"""UnifiedIoTNode: bridges Kerem's SQLite/History/Ledger core with Zeynep's distributed FL-IoT mesh."""
from __future__ import annotations

import json
import math
import sqlite3
from typing import Dict, List, Optional, Tuple

import numpy as np

from device_core.engine import VersionedUpdate
from device_core.ledger import TARGET, Identity, Ledger
from device_core.local_handoff import LocalInbox
from device_core.model_contract import digest, pair
from device_core.schema_views import ACTIVE_SCHEMA_ID, ACTIVE_SCHEMA_SHA256
from device_core.stream_core import DeviceStream, create_streams
from device_core.versions import (
    History,
    create_history,
    next_activation,
)
from iot50.adaptive_scheduler import ResourceAwareScheduler
from iot50.alarm import CollaborativeAlarmAggregator
from iot50.attacks import corrupt_published_weights
from iot50.compression import ErrorFeedbackCodec, make_shared_mask
from iot50.defense import DefenseConfig, aggregate_and_validate_round
from iot50.numpy_ae import (
    DEFAULT_HIDDEN,
    DEFAULT_INPUT_DIM,
    NumPyAutoencoder,
    clone_state,
    state_nbytes_fp32,
    state_sha256,
)
from iot50.transport import (
    DEFAULT_REASSEMBLY_CAP_BYTES,
    BoundedReassemblyBuffer,
    MessageFragment,
    frag_checksum,
    fragment_payload,
)
from iot50.trust_bandit import BanditSelector, TrustManager

from .ae_adapter import NumPyAEAdapter, make_ae_spec


def _fit_robust_asinh(X_train: np.ndarray, iqr_floor: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    tr = np.asarray(X_train, dtype=np.float32)
    med = np.median(tr, axis=0).astype(np.float32)
    iqr = np.maximum(
        np.percentile(tr, 75, axis=0) - np.percentile(tr, 25, axis=0),
        float(iqr_floor),
    ).astype(np.float32)
    return med, iqr


def _transform_robust_asinh(X: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    z = (arr - med) / iqr
    return np.arcsinh(z).astype(np.float32)


class UnifiedIoTNode:
    """One heterogeneous IoT node uniting:

    - Kerem's core: SQLite `DeviceStream`, append-only `History` (`learn`/`gossip_merge`/`rollback`),
      immutable first scores, `LocalInbox` (`VersionedUpdate` receipts), and dual-phase `Ledger`.
    - Zeynep's stack: FP32 `NumPyAutoencoder` (`aligned_80_jit`), `ERK-like` shared mask + Top-K `int8`
      + Error Feedback (`2,286 B`, `26.47×`), `90 KiB` `BoundedReassemblyBuffer`, full defense pipeline,
      asymmetric trust + quarantine + drift detection, UCB/Thompson bandit, `k-of-n` alarm, and
      `ResourceAwareScheduler` (`WAITING <-> ACTIVE`, single-writer `model_version` guard).
    """

    def __init__(
        self,
        device_idx: int,
        device_id: str,
        *,
        dataset: str = "synthetic",
        profile: str = "zeynep_relu_adam_asinh",
        run_id: str = "jury-demo-v1",
        model_seed: int = 42,
        mask_seed: int = 900,
        shared_mask: Optional[Dict[str, np.ndarray]] = None,
        defense_cfg: Optional[DefenseConfig] = None,
        db_path: str = ":memory:",
    ):
        self.device_idx = int(device_idx)
        self.device_id = str(device_id)
        self.dataset = str(dataset)
        self.profile_id = str(profile)
        self.run_id = str(run_id)
        self.model_seed = int(model_seed)
        self.mask_seed = int(mask_seed)

        self.db = sqlite3.connect(db_path)
        create_streams(self.db)
        create_history(self.db)

        self.adapter = NumPyAEAdapter(profile=profile, model_seed=model_seed)
        self.spec = make_ae_spec(self.adapter)
        self.contract_json = json.dumps(self.spec, sort_keys=True)
        self.contract_digest = digest(
            {k: self.spec[k] for k in ("api", "model", "schema_id", "order_sha256", "representation", "method")}
        )

        self._med: Optional[np.ndarray] = None
        self._iqr: Optional[np.ndarray] = None
        self.threshold_99: float = 1.0
        self._val_norm: Optional[np.ndarray] = None

        self.frozen_history: Optional[History] = None
        self.online_history: Optional[History] = None
        self.frozen_stream: Optional[DeviceStream] = None
        self.online_stream: Optional[DeviceStream] = None

        # Shared ERK-like pruning mask (10,000 active params) & Top-K int8 + EF codec
        if shared_mask is None:
            init_w = self.adapter.weights_of(self.adapter.initial)
            self.shared_mask, self.mask_meta = make_shared_mask("erk_like", init_w, target_active=10_000, mask_seed=mask_seed)
        else:
            self.shared_mask = {k: np.array(v, dtype=np.float32, copy=True) for k, v in shared_mask.items()}
            active = int(sum(int((v > 0.5).sum()) for v in self.shared_mask.values()))
            self.mask_meta = {"mask_type": "erk_like", "active_params": active, "total_params": 15_128}
        self.codec = ErrorFeedbackCodec(self.shared_mask, topk_ratio=0.10, error_feedback=True)
        self.reassembly = BoundedReassemblyBuffer(ttl_us=250_000, max_bytes=DEFAULT_REASSEMBLY_CAP_BYTES)

        self.defense_cfg = defense_cfg or DefenseConfig(
            use_clip=True,
            clip_tau=10.0,
            use_cosine=True,
            cos_min=0.0,
            use_single_val=True,
            rel_tol=0.05,
            use_trimmed_mean=True,
            trim_beta=0.20,
            use_trust=True,
            use_combined_val=True,
            combined_rel_tol=0.05,
            mix_w=0.10,
            total_ext_weight=0.15,
            use_low_trust_budget=True,
        )
        self.trust = TrustManager(
            t_min=0.05,
            t_max=0.95,
            t_init=0.25,
            eta_up=0.10,
            eta_down=0.45,
            quarantine_enter=0.22,
            quarantine_exit=0.27,
            enable_drift_detection=True,
        )
        self.bandit = BanditSelector(device_idx=self.device_idx, mode="thompson", pool_size=15, k_select=6, n_explore=2)
        self.alarm_agg = CollaborativeAlarmAggregator(k_required=3, ttl_us=250_000)
        self.scheduler = ResourceAwareScheduler(
            mem_limit_bytes=TARGET,
            optimizer=self.adapter.profile["optimizer"],
        )
        self.inbox = LocalInbox(allowed_devices={"*"}, allow_gossip=True, allow_rollback=True)
        self.last_ledger_summary: Optional[dict] = None
        self.ledger_history: List[dict] = []
        self._msg_seq = 0
        self._round_base_weights: Optional[Dict[str, np.ndarray]] = None
        self._prev_round_weights: Optional[Dict[str, np.ndarray]] = None
        self.last_compression_meta: Optional[dict] = None
        self.stale_base_rejected: int = 0

    def close(self) -> None:
        self.db.close()

    @property
    def online_version(self) -> int:
        return int(self.online_stream.snapshot[1]) if self.online_stream is not None else 0

    @property
    def frozen_version(self) -> int:
        return int(self.frozen_stream.snapshot[1]) if self.frozen_stream is not None else 0

    @property
    def active_state_sha256(self) -> str:
        assert self.online_stream is not None
        return str(self.online_stream.snapshot[0])

    def active_weights(self) -> Dict[str, np.ndarray]:
        return self.adapter.weights_of(self.active_state_sha256)

    def _new_ae(self) -> NumPyAutoencoder:
        ae = NumPyAutoencoder(
            input_dim=DEFAULT_INPUT_DIM,
            hidden=DEFAULT_HIDDEN,
            optimizer=self.adapter.profile["optimizer"],
            lr=self.adapter.profile["lr"],
            activation=self.adapter.profile["activation"],
        )
        ae.set_mask(self.shared_mask)
        return ae

    def _emit_receipt(self, base_version: int, new_version: int, kind: str, state_sha: str) -> dict:
        uid = digest(["A07-v1", self.run_id, self.spec["experiment"], self.device_id, new_version, kind])
        upd = VersionedUpdate(
            update_id=uid,
            experiment=self.spec["experiment"],
            device=self.device_id,
            contract=self.contract_digest,
            base_version=int(base_version),
            new_version=int(new_version),
            kind=kind,
            state_sha256=state_sha,
        )
        return self.inbox.submit(upd)

    def warmup(
        self,
        X_train_raw: np.ndarray,
        X_val_raw: np.ndarray,
        *,
        epochs: int = 3,
        batch_size: int = 32,
    ) -> dict:
        """Fit per-device `device_robust_asinh` STRICTLY on `X_train_raw`, train v0, lock streams."""
        self._med, self._iqr = _fit_robust_asinh(X_train_raw)
        X_tr_norm = _transform_robust_asinh(X_train_raw, self._med, self._iqr)
        X_val_norm = _transform_robust_asinh(X_val_raw, self._med, self._iqr)
        self._val_norm = X_val_norm

        ae = self._new_ae()
        ae.load_state(self.adapter.weights_of(self.adapter.initial))
        loss_val = ae.train_round(
            X_tr_norm,
            round_idx=0,
            train_seed=self.model_seed,
            device_idx=self.device_idx,
            local_epochs=epochs,
            batch_size=batch_size,
        )
        w0 = ae.get_state()
        self.adapter = NumPyAEAdapter(profile=self.profile_id, model_seed=self.model_seed, initial_weights=w0)
        self.spec = make_ae_spec(self.adapter)
        self.contract_json = json.dumps(self.spec, sort_keys=True)
        self.contract_digest = digest(
            {k: self.spec[k] for k in ("api", "model", "schema_id", "order_sha256", "representation", "method")}
        )
        self.threshold_99 = self.adapter.compute_threshold_99(self.adapter.initial, X_val_norm)
        self._round_base_weights = clone_state(w0)
        self._prev_round_weights = None

        with self.db:
            self.frozen_history = History(self.db, self.run_id, self.device_id, "frozen", self.spec, self.adapter)
            self.online_history = History(self.db, self.run_id, self.device_id, "online", self.spec, self.adapter)
            self.frozen_stream = DeviceStream(
                self.db,
                self.adapter,
                run=self.spec["experiment"],
                device=self.device_id,
                arm="frozen",
                contract=self.contract_json,
                width=DEFAULT_INPUT_DIM,
                initial=self.spec["initial"],
                threshold=self.spec["threshold"],
                create=True,
                history=self.frozen_history,
            )
            self.online_stream = DeviceStream(
                self.db,
                self.adapter,
                run=self.spec["experiment"],
                device=self.device_id,
                arm="online",
                contract=self.contract_json,
                width=DEFAULT_INPUT_DIM,
                initial=self.spec["initial"],
                threshold=self.spec["threshold"],
                create=True,
                history=self.online_history,
            )

        self.scheduler.model_version = 0
        self.scheduler._set_state("ACTIVE", "warmup_complete")
        return {
            "device_id": self.device_id,
            "dataset": self.dataset,
            "train_loss": round(loss_val, 6),
            "threshold_99": round(self.threshold_99, 6),
            "v0_sha256": self.adapter.initial,
            "n_train": int(len(X_tr_norm)),
            "n_val": int(len(X_val_norm)),
        }

    def transform(self, x_raw: np.ndarray) -> np.ndarray:
        assert self._med is not None and self._iqr is not None, "Önce warmup() çağrılmalı"
        return _transform_robust_asinh(x_raw, self._med, self._iqr)

    def observe_event(self, rid: str, x_raw: np.ndarray, *, role: str = "stream") -> dict:
        assert self.frozen_stream is not None and self.online_stream is not None
        x_norm = self.transform(np.asarray(x_raw, dtype=np.float32).reshape(1, DEFAULT_INPUT_DIM))[0]
        feat = tuple(float(v) for v in x_norm.tolist())
        with self.db:
            obs_f = self.frozen_stream.observe(rid, feat, contract=self.contract_json, role=role)
            obs_o = self.online_stream.observe(rid, feat, contract=self.contract_json, role=role)
        self.scheduler._set_state("ACTIVE", "stream_event_observed")
        self.scheduler.events_processed += 1
        is_alarm = bool(obs_o.score > self.threshold_99)
        if is_alarm and not obs_o.duplicate:
            self.scheduler.alerts_raised += 1
        return {
            "rid": rid,
            "online_score": float(obs_o.score),
            "frozen_score": float(obs_f.score),
            "threshold": float(self.threshold_99),
            "is_alarm": is_alarm,
            "online_version": int(obs_o.version),
            "frozen_version": int(obs_f.version),
            "duplicate": bool(obs_o.duplicate),
        }

    def confirm_event(self, rid: str, verdict: str) -> dict:
        assert self.frozen_stream is not None and self.online_stream is not None
        base_v = self.online_version
        with self.db:
            act = next_activation(self.db)
            res_f = self.frozen_stream.confirm(rid, verdict)
            res_o = self.online_stream.confirm(rid, verdict, activation=act)
        receipt = None
        if res_o == "UPDATED":
            new_v = self.online_version
            self.scheduler.model_version = new_v
            self.scheduler.local_updates += 1
            receipt = self._emit_receipt(base_v, new_v, "learn", self.active_state_sha256)
        return {
            "rid": rid,
            "verdict": verdict,
            "frozen_result": res_f,
            "online_result": res_o,
            "online_version": self.online_version,
            "frozen_version": self.frozen_version,
            "receipt": receipt,
        }

    def create_gossip_packet(
        self,
        round_idx: int,
        dst_idx: int,
        *,
        attack_type: str = "none",
        honest_refs: Optional[List[Dict[str, np.ndarray]]] = None,
        base_weights: Optional[Dict[str, np.ndarray]] = None,
        pub_weights: Optional[Dict[str, np.ndarray]] = None,
        base_version: Optional[int] = None,
        send_us: int = 0,
        deliver_us: int = 15_000,
    ) -> dict:
        """Encode local update (or attack delta) via `ERK-like + Top-K int8 + EF` into fragmented packet."""
        w_base = clone_state(base_weights if base_weights is not None else self._round_base_weights or self.active_weights())
        w_curr = clone_state(pub_weights) if pub_weights is not None else self.active_weights()
        if attack_type != "none":
            w_pub = corrupt_published_weights(
                attack_type=attack_type,
                w_pub=w_curr,
                w_init=w_base,
                honest_weights_list=honest_refs or [],
                strength=8.0,
                round_idx=round_idx,
            )
        else:
            # Ensure honest delta is non-zero after warmup if needed by caller
            w_pub = w_curr

        # Encode relative to shared round base
        blob, cmeta = self.codec.encode_delta(w_pub, w_base)
        self.last_compression_meta = cmeta
        self._msg_seq += 1
        msg_id = f"r{round_idx}_s{self.device_idx}_d{dst_idx}_q{self._msg_seq}"
        chunks = fragment_payload(blob, frag_payload_bytes=1200)
        frags = [
            MessageFragment(
                msg_id=msg_id,
                seq_no=self._msg_seq,
                round_idx=int(round_idx),
                src=self.device_idx,
                dst=int(dst_idx),
                frag_idx=fi,
                total_frags=len(chunks),
                send_us=int(send_us),
                deliver_us=int(deliver_us),
                payload=ch,
                checksum=frag_checksum(ch),
            )
            for fi, ch in enumerate(chunks)
        ]
        return {
            "msg_id": msg_id,
            "src_idx": self.device_idx,
            "src_device": self.device_id,
            "round_idx": int(round_idx),
            "base_version": int(self.online_version if base_version is None else base_version),
            "schema_id": ACTIVE_SCHEMA_ID,
            "order_sha256": ACTIVE_SCHEMA_SHA256,
            "base_state_sha256": state_sha256(w_base),
            "frags": frags,
            "compression": cmeta,
            "w_base": w_base,
        }

    def _run_dual_phase_ledger(self, round_idx: int) -> dict:
        """Execute Kerem's exact `Ledger` across BOTH `training` and `merge` phases."""
        ident = Identity(
            run_id="jury_demo",
            device=f"dev_{self.device_idx:02d}",
            experiment="A02_aligned_80_jit",
            arm="online",
        )
        ledger = Ledger(ident, version=self.online_version)
        model_bytes = state_nbytes_fp32(self.active_weights())  # 60,512 B
        opt_bytes = (2 * model_bytes) if self.adapter.profile["optimizer"] == "adam" else 0
        ef_bytes = int(self.codec.n_active * 4)  # 40,000 B
        mask_bytes = int(self.codec.n_total)  # 15,128 B (1 B/param uint8)
        grad_bytes = model_bytes  # 60,512 B
        # 32-sample forward/backward activations across 80-64-32-8-32-64-80
        act_bytes = 32 * (80 + 64 + 32 + 8 + 32 + 64 + 80) * 4 * 2  # 92,160 B

        h_model = ledger.reserve("model", "ae_weights_fp32", model_bytes, "float32", "active")
        h_opt = None
        if opt_bytes > 0:
            h_opt = ledger.reserve("optimizer", "adam_moments_fp32", opt_bytes, "float32", "active")
        h_ef = ledger.reserve("ef_residual", "ef_active_fp32", ef_bytes, "float32", "active")
        h_mask = ledger.reserve("shared_mask", "erk_mask_u8", mask_bytes, "uint8", "active")
        h_grad = ledger.reserve("gradients", "ae_grads_fp32", grad_bytes, "float32", "training")
        h_act = ledger.reserve("activations", "ae_batch32_acts", act_bytes, "float32", "training")
        ledger.complete_phase(covered=True)

        # Release transient training buffers before gossip merge
        ledger.release(h_grad)
        ledger.release(h_act)

        handoff_meta = ledger.transition()
        h_buf = ledger.reserve("reassembly_buf", "rx_cap_90kib", DEFAULT_REASSEMBLY_CAP_BYTES, "uint8", "merge")
        h_cand = ledger.reserve("candidate_delta", "cand_weights_fp32", model_bytes, "float32", "merge")
        h_val = ledger.reserve("val_scratch", "val_batch32_fp32", 32 * 80 * 4, "float32", "merge")
        ledger.complete_phase(covered=True)

        ledger.release(h_val)
        ledger.release(h_cand)
        ledger.release(h_buf)
        ledger.release(h_mask)
        ledger.release(h_ef)
        if h_opt is not None:
            ledger.release(h_opt)
        ledger.release(h_model)

        summary = ledger.summary()
        summary["round"] = int(round_idx)
        summary["handoff_items"] = handoff_meta
        summary["peak_kib"] = round(summary["peak"] / 1024.0, 2)
        summary["training_peak_kib"] = round(summary["training_peak"] / 1024.0, 2)
        summary["merge_peak_kib"] = round((summary["merge_peak"] or 0) / 1024.0, 2)
        summary["budget_limit_kib"] = round(TARGET / 1024.0, 2)
        self.last_ledger_summary = summary
        self.ledger_history.append(summary)
        return summary

    def process_gossip_round(
        self,
        round_idx: int,
        packets: List[dict],
        *,
        expected_base_version: int,
        X_val_norm: Optional[np.ndarray] = None,
    ) -> dict:
        """Validate schema contract, enforce single-writer guard, run dual-phase Ledger, reassemble, defend, commit."""
        # 1. Schema contract enforcement across all incoming packets
        for pkt in packets:
            if pkt.get("schema_id") != ACTIVE_SCHEMA_ID or pkt.get("order_sha256") != ACTIVE_SCHEMA_SHA256:
                raise ValueError(
                    f"Gossip paket şeması uyuşmuyor: beklenen {ACTIVE_SCHEMA_ID}, gelen {pkt.get('schema_id')}"
                )

        # 2. Single-writer atomic version guard
        if int(expected_base_version) != self.online_version:
            self.stale_base_rejected += 1
            self.scheduler.stale_base_rejected += 1
            return {
                "round": int(round_idx),
                "committed": False,
                "reason": "stale_base_rejected",
                "expected_base_version": int(expected_base_version),
                "current_online_version": self.online_version,
                "active_state_sha256": self.active_state_sha256,
                "per_peer": [],
                "ledger": self.last_ledger_summary,
            }

        # 3. Dual-phase Ledger accounting (training + merge)
        ledger_summary = self._run_dual_phase_ledger(round_idx)

        # 4. Fragment reassembly through hard-capped 90 KiB buffer
        incoming_peers: List[Tuple[int, Dict[str, np.ndarray]]] = []
        reassembly_events: List[str] = []
        for pkt in packets:
            blob = None
            for frag in pkt["frags"]:
                status, maybe_blob, _ = self.reassembly.push(frag)
                reassembly_events.append(status)
                if status == "complete" and maybe_blob is not None:
                    blob = maybe_blob
            if blob is None:
                continue
            w_peer = self.codec.decode_delta_to_state(blob, pkt["w_base"])
            incoming_peers.append((int(pkt["src_idx"]), w_peer))

        # 5. Defense pipeline (clip, cosine, single val, trimmed mean, trust, combined val)
        w_base = self.active_weights()
        ae_tpl = self._new_ae()
        val_x = np.asarray(X_val_norm if X_val_norm is not None else self._val_norm, dtype=np.float32)
        accepted, w_new, per_peer, rsum = aggregate_and_validate_round(
            w_base=w_base,
            w_prev_round=self._prev_round_weights,
            incoming_peers=incoming_peers,
            model_tpl=ae_tpl,
            accept_val_x=val_x,
            cfg=self.defense_cfg,
            trust_scores={src: self.trust.score(src) for src, _ in incoming_peers},
            quarantined=self.trust.quarantined_peers(),
        )

        # 6. Update local-only asymmetric trust & bandit rewards (never reads attacker IDs!)
        trust_updates: List[dict] = []
        for dec in per_peer:
            s = int(dec["src"])
            ev = float(dec.get("evidence", 0.0))
            t_new, in_q = self.trust.update(s, ev, round_idx=round_idx)
            self.bandit.update_reward(s, bool(dec["accepted"]), ev)
            trust_updates.append({
                "src": s,
                "accepted": bool(dec["accepted"]),
                "reason": dec["reason"],
                "evidence": round(ev, 4),
                "trust_after": round(t_new, 4),
                "quarantined": bool(in_q),
            })

        # 7. Atomically commit gossip_merge version if accepted
        committed = False
        new_version = self.online_version
        if accepted:
            self._prev_round_weights = clone_state(w_base)
            self._round_base_weights = clone_state(w_new)
            old_v = self.online_version
            merged_pair = self.adapter.register_external_state(self.spec, w_new, opt_step=old_v + 1)
            merged_digest = digest([round_idx, [d["src"] for d in per_peer if d["accepted"]], merged_pair.state])
            assert self.online_history is not None
            with self.db:
                act = next_activation(self.db)
                new_version = self.online_history.apply_gossip_merge(
                    merged_pair,
                    f"gossip_round_{round_idx}_accepted_{rsum.get('accepted_count', len(incoming_peers))}",
                    act,
                    merged_digest,
                )
            self.scheduler.model_version = new_version
            self.scheduler.gossip_updates += 1
            self._emit_receipt(old_v, new_version, "gossip_merge", merged_pair.state)
            committed = True

        return {
            "round": int(round_idx),
            "committed": committed,
            "reason": "committed" if committed else "all_rejected_or_combined_fail",
            "online_version": new_version,
            "active_state_sha256": self.active_state_sha256,
            "reassembly_peak_bytes": int(self.reassembly.peak_bytes),
            "reassembly_statuses": reassembly_events,
            "per_peer": trust_updates,
            "quarantined_peers": sorted(self.trust.quarantined_peers()),
            "defense_summary": rsum,
            "ledger": ledger_summary,
        }

    def pause_to_waiting(self) -> dict:
        snap = self.scheduler.pause_to_waiting()
        return {
            "device_id": self.device_id,
            "status": snap["status"],
            "online_version": self.online_version,
            "active_state_sha256": self.active_state_sha256,
            "quarantined_peers": sorted(self.trust.quarantined_peers()),
        }

    def resume_with_event(self, rid: str, x_raw: np.ndarray) -> dict:
        obs = self.observe_event(rid, x_raw)
        return {
            "device_id": self.device_id,
            "status": self.scheduler.state,
            "online_version": self.online_version,
            "observation": obs,
        }

    def rollback_online(self, target_version: int, reason: str, request_id: str) -> dict:
        assert self.online_history is not None and self.frozen_history is not None
        prev_v = self.online_version
        with self.db:
            act = next_activation(self.db)
            self.online_history.restore(int(target_version), reason, request_id, act)
            chain_len = self.online_history.validate()
            frozen_len = self.frozen_history.validate()
        new_v = self.online_version
        self.scheduler.model_version = new_v
        self._emit_receipt(prev_v, new_v, "rollback", self.active_state_sha256)
        return {
            "device_id": self.device_id,
            "previous_version": prev_v,
            "target_version": int(target_version),
            "new_version": new_v,
            "active_state_sha256": self.active_state_sha256,
            "online_chain_length": int(chain_len),
            "frozen_chain_length": int(frozen_len),
            "chain_valid": True,
        }

    def audit_snapshot(self) -> dict:
        assert self.online_history is not None and self.frozen_history is not None
        with self.db:
            o_len = self.online_history.validate()
            f_len = self.frozen_history.validate()
        n_records = int(self.db.execute("SELECT COUNT(*) FROM records").fetchone()[0])
        kinds = {
            row[0]: int(row[1])
            for row in self.db.execute("SELECT kind, COUNT(*) FROM versions GROUP BY kind").fetchall()
        }
        return {
            "device_id": self.device_id,
            "dataset": self.dataset,
            "schema_id": ACTIVE_SCHEMA_ID,
            "order_sha256": ACTIVE_SCHEMA_SHA256,
            "scheduler_state": self.scheduler.state,
            "online_version": self.online_version,
            "frozen_version": self.frozen_version,
            "online_chain_length": int(o_len),
            "frozen_chain_length": int(f_len),
            "version_kinds": kinds,
            "total_records": n_records,
            "inbox_receipts": len(self.inbox.receipts),
            "stale_base_rejected": int(self.stale_base_rejected),
            "reassembly_peak_bytes": int(self.reassembly.peak_bytes),
            "quarantined_peers": sorted(self.trust.quarantined_peers()),
            "trust_scores": self.trust.scores_snapshot(),
            "ledger_status": self.last_ledger_summary["status"] if self.last_ledger_summary else "PENDING",
            "ledger_peak_bytes": self.last_ledger_summary["device_peak"] if self.last_ledger_summary else None,
            "chain_valid": True,
        }
