"""11-Step End-of-Semester Jury Prototype combining Kerem's device_core and Zeynep's iot50 mesh."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import roc_auc_score

from device_core.schema_views import (
    ACTIVE_SCHEMA_ID,
    ACTIVE_SCHEMA_SHA256,
    load_schema_manifest,
    verify_active_schema,
)
from device_core.versions import VerdictConflict
from iot50.alarm import AlarmVote, CollaborativeAlarmAggregator
from iot50.compression import make_shared_mask
from iot50.hetero_data import build_50_device_manifest, make_synthetic_fleet
from iot50.numpy_ae import DEFAULT_HIDDEN, DEFAULT_INPUT_DIM, create_initial_weights

from .node import UnifiedIoTNode


def _load_real_subset(data_root: Path, n_devices: int) -> tuple[List[dict], Dict[str, dict]]:
    """Load a balanced heterogeneous subset spanning nbaiot10_full, medbiot32_mac, and medbiot9."""
    full_manifest = build_50_device_manifest(data_root)
    picks: List[dict] = []
    by_ds: Dict[str, List[dict]] = {}
    for entry in full_manifest:
        by_ds.setdefault(entry["dataset"], []).append(entry)

    # Round-robin across available datasets so the subset is maximally heterogeneous
    quotas = [("nbaiot10_full", 3), ("medbiot32_mac", 3), ("medbiot9", 2)]
    for ds_name, q in quotas:
        for item in by_ds.get(ds_name, [])[:q]:
            if len(picks) < n_devices:
                picks.append(item)
    if len(picks) < n_devices:
        picked_ids = {p["device_id"] for p in picks}
        for entry in full_manifest:
            if entry["device_id"] not in picked_ids and len(picks) < n_devices:
                picks.append(entry)

    bundle: Dict[str, dict] = {}
    for entry in picks:
        z = np.load(entry["npz_path"])
        atk_keys = sorted([k for k in z.files if k.startswith("atk_")])
        atk_parts = [np.asarray(z[k], dtype=np.float32) for k in atk_keys if len(z[k]) > 0]
        if atk_parts:
            atk_all = np.concatenate(atk_parts, axis=0)
            if len(atk_all) > 200:
                idx = np.linspace(0, len(atk_all) - 1, 200, dtype=np.int64)
                atk_all = atk_all[idx]
        else:
            atk_all = np.empty((0, DEFAULT_INPUT_DIM), dtype=np.float32)
        bundle[entry["device_id"]] = {
            "train": np.asarray(z["train"][:400], dtype=np.float32).copy(),
            "accept_val": np.asarray(z["accept_val"][:200], dtype=np.float32).copy(),
            "test_benign": np.asarray(z["test_benign"][:120], dtype=np.float32).copy(),
            "test_attack": atk_all.copy(),
        }
        z.close()
    return picks, bundle


def run_11_step_jury_demo(
    data_root: Optional[str] = None,
    *,
    profile: str = "zeynep_relu_adam_asinh",
    synthetic: bool = False,
    n_devices: int = 8,
    seed: int = 42,
) -> dict:
    """Execute the exact 11-step End-of-Semester Jury Scenario end-to-end."""
    t0 = time.perf_counter()
    data_mode = "synthetic"
    resolved_root = Path(data_root) if data_root else Path(r"D:\fliot_data\processed")

    if not synthetic and (resolved_root / "nbaiot10_full" / "meta.json").exists():
        manifest, bundle = _load_real_subset(resolved_root, n_devices=max(5, int(n_devices)))
        data_mode = "real_nbaiot_medbiot"
    else:
        manifest, bundle = make_synthetic_fleet(
            n_devices=max(5, int(n_devices)),
            data_seed=seed + 101,
            input_dim=DEFAULT_INPUT_DIM,
            n_train=180,
            n_eval=80,
        )
        data_mode = "synthetic"

    steps: List[dict] = []

    # ── STEP 1: System startup & strict aligned_80_jit SHA-256 contract verification
    schema_manifest = load_schema_manifest()
    jit_cols = schema_manifest["schemas"]["aligned_80_jit"]["columns"]
    h_cols = schema_manifest["schemas"]["aligned_80_h"]["columns"]
    verified_sha = verify_active_schema(jit_cols, ACTIVE_SCHEMA_ID)
    rejected_wrong_schema = False
    try:
        verify_active_schema(h_cols, "aligned_80_h")
    except ValueError:
        rejected_wrong_schema = True

    init_w = create_initial_weights(model_seed=seed, input_dim=DEFAULT_INPUT_DIM, hidden=DEFAULT_HIDDEN)
    shared_mask, mask_meta = make_shared_mask("erk_like", init_w, target_active=10_000, mask_seed=900)

    nodes: List[UnifiedIoTNode] = [
        UnifiedIoTNode(
            device_idx=entry["device_idx"],
            device_id=entry["device_id"],
            dataset=entry["dataset"],
            profile=profile,
            run_id="jury-11step",
            model_seed=seed,
            shared_mask=shared_mask,
        )
        for entry in manifest
    ]
    # Primary receiver node = nodes[0]; malicious peer = last node (never leaked into defense!)
    rx_node = nodes[0]
    mal_idx_pos = len(nodes) - 1
    mal_node = nodes[mal_idx_pos]
    honest_peers = nodes[1:mal_idx_pos]

    try:
        steps.append({
            "step": 1,
            "id": "schema_startup",
            "title": "Sistem Başlatma & Şema Sözleşmesi Doğrulaması",
            "status": "PASS" if (verified_sha == ACTIVE_SCHEMA_SHA256 and rejected_wrong_schema) else "FAIL",
            "metrics": {
                "schema_id": ACTIVE_SCHEMA_ID,
                "order_sha256": verified_sha,
                "rejected_aligned_80_h": rejected_wrong_schema,
                "n_devices": len(nodes),
                "data_mode": data_mode,
                "datasets": sorted({n.dataset for n in nodes}),
            },
        })

        # ── STEP 2: Benign warmup (v0 initialized, fixed 99th percentile threshold)
        warmup_stats = []
        for n in nodes:
            sp = bundle[n.device_id]
            ws = n.warmup(sp["train"], sp["accept_val"], epochs=3, batch_size=32)
            warmup_stats.append(ws)
        steps.append({
            "step": 2,
            "id": "benign_warmup",
            "title": "Normal Davranış Öğrenimi (Warmup v0 & Sabit %99 Eşik)",
            "status": "PASS" if all(n.online_version == 0 and n.frozen_version == 0 for n in nodes) else "FAIL",
            "metrics": {
                "profile": profile,
                "mean_train_loss": round(float(np.mean([w["train_loss"] for w in warmup_stats])), 5),
                "mean_threshold_99": round(float(np.mean([w["threshold_99"] for w in warmup_stats])), 5),
                "rx_v0_sha256": rx_node.adapter.initial[:16],
                "mask_active_params": mask_meta["active_params"],
            },
        })

        # ── STEP 3: New traffic arrives & immutable first_score logged in SQLite
        sp_rx = bundle[rx_node.device_id]
        y_true: List[int] = []
        y_score: List[float] = []
        n_stream_each = min(20, len(sp_rx["test_benign"]), len(sp_rx["test_attack"]))
        for i in range(n_stream_each):
            obs_b = rx_node.observe_event(f"ev_benign_{i:02d}", sp_rx["test_benign"][i])
            y_true.append(0)
            y_score.append(obs_b["online_score"])
        for i in range(n_stream_each):
            obs_a = rx_node.observe_event(f"ev_attack_{i:02d}", sp_rx["test_attack"][i])
            y_true.append(1)
            y_score.append(obs_a["online_score"])
        auroc = float(roc_auc_score(y_true, y_score)) if len(set(y_true)) == 2 else 0.0
        atk_scores = [s for y, s in zip(y_true, y_score) if y == 1]
        tpr_at_thr = float(np.mean([s > rx_node.threshold_99 for s in atk_scores])) if atk_scores else 0.0

        # Verify immutable first_score (replay same event id -> duplicate=True, identical score)
        replay_check = rx_node.observe_event("ev_benign_00", sp_rx["test_benign"][0])
        steps.append({
            "step": 3,
            "id": "stream_scoring",
            "title": "Yeni Trafik Akışı & Değişmez İlk Puan Kaydı (SQLite)",
            "status": "PASS" if (replay_check["duplicate"] and auroc > 0.70) else "FAIL",
            "metrics": {
                "events_scored": int(2 * n_stream_each),
                "stream_auroc_pct": round(auroc * 100.0, 2),
                "stream_tpr_pct": round(tpr_at_thr * 100.0, 2),
                "immutable_replay_duplicate": replay_check["duplicate"],
                "rx_threshold_99": round(rx_node.threshold_99, 5),
            },
        })

        # ── STEP 4: Delayed independent normal approval -> continuous learning (v0 -> v1 -> v2)
        c1 = rx_node.confirm_event("ev_benign_00", "normal")
        c2 = rx_node.confirm_event("ev_benign_01", "normal")
        dup_res = rx_node.confirm_event("ev_benign_00", "normal")
        conflict_blocked = False
        try:
            rx_node.confirm_event("ev_benign_00", "attack")
        except VerdictConflict:
            conflict_blocked = True
        # Confirm attack event as attack -> NO_UPDATE
        c_atk = rx_node.confirm_event("ev_attack_00", "attack")
        # Also let honest peers advance 1 local event each so their gossip deltas are non-zero
        for hp in honest_peers:
            sp_h = bundle[hp.device_id]
            hp.observe_event(f"h_ev_{hp.device_idx}", sp_h["test_benign"][0])
            hp.confirm_event(f"h_ev_{hp.device_idx}", "normal")
        # Snapshot rx_node's frozen first score for ev_benign_00
        first_score_locked = rx_node.db.execute(
            "SELECT score, scored_at FROM records WHERE rid='ev_benign_00' AND stream=?",
            (rx_node.online_stream.key,),
        ).fetchone()
        steps.append({
            "step": 4,
            "id": "continuous_learning",
            "title": "Sürekli Öğrenme (Gecikmeli Onay, Frozen/Online Ayrımı, Makbuz)",
            "status": "PASS" if (
                rx_node.online_version == 2
                and rx_node.frozen_version == 0
                and dup_res["online_result"] == "DUPLICATE"
                and conflict_blocked
                and c_atk["online_result"] == "NO_UPDATE"
                and int(first_score_locked[1]) == 0
            ) else "FAIL",
            "metrics": {
                "online_version": rx_node.online_version,
                "frozen_version": rx_node.frozen_version,
                "duplicate_status": dup_res["online_result"],
                "conflict_blocked": conflict_blocked,
                "attack_verdict_result": c_atk["online_result"],
                "inbox_receipts": len(rx_node.inbox.receipts),
            },
        })

        # ── STEP 5: Honest compressed gossip (2,286 B, 26.47×) + dual-phase Ledger (<= 512 KiB)
        rx_val_norm = rx_node.transform(sp_rx["accept_val"])
        round_base_w = rx_node.active_weights()
        base_ver_r1 = rx_node.online_version
        honest_packets = [
            hp.create_gossip_packet(
                round_idx=1,
                dst_idx=rx_node.device_idx,
                attack_type="none",
                base_weights=round_base_w,
                base_version=base_ver_r1,
            )
            for hp in honest_peers
        ]
        r1 = rx_node.process_gossip_round(
            round_idx=1,
            packets=honest_packets,
            expected_base_version=base_ver_r1,
            X_val_norm=rx_val_norm,
        )
        cmeta = honest_packets[0]["compression"]
        led = r1["ledger"]
        steps.append({
            "step": 5,
            "id": "honest_gossip",
            "title": "Sıkıştırılmış Gossip Paylaşımı (2.286 B / 26,47×) & Çift Fazlı Ledger",
            "status": "PASS" if (
                r1["committed"]
                and led["status"] == "UYGUN"
                and led["device_peak"] <= 512 * 1024
                and cmeta["wire_bytes"] == 2286
            ) else "FAIL",
            "metrics": {
                "committed": r1["committed"],
                "online_version_after": rx_node.online_version,
                "wire_bytes": cmeta["wire_bytes"],
                "compression_ratio": cmeta["compression_ratio"],
                "num_frags_1200": cmeta["num_frags_1200"],
                "reassembly_peak_bytes": r1["reassembly_peak_bytes"],
                "ledger_status": led["status"],
                "ledger_training_peak_kib": led["training_peak_kib"],
                "ledger_merge_peak_kib": led["merge_peak_kib"],
                "ledger_device_peak_bytes": led["device_peak"],
                "ledger_budget_limit_kib": led["budget_limit_kib"],
            },
        })

        # ── STEP 6: Malicious injection (sign_flip) + stale-base gossip test against single-writer guard
        ver_before_attack = rx_node.online_version
        sha_before_attack = rx_node.active_state_sha256
        stale_pkt = mal_node.create_gossip_packet(
            round_idx=2,
            dst_idx=rx_node.device_idx,
            attack_type="sign_flip",
            base_weights=round_base_w,
            base_version=max(0, ver_before_attack - 1),
        )
        stale_res = rx_node.process_gossip_round(
            round_idx=2,
            packets=[stale_pkt],
            expected_base_version=max(0, ver_before_attack - 1),
            X_val_norm=rx_val_norm,
        )
        # Fresh-version malicious sign_flip packet
        # Construct honest mesh direction (w_after_R1 - w_before_R1) extrapolated forward
        # so the malicious Byzantine insider genuinely flips the accepted mesh direction.
        mal_base_w = rx_node.active_weights()
        w_prev_r1 = rx_node._prev_round_weights or round_base_w
        mal_honest_dir = {
            k: (mal_base_w[k] + (mal_base_w[k] - w_prev_r1[k])).astype(np.float32)
            for k in sorted(mal_base_w.keys())
        }
        mal_node.codec.reset_residual()
        mal_pkt_r2 = mal_node.create_gossip_packet(
            round_idx=2,
            dst_idx=rx_node.device_idx,
            attack_type="sign_flip",
            base_weights=mal_base_w,
            pub_weights=mal_honest_dir,
            base_version=ver_before_attack,
        )
        steps.append({
            "step": 6,
            "id": "malicious_injection",
            "title": "Kötü Niyetli Güncelleme Enjeksiyonu (Sign-Flip) & Eski Sürüm Testi",
            "status": "PASS" if (stale_res["reason"] == "stale_base_rejected") else "FAIL",
            "metrics": {
                "attacker_device_id": mal_node.device_id,
                "attack_type": "sign_flip",
                "stale_base_reason": stale_res["reason"],
                "stale_base_rejected_count": rx_node.stale_base_rejected,
                "wire_bytes": mal_pkt_r2["compression"]["wire_bytes"],
            },
        })

        # ── STEP 7: Honest peers reject malicious update; active version & SHA-256 unchanged
        r2 = rx_node.process_gossip_round(
            round_idx=2,
            packets=[mal_pkt_r2],
            expected_base_version=ver_before_attack,
            X_val_norm=rx_val_norm,
        )
        mal_dec = r2["per_peer"][0] if r2["per_peer"] else {}
        steps.append({
            "step": 7,
            "id": "byzantine_rejection",
            "title": "Byzantine Savunma Reddi & Model Bütünlüğünün Korunması",
            "status": "PASS" if (
                not r2["committed"]
                and rx_node.online_version == ver_before_attack
                and rx_node.active_state_sha256 == sha_before_attack
                and mal_dec.get("accepted") is False
            ) else "FAIL",
            "metrics": {
                "rejected": not bool(mal_dec.get("accepted", True)),
                "reject_reason": mal_dec.get("reason", "unknown"),
                "evidence": mal_dec.get("evidence", 0.0),
                "trust_after_round2": mal_dec.get("trust_after"),
                "version_unchanged": rx_node.online_version == ver_before_attack,
                "sha256_unchanged": rx_node.active_state_sha256 == sha_before_attack,
            },
        })

        # ── STEP 8: Repeated malicious rounds -> asymmetric trust drop -> quarantine + k-of-n alarm
        trust_curve = [float(mal_dec.get("trust_after", rx_node.trust.score(mal_node.device_idx)))]
        quarantine_round: Optional[int] = 2 if (mal_node.device_idx in r2["quarantined_peers"]) else None
        for r_idx in (3, 4, 5):
            # Malicious insider injects a fresh sign_flip opposite to the benign gradient direction
            mal_node.codec.reset_residual()
            mp = mal_node.create_gossip_packet(
                round_idx=r_idx,
                dst_idx=rx_node.device_idx,
                attack_type="sign_flip",
                base_weights=rx_node.active_weights(),
                pub_weights=mal_honest_dir,
                base_version=rx_node.online_version,
            )
            rr = rx_node.process_gossip_round(
                round_idx=r_idx,
                packets=[mp],
                expected_base_version=rx_node.online_version,
                X_val_norm=rx_val_norm,
            )
            if rr["per_peer"]:
                trust_curve.append(float(rr["per_peer"][0]["trust_after"]))
            if quarantine_round is None and mal_node.device_idx in rr["quarantined_peers"]:
                quarantine_round = r_idx

        # Also validate k-of-n (k=3) collaborative alarm ignoring quarantined sender
        alarm_agg = CollaborativeAlarmAggregator(k_required=3, ttl_us=250_000)
        q_set = rx_node.trust.quarantined_peers()
        for hp in honest_peers[:3]:
            alarm_agg.ingest(AlarmVote(f"a_{hp.device_idx}", 1, hp.device_idx, 0, 0, 20_000, True), quarantined=q_set)
        alarm_agg.ingest(AlarmVote("a_mal", 1, mal_node.device_idx, 0, 0, 20_000, False), quarantined=q_set)
        alarm_agg.ingest(AlarmVote("a_stale", 1, honest_peers[0].device_idx, 0, 0, 400_000, True), quarantined=q_set)
        alarm_confirmed, n_pos, n_valid = alarm_agg.evaluate_window(1)
        steps.append({
            "step": 8,
            "id": "trust_quarantine",
            "title": "Asimetrik Güven Düşüşü, Karantina & k-of-n Ortak Alarm",
            "status": "PASS" if (
                mal_node.device_idx in q_set
                and alarm_confirmed
                and alarm_agg.stats["dropped_quarantined"] == 1
                and alarm_agg.stats["dropped_ttl"] == 1
            ) else "FAIL",
            "metrics": {
                "quarantined_device_indices": sorted(q_set),
                "attacker_quarantined": mal_node.device_idx in q_set,
                "quarantine_round": quarantine_round,
                "attacker_trust_curve": trust_curve,
                "final_attacker_trust": trust_curve[-1],
                "alarm_k_of_n_confirmed": alarm_confirmed,
                "alarm_valid_positive_votes": n_pos,
                "alarm_dropped_quarantined": alarm_agg.stats["dropped_quarantined"],
                "alarm_dropped_ttl": alarm_agg.stats["dropped_ttl"],
            },
        })

        # ── STEP 9: Traffic exhausted -> clean transition ACTIVE -> WAITING (state preserved)
        ver_before_wait = rx_node.online_version
        sha_before_wait = rx_node.active_state_sha256
        wait_snap = rx_node.pause_to_waiting()
        steps.append({
            "step": 9,
            "id": "idle_waiting",
            "title": "Trafik Kesildiğinde Bekleme Modu (WAITING, Durum Korunarak)",
            "status": "PASS" if (
                wait_snap["status"] == "WAITING"
                and wait_snap["online_version"] == ver_before_wait
                and wait_snap["active_state_sha256"] == sha_before_wait
            ) else "FAIL",
            "metrics": wait_snap,
        })

        # ── STEP 10: New traffic resumes WAITING -> ACTIVE + verified SQLite rollback
        resume_res = rx_node.resume_with_event("ev_resume_01", sp_rx["test_benign"][min(21, len(sp_rx["test_benign"]) - 1)])
        confirm_res = rx_node.confirm_event("ev_resume_01", "normal")
        rb_res = rx_node.rollback_online(
            target_version=0,
            reason="jury_demo_rollback_verification",
            request_id="rb-jury-001",
        )
        steps.append({
            "step": 10,
            "id": "resume_and_rollback",
            "title": "Yeniden Başlatmadan Devam (ACTIVE) & SQLite Geri Alma (Rollback)",
            "status": "PASS" if (
                resume_res["status"] == "ACTIVE"
                and confirm_res["online_result"] == "UPDATED"
                and rb_res["chain_valid"]
                and rb_res["new_version"] > rb_res["previous_version"]
            ) else "FAIL",
            "metrics": {
                "resumed_state": resume_res["status"],
                "post_resume_confirm": confirm_res["online_result"],
                "rollback": rb_res,
            },
        })

        # ── STEP 11: Unified audit export for live dashboard
        rx_audit = rx_node.audit_snapshot()
        all_prev_pass = all(s["status"] == "PASS" for s in steps)
        steps.append({
            "step": 11,
            "id": "dashboard_export",
            "title": "Birleşik Dashboard Telemetrisi & Kriptografik Zincir Özeti",
            "status": "PASS" if (all_prev_pass and rx_audit["chain_valid"]) else "FAIL",
            "metrics": {
                "online_chain_length": rx_audit["online_chain_length"],
                "frozen_chain_length": rx_audit["frozen_chain_length"],
                "version_kinds": rx_audit["version_kinds"],
                "total_records": rx_audit["total_records"],
                "inbox_receipts": rx_audit["inbox_receipts"],
                "stale_base_rejected": rx_audit["stale_base_rejected"],
                "ledger_status": rx_audit["ledger_status"],
                "ledger_peak_bytes": rx_audit["ledger_peak_bytes"],
                "chain_valid": rx_audit["chain_valid"],
            },
        })

        elapsed_s = round(time.perf_counter() - t0, 3)
        return {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "data_mode": data_mode,
            "profile": profile,
            "schema_id": ACTIVE_SCHEMA_ID,
            "order_sha256": ACTIVE_SCHEMA_SHA256,
            "n_devices": len(nodes),
            "elapsed_sec": elapsed_s,
            "all_passed": all(s["status"] == "PASS" for s in steps),
            "steps_passed": sum(1 for s in steps if s["status"] == "PASS"),
            "steps_total": len(steps),
            "steps": steps,
            "rx_node_audit": rx_audit,
        }
    finally:
        for n in nodes:
            n.close()
