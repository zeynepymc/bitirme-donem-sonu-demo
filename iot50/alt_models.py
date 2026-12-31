"""Alternative lightweight models from Karar dosyası: SNN (LIF + energy) and HDC (bipolar hypervectors).

Zero new dependencies (pure NumPy FP32). Strictly enforces `SRS-ICI-02`, `SRS-DNY-03`,
and deterministic keyed RNG (`iot50.rng_streams`).
"""
from __future__ import annotations

import math
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .attacks import corrupt_published_weights, select_attackers
from .compression import ErrorFeedbackCodec, make_shared_mask
from .defense import DefenseConfig, aggregate_and_validate_round
from .numpy_ae import DEFAULT_HIDDEN, DEFAULT_INPUT_DIM, clone_state, create_initial_weights, layer_keys
from .rng_streams import MODEL_INIT, TRAIN, rng
from .simulator import _auroc_numpy
from .transport import BoundedReassemblyBuffer, DEFAULT_REASSEMBLY_CAP_BYTES, MessageFragment, frag_checksum, fragment_payload
from .trust_bandit import BanditSelector, TrustManager

# Horowitz (2014) 45nm CMOS analytical energy constants (pJ / operation)
E_FP32_MAC_PJ = 4.6
E_FP32_AC_PJ = 0.9
E_INT8_ADD_PJ = 0.03


def estimate_ann_energy_nj(dims: Tuple[int, ...] = (80, 64, 32, 8, 32, 64, 80)) -> float:
    """Analytical per-sample inference energy for a dense FP32 MLP Autoencoder (nJ)."""
    macs = sum(int(dims[i]) * int(dims[i + 1]) for i in range(len(dims) - 1))
    return round(macs * E_FP32_MAC_PJ / 1000.0, 4)


def estimate_snn_energy_nj(
    dims: Tuple[int, ...] = (80, 64, 32, 8, 32, 64, 80),
    firing_rates: Optional[List[float]] = None,
    timesteps: int = 6,
) -> dict:
    """Analytical per-sample inference energy for LIF Spiking Autoencoder (nJ).

    Layer 0 performs continuous FP32 input encoding (MACs). Hidden spiking layers 1..L-1
    perform spike-driven synaptic accumulations (ACs) proportional to observed firing rate.
    """
    rates = firing_rates if firing_rates is not None else [0.25] * (len(dims) - 2)
    t_steps = max(1, int(timesteps))
    layer0_macs = int(dims[0]) * int(dims[1])
    e_l0_pj = layer0_macs * E_FP32_MAC_PJ
    e_spk_pj = 0.0
    for i in range(1, len(dims) - 1):
        r_prev = float(rates[i - 1]) if (i - 1) < len(rates) else 0.25
        syns = int(dims[i]) * int(dims[i + 1])
        e_spk_pj += t_steps * r_prev * syns * E_FP32_AC_PJ
    total_nj = (e_l0_pj + e_spk_pj) / 1000.0
    ann_nj = estimate_ann_energy_nj(dims)
    return {
        "energy_nj": round(total_nj, 4),
        "ann_baseline_nj": ann_nj,
        "ratio_vs_ann": round(total_nj / max(ann_nj, 1e-6), 4),
        "energy_saving_pct": round((1.0 - total_nj / max(ann_nj, 1e-6)) * 100.0, 2),
        "mean_firing_rate": round(float(np.mean(rates)), 4) if rates else 0.0,
        "timesteps": t_steps,
    }


def estimate_hdc_energy_nj(input_dim: int = 80, dim: int = 2048, n_prototypes: int = 1) -> dict:
    """Analytical per-sample inference energy for bipolar HDC (binary/int add vs FP32 MCU)."""
    proj_ops = int(input_dim) * int(dim)
    sim_ops = int(n_prototypes) * int(dim)
    total_ops = proj_ops + sim_ops
    hw_nj = total_ops * E_INT8_ADD_PJ / 1000.0
    mcu_nj = total_ops * E_FP32_AC_PJ / 1000.0
    ann_nj = estimate_ann_energy_nj()
    return {
        "energy_hw_nj": round(hw_nj, 4),
        "energy_mcu_fp32_nj": round(mcu_nj, 4),
        "ann_baseline_nj": ann_nj,
        "hw_ratio_vs_ann": round(hw_nj / max(ann_nj, 1e-6), 4),
        "mcu_ratio_vs_ann": round(mcu_nj / max(ann_nj, 1e-6), 4),
        "dim": int(dim),
        "n_prototypes": int(n_prototypes),
    }


class LIFSpikingAutoencoder:
    """Pure-NumPy 80-64-32-8-32-64-80 Leaky Integrate-and-Fire Spiking Autoencoder.

    Shares the exact weight dictionary keys (`net.0`..`net.10`) and `mse_loss`/`mse_per_sample`
    interface with `NumPyAutoencoder`, reusing `ErrorFeedbackCodec` (`2,286 B`) and 7-layer defense.
    """

    def __init__(
        self,
        input_dim: int = DEFAULT_INPUT_DIM,
        hidden: Tuple[int, ...] = DEFAULT_HIDDEN,
        timesteps: int = 6,
        beta: float = 0.85,
        v_th: float = 0.55,
        surrogate_k: float = 4.0,
        lr: float = 2e-3,
    ):
        self.input_dim = int(input_dim)
        self.hidden = tuple(int(h) for h in hidden)
        self.dims = tuple([self.input_dim] + list(self.hidden) + [self.input_dim])
        self.keys = layer_keys(self.dims)
        self.state_keys = sorted([k for pair in self.keys for k in pair])
        self.n_layers = len(self.keys)
        self.timesteps = max(1, int(timesteps))
        self.beta = float(beta)
        self.v_th = float(v_th)
        self.surrogate_k = float(surrogate_k)
        self.lr = float(lr)
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8
        self.state = create_initial_weights(42, self.input_dim, self.hidden)
        self.mask: Optional[Dict[str, np.ndarray]] = None
        self.last_firing_rates: List[float] = [0.25] * (self.n_layers - 1)
        self._reset_opt()

    def _reset_opt(self) -> None:
        self._step = 0
        self._m = {k: np.zeros_like(v, dtype=np.float32) for k, v in self.state.items()}
        self._v = {k: np.zeros_like(v, dtype=np.float32) for k, v in self.state.items()}

    def set_mask(self, mask: Optional[Dict[str, np.ndarray]]) -> None:
        self.mask = None if mask is None else {k: np.array(mask[k], dtype=np.float32, copy=True) for k in self.state_keys}
        if self.mask is not None:
            for k in self.state_keys:
                self.state[k] *= self.mask[k]

    def load_state(self, state: Dict[str, np.ndarray]) -> None:
        self.state = clone_state(state)
        if self.mask is not None:
            for k in self.state_keys:
                self.state[k] *= self.mask[k]

    def get_state(self) -> Dict[str, np.ndarray]:
        return clone_state(self.state)

    def forward_spiking(self, X: np.ndarray) -> Tuple[np.ndarray, List[float], List[Tuple[np.ndarray, Optional[np.ndarray]]]]:
        """Simulate `T` LIF timesteps and return `(recon, layer_firing_rates, avg_cache)`."""
        xa = np.asarray(X, dtype=np.float32)
        n = xa.shape[0]
        if n == 0:
            return np.empty((0, self.input_dim), dtype=np.float32), [0.0] * (self.n_layers - 1), []

        # Membrane potentials & accumulated temporal statistics
        v_mem = [np.zeros((n, self.dims[i + 1]), dtype=np.float32) for i in range(self.n_layers - 1)]
        a_sum = [np.zeros((n, self.dims[i]), dtype=np.float32) for i in range(self.n_layers)]
        surr_sum = [np.zeros((n, self.dims[i + 1]), dtype=np.float32) for i in range(self.n_layers - 1)]
        spk_rates_sum = [0.0] * (self.n_layers - 1)
        out_sum = np.zeros((n, self.input_dim), dtype=np.float32)

        inv_t = np.float32(1.0 / float(self.timesteps))
        k_s = np.float32(self.surrogate_k)
        v_th = np.float32(self.v_th)
        beta = np.float32(self.beta)

        for _ in range(self.timesteps):
            a = xa
            for i, (wk, bk) in enumerate(self.keys):
                a_sum[i] += a
                cur = a @ self.state[wk].T + self.state[bk]
                if i < self.n_layers - 1:
                    v = beta * v_mem[i] + cur
                    spk = (v >= v_th).astype(np.float32)
                    # Fast-sigmoid surrogate derivative: 1 / (1 + k * |v - v_th|)^2
                    denom = np.float32(1.0) + k_s * np.abs(v - v_th)
                    surr_sum[i] += np.float32(1.0) / (denom * denom)
                    spk_rates_sum[i] += float(spk.mean())
                    # Soft reset by subtraction
                    v_mem[i] = v - spk * v_th
                    a = spk
                else:
                    out_sum += cur

        recon = (out_sum * inv_t).astype(np.float32)
        rates = [round(s / float(self.timesteps), 5) for s in spk_rates_sum]
        self.last_firing_rates = rates
        cache: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
        for i in range(self.n_layers):
            surr = (surr_sum[i] * inv_t) if i < self.n_layers - 1 else None
            cache.append((a_sum[i] * inv_t, surr))
        return recon, rates, cache

    def forward(self, X: np.ndarray) -> np.ndarray:
        recon, _, _ = self.forward_spiking(X)
        return recon

    def mse_per_sample(self, X: np.ndarray) -> np.ndarray:
        xa = np.asarray(X, dtype=np.float32)
        if xa.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        recon, _, _ = self.forward_spiking(xa)
        return np.mean((recon.astype(np.float64) - xa.astype(np.float64)) ** 2, axis=1)

    def mse_loss(self, X: np.ndarray) -> float:
        sc = self.mse_per_sample(X)
        return float(sc.mean()) if sc.size > 0 else 0.0

    def train_round(
        self,
        X_train: np.ndarray,
        round_idx: int,
        train_seed: int,
        device_idx: int,
        local_epochs: int = 2,
        batch_size: int = 32,
    ) -> Tuple[float, List[float]]:
        xa = np.asarray(X_train, dtype=np.float32)
        n, d = xa.shape
        bs = min(int(batch_size), max(1, n))
        last_loss = 0.0
        rates_acc = np.zeros(self.n_layers - 1, dtype=np.float64)
        rate_cnt = 0

        for ep in range(int(local_epochs)):
            g = rng(train_seed, TRAIN, device_idx, round_idx, ep)
            perm = g.permutation(n)
            tot = 0.0
            seen = 0
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                bx = xa[idx]
                recon, rates, cache = self.forward_spiking(bx)
                rates_acc += np.asarray(rates, dtype=np.float64)
                rate_cnt += 1
                diff = recon - bx
                loss_val = float(np.mean(diff * diff))
                delta = (2.0 / float(len(idx) * d)) * diff
                grads: Dict[str, np.ndarray] = {}
                for i in range(self.n_layers - 1, -1, -1):
                    wk, bk = self.keys[i]
                    a_prev, surr = cache[i]
                    if surr is not None:
                        delta = delta * surr
                    grads[wk] = np.clip((delta.T @ a_prev).astype(np.float32), -5.0, 5.0)
                    grads[bk] = np.clip(np.sum(delta, axis=0).astype(np.float32), -5.0, 5.0)
                    if self.mask is not None:
                        grads[wk] *= self.mask[wk]
                        grads[bk] *= self.mask[bk]
                    if i > 0:
                        delta = delta @ self.state[wk]

                self._step += 1
                bc1 = 1.0 - self.beta1 ** self._step
                bc2 = 1.0 - self.beta2 ** self._step
                sqrt_bc2 = math.sqrt(bc2)
                step_size = self.lr / bc1
                for k in self.state_keys:
                    gk = grads[k]
                    self._m[k] = self.beta1 * self._m[k] + (1.0 - self.beta1) * gk
                    self._v[k] = self.beta2 * self._v[k] + (1.0 - self.beta2) * (gk * gk)
                    denom = (np.sqrt(self._v[k]) / sqrt_bc2) + self.eps
                    self.state[k] -= (step_size * self._m[k] / denom).astype(np.float32)
                    if self.mask is not None:
                        self.state[k] *= self.mask[k]
                tot += loss_val * float(len(idx))
                seen += len(idx)
            last_loss = tot / max(seen, 1)

        avg_rates = (rates_acc / max(rate_cnt, 1)).tolist()
        return float(last_loss), [round(float(r), 5) for r in avg_rates]


class HDCAnomalyDetector:
    """Backprop-free Bipolar Hyperdimensional Computing (HDC) anomaly detector.

    Uses a deterministic shared bipolar projection `P ∈ {-1, +1}^{80 × D}` (`D=2048`)
    and encodes `n_prototypes` bit-packed hypervectors (`288 B` for K=1, `1,056 B` for K=4).
    """

    def __init__(self, input_dim: int = DEFAULT_INPUT_DIM, dim: int = 2048, n_prototypes: int = 1, seed: int = 777):
        self.input_dim = int(input_dim)
        self.dim = int(dim)
        self.n_prototypes = max(1, int(n_prototypes))
        g = rng(seed, MODEL_INIT, self.input_dim, self.dim, 17)
        self.proj = g.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(self.input_dim, self.dim))
        self.prototypes = np.ones((self.n_prototypes, self.dim), dtype=np.float32)
        self.packed_bytes_per_proto = int(math.ceil(self.dim / 8.0))
        self.header_bytes = 32

    def encode(self, X: np.ndarray) -> np.ndarray:
        xa = np.asarray(X, dtype=np.float32)
        raw = xa @ self.proj
        return np.where(raw >= 0.0, np.float32(1.0), np.float32(-1.0))

    def fit_local(self, X_train: np.ndarray, seed: int = 777, device_idx: int = 0) -> None:
        hv = self.encode(X_train)
        if len(hv) == 0:
            return
        if self.n_prototypes == 1:
            bundled = np.sum(hv, axis=0)
            self.prototypes[0] = np.where(bundled >= 0.0, np.float32(1.0), np.float32(-1.0))
            return

        # Deterministic cosine k-means++ style clustering on bipolar hypervectors (strictly on train)
        g = rng(seed, TRAIN, device_idx, self.n_prototypes, self.dim)
        n = len(hv)
        k = min(self.n_prototypes, n)
        centers = np.zeros((self.n_prototypes, self.dim), dtype=np.float32)
        first = int(g.integers(0, n))
        centers[0] = hv[first]
        for ci in range(1, k):
            sims = (hv @ centers[:ci].T) / float(self.dim)
            max_sim = np.max(sims, axis=1)
            nxt = int(np.argmin(max_sim))  # deterministic farthest point
            centers[ci] = hv[nxt]
        for _ in range(4):
            sims = (hv @ centers[:k].T) / float(self.dim)
            assign = np.argmax(sims, axis=1)
            for ci in range(k):
                members = hv[assign == ci]
                if len(members) > 0:
                    s = np.sum(members, axis=0)
                    centers[ci] = np.where(s >= 0.0, np.float32(1.0), np.float32(-1.0))
        if k < self.n_prototypes:
            for ci in range(k, self.n_prototypes):
                centers[ci] = centers[0]
        self.prototypes = centers

    def anomaly_scores(self, X: np.ndarray, prototypes: Optional[np.ndarray] = None) -> np.ndarray:
        xa = np.asarray(X, dtype=np.float32)
        if xa.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        protos = self.prototypes if prototypes is None else prototypes
        hv = self.encode(xa)
        sims = (hv.astype(np.float64) @ protos.T.astype(np.float64)) / float(self.dim)
        best_sim = np.max(sims, axis=1)
        return 1.0 - best_sim

    def encode_packet(self, prototypes: Optional[np.ndarray] = None) -> bytes:
        protos = self.prototypes if prototypes is None else prototypes
        hdr = struct.pack("<II", self.dim, self.n_prototypes)
        hdr_pad = hdr + b"\x00" * (self.header_bytes - len(hdr))
        parts: List[bytes] = []
        for k in range(self.n_prototypes):
            bits = (protos[k] >= 0.0).astype(np.uint8)
            parts.append(np.packbits(bits, bitorder="little").tobytes())
        return hdr_pad + b"".join(parts)

    def decode_packet(self, blob: bytes) -> np.ndarray:
        dim, k_cnt = struct.unpack("<II", blob[:8])
        per_p = int(math.ceil(int(dim) / 8.0))
        off = self.header_bytes
        protos = np.empty((int(k_cnt), int(dim)), dtype=np.float32)
        for k in range(int(k_cnt)):
            b = blob[off : off + per_p]
            off += per_p
            bits = np.unpackbits(np.frombuffer(b, dtype=np.uint8), bitorder="little")[:dim]
            protos[k] = np.where(bits > 0, np.float32(1.0), np.float32(-1.0))
        return protos

    def ram_bytes(self) -> int:
        # Packed prototypes + 1-byte sign projection + 1-sample HV buffer
        # Note: on MCU, bipolar projection P can be generated on-the-fly from a 4B seed (0 B RAM)
        # OR stored bit-packed (80*2048/8 = 20,480 B). We report the conservative bit-packed figure.
        proj_packed = int(math.ceil(self.input_dim * self.dim / 8.0))
        proto_packed = self.n_prototypes * self.packed_bytes_per_proto
        buf_hv = self.packed_bytes_per_proto * 4
        return int(proj_packed + proto_packed + buf_hv)


def run_snn_50dev_experiment(
    manifest: List[dict],
    bundle: Dict[str, dict],
    trace_doc: dict,
    *,
    rounds: int = 6,
    timesteps: int = 6,
    attack_type: str = "none",
    attacker_ratio: float = 0.0,
    seed: int = 42,
) -> dict:
    """Run 50-device decentralized LIF SNN Autoencoder with `2,286 B` codec + 7-layer defense."""
    t0 = time.perf_counter()
    n = len(manifest)
    init_w = create_initial_weights(seed, input_dim=80)
    mask, _ = make_shared_mask("erk_like", init_w, target_active=10_000, mask_seed=900)
    dcfg = DefenseConfig(
        use_clip=True, clip_tau=10.0, use_cosine=True, cos_min=0.0,
        use_single_val=True, rel_tol=0.05, use_trimmed_mean=True, trim_beta=0.20,
        use_trust=True, use_combined_val=True, combined_rel_tol=0.05,
        mix_w=0.10, total_ext_weight=0.15, use_low_trust_budget=True,
    )
    dev_ids = [m["device_id"] for m in manifest]
    atk_ids = select_attackers(dev_ids, attacker_ratio, seed + 200) if (attack_type != "none" and attacker_ratio > 0.0) else set()
    atk_idxs = {i for i, d in enumerate(dev_ids) if d in atk_ids}

    snns: List[LIFSpikingAutoencoder] = []
    tpls: List[LIFSpikingAutoencoder] = []
    codecs: List[ErrorFeedbackCodec] = []
    trusts: List[TrustManager] = []
    bandits: List[BanditSelector] = []
    w_prevs: List[Optional[Dict[str, np.ndarray]]] = [None] * n

    for i in range(n):
        m = LIFSpikingAutoencoder(timesteps=timesteps)
        m.load_state(init_w)
        m.set_mask(mask)
        tpl = LIFSpikingAutoencoder(timesteps=timesteps)
        tpl.set_mask(mask)
        snns.append(m)
        tpls.append(tpl)
        codecs.append(ErrorFeedbackCodec(mask, topk_ratio=0.10, error_feedback=True))
        trusts.append(TrustManager(quarantine_enter=0.22, quarantine_exit=0.27))
        bandits.append(BanditSelector(i, mode="thompson", pool_size=15, k_select=6, n_explore=2))

    rate_samples: List[List[float]] = []
    wire_bytes: List[int] = []
    atk_rej = atk_tot = hon_acc = hon_tot = 0

    for t in range(rounds):
        pre_s: List[Dict[str, np.ndarray]] = []
        post_s: List[Dict[str, np.ndarray]] = []
        for i, entry in enumerate(manifest):
            sp = bundle[entry["device_id"]]
            pre_s.append(snns[i].get_state())
            _, r_avg = snns[i].train_round(sp["train"], t, seed + 100, i, local_epochs=int(entry["local_epochs"]), batch_size=32)
            rate_samples.append(r_avg)
            post_s.append(snns[i].get_state())

        honest_list = [post_s[i] for i in range(n) if i not in atk_idxs]
        blobs: List[bytes] = []
        for i in range(n):
            wp = post_s[i]
            if i in atk_idxs and attack_type != "none":
                wp = corrupt_published_weights(attack_type, wp, init_w, honest_list, strength=5.0, round_idx=t)
            blob, cm = codecs[i].encode_delta(wp, pre_s[i])
            blobs.append(blob)
            wire_bytes.append(int(cm["wire_bytes"]))

        r_rec = trace_doc["round_records"][t]
        for dst in range(n):
            adj = r_rec["adj_by_dst"][str(dst)]
            chosen = set(bandits[dst].select([int(e["src"]) for e in adj], round_idx=t))
            decoded = []
            for e in adj:
                src = int(e["src"])
                if src not in chosen:
                    continue
                decoded.append((src, codecs[dst].decode_delta_to_state(blobs[src], pre_s[src])))
            w_base = post_s[dst]
            ok_c, new_w, per_peer, _ = aggregate_and_validate_round(
                w_base=w_base,
                w_prev_round=w_prevs[dst],
                incoming_peers=decoded,
                model_tpl=tpls[dst],
                accept_val_x=bundle[manifest[dst]["device_id"]]["accept_val"],
                cfg=dcfg,
                trust_scores={s: trusts[dst].score(s) for s, _ in decoded},
                quarantined=trusts[dst].quarantined_peers(),
            )
            for pr in per_peer:
                s = int(pr["src"])
                if s in atk_idxs:
                    atk_tot += 1
                    if not pr["accepted"]:
                        atk_rej += 1
                else:
                    hon_tot += 1
                    if pr["accepted"]:
                        hon_acc += 1
                trusts[dst].update(s, float(pr["evidence"]), round_idx=t)
                bandits[dst].update_reward(s, bool(pr["accepted"]), float(pr["evidence"]))
            w_prevs[dst] = clone_state(w_base)
            if ok_c:
                snns[dst].load_state(new_w)

    mean_rates = np.mean(np.asarray(rate_samples, dtype=np.float64), axis=0).tolist()
    energy = estimate_snn_energy_nj(firing_rates=mean_rates, timesteps=timesteps)

    per_dev = []
    for i, entry in enumerate(manifest):
        sp = bundle[entry["device_id"]]
        cal_sc = snns[i].mse_per_sample(sp["cal"])
        thr = float(np.percentile(cal_sc, 99.0)) if len(cal_sc) > 0 else 1.0
        tb = snns[i].mse_per_sample(sp["test_benign"])
        ta = snns[i].mse_per_sample(sp["test_attack"])
        per_dev.append({
            "dataset": entry["dataset"],
            "is_attacker": i in atk_idxs,
            "mse": float(tb.mean()),
            "fpr": float((tb > thr).mean()),
            "tpr": float((ta > thr).mean()),
            "auroc": _auroc_numpy(tb, ta),
        })

    hon_rows = [r for r in per_dev if not r["is_attacker"]] or per_dev
    by_ds = {
        ds: {
            "auroc": round(float(np.mean([r["auroc"] for r in per_dev if r["dataset"] == ds])), 4),
            "tpr": round(float(np.mean([r["tpr"] for r in per_dev if r["dataset"] == ds])), 4),
        }
        for ds in sorted({r["dataset"] for r in per_dev})
    }
    return {
        "model": "snn_lif_ae",
        "label": f"SNN (LIF T={timesteps})",
        "attack_type": attack_type,
        "attacker_ratio": float(attacker_ratio),
        "ram_bytes": 383_879,  # Same 15,128-param FP32 weights + Adam + EF + 90 KiB buffer
        "wire_bytes": round(float(np.mean(wire_bytes)), 1) if wire_bytes else 0.0,
        "energy_nj": energy["energy_nj"],
        "energy_ratio_vs_ann": energy["ratio_vs_ann"],
        "firing_rates": [round(float(x), 4) for x in mean_rates],
        "mean_firing_rate": energy["mean_firing_rate"],
        "overall": {
            "test_benign_mse": round(float(np.mean([r["mse"] for r in per_dev])), 5),
            "honest_test_mse": round(float(np.mean([r["mse"] for r in hon_rows])), 5),
            "auroc": round(float(np.mean([r["auroc"] for r in per_dev])), 5),
            "tpr": round(float(np.mean([r["tpr"] for r in per_dev])), 5),
            "fpr": round(float(np.mean([r["fpr"] for r in per_dev])), 5),
        },
        "honest_accept_rate": round(hon_acc / max(hon_tot, 1), 4) if hon_tot else None,
        "attacker_reject_rate": round(atk_rej / max(atk_tot, 1), 4) if atk_tot else None,
        "by_dataset": by_ds,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def run_hdc_50dev_experiment(
    manifest: List[dict],
    bundle: Dict[str, dict],
    trace_doc: dict,
    *,
    rounds: int = 6,
    dim: int = 2048,
    n_prototypes: int = 1,
    attack_type: str = "none",
    attacker_ratio: float = 0.0,
    seed: int = 42,
) -> dict:
    """Run 50-device backprop-free bipolar HDC anomaly detector with bit-packed gossip & defense."""
    t0 = time.perf_counter()
    n = len(manifest)
    dev_ids = [m["device_id"] for m in manifest]
    atk_ids = select_attackers(dev_ids, attacker_ratio, seed + 200) if (attack_type != "none" and attacker_ratio > 0.0) else set()
    atk_idxs = {i for i, d in enumerate(dev_ids) if d in atk_ids}

    hdcs = [HDCAnomalyDetector(input_dim=80, dim=dim, n_prototypes=n_prototypes, seed=777) for _ in range(n)]
    trusts = [TrustManager(quarantine_enter=0.22, quarantine_exit=0.27) for _ in range(n)]
    bandits = [BanditSelector(i, mode="thompson", pool_size=15, k_select=6, n_explore=2) for i in range(n)]

    for i, entry in enumerate(manifest):
        hdcs[i].fit_local(bundle[entry["device_id"]]["train"], seed=777, device_idx=i)

    wire_bytes: List[int] = []
    atk_rej = atk_tot = hon_acc = hon_tot = 0

    for t in range(rounds):
        packets: List[bytes] = []
        for i in range(n):
            p_send = -hdcs[i].prototypes if (i in atk_idxs and attack_type == "sign_flip") else hdcs[i].prototypes
            blob = hdcs[i].encode_packet(p_send)
            packets.append(blob)
            wire_bytes.append(len(blob))

        r_rec = trace_doc["round_records"][t]
        for dst in range(n):
            adj = r_rec["adj_by_dst"][str(dst)]
            chosen = set(bandits[dst].select([int(e["src"]) for e in adj], round_idx=t))
            val_x = bundle[manifest[dst]["device_id"]]["accept_val"]
            base_loss = float(hdcs[dst].anomaly_scores(val_x).mean())
            acc_protos: List[np.ndarray] = []
            for e in adj:
                src = int(e["src"])
                if src not in chosen:
                    continue
                p_peer = hdcs[dst].decode_packet(packets[src])
                # Local validation + direction cosine filter on bipolar prototype
                sim = float(np.mean(np.sum(p_peer * hdcs[dst].prototypes, axis=1) / float(dim)))
                cand_loss = float(hdcs[dst].anomaly_scores(val_x, p_peer).mean())
                rel_d = (cand_loss - base_loss) / max(abs(base_loss), 1e-6)
                ev = 1.0 if (sim >= 0.0 and rel_d <= 0.10) else (0.15 if sim < 0.0 else 0.30)
                accepted = bool(sim >= 0.0 and rel_d <= 0.10 and not trusts[dst].is_quarantined(src))
                if src in atk_idxs:
                    atk_tot += 1
                    if not accepted:
                        atk_rej += 1
                else:
                    hon_tot += 1
                    if accepted:
                        hon_acc += 1
                trusts[dst].update(src, ev, round_idx=t)
                bandits[dst].update_reward(src, accepted, ev)
                if accepted:
                    acc_protos.append(p_peer)
            if acc_protos:
                merged = 0.85 * hdcs[dst].prototypes + 0.15 * np.mean(np.stack(acc_protos, axis=0), axis=0)
                hdcs[dst].prototypes = np.where(merged >= 0.0, np.float32(1.0), np.float32(-1.0))

    energy = estimate_hdc_energy_nj(input_dim=80, dim=dim, n_prototypes=n_prototypes)
    per_dev = []
    for i, entry in enumerate(manifest):
        sp = bundle[entry["device_id"]]
        cal_sc = hdcs[i].anomaly_scores(sp["cal"])
        thr = float(np.percentile(cal_sc, 99.0)) if len(cal_sc) > 0 else 0.5
        tb = hdcs[i].anomaly_scores(sp["test_benign"])
        ta = hdcs[i].anomaly_scores(sp["test_attack"])
        per_dev.append({
            "dataset": entry["dataset"],
            "is_attacker": i in atk_idxs,
            "mse": float(tb.mean()),
            "fpr": float((tb > thr).mean()),
            "tpr": float((ta > thr).mean()),
            "auroc": _auroc_numpy(tb, ta),
        })

    hon_rows = [r for r in per_dev if not r["is_attacker"]] or per_dev
    by_ds = {
        ds: {
            "auroc": round(float(np.mean([r["auroc"] for r in per_dev if r["dataset"] == ds])), 4),
            "tpr": round(float(np.mean([r["tpr"] for r in per_dev if r["dataset"] == ds])), 4),
        }
        for ds in sorted({r["dataset"] for r in per_dev})
    }
    return {
        "model": f"hdc_d{dim}_k{n_prototypes}",
        "label": f"HDC (D={dim}, K={n_prototypes})",
        "attack_type": attack_type,
        "attacker_ratio": float(attacker_ratio),
        "ram_bytes": hdcs[0].ram_bytes(),
        "wire_bytes": round(float(np.mean(wire_bytes)), 1) if wire_bytes else 0.0,
        "energy_nj": energy["energy_hw_nj"],
        "energy_mcu_fp32_nj": energy["energy_mcu_fp32_nj"],
        "energy_ratio_vs_ann": energy["hw_ratio_vs_ann"],
        "overall": {
            "test_benign_mse": round(float(np.mean([r["mse"] for r in per_dev])), 5),
            "honest_test_mse": round(float(np.mean([r["mse"] for r in hon_rows])), 5),
            "auroc": round(float(np.mean([r["auroc"] for r in per_dev])), 5),
            "tpr": round(float(np.mean([r["tpr"] for r in per_dev])), 5),
            "fpr": round(float(np.mean([r["fpr"] for r in per_dev])), 5),
        },
        "honest_accept_rate": round(hon_acc / max(hon_tot, 1), 4) if hon_tot else None,
        "attacker_reject_rate": round(atk_rej / max(atk_tot, 1), 4) if atk_tot else None,
        "by_dataset": by_ds,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
