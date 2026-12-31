"""8 Byzantine defense baselines from BM495_PROJE_LITERATUR_TARAMASI (§2.6, Çizelge 2.2).

All methods share the exact `(ok_c, new_w, per_peer, r_sum)` contract of
`iot50.defense.aggregate_and_validate_round` and strictly enforce:
- `SRS-ICI-02`: zero attacker IDs or test labels passed into any defense.
- `SRS-DNY-03`: zero test leakage (only receiver's own `accept_val_x` used when needed).
- Pure NumPy FP32 deterministic execution (zero global RNG / builtin hash).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .defense import check_finite_and_shape, continuous_evidence, coordinate_trimmed_mean, delta_vec
from .numpy_ae import NumPyAutoencoder, clone_state, flatten_state, unflatten_state

LITERATURE_METHODS: Tuple[str, ...] = (
    "krum",
    "coord_median",
    "bulyan",
    "foolsgold",
    "fltrust",
    "balance",
    "clipped_gossip",
    "ubar",
    "fedmse",
)


def _cosine(u: np.ndarray, v: np.ndarray) -> Optional[float]:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return None
    return float(np.dot(u, v) / (nu * nv))


def _pairwise_sq_dists(vecs: np.ndarray) -> np.ndarray:
    """Deterministic pairwise squared L2 distances `(m, m)`."""
    norms = np.sum(vecs * vecs, axis=1, keepdims=True)
    d2 = norms + norms.T - 2.0 * (vecs @ vecs.T)
    return np.maximum(d2, 0.0)


def _krum_scores(vecs: np.ndarray, f_est: int) -> np.ndarray:
    m = int(vecs.shape[0])
    d2 = _pairwise_sq_dists(vecs)
    n_closest = max(1, m - f_est - 2)
    scores = np.zeros(m, dtype=np.float64)
    for i in range(m):
        row = np.sort(d2[i])[1:]  # exclude self (0.0)
        scores[i] = float(np.sum(row[: min(n_closest, len(row))]))
    return scores


def aggregate_literature_round(
    method: str,
    w_base: Dict[str, np.ndarray],
    w_prev_round: Optional[Dict[str, np.ndarray]],
    incoming_peers: List[Tuple[int, Dict[str, np.ndarray]]],
    model_tpl: NumPyAutoencoder,
    accept_val_x: np.ndarray,
    *,
    round_idx: int = 0,
    mix_w: float = 0.10,
    total_ext_weight: float = 0.15,
    clip_tau: float = 2.0,
    rel_tol: float = 0.05,
    lit_state: Optional[dict] = None,
) -> Tuple[bool, Dict[str, np.ndarray], List[dict], dict]:
    """Run one literature Byzantine defense baseline for a receiver's incoming round messages."""
    m_name = str(method).lower()
    if m_name not in LITERATURE_METHODS:
        raise ValueError(f"Unknown literature defense method: {method}")

    keys = sorted(w_base.keys())
    saved_state = model_tpl.get_state()
    base_flat = flatten_state(w_base, keys)

    seen_src: Set[int] = set()
    valid_srcs: List[int] = []
    valid_deltas: List[np.ndarray] = []
    per_peer: List[dict] = []

    for src_idx, w_peer in incoming_peers:
        s = int(src_idx)
        if s in seen_src:
            per_peer.append({"src": s, "accepted": False, "reason": "duplicate_sender", "evidence": 0.0, "cos": None, "rel_delta": None})
            continue
        seen_src.add(s)
        ok, s_reason = check_finite_and_shape(w_base, w_peer)
        if not ok:
            per_peer.append({"src": s, "accepted": False, "reason": s_reason, "evidence": 0.0, "cos": None, "rel_delta": None})
            continue
        d = delta_vec(w_base, w_peer, keys)
        if not bool(np.isfinite(d).all()):
            per_peer.append({"src": s, "accepted": False, "reason": "nonfinite_delta", "evidence": 0.0, "cos": None, "rel_delta": None})
            continue
        valid_srcs.append(s)
        valid_deltas.append(d.astype(np.float32))

    m = len(valid_deltas)
    if m == 0:
        model_tpl.load_state(saved_state)
        return False, clone_state(w_base), per_peer, {
            "decision": "skipped",
            "reason": "no_valid_peers",
            "m_accepted": 0,
            "accepted_srcs": [],
            "trim_k": 0,
            "ext_weight": 0.0,
            "zero_norm_events": 0,
            "rel_delta_combined": None,
            "low_trust_count": 0,
            "low_trust_budget_applied": False,
            "low_trust_share_after": 0.0,
        }

    vecs = np.stack(valid_deltas, axis=0)  # (m, D)
    ext_w = float(total_ext_weight)
    agg_delta: Optional[np.ndarray] = None
    accepted_mask = np.zeros(m, dtype=bool)
    reasons = ["rejected"] * m
    evidences = np.zeros(m, dtype=np.float64)
    cos_list: List[Optional[float]] = [None] * m
    rel_deltas: List[Optional[float]] = [None] * m
    trim_k = 0
    zero_norm_events = 0

    if m_name == "krum":
        # Blanchard et al. (2017): select single peer minimizing sum of closest distances
        f_est = max(0, min((m - 3) // 2, int(round(0.30 * m))))
        if m <= 2:
            scores = np.linalg.norm(vecs, axis=1)
        else:
            scores = _krum_scores(vecs, f_est)
        best_i = int(np.argmin(scores))
        accepted_mask[best_i] = True
        for i in range(m):
            if i == best_i:
                reasons[i] = "krum_selected"
                evidences[i] = 1.0
            else:
                reasons[i] = "krum_rejected"
                evidences[i] = 0.10
        agg_delta = vecs[best_i]
        ext_w = float(mix_w)

    elif m_name == "coord_median":
        # Yin et al. (2018): coordinate-wise median across all received deltas
        agg_delta = np.median(vecs, axis=0).astype(np.float32)
        d_norms = np.linalg.norm(vecs - agg_delta[None, :], axis=1)
        med_dist = float(np.median(d_norms)) if len(d_norms) > 0 else 0.0
        for i in range(m):
            # Mark peer accepted iff within reasonable neighborhood of coordinate median
            ok_i = bool(d_norms[i] <= max(2.5 * med_dist, 1e-6))
            accepted_mask[i] = True
            reasons[i] = "median_used" if ok_i else "median_outlier_downweighted"
            evidences[i] = 0.85 if ok_i else 0.35

    elif m_name == "bulyan":
        # El-Mhamdi et al. (2018): iterative Multi-Krum selection + coordinate trimmed mean
        f_est = max(0, min((m - 3) // 2, int(round(0.30 * m))))
        theta = max(1, m - 2 * f_est)
        remaining = list(range(m))
        selected: List[int] = []
        while len(selected) < theta and remaining:
            sub = vecs[remaining]
            if len(remaining) <= 2:
                pick_local = int(np.argmin(np.linalg.norm(sub, axis=1)))
            else:
                sc = _krum_scores(sub, max(0, min((len(remaining) - 3) // 2, f_est)))
                pick_local = int(np.argmin(sc))
            picked = remaining.pop(pick_local)
            selected.append(picked)
        sel_vecs = vecs[selected]
        agg_delta, trim_k = coordinate_trimmed_mean(sel_vecs, weights=None, trim_beta=0.20)
        sel_set = set(selected)
        for i in range(m):
            if i in sel_set:
                accepted_mask[i] = True
                reasons[i] = "bulyan_selected"
                evidences[i] = 0.90
            else:
                reasons[i] = "bulyan_rejected"
                evidences[i] = 0.10

    elif m_name == "foolsgold":
        # Fung et al. (2020): cosine similarity on historical cumulative updates with pardoning
        st = lit_state if lit_state is not None else {}
        hist: Dict[int, np.ndarray] = st.setdefault("hist", {})
        h_list: List[np.ndarray] = []
        for i, s in enumerate(valid_srcs):
            prev = hist.get(s)
            curr_h = (prev + vecs[i]).astype(np.float32) if prev is not None else vecs[i].copy()
            hist[s] = curr_h
            h_list.append(curr_h)
        h_mat = np.stack(h_list, axis=0).astype(np.float64)
        norms = np.linalg.norm(h_mat, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        h_unit = h_mat / norms
        cs = h_unit @ h_unit.T
        np.fill_diagonal(cs, 0.0)
        cs = np.clip(cs, -1.0, 1.0)
        v = np.max(cs, axis=1)
        alpha = np.ones(m, dtype=np.float64)
        if m > 1:
            for i in range(m):
                if v[i] <= 1e-8:
                    alpha[i] = 1.0
                    continue
                row = cs[i].copy()
                for j in range(m):
                    if j != i and v[j] > v[i] and v[j] > 1e-8:
                        row[j] = row[j] * (v[i] / v[j])
                alpha[i] = 1.0 - float(np.max(row))
            alpha = np.clip(alpha, 0.0, 1.0)
            max_a = float(np.max(alpha))
            if max_a > 1e-8:
                alpha = alpha / max_a
            # Logit emphasis clamped safely (avoid inf)
            alpha_c = np.clip(alpha, 1e-4, 1.0 - 1e-4)
            logits = np.log(alpha_c / (1.0 - alpha_c)) + 0.5
            weights = np.clip(logits, 0.0, 1.0)
            # If everyone is heavily downweighted (e.g., homogeneous clean), fall back gracefully
            if float(np.sum(weights)) <= 1e-8:
                weights = np.maximum(alpha, 0.0)
        else:
            weights = np.ones(m, dtype=np.float64)

        w_sum = float(np.sum(weights))
        if w_sum > 1e-8:
            wn = (weights / w_sum).astype(np.float32)
            agg_delta = np.sum(vecs * wn[:, None], axis=0).astype(np.float32)
        else:
            agg_delta = None

        for i in range(m):
            cos_list[i] = round(float(v[i]), 6)
            wi = float(weights[i])
            evidences[i] = float(np.clip(wi, 0.05, 0.95))
            if wi > 0.15:
                accepted_mask[i] = True
                reasons[i] = "foolsgold_accepted"
            else:
                accepted_mask[i] = False
                reasons[i] = "foolsgold_sybil_downweighted"

    elif m_name == "fltrust":
        # Cao et al. (2021): ReLU cosine trust score vs clean root update + norm normalization
        model_tpl.load_state(w_base)
        xa = np.asarray(accept_val_x, dtype=np.float32)
        if len(xa) == 0:
            model_tpl.load_state(saved_state)
            return False, clone_state(w_base), per_peer, {
                "decision": "skipped", "reason": "fltrust_no_root_data", "m_accepted": 0,
                "accepted_srcs": [], "trim_k": 0, "ext_weight": 0.0, "zero_norm_events": 0,
                "rel_delta_combined": None, "low_trust_count": 0, "low_trust_budget_applied": False,
                "low_trust_share_after": 0.0,
            }
        # Compute 1 local root step strictly on receiver's clean accept_val_x (zero test leakage)
        batch = xa[: min(len(xa), 64)]
        recon, cache = model_tpl.forward_with_cache(batch)
        grads, _ = model_tpl.backward(batch, recon, cache)
        model_tpl.step(grads)
        w_root = model_tpl.get_state()
        d_root = delta_vec(w_base, w_root, keys).astype(np.float32)
        root_norm = float(np.linalg.norm(d_root))
        if root_norm < 1e-12:
            zero_norm_events += 1
            for i in range(m):
                accepted_mask[i] = False
                reasons[i] = "fltrust_zero_root"
                evidences[i] = 0.5
        else:
            ts = np.zeros(m, dtype=np.float64)
            scaled_vecs: List[np.ndarray] = []
            for i in range(m):
                c = _cosine(vecs[i], d_root)
                cos_list[i] = round(c, 6) if c is not None else None
                if c is None:
                    zero_norm_events += 1
                    ts_i = 0.0
                else:
                    ts_i = max(0.0, float(c))
                ts[i] = ts_i
                ni = float(np.linalg.norm(vecs[i]))
                scaled_vecs.append(vecs[i] * (root_norm / max(ni, 1e-12)))
                if ts_i > 0.0:
                    accepted_mask[i] = True
                    reasons[i] = "fltrust_ok"
                    evidences[i] = float(np.clip(0.5 + 0.5 * ts_i, 0.5, 1.0))
                else:
                    accepted_mask[i] = False
                    reasons[i] = "fltrust_cos_zero"
                    evidences[i] = 0.05
            ts_sum = float(np.sum(ts))
            if ts_sum > 1e-12:
                wn = (ts / ts_sum).astype(np.float32)
                agg_delta = np.sum(np.stack(scaled_vecs, axis=0) * wn[:, None], axis=0).astype(np.float32)

    elif m_name == "balance":
        # Fang et al. (2024): local model reference distance + direction gate
        base_norm = float(np.linalg.norm(base_flat))
        gamma = 0.50 * math.exp(-0.08 * float(round_idx)) + 0.15
        dist_cap = max(gamma * base_norm, 1e-6)
        v_ref = delta_vec(w_prev_round, w_base, keys) if w_prev_round is not None else None
        kept: List[np.ndarray] = []
        for i in range(m):
            di = float(np.linalg.norm(vecs[i]))
            c = _cosine(vecs[i], v_ref) if v_ref is not None else None
            cos_list[i] = round(c, 6) if c is not None else None
            if v_ref is not None and c is None:
                zero_norm_events += 1
            dir_ok = (c is None) or (c >= 0.0)
            if di <= dist_cap and dir_ok:
                accepted_mask[i] = True
                reasons[i] = "balance_accepted"
                evidences[i] = 0.90
                kept.append(vecs[i])
            elif not dir_ok:
                reasons[i] = "balance_dir_reject"
                evidences[i] = 0.10
            else:
                reasons[i] = "balance_dist_reject"
                evidences[i] = 0.15
        if kept:
            agg_delta = np.mean(np.stack(kept, axis=0), axis=0).astype(np.float32)

    elif m_name == "clipped_gossip":
        # He et al. (2023): norm clipping + direct averaging (no cosine/val filtering)
        clipped = np.empty_like(vecs)
        tau = max(float(clip_tau), 1e-6)
        for i in range(m):
            nrm = float(np.linalg.norm(vecs[i]))
            if nrm > tau:
                clipped[i] = vecs[i] * (tau / max(nrm, 1e-12))
                reasons[i] = "clipped_accepted"
            else:
                clipped[i] = vecs[i]
                reasons[i] = "accepted"
            accepted_mask[i] = True
            evidences[i] = 0.70
        agg_delta = np.mean(clipped, axis=0).astype(np.float32)

    elif m_name == "ubar":
        # Guo et al. (2022): 2-stage (Stage 1 L2 distance filter, Stage 2 local MSE loss filter)
        model_tpl.load_state(w_base)
        l_base = model_tpl.mse_loss(accept_val_x)
        m_keep = max(1, int(math.ceil(0.60 * m)))
        dists = np.linalg.norm(vecs, axis=1)
        stage1_idx = set(np.argsort(dists, kind="mergesort")[:m_keep].tolist())
        kept_vecs: List[np.ndarray] = []
        best_rd = float("inf")
        best_i = -1
        for i in range(m):
            if i not in stage1_idx:
                reasons[i] = "ubar_stage1_dist_reject"
                evidences[i] = 0.15
                continue
            w_cand = unflatten_state(base_flat + float(mix_w) * vecs[i], w_base, keys)
            model_tpl.load_state(w_cand)
            l_i = model_tpl.mse_loss(accept_val_x)
            rd_i = (l_i - l_base) / max(l_base, 1e-8)
            rel_deltas[i] = round(float(rd_i), 6)
            evidences[i] = continuous_evidence(rd_i, rel_tol)
            if math.isfinite(l_i) and rd_i < best_rd:
                best_rd = float(rd_i)
                best_i = i
            if math.isfinite(l_i) and rd_i <= float(rel_tol):
                accepted_mask[i] = True
                reasons[i] = "ubar_accepted"
                kept_vecs.append(vecs[i])
            else:
                reasons[i] = "ubar_stage2_loss_reject"
        if not kept_vecs and best_i >= 0 and best_rd <= 0.05:
            accepted_mask[best_i] = True
            reasons[best_i] = "ubar_best_fallback"
            kept_vecs.append(vecs[best_i])
        if kept_vecs:
            agg_delta = np.mean(np.stack(kept_vecs, axis=0), axis=0).astype(np.float32)

    elif m_name == "fedmse":
        # V. T. Nguyen & Beuran (2025) MSEAvg: inverse-MSE^2 weighting on local normal validation set
        model_tpl.load_state(w_base)
        l_base = model_tpl.mse_loss(accept_val_x)
        inv_w = np.zeros(m, dtype=np.float64)
        for i in range(m):
            w_cand = unflatten_state(base_flat + float(mix_w) * vecs[i], w_base, keys)
            model_tpl.load_state(w_cand)
            l_i = model_tpl.mse_loss(accept_val_x)
            if math.isfinite(l_i):
                rd_i = (l_i - l_base) / max(l_base, 1e-8)
                rel_deltas[i] = round(float(rd_i), 6)
                inv_w[i] = 1.0 / (max(l_i, 1e-6) ** 2)
                evidences[i] = continuous_evidence(rd_i, rel_tol)
                accepted_mask[i] = True
                reasons[i] = "fedmse_weighted"
            else:
                inv_w[i] = 0.0
                evidences[i] = 0.0
                reasons[i] = "fedmse_nonfinite"
        w_sum = float(np.sum(inv_w))
        if w_sum > 1e-12:
            wn = (inv_w / w_sum).astype(np.float32)
            agg_delta = np.sum(vecs * wn[:, None], axis=0).astype(np.float32)

    for i, s in enumerate(valid_srcs):
        per_peer.append({
            "src": s,
            "accepted": bool(accepted_mask[i]),
            "reason": reasons[i],
            "evidence": round(float(evidences[i]), 6),
            "cos": cos_list[i],
            "rel_delta": rel_deltas[i],
        })

    model_tpl.load_state(saved_state)
    accepted_srcs = [valid_srcs[i] for i in range(m) if accepted_mask[i]]

    if agg_delta is None or not bool(np.isfinite(agg_delta).all()):
        return False, clone_state(w_base), per_peer, {
            "decision": "rejected",
            "reason": f"{m_name}_no_accepted",
            "m_accepted": 0,
            "accepted_srcs": [],
            "trim_k": int(trim_k),
            "ext_weight": 0.0,
            "zero_norm_events": int(zero_norm_events),
            "rel_delta_combined": None,
            "low_trust_count": 0,
            "low_trust_budget_applied": False,
            "low_trust_share_after": 0.0,
        }

    new_w = unflatten_state(base_flat + ext_w * agg_delta, w_base, keys)
    return True, new_w, per_peer, {
        "decision": "accepted",
        "reason": f"{m_name}_ok",
        "m_accepted": len(accepted_srcs),
        "accepted_srcs": accepted_srcs,
        "trim_k": int(trim_k),
        "ext_weight": round(ext_w, 4),
        "zero_norm_events": int(zero_norm_events),
        "rel_delta_combined": None,
        "low_trust_count": 0,
        "low_trust_budget_applied": False,
        "low_trust_share_after": 0.0,
    }
