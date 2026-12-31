"""Centralized FedAvg/FedMedian baselines + pure-NumPy ClassifierHead (8-32-1, 321p) & Zero-Day Mirai/LOO.

Self-contained (pure NumPy FP32, zero PyTorch/Flower mandatory dependency) so every
method from the Karar dosyası runs directly inside `bitirme-donem-sonu-demo`.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .attacks import corrupt_published_weights, select_attackers
from .compression import ErrorFeedbackCodec, make_shared_mask
from .defense import DefenseConfig, aggregate_and_validate_round
from .hetero_data import DATA_ROOT
from .numpy_ae import (
    DEFAULT_HIDDEN,
    DEFAULT_INPUT_DIM,
    NumPyAutoencoder,
    clone_state,
    create_initial_weights,
    flatten_state,
    state_nbytes_fp32,
    unflatten_state,
)
from .rng_streams import MODEL_INIT, SELECT, TRAIN, rng
from .simulator import _auroc_numpy
from .trust_bandit import BanditSelector, TrustManager

MIRAI_SUBTYPES: Tuple[str, ...] = (
    "mirai_ack",
    "mirai_scan",
    "mirai_syn",
    "mirai_udp",
    "mirai_udpplain",
)
GAFGYT_NON_DUP: Tuple[str, ...] = ("gafgyt_combo", "gafgyt_junk", "gafgyt_scan")


def run_centralized_fl_50dev(
    manifest: List[dict],
    bundle: Dict[str, dict],
    *,
    strategy: str = "fedavg",
    rounds: int = 6,
    attack_type: str = "none",
    attacker_ratio: float = 0.0,
    participation_rate: float = 0.65,
    lr: float = 1e-3,
    seed: int = 42,
    return_states: bool = False,
) -> dict:
    """Run centralized server-coordinated `FedAvg` (McMahan 2017) or `FedMedian` (Yin 2018)."""
    t0 = time.perf_counter()
    strat = str(strategy).lower()
    if strat not in ("fedavg", "fedmedian"):
        raise ValueError(f"Unsupported centralized strategy: {strategy}")

    n = len(manifest)
    keys = sorted(create_initial_weights(seed, input_dim=80).keys())
    global_w = create_initial_weights(seed, input_dim=80)
    model_bytes = state_nbytes_fp32(global_w)  # 60,512 B

    dev_ids = [m["device_id"] for m in manifest]
    atk_ids = select_attackers(dev_ids, attacker_ratio, seed + 200) if (attack_type != "none" and attacker_ratio > 0.0) else set()
    atk_idxs = {i for i, d in enumerate(dev_ids) if d in atk_ids}

    total_comm_bytes = 0
    server_peak_bytes = 0
    n_part = max(1, int(round(n * float(participation_rate))))

    for t in range(rounds):
        gs = rng(seed + 400, SELECT, n, t, 0 if strat == "fedavg" else 1)
        part_idxs = sorted([int(x) for x in gs.choice(n, size=min(n_part, n), replace=False).tolist()])
        client_states: List[Dict[str, np.ndarray]] = []
        client_weights: List[float] = []
        honest_states: List[Dict[str, np.ndarray]] = []
        raw_pairs: List[Tuple[int, Dict[str, np.ndarray], float]] = []

        for idx in part_idxs:
            entry = manifest[idx]
            sp = bundle[entry["device_id"]]
            ae = NumPyAutoencoder(input_dim=80, optimizer="adam", lr=lr, activation="relu")
            ae.load_state(global_w)
            ae.train_round(sp["train"], round_idx=t, train_seed=seed + 100, device_idx=idx, local_epochs=int(entry["local_epochs"]), batch_size=int(entry["batch_size"]))
            w_loc = ae.get_state()
            n_samp = float(max(1, len(sp["train"])))
            if idx not in atk_idxs:
                honest_states.append(w_loc)
            raw_pairs.append((idx, w_loc, n_samp))

        for idx, w_loc, n_samp in raw_pairs:
            if idx in atk_idxs and attack_type != "none":
                w_pub = corrupt_published_weights(attack_type, w_loc, global_w, honest_states, strength=5.0, round_idx=t)
            else:
                w_pub = w_loc
            client_states.append(w_pub)
            client_weights.append(n_samp)

        # Server upload + download bytes (dense FP32)
        round_comm = 2 * len(part_idxs) * model_bytes
        total_comm_bytes += round_comm
        server_peak_bytes = max(server_peak_bytes, len(part_idxs) * model_bytes)

        if strat == "fedavg":
            ws = np.asarray(client_weights, dtype=np.float64)
            wn = ws / max(float(ws.sum()), 1e-12)
            new_g: Dict[str, np.ndarray] = {}
            for k in keys:
                st = np.stack([cs[k].astype(np.float64) for cs in client_states], axis=0)
                new_g[k] = np.tensordot(wn, st, axes=(0, 0)).astype(np.float32)
            global_w = new_g
        else:  # fedmedian
            new_g = {}
            for k in keys:
                st = np.stack([cs[k] for cs in client_states], axis=0)
                new_g[k] = np.median(st, axis=0).astype(np.float32)
            global_w = new_g

    per_dev: List[dict] = []
    ae_eval = NumPyAutoencoder(input_dim=80, optimizer="adam", lr=lr, activation="relu")
    ae_eval.load_state(global_w)
    for i, entry in enumerate(manifest):
        sp = bundle[entry["device_id"]]
        cal_sc = ae_eval.mse_per_sample(sp["cal"])
        thr = float(np.percentile(cal_sc, 99.0)) if len(cal_sc) > 0 else 1.0
        tb = ae_eval.mse_per_sample(sp["test_benign"])
        ta = ae_eval.mse_per_sample(sp["test_attack"])
        per_dev.append({
            "dataset": entry["dataset"],
            "is_attacker": i in atk_idxs,
            "test_benign_mse": float(tb.mean()),
            "fpr": float((tb > thr).mean()),
            "tpr": float((ta > thr).mean()),
            "auroc": _auroc_numpy(tb, ta),
        })

    hon_rows = [r for r in per_dev if not r["is_attacker"]] or per_dev
    out = {
        "strategy": strat,
        "attack_type": attack_type,
        "attacker_ratio": float(attacker_ratio),
        "rounds": int(rounds),
        "n_devices": n,
        "total_comm_kb": round(total_comm_bytes / 1024.0, 1),
        "comm_per_client_round_bytes": round((total_comm_bytes / max(rounds * n, 1)), 1),
        "server_peak_bytes": int(server_peak_bytes),
        "overall": {
            "test_benign_mse": round(float(np.mean([r["test_benign_mse"] for r in per_dev])), 5),
            "auroc": round(float(np.mean([r["auroc"] for r in per_dev])), 5),
            "tpr": round(float(np.mean([r["tpr"] for r in per_dev])), 5),
            "fpr": round(float(np.mean([r["fpr"] for r in per_dev])), 5),
        },
        "honest_overall": {
            "test_benign_mse": round(float(np.mean([r["test_benign_mse"] for r in hon_rows])), 5),
            "auroc": round(float(np.mean([r["auroc"] for r in hon_rows])), 5),
            "tpr": round(float(np.mean([r["tpr"] for r in hon_rows])), 5),
            "fpr": round(float(np.mean([r["fpr"] for r in hon_rows])), 5),
        },
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    if return_states:
        out["final_states"] = [clone_state(global_w) for _ in range(n)]
    return out


def encode_bottleneck(ae: NumPyAutoencoder, X: np.ndarray) -> np.ndarray:
    """Encode input `X (N, 80)` into bottleneck representation `Z (N, 8)` without mutating `ae`."""
    a = np.asarray(X, dtype=np.float32)
    if a.shape[0] == 0:
        return np.empty((0, 8), dtype=np.float32)
    for i in range(3):  # net.0 (80->64), net.2 (64->32), net.4 (32->8)
        wk, bk = ae.keys[i]
        z = a @ ae.state[wk].T + ae.state[bk]
        a = np.maximum(z, 0.0) if ae.activation == "relu" else np.tanh(z)
    return a.astype(np.float32)


class NumPyClassifierHead:
    """Pure-NumPy `8 -> 32 -> 1` Classifier Head (exact `321` FP32 params = `1,284 B`)."""

    def __init__(self, bottleneck_dim: int = 8, hidden_dim: int = 32, lr: float = 5e-3, seed: int = 501):
        self.bottleneck_dim = int(bottleneck_dim)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        g = rng(seed, MODEL_INIT, self.bottleneck_dim, self.hidden_dim, 99)
        b1 = 1.0 / math.sqrt(self.bottleneck_dim)
        b2 = 1.0 / math.sqrt(self.hidden_dim)
        self.w1 = g.uniform(-b1, b1, size=(self.hidden_dim, self.bottleneck_dim)).astype(np.float32)
        self.b1 = np.zeros((self.hidden_dim,), dtype=np.float32)
        self.w2 = g.uniform(-b2, b2, size=(1, self.hidden_dim)).astype(np.float32)
        self.b2 = np.zeros((1,), dtype=np.float32)

    def param_count(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    def predict_proba(self, Z: np.ndarray) -> np.ndarray:
        za = np.asarray(Z, dtype=np.float32)
        if za.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        h = np.maximum(za @ self.w1.T + self.b1, 0.0)
        logits = (h @ self.w2.T + self.b2).ravel().astype(np.float64)
        logits = np.clip(logits, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def fit(
        self,
        Z_train: np.ndarray,
        y_train: np.ndarray,
        *,
        epochs: int = 18,
        batch_size: int = 64,
        seed: int = 501,
        device_idx: int = 0,
        fold_idx: int = 0,
    ) -> float:
        Z = np.asarray(Z_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.float32).reshape(-1, 1)
        n = int(Z.shape[0])
        if n == 0:
            return 0.0
        n_pos = max(float(y.sum()), 1.0)
        n_neg = max(float(n - y.sum()), 1.0)
        pos_w = np.float32(n_neg / n_pos)

        m = {k: np.zeros_like(v) for k, v in [("w1", self.w1), ("b1", self.b1), ("w2", self.w2), ("b2", self.b2)]}
        v = {k: np.zeros_like(val) for k, val in m.items()}
        step = 0
        bs = min(int(batch_size), n)
        last_loss = 0.0

        for ep in range(int(epochs)):
            g = rng(seed, TRAIN, device_idx, fold_idx, ep)
            perm = g.permutation(n)
            tot = 0.0
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                zb, yb = Z[idx], y[idx]
                pre = zb @ self.w1.T + self.b1
                mask = (pre > 0.0).astype(np.float32)
                h = pre * mask
                logits = np.clip(h @ self.w2.T + self.b2, -30.0, 30.0)
                prob = 1.0 / (1.0 + np.exp(-logits))
                # Weighted BCE gradient w.r.t. logits
                wt = np.where(yb > 0.5, pos_w, np.float32(1.0))
                dlog = ((prob - yb) * wt) / float(len(idx))
                gw2 = (dlog.T @ h).astype(np.float32)
                gb2 = np.sum(dlog, axis=0).astype(np.float32)
                dh = (dlog @ self.w2) * mask
                gw1 = (dh.T @ zb).astype(np.float32)
                gb1 = np.sum(dh, axis=0).astype(np.float32)

                step += 1
                bc1 = 1.0 - 0.9 ** step
                bc2 = 1.0 - 0.999 ** step
                ss = self.lr / bc1
                sq = math.sqrt(bc2)
                for name, p, gp in [("w1", self.w1, gw1), ("b1", self.b1, gb1), ("w2", self.w2, gw2), ("b2", self.b2, gb2)]:
                    m[name] = 0.9 * m[name] + 0.1 * gp
                    v[name] = 0.999 * v[name] + 0.001 * (gp * gp)
                    p -= (ss * m[name] / (np.sqrt(v[name]) / sq + 1e-8)).astype(np.float32)

                eps = 1e-7
                pc = np.clip(prob, eps, 1.0 - eps)
                loss = float(np.mean(-wt * (yb * np.log(pc) + (1.0 - yb) * np.log(1.0 - pc))))
                tot += loss * len(idx)
            last_loss = tot / n
        return float(last_loss)


def _load_nbaiot10_full_named(data_root: Path, max_train: int, max_eval: int) -> Tuple[List[dict], Dict[str, dict], List[str]]:
    root = data_root / "nbaiot10_full"
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    manifest: List[dict] = []
    bundle: Dict[str, dict] = {}
    undefined_no_mirai: List[str] = []

    for idx, dev_id in enumerate(sorted(meta["device_ids"])):
        dmeta = meta["devices"][dev_id]
        anames = dmeta["attack_names"]
        z = np.load(root / f"{dev_id}.npz")
        # Fit device_robust_asinh strictly on train benign (SRS-DNY-03)
        tr_raw = np.asarray(z["train"][:max_train], dtype=np.float32)
        med = np.median(tr_raw, axis=0).astype(np.float32)
        iqr = np.maximum(np.percentile(tr_raw, 75, axis=0) - np.percentile(tr_raw, 25, axis=0), 1.0).astype(np.float32)

        def _norm(arr: np.ndarray) -> np.ndarray:
            a = np.asarray(arr, dtype=np.float32)
            return np.arcsinh((a - med) / iqr).astype(np.float32) if len(a) > 0 else a

        named_atks: Dict[str, np.ndarray] = {}
        for ai, aname in enumerate(anames):
            key = f"atk_{ai}"
            if key in z.files and len(z[key]) > 0:
                named_atks[aname] = _norm(z[key][:max_eval])
        has_mirai = any(k.startswith("mirai_") for k in named_atks)
        if not has_mirai:
            undefined_no_mirai.append(dev_id)

        atk_all = np.concatenate(list(named_atks.values()), axis=0) if named_atks else np.empty((0, 80), dtype=np.float32)
        bundle[dev_id] = {
            "train": _norm(tr_raw),
            "accept_val": _norm(z["accept_val"][:max_eval]),
            "cal": _norm(z["cal"][:max_eval]),
            "test_benign": _norm(z["test_benign"][:max_eval]),
            "test_attack": atk_all[:max_eval],
            "named_attacks": named_atks,
            "has_mirai": has_mirai,
        }
        z.close()
        manifest.append({"device_idx": idx, "device_id": dev_id, "dataset": "nbaiot10_full", "local_epochs": 2, "batch_size": 32})
    return manifest, bundle, undefined_no_mirai


def _train_backbone_states(manifest: List[dict], bundle: Dict[str, dict], backbone: str, rounds: int, seed: int) -> List[Dict[str, np.ndarray]]:
    n = len(manifest)
    if backbone in ("fedavg", "fedmedian"):
        res = run_centralized_fl_50dev(manifest, bundle, strategy=backbone, rounds=rounds, participation_rate=1.0, seed=seed, return_states=True)
        return res["final_states"]

    init_w = create_initial_weights(seed, input_dim=80)
    mask, _ = make_shared_mask("erk_like", init_w, target_active=10_000, mask_seed=900)
    aes = [NumPyAutoencoder(input_dim=80, optimizer="adam", lr=1e-3, activation="relu") for _ in range(n)]
    tpls = [NumPyAutoencoder(input_dim=80, optimizer="adam", lr=1e-3, activation="relu") for _ in range(n)]
    codecs = [ErrorFeedbackCodec(mask, topk_ratio=0.10, error_feedback=True) for _ in range(n)]
    trusts = [TrustManager(quarantine_enter=0.22, quarantine_exit=0.27) for _ in range(n)]
    w_prevs: List[Optional[Dict[str, np.ndarray]]] = [None] * n
    dcfg = DefenseConfig(use_clip=True, clip_tau=10.0, use_cosine=True, cos_min=0.0, use_single_val=True, rel_tol=0.05, use_trimmed_mean=True, trim_beta=0.20, use_trust=True, use_combined_val=True, combined_rel_tol=0.05, mix_w=0.10, total_ext_weight=0.15)
    for i in range(n):
        aes[i].load_state(init_w)
        aes[i].set_mask(mask)
        tpls[i].set_mask(mask)

    for t in range(rounds):
        pre_s = [aes[i].get_state() for i in range(n)]
        for i, e in enumerate(manifest):
            aes[i].train_round(bundle[e["device_id"]]["train"], t, seed + 100, i, local_epochs=2, batch_size=32)
        post_s = [aes[i].get_state() for i in range(n)]
        if backbone == "local":
            continue
        blobs = [codecs[i].encode_delta(post_s[i], pre_s[i])[0] for i in range(n)]
        for dst in range(n):
            incoming = [(src, codecs[dst].decode_delta_to_state(blobs[src], pre_s[src])) for src in range(n) if src != dst]
            ok_c, new_w, per_peer, _ = aggregate_and_validate_round(
                post_s[dst], w_prevs[dst], incoming, tpls[dst], bundle[manifest[dst]["device_id"]]["accept_val"], dcfg,
                {s: trusts[dst].score(s) for s, _ in incoming}, trusts[dst].quarantined_peers(),
            )
            for pr in per_peer:
                trusts[dst].update(int(pr["src"]), float(pr["evidence"]), round_idx=t)
            w_prevs[dst] = clone_state(post_s[dst])
            if ok_c:
                aes[dst].load_state(new_w)
    return [ae.get_state() for ae in aes]


def run_zeroday_mirai_and_loo(
    data_root: Path = DATA_ROOT,
    *,
    backbones: Tuple[str, ...] = ("local", "fedavg", "fedmedian", "ours_gossip"),
    rounds: int = 6,
    max_train: int = 500,
    max_eval: int = 300,
    seed: int = 42,
) -> dict:
    """Zero-Day Mirai Family Holdout + Single-Attack LOO on all 8 Mirai-equipped nbaiot10_full devices."""
    t0 = time.perf_counter()
    manifest, bundle, undefined_no_mirai = _load_nbaiot10_full_named(Path(data_root), max_train=max_train, max_eval=max_eval)
    mirai_devs = [m for m in manifest if bundle[m["device_id"]]["has_mirai"]]

    backbone_results: Dict[str, dict] = {}
    for bb in backbones:
        states = _train_backbone_states(manifest, bundle, bb, rounds=rounds, seed=seed)
        holdout_rows: List[dict] = []
        subtype_holdout: Dict[str, List[dict]] = {m: [] for m in MIRAI_SUBTYPES}
        subtype_loo: Dict[str, List[dict]] = {m: [] for m in MIRAI_SUBTYPES}

        for entry in mirai_devs:
            idx = entry["device_idx"]
            sp = bundle[entry["device_id"]]
            ae = NumPyAutoencoder(input_dim=80, optimizer="adam", lr=1e-3, activation="relu")
            ae.load_state(states[idx])
            named = sp["named_attacks"]

            z_tr_b = encode_bottleneck(ae, sp["train"][:300])
            z_cal_b = encode_bottleneck(ae, sp["cal"])
            z_te_b = encode_bottleneck(ae, sp["test_benign"])
            ae_cal_b = ae.mse_per_sample(sp["cal"])
            ae_te_b = ae.mse_per_sample(sp["test_benign"])
            ae_thr = float(np.percentile(ae_cal_b, 99.0))

            # 1) Mirai Family Holdout: train ONLY on benign + Gafgyt (0 Mirai rows!)
            gaf_parts = [named[k][:150] for k in GAFGYT_NON_DUP if k in named]
            z_tr_gaf = encode_bottleneck(ae, np.concatenate(gaf_parts, axis=0))
            Z_tr = np.concatenate([z_tr_b, z_tr_gaf], axis=0)
            y_tr = np.concatenate([np.zeros(len(z_tr_b), dtype=np.float32), np.ones(len(z_tr_gaf), dtype=np.float32)])
            clf = NumPyClassifierHead(lr=5e-3, seed=501)
            clf.fit(Z_tr, y_tr, epochs=18, device_idx=idx, fold_idx=0)
            clf_thr = float(np.percentile(clf.predict_proba(z_cal_b), 99.0))
            clf_te_b = clf.predict_proba(z_te_b)

            # Seen Gafgyt
            gaf_eval = np.concatenate([named[k][150:] for k in GAFGYT_NON_DUP if k in named and len(named[k]) > 150], axis=0)
            gaf_z = encode_bottleneck(ae, gaf_eval)
            gaf_clf = clf.predict_proba(gaf_z)
            gaf_ae = ae.mse_per_sample(gaf_eval)

            # Unseen Mirai subtypes
            mir_tprs_clf, mir_aucs_clf, mir_tprs_ae, mir_aucs_ae = [], [], [], []
            for ms in MIRAI_SUBTYPES:
                if ms not in named:
                    continue
                arr = named[ms]
                zm = encode_bottleneck(ae, arr)
                pm = clf.predict_proba(zm)
                am = ae.mse_per_sample(arr)
                rc_tpr = float((pm > clf_thr).mean())
                rc_auc = _auroc_numpy(clf_te_b, pm)
                ra_tpr = float((am > ae_thr).mean())
                ra_auc = _auroc_numpy(ae_te_b, am)
                subtype_holdout[ms].append({"clf_tpr": rc_tpr, "clf_auroc": rc_auc, "ae_tpr": ra_tpr, "ae_auroc": ra_auc})
                mir_tprs_clf.append(rc_tpr); mir_aucs_clf.append(rc_auc)
                mir_tprs_ae.append(ra_tpr); mir_aucs_ae.append(ra_auc)

            holdout_rows.append({
                "gaf_clf_tpr": float((gaf_clf > clf_thr).mean()),
                "gaf_clf_auroc": _auroc_numpy(clf_te_b, gaf_clf),
                "gaf_ae_tpr": float((gaf_ae > ae_thr).mean()),
                "gaf_ae_auroc": _auroc_numpy(ae_te_b, gaf_ae),
                "mir_clf_tpr": float(np.mean(mir_tprs_clf)),
                "mir_clf_auroc": float(np.mean(mir_aucs_clf)),
                "mir_ae_tpr": float(np.mean(mir_tprs_ae)),
                "mir_ae_auroc": float(np.mean(mir_aucs_ae)),
            })

            # 2) Single-Attack LOO: hold out ONE Mirai subtype at a time
            for fold_i, held in enumerate(MIRAI_SUBTYPES):
                if held not in named:
                    continue
                other_parts = [named[k][:120] for k in GAFGYT_NON_DUP if k in named]
                other_parts += [named[k][:120] for k in MIRAI_SUBTYPES if k != held and k in named]
                z_other = encode_bottleneck(ae, np.concatenate(other_parts, axis=0))
                Z_loo = np.concatenate([z_tr_b, z_other], axis=0)
                y_loo = np.concatenate([np.zeros(len(z_tr_b), dtype=np.float32), np.ones(len(z_other), dtype=np.float32)])
                c_loo = NumPyClassifierHead(lr=5e-3, seed=501)
                c_loo.fit(Z_loo, y_loo, epochs=15, device_idx=idx, fold_idx=fold_i + 1)
                thr_l = float(np.percentile(c_loo.predict_proba(z_cal_b), 99.0))
                tb_l = c_loo.predict_proba(z_te_b)
                ah = named[held]
                pm_h = c_loo.predict_proba(encode_bottleneck(ae, ah))
                am_h = ae.mse_per_sample(ah)
                subtype_loo[held].append({
                    "clf_tpr": float((pm_h > thr_l).mean()),
                    "clf_auroc": _auroc_numpy(tb_l, pm_h),
                    "ae_tpr": float((am_h > ae_thr).mean()),
                    "ae_auroc": _auroc_numpy(ae_te_b, am_h),
                })

        backbone_results[bb] = {
            "clf_param_count": NumPyClassifierHead().param_count(),
            "holdout_summary": {k: round(float(np.mean([r[k] for r in holdout_rows])), 4) for k in holdout_rows[0]},
            "mirai_subtype_holdout": {
                ms: {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
                for ms, rows in subtype_holdout.items() if rows
            },
            "mirai_subtype_loo": {
                ms: {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
                for ms, rows in subtype_loo.items() if rows
            },
        }

    return {
        "n_mirai_devices": len(mirai_devs),
        "n_mirai_files": sum(len([k for k in bundle[m["device_id"]]["named_attacks"] if k.startswith("mirai_")]) for m in mirai_devs),
        "undefined_no_mirai_in_dataset": undefined_no_mirai,
        "backbones": backbone_results,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
