"""Heterogeneous-input federation: 5 real datasets, 3 input schemas, local I/O + shared 4,744-param core.

Implements the Karar dosyası "Heterojen girdi" experiment:
- `nbaiot10_full` (d=80), `medbiot32_mac` (d=80), `medbiot9` Torii (d=80)
- `ton_iot` (d=24: 16 numeric flow features + 8 fixed protocol/flag indicators)
- `edge_iiotset` (d=38: pure numeric protocol/header telemetry; zero IP/URI/label leakage)

Every device keeps its input/output layers (`d_i -> 64`, `64 -> d_i`) strictly local and
exchanges ONLY the identical-shape `64-32-8-32-64` core (`4,744` FP32 params = `18,976 B`),
compressed via `%10 top-k + int8 + bitmap + Error Feedback` to **`1,103 B` (`1` radio fragment)**.
"""
from __future__ import annotations

import csv
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .attacks import corrupt_published_weights, select_attackers
from .defense import (
    DefenseConfig,
    check_finite_and_shape,
    continuous_evidence,
    coordinate_trimmed_mean,
    delta_vec,
    loose_cosine_check,
)
from .hetero_data import DATA_ROOT, build_50_device_manifest
from .numpy_ae import (
    DEFAULT_HIDDEN,
    NumPyAutoencoder,
    clone_state,
    create_initial_weights,
    flatten_state,
    unflatten_state,
)
from .rng_streams import ATTACK, DATA, MODEL_INIT, SELECT, rng
from .simulator import _auroc_numpy
from .transport import (
    DEFAULT_REASSEMBLY_CAP_BYTES,
    BoundedReassemblyBuffer,
    MessageFragment,
    frag_checksum,
    fragment_payload,
)
from .trust_bandit import BanditSelector, TrustManager

SHARED_CORE_KEYS: Tuple[str, ...] = (
    "net.2.weight",
    "net.2.bias",
    "net.4.weight",
    "net.4.bias",
    "net.6.weight",
    "net.6.bias",
    "net.8.weight",
    "net.8.bias",
)
LOCAL_IO_KEYS: Tuple[str, ...] = (
    "net.0.weight",
    "net.0.bias",
    "net.10.weight",
    "net.10.bias",
)
EXPECTED_CORE_PARAMS = 4744
HEADER_BYTES = 32

TON_IOT_NUM_COLS: Tuple[str, ...] = (
    "src_port", "dst_port", "duration", "src_bytes", "dst_bytes", "missed_bytes",
    "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes",
    "dns_qclass", "dns_qtype", "dns_rcode",
    "http_request_body_len", "http_response_body_len", "http_status_code",
)
# Total TON_IoT dims = 16 numeric + 8 fixed protocol/flag indicators = 24
TON_IOT_DIM = 24

EDGE_IIOT_NUM_COLS: Tuple[str, ...] = (
    "arp.opcode", "arp.hw.size",
    "icmp.checksum", "icmp.seq_le", "icmp.transmit_timestamp", "icmp.unused",
    "http.content_length", "http.request.method", "http.response", "http.tls_port",
    "tcp.ack", "tcp.ack_raw", "tcp.checksum", "tcp.connection.fin",
    "tcp.connection.rst", "tcp.connection.syn", "tcp.connection.synack",
    "tcp.dstport", "tcp.flags", "tcp.flags.ack", "tcp.len", "tcp.seq", "tcp.srcport",
    "udp.port", "udp.stream", "udp.time_delta",
    "dns.qry.name.len", "dns.qry.qu", "dns.qry.type",
    "dns.retransmission", "dns.retransmit_request",
    "mqtt.conack.flags", "mqtt.conflag.cleansess", "mqtt.conflags",
    "mqtt.len", "mqtt.msgtype", "mqtt.topic_len",
    "mbtcp.len",
)
EDGE_IIOT_DIM = len(EDGE_IIOT_NUM_COLS)  # 38


def _safe_float(val: object) -> float:
    if val is None:
        return 0.0
    s = str(val).strip()
    if not s or s in ("-", "nan", "NaN", "inf", "-inf", "None"):
        return 0.0
    try:
        x = float(s)
        return x if math.isfinite(x) else 0.0
    except ValueError:
        return 0.0


def _truthy_flag(val: object) -> float:
    s = str(val or "").strip().upper()
    return 1.0 if s in ("T", "TRUE", "1", "YES") else 0.0


def extract_core(full_state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Extract the 4,744-param shared core (`64-32-8-32-64`)."""
    return {k: np.array(full_state[k], dtype=np.float32, copy=True) for k in SHARED_CORE_KEYS}


def inject_core(full_state: Dict[str, np.ndarray], core_state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Inject a shared core into a full AE state WITHOUT modifying local I/O layers."""
    out = clone_state(full_state)
    for k in SHARED_CORE_KEYS:
        out[k] = np.array(core_state[k], dtype=np.float32, copy=True)
    return out


def core_param_count(state: Dict[str, np.ndarray]) -> int:
    return int(sum(int(state[k].size) for k in SHARED_CORE_KEYS))


def create_shared_core_init(model_seed: int = 42, init_mode: str = "kaiming_uniform") -> Dict[str, np.ndarray]:
    """Deterministic shared core initialization identical across every schema."""
    ref_full = create_initial_weights(model_seed=model_seed, input_dim=80, hidden=DEFAULT_HIDDEN, init_mode=init_mode)
    return extract_core(ref_full)


class SharedCoreEFCodec:
    """Top-K (`10%`) + symmetric `int8` + bitmap + Error Feedback codec for the 4,744-param core."""

    def __init__(self, template_core: Dict[str, np.ndarray], topk_ratio: float = 0.10, error_feedback: bool = True):
        self.keys = list(SHARED_CORE_KEYS)
        self.shapes = {k: tuple(int(s) for s in template_core[k].shape) for k in self.keys}
        self.n_total = int(sum(int(np.prod(self.shapes[k])) for k in self.keys))
        self.k = max(1, min(self.n_total, int(round(float(topk_ratio) * self.n_total))))
        self.bitmap_bytes = int(math.ceil(self.n_total / 8.0))
        self.error_feedback = bool(error_feedback)
        self.header_bytes = HEADER_BYTES
        self.residual = np.zeros(self.n_total, dtype=np.float32)

    def _flatten(self, core: Dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([np.ascontiguousarray(core[k], dtype=np.float32).ravel() for k in self.keys])

    def _unflatten(self, vec: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        off = 0
        for k in self.keys:
            sz = int(np.prod(self.shapes[k]))
            out[k] = np.array(vec[off : off + sz], dtype=np.float32).reshape(self.shapes[k])
            off += sz
        return out

    def encode_delta(self, core_curr: Dict[str, np.ndarray], core_base: Dict[str, np.ndarray]) -> Tuple[bytes, dict]:
        delta = self._flatten(core_curr) - self._flatten(core_base)
        u = (delta + self.residual) if self.error_feedback else delta
        order = np.argsort(-np.abs(u), kind="mergesort")
        sel = np.sort(order[: self.k])
        vals = u[sel]
        max_abs = float(np.max(np.abs(vals))) if vals.size > 0 else 0.0
        scale = float(max_abs / 127.0) if max_abs > 1e-12 else 1.0
        q_vals = np.clip(np.round(vals / scale), -127, 127).astype(np.int8)

        bm_bits = np.zeros(self.n_total, dtype=np.uint8)
        bm_bits[sel] = 1
        bm_bytes = np.packbits(bm_bits, bitorder="little").tobytes()
        hdr = struct.pack("<IIII", self.n_total, int(sel.size), self.bitmap_bytes, 1 if self.error_feedback else 0)
        hdr_pad = hdr + b"\x00" * max(0, self.header_bytes - len(hdr))
        blob = hdr_pad + bm_bytes + q_vals.tobytes(order="C") + struct.pack("<f", scale)

        if self.error_feedback:
            deq = np.zeros(self.n_total, dtype=np.float32)
            deq[sel] = q_vals.astype(np.float32) * np.float32(scale)
            self.residual = (u - deq).astype(np.float32)
        else:
            self.residual.fill(0.0)

        dense_core_bytes = self.n_total * 4
        return blob, {
            "wire_bytes": len(blob),
            "dense_core_bytes": dense_core_bytes,
            "ratio_vs_core": round(dense_core_bytes / max(len(blob), 1), 3),
            "ratio_vs_80dim_full": round((15_128 * 4) / max(len(blob), 1), 3),
            "num_frags_1200": int(math.ceil(len(blob) / 1200.0)),
        }

    def decode_delta_to_core(self, blob: bytes, core_base: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        n_total, k_cnt, bm_len, _ = struct.unpack("<IIII", blob[:16])
        off = self.header_bytes
        bm_bytes = blob[off : off + bm_len]
        off += bm_len
        q_bytes = blob[off : off + k_cnt]
        off += k_cnt
        (scale,) = struct.unpack("<f", blob[off : off + 4])
        bm_bits = np.unpackbits(np.frombuffer(bm_bytes, dtype=np.uint8), bitorder="little")[:n_total]
        sel = np.flatnonzero(bm_bits)
        q_vals = np.frombuffer(q_bytes, dtype=np.int8)
        deq = np.zeros(n_total, dtype=np.float32)
        deq[sel] = q_vals.astype(np.float32) * np.float32(scale)
        return self._unflatten(self._flatten(core_base) + deq)


def _fit_transform_device_asinh(sp: dict, iqr_floor: float = 1.0) -> dict:
    """Fit median/IQR strictly on device's `train` split and apply arcsinh (SRS-DNY-03)."""
    tr = np.asarray(sp["train"], dtype=np.float32)
    med = np.median(tr, axis=0).astype(np.float32)
    iqr = np.maximum(
        np.percentile(tr, 75, axis=0) - np.percentile(tr, 25, axis=0),
        float(iqr_floor),
    ).astype(np.float32)
    out = {}
    for k, v in sp.items():
        arr = np.asarray(v, dtype=np.float32)
        if arr.ndim == 2 and len(arr) > 0:
            out[k] = np.arcsinh((arr - med) / iqr).astype(np.float32)
        else:
            out[k] = arr.copy()
    return out


def _split_into_virtual_devices(
    benign_mat: np.ndarray,
    attack_mat: np.ndarray,
    n_devices: int,
    max_train: int,
    max_eval: int,
    max_eval_attacks: int,
    seed: int,
) -> List[dict]:
    g = rng(seed, DATA, n_devices, benign_mat.shape[1], 0)
    b_idx = g.permutation(len(benign_mat))
    a_idx = g.permutation(len(attack_mat))
    b_chunks = np.array_split(b_idx, n_devices)
    a_chunks = np.array_split(a_idx, n_devices)

    splits: List[dict] = []
    for i in range(n_devices):
        bi = b_chunks[i]
        ai = a_chunks[i]
        n_b = len(bi)
        # Disjoint non-overlapping splits: 45% train, 20% accept_val, 15% cal, 20% test_benign
        i1 = int(0.45 * n_b)
        i2 = int(0.65 * n_b)
        i3 = int(0.80 * n_b)
        tr = benign_mat[bi[:i1]][:max_train].copy()
        av = benign_mat[bi[i1:i2]][:max_eval].copy()
        cal = benign_mat[bi[i2:i3]][:max_eval].copy()
        tb = benign_mat[bi[i3:]][:max_eval].copy()
        ta = attack_mat[ai][:max_eval_attacks].copy()
        splits.append({
            "train": tr,
            "accept_val": av,
            "cal": cal,
            "dev": av.copy(),
            "test_benign": tb,
            "test_attack": ta,
        })
    return splits


def load_ton_iot_devices(
    csv_path: Path,
    n_devices: int = 6,
    max_train: int = 400,
    max_eval: int = 250,
    max_eval_attacks: int = 300,
    seed: int = 301,
) -> List[dict]:
    """Read-only loader for TON_IoT network CSV (`d=24`, zero IP/URI/label leakage)."""
    benign_rows: List[List[float]] = []
    attack_rows: List[List[float]] = []
    max_b_keep = max(4000, n_devices * (max_train + 3 * max_eval) + 500)
    max_a_keep = max(4000, n_devices * max_eval_attacks + 500)

    with csv_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            lbl = str(row.get("label", "")).strip()
            if lbl == "0" and len(benign_rows) >= max_b_keep:
                if len(attack_rows) >= max_a_keep:
                    break
                continue
            if lbl == "1" and len(attack_rows) >= max_a_keep:
                continue
            proto = str(row.get("proto", "")).strip().lower()
            vec = [_safe_float(row.get(c)) for c in TON_IOT_NUM_COLS]
            vec.extend([
                1.0 if proto == "tcp" else 0.0,
                1.0 if proto == "udp" else 0.0,
                1.0 if proto == "icmp" else 0.0,
                _truthy_flag(row.get("dns_AA")),
                _truthy_flag(row.get("dns_RD")),
                _truthy_flag(row.get("dns_RA")),
                _truthy_flag(row.get("ssl_resumed")),
                _truthy_flag(row.get("ssl_established")),
            ])
            if lbl == "0":
                benign_rows.append(vec)
            elif lbl == "1":
                attack_rows.append(vec)

    b_mat = np.asarray(benign_rows, dtype=np.float32)
    a_mat = np.asarray(attack_rows, dtype=np.float32)
    return _split_into_virtual_devices(b_mat, a_mat, n_devices, max_train, max_eval, max_eval_attacks, seed)


def load_edge_iiotset_devices(
    csv_path: Path,
    n_devices: int = 6,
    max_train: int = 400,
    max_eval: int = 250,
    max_eval_attacks: int = 300,
    seed: int = 302,
) -> List[dict]:
    """Read-only loader for Edge-IIoTset CSV (`d=38`, pure numeric telemetry)."""
    benign_rows: List[List[float]] = []
    attack_rows: List[List[float]] = []
    max_b_keep = max(4000, n_devices * (max_train + 3 * max_eval) + 500)
    max_a_keep = max(4000, n_devices * max_eval_attacks + 500)

    with csv_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            lbl = str(row.get("Attack_label", "")).strip()
            if lbl == "0" and len(benign_rows) >= max_b_keep:
                if len(attack_rows) >= max_a_keep:
                    break
                continue
            if lbl == "1" and len(attack_rows) >= max_a_keep:
                continue
            vec = [_safe_float(row.get(c)) for c in EDGE_IIOT_NUM_COLS]
            if lbl == "0":
                benign_rows.append(vec)
            elif lbl == "1":
                attack_rows.append(vec)

    b_mat = np.asarray(benign_rows, dtype=np.float32)
    a_mat = np.asarray(attack_rows, dtype=np.float32)
    return _split_into_virtual_devices(b_mat, a_mat, n_devices, max_train, max_eval, max_eval_attacks, seed)


def build_multischema_fleet(
    processed_root: Path = DATA_ROOT,
    raw_root: Path = Path(r"D:\fliot_data\raw"),
    *,
    max_train: int = 400,
    max_eval: int = 250,
    max_eval_attacks: int = 300,
) -> Tuple[List[dict], Dict[str, dict]]:
    """Build 32-device, 5-dataset, 3-schema real fleet (`d=80`, `d=24`, `d=38`)."""
    full50 = build_50_device_manifest(processed_root)
    picks_80: List[dict] = []
    by_ds: Dict[str, List[dict]] = {}
    for e in full50:
        by_ds.setdefault(e["dataset"], []).append(e)
    for ds_name, quota in [("nbaiot10_full", 8), ("medbiot32_mac", 8), ("medbiot9", 4)]:
        picks_80.extend(by_ds[ds_name][:quota])

    manifest: List[dict] = []
    bundle: Dict[str, dict] = {}
    idx = 0
    for e in picks_80:
        z = np.load(e["npz_path"])
        atk_keys = sorted([k for k in z.files if k.startswith("atk_")])
        atk_parts = [np.asarray(z[k], dtype=np.float32) for k in atk_keys if len(z[k]) > 0]
        atk_all = np.concatenate(atk_parts, axis=0) if atk_parts else np.empty((0, 80), dtype=np.float32)
        if len(atk_all) > max_eval_attacks:
            li = np.linspace(0, len(atk_all) - 1, max_eval_attacks, dtype=np.int64)
            atk_all = atk_all[li]
        sp_raw = {
            "train": np.asarray(z["train"][:max_train], dtype=np.float32).copy(),
            "accept_val": np.asarray(z["accept_val"][:max_eval], dtype=np.float32).copy(),
            "cal": np.asarray(z["cal"][:max_eval], dtype=np.float32).copy(),
            "dev": np.asarray(z["dev"][:max_eval], dtype=np.float32).copy(),
            "test_benign": np.asarray(z["test_benign"][:max_eval], dtype=np.float32).copy(),
            "test_attack": atk_all.copy(),
        }
        z.close()
        did = f"ms_{idx:02d}_{e['dataset'][:6]}_{e['source_device_id'][:12]}"
        manifest.append({"device_idx": idx, "device_id": did, "dataset": e["dataset"], "schema": "d80_kitstat", "input_dim": 80})
        bundle[did] = _fit_transform_device_asinh(sp_raw)
        idx += 1

    ton_splits = load_ton_iot_devices(raw_root / "ton_iot" / "train_test_network.csv", n_devices=6, max_train=max_train, max_eval=max_eval, max_eval_attacks=max_eval_attacks)
    for ti, sp_raw in enumerate(ton_splits):
        did = f"ms_{idx:02d}_ton_iot_{ti:02d}"
        manifest.append({"device_idx": idx, "device_id": did, "dataset": "ton_iot", "schema": "d24_toniot", "input_dim": TON_IOT_DIM})
        bundle[did] = _fit_transform_device_asinh(sp_raw)
        idx += 1

    edge_splits = load_edge_iiotset_devices(raw_root / "edge_iiotset" / "ML-EdgeIIoT-dataset.csv", n_devices=6, max_train=max_train, max_eval=max_eval, max_eval_attacks=max_eval_attacks)
    for ei, sp_raw in enumerate(edge_splits):
        did = f"ms_{idx:02d}_edge_iiot_{ei:02d}"
        manifest.append({"device_idx": idx, "device_id": did, "dataset": "edge_iiotset", "schema": "d38_edgeiiot", "input_dim": EDGE_IIOT_DIM})
        bundle[did] = _fit_transform_device_asinh(sp_raw)
        idx += 1

    return manifest, bundle


def make_synthetic_multischema_fleet(
    n_per_schema: int = 3,
    seed: int = 303,
    n_train: int = 100,
    n_eval: int = 50,
) -> Tuple[List[dict], Dict[str, dict]]:
    """Fast deterministic synthetic 3-schema fleet (`d=80`, `d=24`, `d=38`)."""
    schemas = [("syn_d80", "d80_kitstat", 80), ("ton_iot", "d24_toniot", 24), ("edge_iiotset", "d38_edgeiiot", 38)]
    manifest: List[dict] = []
    bundle: Dict[str, dict] = {}
    idx = 0
    for ds_name, sch, dim in schemas:
        for j in range(n_per_schema):
            g = rng(seed, DATA, idx, dim, j)
            center = g.normal(0.0, 0.7, size=(1, dim)).astype(np.float32)
            sp = {
                "train": (center + g.normal(0.0, 0.4, (n_train, dim))).astype(np.float32),
                "accept_val": (center + g.normal(0.0, 0.4, (n_eval, dim))).astype(np.float32),
                "cal": (center + g.normal(0.0, 0.4, (n_eval, dim))).astype(np.float32),
                "dev": (center + g.normal(0.0, 0.4, (n_eval, dim))).astype(np.float32),
                "test_benign": (center + g.normal(0.0, 0.4, (n_eval, dim))).astype(np.float32),
                "test_attack": (center + 2.5 + g.normal(0.0, 0.4, (n_eval, dim))).astype(np.float32),
            }
            did = f"synms_{idx:02d}_{sch}"
            manifest.append({"device_idx": idx, "device_id": did, "dataset": ds_name, "schema": sch, "input_dim": dim})
            bundle[did] = _fit_transform_device_asinh(sp)
            idx += 1
    return manifest, bundle


def _aggregate_shared_core_round(
    w_full_base: Dict[str, np.ndarray],
    core_prev_round: Optional[Dict[str, np.ndarray]],
    incoming_cores: List[Tuple[int, Dict[str, np.ndarray]]],
    model_tpl: NumPyAutoencoder,
    accept_val_x: np.ndarray,
    cfg: DefenseConfig,
    trust_scores: Dict[int, float],
    quarantined: set[int],
) -> Tuple[bool, Dict[str, np.ndarray], List[dict]]:
    """Apply 7-layer defense strictly on the 4,744-param shared core, evaluating MSE on receiver's full AE."""
    keys = list(SHARED_CORE_KEYS)
    core_base = extract_core(w_full_base)
    saved = model_tpl.get_state()
    model_tpl.load_state(w_full_base)
    l_base = model_tpl.mse_loss(accept_val_x)

    acc_vecs: List[np.ndarray] = []
    acc_wts: List[float] = []
    per_peer: List[dict] = []

    for src, c_peer in incoming_cores:
        s = int(src)
        ok, reason = check_finite_and_shape(core_base, c_peer)
        if not ok:
            per_peer.append({"src": s, "accepted": False, "reason": reason, "evidence": 0.0})
            continue
        if cfg.use_trust and s in quarantined:
            c_ok, _, _ = loose_cosine_check(c_peer, core_base, core_prev_round, keys, cos_min=cfg.cos_min) if cfg.use_cosine else (True, None, "skip")
            if not c_ok:
                per_peer.append({"src": s, "accepted": False, "reason": "quarantined_cosine_reject", "evidence": 0.15})
                continue
            d_p = delta_vec(core_base, c_peer, keys)
            if cfg.use_clip and cfg.clip_tau > 0.0:
                nrm = float(np.linalg.norm(d_p))
                if nrm > cfg.clip_tau:
                    d_p = d_p * (cfg.clip_tau / max(nrm, 1e-12))
            c_cand = unflatten_state(flatten_state(core_base, keys) + cfg.mix_w * d_p, core_base, keys)
            model_tpl.load_state(inject_core(w_full_base, c_cand))
            l_q = model_tpl.mse_loss(accept_val_x)
            ev_q = continuous_evidence((l_q - l_base) / max(l_base, 1e-8), cfg.rel_tol)
            per_peer.append({"src": s, "accepted": False, "reason": "quarantined_probe", "evidence": round(ev_q, 6)})
            continue

        if cfg.use_cosine:
            c_ok, _, c_reason = loose_cosine_check(c_peer, core_base, core_prev_round, keys, cos_min=cfg.cos_min)
            if not c_ok:
                per_peer.append({"src": s, "accepted": False, "reason": c_reason, "evidence": 0.15})
                continue

        d_vec = delta_vec(core_base, c_peer, keys)
        if cfg.use_clip and cfg.clip_tau > 0.0:
            nrm = float(np.linalg.norm(d_vec))
            if nrm > cfg.clip_tau:
                d_vec = d_vec * (cfg.clip_tau / max(nrm, 1e-12))

        if cfg.use_single_val:
            c_blend = unflatten_state(flatten_state(core_base, keys) + cfg.mix_w * d_vec, core_base, keys)
            model_tpl.load_state(inject_core(w_full_base, c_blend))
            l_c = model_tpl.mse_loss(accept_val_x)
            rd = (l_c - l_base) / max(l_base, 1e-8)
            ev = continuous_evidence(rd, cfg.rel_tol)
            if not (math.isfinite(l_c) and rd <= cfg.rel_tol):
                per_peer.append({"src": s, "accepted": False, "reason": "exceeds_rel_tol", "evidence": round(ev, 6)})
                continue
        else:
            ev = 1.0

        acc_vecs.append(d_vec.astype(np.float32))
        acc_wts.append(float(trust_scores.get(s, 0.25)) if cfg.use_trust else 1.0)
        per_peer.append({"src": s, "accepted": True, "reason": "accepted", "evidence": round(ev, 6)})

    if not acc_vecs:
        model_tpl.load_state(saved)
        return False, core_base, per_peer

    mat = np.stack(acc_vecs, axis=0)
    wts = np.asarray(acc_wts, dtype=np.float32)
    if cfg.use_trimmed_mean:
        agg_d, _ = coordinate_trimmed_mean(mat, wts if cfg.use_trust else None, trim_beta=cfg.trim_beta)
    else:
        wn = wts / max(float(wts.sum()), 1e-12)
        agg_d = np.sum(mat * wn[:, None], axis=0).astype(np.float32)

    c_new = unflatten_state(flatten_state(core_base, keys) + cfg.total_ext_weight * agg_d, core_base, keys)
    if cfg.use_combined_val:
        model_tpl.load_state(inject_core(w_full_base, c_new))
        l_comb = model_tpl.mse_loss(accept_val_x)
        rd_comb = (l_comb - l_base) / max(l_base, 1e-8)
        if not (math.isfinite(l_comb) and rd_comb <= cfg.combined_rel_tol):
            model_tpl.load_state(saved)
            return False, core_base, per_peer

    model_tpl.load_state(saved)
    return True, c_new, per_peer


def run_multischema_experiment(
    manifest: List[dict],
    bundle: Dict[str, dict],
    *,
    rounds: int = 8,
    mode: str = "cross_schema_full_def",
    attack_type: str = "none",
    attacker_ratio: float = 0.0,
    k_select: int = 6,
    seed: int = 42,
) -> dict:
    """Run one heterogeneous-input shared-core gossip experiment."""
    t0 = time.perf_counter()
    n = len(manifest)
    if mode not in ("local_only", "same_schema_full_def", "cross_schema_no_def", "cross_schema_full_def"):
        raise ValueError(f"Unknown multischema mode: {mode}")

    full_def_cfg = DefenseConfig(
        use_clip=True, clip_tau=10.0, use_cosine=True, cos_min=0.0,
        use_single_val=True, rel_tol=0.05, use_trimmed_mean=True, trim_beta=0.20,
        use_trust=True, use_combined_val=True, combined_rel_tol=0.05,
        mix_w=0.10, total_ext_weight=0.15,
    )
    no_def_cfg = DefenseConfig(
        use_clip=False, use_cosine=False, use_single_val=False,
        use_trimmed_mean=False, use_trust=False, use_combined_val=False,
    )
    dcfg = no_def_cfg if mode == "cross_schema_no_def" else full_def_cfg

    shared_core_init = create_shared_core_init(model_seed=seed)
    dev_ids = [m["device_id"] for m in manifest]
    atk_ids = select_attackers(dev_ids, attacker_ratio, seed + 200) if (attack_type != "none" and attacker_ratio > 0.0) else set()
    atk_idxs = {i for i, d in enumerate(dev_ids) if d in atk_ids}

    aes: List[NumPyAutoencoder] = []
    tpls: List[NumPyAutoencoder] = []
    codecs: List[SharedCoreEFCodec] = []
    bufs: List[BoundedReassemblyBuffer] = []
    trusts: List[TrustManager] = []
    bandits: List[BanditSelector] = []
    core_prevs: List[Optional[Dict[str, np.ndarray]]] = [None] * n

    for i, entry in enumerate(manifest):
        d_in = int(entry["input_dim"])
        w_init = create_initial_weights(seed + i * 7, input_dim=d_in, hidden=DEFAULT_HIDDEN)
        w_init = inject_core(w_init, shared_core_init)  # identical starting core across all schemas
        ae = NumPyAutoencoder(input_dim=d_in, hidden=DEFAULT_HIDDEN, optimizer="adam", lr=1e-3, activation="relu")
        ae.load_state(w_init)
        tpl = NumPyAutoencoder(input_dim=d_in, hidden=DEFAULT_HIDDEN, optimizer="adam", lr=1e-3, activation="relu")
        aes.append(ae)
        tpls.append(tpl)
        codecs.append(SharedCoreEFCodec(shared_core_init, topk_ratio=0.10, error_feedback=True))
        bufs.append(BoundedReassemblyBuffer(ttl_us=250_000, max_bytes=DEFAULT_REASSEMBLY_CAP_BYTES))
        trusts.append(TrustManager(quarantine_enter=0.22, quarantine_exit=0.27, enable_drift_detection=True))
        bandits.append(BanditSelector(i, mode="thompson", pool_size=15, k_select=k_select, n_explore=2, select_seed=seed + 400))

    wire_bytes: List[int] = []
    same_acc = same_tot = cross_acc = cross_tot = 0
    atk_rej = atk_tot = 0

    for t in range(rounds):
        pre_cores: List[Dict[str, np.ndarray]] = []
        post_cores: List[Dict[str, np.ndarray]] = []
        for i, entry in enumerate(manifest):
            sp = bundle[entry["device_id"]]
            pre_cores.append(extract_core(aes[i].get_state()))
            aes[i].train_round(sp["train"], round_idx=t, train_seed=seed + 100, device_idx=i, local_epochs=2, batch_size=32)
            post_cores.append(extract_core(aes[i].get_state()))

        if mode == "local_only":
            continue

        honest_cores = [post_cores[i] for i in range(n) if i not in atk_idxs]
        blobs: List[bytes] = []
        for i in range(n):
            c_pub = post_cores[i]
            if i in atk_idxs and attack_type != "none":
                c_pub = corrupt_published_weights(attack_type, c_pub, shared_core_init, honest_cores, strength=5.0, round_idx=t)
            blob, cm = codecs[i].encode_delta(c_pub, pre_cores[i])
            blobs.append(blob)
            wire_bytes.append(int(cm["wire_bytes"]))

        send_us = int(t * 1_000_000)
        for dst, entry in enumerate(manifest):
            dst_schema = entry["schema"]
            if mode == "same_schema_full_def":
                cands = [i for i in range(n) if i != dst and manifest[i]["schema"] == dst_schema]
            else:
                cands = [i for i in range(n) if i != dst]
            chosen = bandits[dst].select(cands, round_idx=t)
            incoming: List[Tuple[int, Dict[str, np.ndarray]]] = []
            for src in chosen:
                msg_id = f"ms_r{t}_s{src}_d{dst}"
                chunks = fragment_payload(blobs[src], 1200)
                cblob: Optional[bytes] = None
                for fi, ch in enumerate(chunks):
                    st_f, out_b, _ = bufs[dst].push(MessageFragment(msg_id, t, t, src, dst, fi, len(chunks), send_us, send_us + 15_000, ch, frag_checksum(ch)))
                    if st_f == "complete" and out_b is not None:
                        cblob = out_b
                if cblob is not None:
                    incoming.append((src, codecs[dst].decode_delta_to_core(cblob, pre_cores[src])))

            w_base = aes[dst].get_state()
            sp_dst = bundle[entry["device_id"]]
            ok_c, core_new, per_peer = _aggregate_shared_core_round(
                w_base, core_prevs[dst], incoming, tpls[dst], sp_dst["accept_val"], dcfg,
                {s: trusts[dst].score(s) for s, _ in incoming},
                trusts[dst].quarantined_peers(),
            )
            for pr in per_peer:
                src = int(pr["src"])
                if src in atk_idxs:
                    atk_tot += 1
                    if not pr["accepted"]:
                        atk_rej += 1
                else:
                    if manifest[src]["schema"] == dst_schema:
                        same_tot += 1
                        if pr["accepted"]:
                            same_acc += 1
                    else:
                        cross_tot += 1
                        if pr["accepted"]:
                            cross_acc += 1
                trusts[dst].update(src, float(pr["evidence"]), round_idx=t)
                bandits[dst].update_reward(src, bool(pr["accepted"]), float(pr["evidence"]))

            core_prevs[dst] = extract_core(w_base)
            if ok_c:
                aes[dst].load_state(inject_core(w_base, core_new))

    # Per-device evaluation (strictly on held-out cal/test_benign/test_attack)
    per_dev: List[dict] = []
    for i, entry in enumerate(manifest):
        sp = bundle[entry["device_id"]]
        cal_sc = aes[i].mse_per_sample(sp["cal"])
        thr = float(np.percentile(cal_sc, 99.0)) if len(cal_sc) > 0 else 1.0
        tb_sc = aes[i].mse_per_sample(sp["test_benign"])
        ta_sc = aes[i].mse_per_sample(sp["test_attack"])
        per_dev.append({
            "dataset": entry["dataset"],
            "schema": entry["schema"],
            "input_dim": int(entry["input_dim"]),
            "is_attacker": i in atk_idxs,
            "test_benign_mse": float(tb_sc.mean()),
            "fpr": float((tb_sc > thr).mean()),
            "tpr": float((ta_sc > thr).mean()),
            "auroc": _auroc_numpy(tb_sc, ta_sc),
        })

    by_dataset: Dict[str, dict] = {}
    for ds in sorted({r["dataset"] for r in per_dev}):
        rows = [r for r in per_dev if r["dataset"] == ds]
        h_rows = [r for r in rows if not r["is_attacker"]] or rows
        by_dataset[ds] = {
            "n_devices": len(rows),
            "input_dim": int(rows[0]["input_dim"]),
            "test_benign_mse": round(float(np.mean([r["test_benign_mse"] for r in rows])), 5),
            "honest_test_mse": round(float(np.mean([r["test_benign_mse"] for r in h_rows])), 5),
            "auroc": round(float(np.mean([r["auroc"] for r in rows])), 5),
            "tpr": round(float(np.mean([r["tpr"] for r in rows])), 5),
            "fpr": round(float(np.mean([r["fpr"] for r in rows])), 5),
        }

    honest_rows = [r for r in per_dev if not r["is_attacker"]] or per_dev
    return {
        "mode": mode,
        "attack_type": attack_type,
        "attacker_ratio": float(attacker_ratio),
        "rounds": int(rounds),
        "n_devices": n,
        "core_params": core_param_count(shared_core_init),
        "wire_bytes_mean": round(float(np.mean(wire_bytes)), 1) if wire_bytes else 0.0,
        "num_frags_1200": int(math.ceil(float(np.mean(wire_bytes)) / 1200.0)) if wire_bytes else 0,
        "same_schema_accept_rate": round(same_acc / max(same_tot, 1), 4) if same_tot else None,
        "cross_schema_accept_rate": round(cross_acc / max(cross_tot, 1), 4) if cross_tot else None,
        "attacker_reject_rate": round(atk_rej / max(atk_tot, 1), 4) if atk_tot else None,
        "overall": {
            "test_benign_mse": round(float(np.mean([r["test_benign_mse"] for r in per_dev])), 5),
            "honest_test_mse": round(float(np.mean([r["test_benign_mse"] for r in honest_rows])), 5),
            "auroc": round(float(np.mean([r["auroc"] for r in per_dev])), 5),
            "tpr": round(float(np.mean([r["tpr"] for r in per_dev])), 5),
            "fpr": round(float(np.mean([r["fpr"] for r in per_dev])), 5),
        },
        "by_dataset": by_dataset,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
