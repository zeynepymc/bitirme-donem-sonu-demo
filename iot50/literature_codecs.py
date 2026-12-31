"""Literature compression & partial-sharing codecs (§2.3 CAFNet, §2.5 QSGD & DGC).

All codecs share the exact `encode_delta(w_curr, w_base) -> (bytes, dict)` and
`decode_delta_to_state(blob, w_base) -> Dict[str, np.ndarray]` interface of
`iot50.compression.ErrorFeedbackCodec`.
"""
from __future__ import annotations

import math
import struct
from typing import Dict, List, Tuple

import numpy as np

from .compression import HEADER_BYTES, ErrorFeedbackCodec
from .rng_streams import MASK_INIT, rng

CODEC_TYPES: Tuple[str, ...] = ("ours", "cafnet", "qsgd8", "qsgd4", "dgc", "dgc_noef")
CAFNET_SHARED_KEYS: Tuple[str, ...] = ("net.4.weight", "net.4.bias", "net.6.weight", "net.6.bias")


class CAFNetCodec:
    """Tayeen et al. (2023): share ONLY bottleneck-adjacent parameters in FP32; outer layers stay local."""

    def __init__(self, mask: Dict[str, np.ndarray], header_bytes: int = HEADER_BYTES):
        self.keys = sorted(mask.keys())
        self.shapes = {k: tuple(int(s) for s in mask[k].shape) for k in self.keys}
        self.shared_keys = [k for k in CAFNET_SHARED_KEYS if k in mask]
        self.n_total = int(sum(int(np.prod(self.shapes[k])) for k in self.keys))
        self.n_shared = int(sum(int(np.prod(self.shapes[k])) for k in self.shared_keys))
        self.header_bytes = int(header_bytes)

    def encode_delta(self, w_curr: Dict[str, np.ndarray], w_base: Dict[str, np.ndarray]) -> Tuple[bytes, dict]:
        dense_bytes = self.n_total * 4
        parts = [
            (np.ascontiguousarray(w_curr[k], dtype=np.float32) - np.ascontiguousarray(w_base[k], dtype=np.float32)).ravel()
            for k in self.shared_keys
        ]
        vals = np.concatenate(parts).astype(np.float32)
        hdr = struct.pack("<II", self.n_shared, len(self.shared_keys))
        hdr_pad = hdr + b"\x00" * max(0, self.header_bytes - len(hdr))
        blob = hdr_pad + vals.tobytes(order="C")
        return blob, {
            "codec": "cafnet_bottleneck_fp32",
            "wire_bytes": len(blob),
            "payload_bytes_no_hdr": len(blob) - self.header_bytes,
            "dense_fp32_bytes": dense_bytes,
            "compression_ratio": round(dense_bytes / max(len(blob), 1), 3),
            "k": self.n_shared,
            "n_active": self.n_shared,
            "num_frags_1200": int(math.ceil(len(blob) / 1200.0)),
        }

    def decode_delta_to_state(self, blob: bytes, w_base: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        out = {k: np.array(w_base[k], dtype=np.float32, copy=True) for k in self.keys}
        raw = np.frombuffer(blob[self.header_bytes :], dtype=np.float32)
        off = 0
        for k in self.shared_keys:
            sz = int(np.prod(self.shapes[k]))
            out[k] = (out[k] + raw[off : off + sz].reshape(self.shapes[k])).astype(np.float32)
            off += sz
        return out


class QSGDCodec:
    """Alistarh et al. (2017): unbiased stochastic quantization at 8-bit (s=127) or 4-bit (s=7)."""

    def __init__(
        self,
        mask: Dict[str, np.ndarray],
        bits: int = 8,
        device_idx: int = 0,
        seed: int = 901,
        header_bytes: int = HEADER_BYTES,
    ):
        if bits not in (4, 8):
            raise ValueError(f"QSGDCodec supports bits in (4, 8), got {bits}")
        self.keys = sorted(mask.keys())
        self.shapes = {k: tuple(int(s) for s in mask[k].shape) for k in self.keys}
        self.n_total = int(sum(int(np.prod(self.shapes[k])) for k in self.keys))
        self.bits = int(bits)
        self.levels = 127 if self.bits == 8 else 7
        self.device_idx = int(device_idx)
        self.seed = int(seed)
        self.header_bytes = int(header_bytes)
        self._call_idx = 0

    def encode_delta(self, w_curr: Dict[str, np.ndarray], w_base: Dict[str, np.ndarray]) -> Tuple[bytes, dict]:
        dense_bytes = self.n_total * 4
        flat = np.concatenate([
            (np.ascontiguousarray(w_curr[k], dtype=np.float32) - np.ascontiguousarray(w_base[k], dtype=np.float32)).ravel()
            for k in self.keys
        ]).astype(np.float32)
        norm = float(np.linalg.norm(flat))
        hdr = struct.pack("<IIf", self.n_total, self.bits, norm)
        hdr_pad = hdr + b"\x00" * max(0, self.header_bytes - len(hdr))

        self._call_idx += 1
        g = rng(self.seed, MASK_INIT, self.device_idx, self._call_idx, self.bits)
        if norm < 1e-12:
            q_signed = np.zeros(self.n_total, dtype=np.int8)
        else:
            scaled = np.abs(flat) / norm * float(self.levels)
            lo = np.floor(scaled)
            prob = scaled - lo
            xi = (g.random(self.n_total) < prob).astype(np.float32)
            mag = np.clip(lo + xi, 0.0, float(self.levels))
            q_signed = (np.sign(flat) * mag).astype(np.int8)

        if self.bits == 8:
            payload = q_signed.tobytes(order="C")
        else:
            # Map signed [-7, +7] -> unsigned [0, 15] and pack 2 nibbles per byte
            u = (q_signed.astype(np.int16) + 8).clip(0, 15).astype(np.uint8)
            if u.size % 2 == 1:
                u = np.concatenate([u, np.array([8], dtype=np.uint8)])
            packed = ((u[0::2] & 0x0F) << 4) | (u[1::2] & 0x0F)
            payload = packed.tobytes(order="C")

        blob = hdr_pad + payload
        return blob, {
            "codec": f"qsgd_int{self.bits}",
            "wire_bytes": len(blob),
            "payload_bytes_no_hdr": len(payload),
            "dense_fp32_bytes": dense_bytes,
            "compression_ratio": round(dense_bytes / max(len(blob), 1), 3),
            "k": self.n_total,
            "n_active": self.n_total,
            "num_frags_1200": int(math.ceil(len(blob) / 1200.0)),
        }

    def decode_delta_to_state(self, blob: bytes, w_base: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        n_total, bits, norm = struct.unpack("<IIf", blob[:12])
        levels = 127.0 if int(bits) == 8 else 7.0
        raw_bytes = blob[self.header_bytes :]
        if int(bits) == 8:
            q_signed = np.frombuffer(raw_bytes, dtype=np.int8)[:n_total].astype(np.float32)
        else:
            packed = np.frombuffer(raw_bytes, dtype=np.uint8)
            hi = (packed >> 4) & 0x0F
            lo = packed & 0x0F
            u = np.empty(packed.size * 2, dtype=np.int16)
            u[0::2] = hi
            u[1::2] = lo
            q_signed = (u[:n_total] - 8).astype(np.float32)

        delta = (q_signed / levels) * np.float32(norm) if norm > 1e-12 else np.zeros(n_total, dtype=np.float32)
        out: Dict[str, np.ndarray] = {}
        off = 0
        for k in self.keys:
            sz = int(np.prod(self.shapes[k]))
            out[k] = (np.asarray(w_base[k], dtype=np.float32) + delta[off : off + sz].reshape(self.shapes[k])).astype(np.float32)
            off += sz
        return out


class DGCCodec:
    """Y. Lin et al. (2018): Deep Gradient Compression (local clip + top-k FP32 + uint16 idx + optional EF)."""

    def __init__(
        self,
        mask: Dict[str, np.ndarray],
        topk_ratio: float = 0.10,
        error_feedback: bool = True,
        clip_tau: float = 2.0,
        header_bytes: int = HEADER_BYTES,
    ):
        self.keys = sorted(mask.keys())
        self.shapes = {k: tuple(int(s) for s in mask[k].shape) for k in self.keys}
        self.n_total = int(sum(int(np.prod(self.shapes[k])) for k in self.keys))
        self.k = max(1, min(self.n_total, int(round(float(topk_ratio) * self.n_total))))
        self.error_feedback = bool(error_feedback)
        self.clip_tau = float(clip_tau)
        self.header_bytes = int(header_bytes)
        self.residual = np.zeros(self.n_total, dtype=np.float32)

    def encode_delta(self, w_curr: Dict[str, np.ndarray], w_base: Dict[str, np.ndarray]) -> Tuple[bytes, dict]:
        dense_bytes = self.n_total * 4
        delta = np.concatenate([
            (np.ascontiguousarray(w_curr[k], dtype=np.float32) - np.ascontiguousarray(w_base[k], dtype=np.float32)).ravel()
            for k in self.keys
        ]).astype(np.float32)

        nrm = float(np.linalg.norm(delta))
        if self.clip_tau > 0.0 and nrm > self.clip_tau:
            delta = delta * np.float32(self.clip_tau / max(nrm, 1e-12))

        u = (delta + self.residual) if self.error_feedback else delta
        order = np.argsort(-np.abs(u), kind="mergesort")
        sel = np.sort(order[: self.k]).astype(np.uint16)
        vals = u[sel.astype(np.int64)].astype(np.float32)

        if self.error_feedback:
            sent = np.zeros(self.n_total, dtype=np.float32)
            sent[sel.astype(np.int64)] = vals
            self.residual = (u - sent).astype(np.float32)
        else:
            self.residual.fill(0.0)

        hdr = struct.pack("<III", self.n_total, int(sel.size), 1 if self.error_feedback else 0)
        hdr_pad = hdr + b"\x00" * max(0, self.header_bytes - len(hdr))
        payload = sel.tobytes(order="C") + vals.tobytes(order="C")
        blob = hdr_pad + payload
        return blob, {
            "codec": "dgc_topk_fp32" + ("_ef" if self.error_feedback else ""),
            "wire_bytes": len(blob),
            "payload_bytes_no_hdr": len(payload),
            "dense_fp32_bytes": dense_bytes,
            "compression_ratio": round(dense_bytes / max(len(blob), 1), 3),
            "k": int(sel.size),
            "n_active": self.n_total,
            "num_frags_1200": int(math.ceil(len(blob) / 1200.0)),
        }

    def decode_delta_to_state(self, blob: bytes, w_base: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        n_total, k_cnt, _ = struct.unpack("<III", blob[:12])
        off = self.header_bytes
        idx_bytes = int(k_cnt) * 2
        sel = np.frombuffer(blob[off : off + idx_bytes], dtype=np.uint16).astype(np.int64)
        off += idx_bytes
        vals = np.frombuffer(blob[off : off + int(k_cnt) * 4], dtype=np.float32)
        delta = np.zeros(n_total, dtype=np.float32)
        delta[sel] = vals
        out: Dict[str, np.ndarray] = {}
        cur = 0
        for k in self.keys:
            sz = int(np.prod(self.shapes[k]))
            out[k] = (np.asarray(w_base[k], dtype=np.float32) + delta[cur : cur + sz].reshape(self.shapes[k])).astype(np.float32)
            cur += sz
        return out


def make_codec(
    codec_type: str,
    mask: Dict[str, np.ndarray],
    *,
    topk_ratio: float = 0.10,
    error_feedback: bool = True,
    dense_fp32: bool = False,
    device_idx: int = 0,
    seed: int = 901,
):
    ct = str(codec_type).lower()
    if ct == "ours":
        return ErrorFeedbackCodec(mask, topk_ratio=topk_ratio, error_feedback=error_feedback, dense_fp32=dense_fp32)
    if ct == "cafnet":
        return CAFNetCodec(mask)
    if ct == "qsgd8":
        return QSGDCodec(mask, bits=8, device_idx=device_idx, seed=seed)
    if ct == "qsgd4":
        return QSGDCodec(mask, bits=4, device_idx=device_idx, seed=seed)
    if ct == "dgc":
        return DGCCodec(mask, topk_ratio=topk_ratio, error_feedback=True)
    if ct == "dgc_noef":
        return DGCCodec(mask, topk_ratio=topk_ratio, error_feedback=False)
    raise ValueError(f"Unknown codec_type: {codec_type}")
