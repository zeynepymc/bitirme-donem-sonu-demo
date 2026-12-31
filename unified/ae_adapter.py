"""Real FP32 NumPy Autoencoder adapter implementing Kerem's `Adapter` contract.

Binds `iot50.numpy_ae.NumPyAutoencoder` (80-64-32-8-32-64-80, 15,128 params)
strictly to `aligned_80_jit` (`SHA-256 = 210354d0b70be223593708effc315a1f54a4119f78f9d7a13a252a7346b9d10a`).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from device_core.model_contract import API, Pair, pair, register_adapter, require
from device_core.schema_views import ACTIVE_SCHEMA_ID, ACTIVE_SCHEMA_SHA256
from iot50.numpy_ae import (
    DEFAULT_HIDDEN,
    DEFAULT_INPUT_DIM,
    NumPyAutoencoder,
    clone_state,
    create_initial_weights,
    state_sha256,
)

PROFILES: Dict[str, dict] = {
    "zeynep_relu_adam_asinh": {
        "profile_id": "zeynep_relu_adam_asinh",
        "model_name": "numpy-ae-80-relu-v1",
        "optimizer_name": "adam-lr1e-3-v1",
        "activation": "relu",
        "optimizer": "adam",
        "lr": 1e-3,
        "init_mode": "kaiming_uniform",
        "normalization": "device_robust_asinh",
    },
    "kerem_tanh_sgd_asinh": {
        "profile_id": "kerem_tanh_sgd_asinh",
        "model_name": "numpy-ae-80-tanh-v1",
        "optimizer_name": "sgd-lr3e-2-v1",
        "activation": "tanh",
        "optimizer": "sgd",
        "lr": 3e-2,
        "init_mode": "xavier_uniform",
        "normalization": "device_robust_asinh",
    },
}


def make_ae_spec(
    adapter: "NumPyAEAdapter",
    *,
    schema_id: str = ACTIVE_SCHEMA_ID,
    order_sha256: str = ACTIVE_SCHEMA_SHA256,
    preprocessing: Optional[str] = None,
) -> dict:
    """Build a contract specification locked to `aligned_80_jit`."""
    require(
        schema_id == ACTIVE_SCHEMA_ID and order_sha256 == ACTIVE_SCHEMA_SHA256,
        f"Şema uyuşmazlığı: beklenen {ACTIVE_SCHEMA_ID} ({ACTIVE_SCHEMA_SHA256[:12]}...), "
        f"verilen {schema_id} ({str(order_sha256)[:12]}...)",
    )
    prep = preprocessing or adapter.profile["normalization"]
    spec = {
        "api": API,
        "experiment": f"A02-{schema_id}",
        "schema_id": schema_id,
        "order_sha256": order_sha256,
        "preprocessing": prep,
        "representation": "float32",
        "method": prep,
        "model": adapter.model,
        "optimizer": adapter.optimizer,
        "initial": adapter.initial,
    }
    spec["threshold"] = pair(spec, spec["initial"], adapter.initial_optimizer).threshold_id
    return spec


class NumPyAEAdapter:
    """Content-addressed, pure-contract Adapter wrapping `NumPyAutoencoder` (15,128 params)."""

    api = API
    initial_optimizer = "0"

    def __init__(
        self,
        profile: str = "zeynep_relu_adam_asinh",
        model_seed: int = 42,
        initial_weights: Optional[Dict[str, np.ndarray]] = None,
    ):
        require(profile in PROFILES, f"Bilinmeyen AE profili: {profile}")
        self.profile = dict(PROFILES[profile])
        self.profile_id = self.profile["profile_id"]
        self.model = self.profile["model_name"]
        self.optimizer = self.profile["optimizer_name"]
        self.model_seed = int(model_seed)
        self.schema_id = ACTIVE_SCHEMA_ID
        self.order_sha256 = ACTIVE_SCHEMA_SHA256

        w0 = (
            clone_state(initial_weights)
            if initial_weights is not None
            else create_initial_weights(
                model_seed=self.model_seed,
                input_dim=DEFAULT_INPUT_DIM,
                hidden=DEFAULT_HIDDEN,
                init_mode=self.profile["init_mode"],
            )
        )
        self._states: Dict[str, Dict[str, np.ndarray]] = {}
        self._opt_states: Dict[Tuple[str, str], dict] = {}
        self.initial = state_sha256(w0)
        self._states[self.initial] = clone_state(w0)
        self._opt_states[(self.initial, "0")] = self._empty_opt_state(w0)

    def _new_ae(self) -> NumPyAutoencoder:
        return NumPyAutoencoder(
            input_dim=DEFAULT_INPUT_DIM,
            hidden=DEFAULT_HIDDEN,
            optimizer=self.profile["optimizer"],
            lr=self.profile["lr"],
            activation=self.profile["activation"],
        )

    def _empty_opt_state(self, ref_w: Dict[str, np.ndarray]) -> dict:
        if self.profile["optimizer"] == "adam":
            return {
                "step": 0,
                "m": {k: np.zeros_like(v, dtype=np.float32) for k, v in ref_w.items()},
                "v": {k: np.zeros_like(v, dtype=np.float32) for k, v in ref_w.items()},
            }
        return {"step": 0, "m": {}, "v": {}}

    def _clone_opt(self, opt: dict) -> dict:
        return {
            "step": int(opt["step"]),
            "m": {k: np.array(v, dtype=np.float32, copy=True) for k, v in opt["m"].items()},
            "v": {k: np.array(v, dtype=np.float32, copy=True) for k, v in opt["v"].items()},
        }

    def _check_spec(self, spec: dict) -> None:
        require(
            isinstance(spec, dict)
            and spec.get("schema_id") == ACTIVE_SCHEMA_ID
            and spec.get("order_sha256") == ACTIVE_SCHEMA_SHA256
            and spec.get("model") == self.model
            and spec.get("optimizer") == self.optimizer,
            "NumPyAEAdapter sözleşmesi (aligned_80_jit / model / optimizer) uyuşmuyor",
        )

    def _check_features(self, features: tuple[float, ...]) -> np.ndarray:
        require(
            isinstance(features, tuple)
            and len(features) == DEFAULT_INPUT_DIM
            and all(type(v) in (int, float) and math.isfinite(v) for v in features),
            "80 sonlu sayısal öznitelik gerekli",
        )
        return np.asarray(features, dtype=np.float32).reshape(1, DEFAULT_INPUT_DIM)

    def weights_of(self, state: str) -> Dict[str, np.ndarray]:
        require(state in self._states, f"Bilinmeyen model durumu: {state[:12]}")
        return clone_state(self._states[state])

    def register_external_state(
        self,
        spec: dict,
        weights: Dict[str, np.ndarray],
        opt_step: int,
        opt_state: Optional[dict] = None,
    ) -> Pair:
        """Register warmup or gossip-merged weights into content-addressed store."""
        self._check_spec(spec)
        sha = state_sha256(weights)
        step_str = str(int(opt_step))
        self._states[sha] = clone_state(weights)
        if opt_state is not None:
            self._opt_states[(sha, step_str)] = self._clone_opt(opt_state)
        elif (sha, step_str) not in self._opt_states:
            o = self._empty_opt_state(weights)
            o["step"] = int(opt_step)
            self._opt_states[(sha, step_str)] = o
        return pair(spec, sha, step_str)

    def score(self, state: str, features: tuple[float, ...]) -> float:
        require(state in self._states, f"Bilinmeyen model durumu: {state[:12]}")
        x = self._check_features(features)
        ae = self._new_ae()
        ae.load_state(self._states[state])
        sc = float(ae.mse_per_sample(x)[0])
        require(math.isfinite(sc), "Sonlu olmayan rekonstrüksiyon hatası")
        return sc

    def compute_threshold_99(self, state: str, X_val_norm: np.ndarray) -> float:
        require(state in self._states, f"Bilinmeyen model durumu: {state[:12]}")
        ae = self._new_ae()
        ae.load_state(self._states[state])
        scores = ae.mse_per_sample(np.asarray(X_val_norm, dtype=np.float32))
        if scores.size == 0:
            return 1.0
        return float(np.percentile(scores, 99.0))

    def restore(self, spec: dict, content: Pair) -> Pair:
        self._check_spec(spec)
        require(
            type(content) is Pair
            and type(content.state) is str
            and type(content.optimizer_state) is str
            and content.state in self._states
            and content == pair(spec, content.state, content.optimizer_state),
            "Durum özeti, optimizer veya eşik kimliği eşleşmiyor",
        )
        require(
            content.optimizer_state.isascii() and content.optimizer_state.isdecimal(),
            "Optimizer adımı negatif olmayan tamsayı dizgesi olmalı",
        )
        return content

    def candidate(
        self,
        spec: dict,
        state: str,
        optimizer: str,
        features: tuple[float, ...],
    ) -> Pair:
        self.restore(spec, pair(spec, state, optimizer))
        x = self._check_features(features)
        ae = self._new_ae()
        ae.load_state(self._states[state])

        opt_prev = self._opt_states.get((state, optimizer))
        if opt_prev is not None:
            ae._step = int(opt_prev["step"])
            if self.profile["optimizer"] == "adam":
                ae._m = {k: np.array(v, dtype=np.float32, copy=True) for k, v in opt_prev["m"].items()}
                ae._v = {k: np.array(v, dtype=np.float32, copy=True) for k, v in opt_prev["v"].items()}
        else:
            ae._step = int(optimizer)

        recon, cache = ae.forward_with_cache(x)
        grads, _ = ae.backward(x, recon, cache)
        ae.step(grads)

        new_w = ae.get_state()
        new_sha = state_sha256(new_w)
        new_step = str(int(optimizer) + 1)
        self._states[new_sha] = clone_state(new_w)
        self._opt_states[(new_sha, new_step)] = {
            "step": int(ae._step),
            "m": {k: np.array(v, dtype=np.float32, copy=True) for k, v in ae._m.items()},
            "v": {k: np.array(v, dtype=np.float32, copy=True) for k, v in ae._v.items()},
        }
        return pair(spec, new_sha, new_step)

    def check_step(
        self,
        spec: dict,
        previous: Pair,
        content: Pair,
        features: tuple[float, ...],
    ) -> None:
        self._check_features(features)
        require(content.state in self._states, "Aday ağırlık durumu bulunamadı")
        require(
            int(content.optimizer_state) == int(previous.optimizer_state) + 1,
            "Optimizer adımı tam olarak +1 artmalı",
        )
        require(content.state != previous.state, "Aday durumu önceki durumla aynı olamaz")


register_adapter("numpy_ae_relu_adam", NumPyAEAdapter)
