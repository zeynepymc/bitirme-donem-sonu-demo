"""Unit & integration tests for heterogeneous-input shared-core federation (`d=80/24/38`, 4,744p core)."""
from __future__ import annotations

import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from dashboard.server import make_handler
from iot50.hetero_schema import (
    EXPECTED_CORE_PARAMS,
    LOCAL_IO_KEYS,
    SHARED_CORE_KEYS,
    SharedCoreEFCodec,
    core_param_count,
    create_shared_core_init,
    extract_core,
    inject_core,
    make_synthetic_multischema_fleet,
    run_multischema_experiment,
)
from iot50.numpy_ae import create_initial_weights


def test_shared_core_exact_4744_params_and_local_io_preserved():
    core0 = create_shared_core_init(42)
    assert core_param_count(core0) == EXPECTED_CORE_PARAMS
    for dim in (80, 24, 38):
        w = create_initial_weights(10 + dim, input_dim=dim)
        assert core_param_count(w) == EXPECTED_CORE_PARAMS
        saved_io = {k: w[k].copy() for k in LOCAL_IO_KEYS}
        merged = inject_core(w, core0)
        for k in LOCAL_IO_KEYS:
            assert np.array_equal(merged[k], saved_io[k])
        for k in SHARED_CORE_KEYS:
            assert np.array_equal(merged[k], core0[k])


def test_shared_core_codec_exact_1103_bytes_single_fragment():
    c0 = create_shared_core_init(42)
    g = np.random.default_rng(7)
    c1 = {k: (c0[k] + g.normal(0.0, 0.02, size=c0[k].shape).astype(np.float32)) for k in c0}
    codec = SharedCoreEFCodec(c0, topk_ratio=0.10, error_feedback=True)
    blob, meta = codec.encode_delta(c1, c0)
    assert len(blob) == 1103
    assert meta["wire_bytes"] == 1103
    assert meta["num_frags_1200"] == 1
    dec = codec.decode_delta_to_core(blob, c0)
    assert set(dec.keys()) == set(SHARED_CORE_KEYS)
    for v in dec.values():
        assert bool(np.isfinite(v).all())


@pytest.mark.parametrize("mode", ["local_only", "same_schema_full_def", "cross_schema_no_def", "cross_schema_full_def"])
def test_multischema_experiment_modes_run_cleanly(mode: str):
    manifest, bundle = make_synthetic_multischema_fleet(n_per_schema=2, seed=303, n_train=60, n_eval=30)
    res = run_multischema_experiment(manifest, bundle, rounds=2, mode=mode, k_select=3)
    assert res["core_params"] == EXPECTED_CORE_PARAMS
    assert np.isfinite(res["overall"]["test_benign_mse"])
    assert 0.0 <= res["overall"]["auroc"] <= 1.0
    if mode != "local_only":
        assert res["wire_bytes_mean"] == 1103.0
        assert res["num_frags_1200"] == 1


def test_multischema_defense_rejects_sign_flip():
    manifest, bundle = make_synthetic_multischema_fleet(n_per_schema=3, seed=309, n_train=60, n_eval=30)
    res = run_multischema_experiment(manifest, bundle, rounds=3, mode="cross_schema_full_def", attack_type="sign_flip", attacker_ratio=0.33, k_select=4)
    assert res["attacker_reject_rate"] is not None
    assert res["attacker_reject_rate"] > 0.50


def test_dashboard_hetero_schema_route_exists():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/hetero-schema", timeout=5) as resp:
            assert resp.status == 200
    finally:
        srv.shutdown()
        srv.server_close()
