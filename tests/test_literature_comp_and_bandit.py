"""Unit & integration tests for literature codecs (CAFNet, QSGD, DGC), FedMSE, and Bandit variants."""
from __future__ import annotations

import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from dashboard.server import make_handler
from iot50.compression import make_shared_mask
from iot50.hetero_data import make_synthetic_fleet
from iot50.literature_codecs import CAFNET_SHARED_KEYS, make_codec
from iot50.literature_defenses import aggregate_literature_round
from iot50.net_trace import make_trace_50
from iot50.numpy_ae import NumPyAutoencoder, create_initial_weights
from iot50.simulator import run_50dev_experiment
from iot50.trust_bandit import BanditSelector


@pytest.mark.parametrize("ctype,expected_bytes", [
    ("cafnet", 2240),
    ("qsgd8", 15160),
    ("qsgd4", 7596),
    ("dgc", 9110),
    ("dgc_noef", 9110),
])
def test_literature_codec_exact_wire_bytes_and_finite_decode(ctype: str, expected_bytes: int):
    w0 = create_initial_weights(42, 80)
    g = np.random.default_rng(7)
    w1 = {k: (w0[k] + g.normal(0.0, 0.02, size=w0[k].shape).astype(np.float32)) for k in w0}
    mask, _ = make_shared_mask("erk_like", w0, target_active=10_000, mask_seed=900)
    codec = make_codec(ctype, mask, topk_ratio=0.10, device_idx=0, seed=901)
    blob, meta = codec.encode_delta(w1, w0)
    assert len(blob) == expected_bytes
    assert meta["wire_bytes"] == expected_bytes
    decoded = codec.decode_delta_to_state(blob, w0)
    assert set(decoded.keys()) == set(w0.keys())
    for k, v in decoded.items():
        assert v.shape == w0[k].shape
        assert bool(np.isfinite(v).all())
    if ctype == "cafnet":
        for k in w0:
            if k not in CAFNET_SHARED_KEYS:
                assert np.allclose(decoded[k], w0[k])


def test_qsgd_is_deterministic_under_fixed_seed():
    w0 = create_initial_weights(42, 80)
    g = np.random.default_rng(19)
    w1 = {k: (w0[k] + g.normal(0.0, 0.05, size=w0[k].shape).astype(np.float32)) for k in w0}
    mask, _ = make_shared_mask("dense", w0)
    b1, _ = make_codec("qsgd4", mask, device_idx=3, seed=901).encode_delta(w1, w0)
    b2, _ = make_codec("qsgd4", mask, device_idx=3, seed=901).encode_delta(w1, w0)
    assert b1 == b2


def test_fedmse_favors_low_mse_peer_over_poisoned_peer():
    w0 = create_initial_weights(42, 80)
    ae = NumPyAutoencoder(input_dim=80, optimizer="adam", lr=1e-3)
    ae.load_state(w0)
    g = np.random.default_rng(9)
    val_x = g.normal(0.0, 0.5, size=(32, 80)).astype(np.float32)
    ae_h = NumPyAutoencoder(input_dim=80, optimizer="adam", lr=1e-2)
    ae_h.load_state(w0)
    recon, cache = ae_h.forward_with_cache(val_x)
    grads, _ = ae_h.backward(val_x, recon, cache)
    ae_h.step(grads)
    w_good = ae_h.get_state()
    w_bad = {k: (w0[k] - 15.0 * (w_good[k] - w0[k])).astype(np.float32) for k in w0}
    ok, w_new, per_peer, _ = aggregate_literature_round(
        "fedmse", w0, None, [(0, w_good), (1, w_bad)], ae, val_x
    )
    assert ok is True
    assert bool(np.isfinite(next(iter(w_new.values()))).all())
    ev_good = next(p["evidence"] for p in per_peer if p["src"] == 0)
    ev_bad = next(p["evidence"] for p in per_peer if p["src"] == 1)
    assert ev_good > ev_bad


@pytest.mark.parametrize("mode", ["discounted_ucb", "sw_ucb", "pens", "thompson_discounted"])
def test_nonstationary_selectors_adapt_after_sleeper_switch(mode: str):
    sel = BanditSelector(0, mode=mode, pool_size=6, k_select=2, n_explore=0, select_seed=400)
    # Phase 1: peer 1 is great, peer 2 is moderate
    for _ in range(5):
        sel.update_reward(1, True, 0.95)
        sel.update_reward(2, True, 0.70)
        sel.update_reward(3, True, 0.75)
    # Phase 2: peer 1 turns malicious (sleeper activation)
    for _ in range(6):
        sel.update_reward(1, False, 0.02)
        sel.update_reward(2, True, 0.80)
        sel.update_reward(3, True, 0.85)
    counts = {1: 0, 2: 0, 3: 0}
    for r in range(10):
        for p in sel.select([1, 2, 3], round_idx=r):
            counts[p] += 1
    assert counts[1] < counts[3], f"{mode} failed to demote sleeper peer 1: {counts}"


def test_simulator_supports_new_codecs_and_selectors():
    manifest, bundle = make_synthetic_fleet(n_devices=8, data_seed=33, n_train=64, n_eval=32)
    trace = make_trace_50(77, n=8, rounds=2, cfg={"area": 100.0, "range": 150.0, "step": 2.0, "frags": 2, "p_loss": 0.0, "mean_delay": 0.01})
    for ctype, bmode in [("cafnet", "pens"), ("qsgd4", "sw_ucb"), ("dgc", "discounted_ucb"), ("qsgd8", "thompson_discounted")]:
        res = run_50dev_experiment(manifest, bundle, trace, rounds=2, codec_type=ctype, bandit_mode=bmode, k_select=4)
        assert res["codec_type"] == ctype
        assert res["bandit_mode"] == bmode
        assert np.isfinite(res["overall"]["test_benign_mse"])


def test_dashboard_literature_comp_bandit_route_exists():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/literature-comp-bandit", timeout=5) as resp:
            assert resp.status == 200
    finally:
        srv.shutdown()
        srv.server_close()
