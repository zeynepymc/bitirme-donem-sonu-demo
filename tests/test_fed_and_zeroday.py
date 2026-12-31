"""Unit & integration tests for FedAvg/FedMedian baselines, ClassifierHead (321p), and Zero-Day helpers."""
from __future__ import annotations

import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from dashboard.server import make_handler
from iot50.fed_baselines_and_zeroday import (
    NumPyClassifierHead,
    encode_bottleneck,
    run_centralized_fl_50dev,
)
from iot50.hetero_data import make_synthetic_fleet
from iot50.numpy_ae import NumPyAutoencoder, create_initial_weights


def test_classifier_head_exact_321_params_and_separable_fit():
    clf = NumPyClassifierHead(bottleneck_dim=8, hidden_dim=32, lr=1e-2, seed=501)
    assert clf.param_count() == 321
    g = np.random.default_rng(15)
    z0 = g.normal(-1.0, 0.4, size=(60, 8)).astype(np.float32)
    z1 = g.normal(1.5, 0.4, size=(60, 8)).astype(np.float32)
    Z = np.vstack([z0, z1])
    y = np.concatenate([np.zeros(60, dtype=np.float32), np.ones(60, dtype=np.float32)])
    clf.fit(Z, y, epochs=25, batch_size=32, seed=501)
    p0 = float(clf.predict_proba(z0).mean())
    p1 = float(clf.predict_proba(z1).mean())
    assert p1 > 0.85 and p0 < 0.25


def test_encode_bottleneck_shape_and_non_mutating():
    ae = NumPyAutoencoder(input_dim=80, optimizer="adam")
    ae.load_state(create_initial_weights(42, 80))
    before = {k: v.copy() for k, v in ae.state.items()}
    x = np.ones((12, 80), dtype=np.float32)
    z = encode_bottleneck(ae, x)
    assert z.shape == (12, 8)
    assert bool(np.isfinite(z).all())
    for k in before:
        assert np.array_equal(before[k], ae.state[k])


@pytest.mark.parametrize("strategy", ["fedavg", "fedmedian"])
def test_centralized_fl_runs_clean_and_sign_flip(strategy: str):
    manifest, bundle = make_synthetic_fleet(n_devices=6, data_seed=61, n_train=64, n_eval=32)
    res = run_centralized_fl_50dev(manifest, bundle, strategy=strategy, rounds=2, attack_type="sign_flip", attacker_ratio=0.33, participation_rate=1.0)
    assert res["strategy"] == strategy
    assert res["server_peak_bytes"] == 6 * 60_512
    assert np.isfinite(res["overall"]["test_benign_mse"])
    assert 0.0 <= res["overall"]["auroc"] <= 1.0


def test_dashboard_fed_zeroday_route_exists():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/fed-zeroday", timeout=5) as resp:
            assert resp.status == 200
    finally:
        srv.shutdown()
        srv.server_close()
