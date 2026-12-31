"""Unit & integration tests for SNN (LIF) and HDC alternative models."""
from __future__ import annotations

import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from dashboard.server import make_handler
from iot50.alt_models import (
    HDCAnomalyDetector,
    LIFSpikingAutoencoder,
    estimate_ann_energy_nj,
    estimate_hdc_energy_nj,
    estimate_snn_energy_nj,
    run_hdc_50dev_experiment,
    run_snn_50dev_experiment,
)
from iot50.hetero_data import make_synthetic_fleet
from iot50.net_trace import make_trace_50


def test_lif_snn_forward_train_and_energy():
    snn = LIFSpikingAutoencoder(timesteps=4, lr=3e-3)
    g = np.random.default_rng(11)
    x = g.normal(0.0, 0.5, size=(48, 80)).astype(np.float32)
    l0 = snn.mse_loss(x)
    l1, rates = snn.train_round(x, round_idx=0, train_seed=100, device_idx=0, local_epochs=3, batch_size=16)
    assert np.isfinite(l0) and np.isfinite(l1)
    assert l1 <= l0 + 1e-2
    assert len(rates) == 5
    assert all(0.0 <= r <= 1.0 for r in rates)
    e_snn = estimate_snn_energy_nj(firing_rates=rates, timesteps=4)
    assert e_snn["energy_nj"] > 0.0
    assert estimate_ann_energy_nj() > 0.0


@pytest.mark.parametrize("k_proto,expected_bytes", [(1, 288), (4, 1056)])
def test_hdc_pack_unpack_and_detection(k_proto: int, expected_bytes: int):
    g = np.random.default_rng(23)
    center = g.normal(0.0, 0.8, size=(1, 80)).astype(np.float32)
    tr = (center + g.normal(0.0, 0.4, size=(80, 80))).astype(np.float32)
    te_b = (center + g.normal(0.0, 0.4, size=(40, 80))).astype(np.float32)
    te_a = (center + 2.5 + g.normal(0.0, 0.4, size=(40, 80))).astype(np.float32)
    hdc = HDCAnomalyDetector(input_dim=80, dim=2048, n_prototypes=k_proto, seed=777)
    hdc.fit_local(tr, seed=777, device_idx=0)
    blob = hdc.encode_packet()
    assert len(blob) == expected_bytes
    dec = hdc.decode_packet(blob)
    assert np.array_equal(dec, hdc.prototypes)
    assert float(hdc.anomaly_scores(te_a).mean()) > float(hdc.anomaly_scores(te_b).mean())
    e = estimate_hdc_energy_nj(80, 2048, k_proto)
    assert e["energy_hw_nj"] < e["ann_baseline_nj"]


def test_snn_and_hdc_synthetic_fleet_runs():
    manifest, bundle = make_synthetic_fleet(n_devices=6, data_seed=41, n_train=64, n_eval=32)
    trace = make_trace_50(77, n=6, rounds=2, cfg={"area": 100.0, "range": 150.0, "step": 2.0, "frags": 2, "p_loss": 0.0, "mean_delay": 0.01})
    rs = run_snn_50dev_experiment(manifest, bundle, trace, rounds=2, timesteps=4, attack_type="sign_flip", attacker_ratio=0.33)
    assert np.isfinite(rs["overall"]["test_benign_mse"])
    assert 0.0 <= rs["overall"]["auroc"] <= 1.0
    rh = run_hdc_50dev_experiment(manifest, bundle, trace, rounds=2, dim=2048, n_prototypes=1, attack_type="sign_flip", attacker_ratio=0.33)
    assert rh["wire_bytes"] == 288.0
    assert rh["attacker_reject_rate"] is not None and rh["attacker_reject_rate"] > 0.5


def test_dashboard_alt_models_route_exists():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/alt-models", timeout=5) as resp:
            assert resp.status == 200
    finally:
        srv.shutdown()
        srv.server_close()
