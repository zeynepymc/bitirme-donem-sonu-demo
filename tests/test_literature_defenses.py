"""Unit & integration tests for the 8 literature Byzantine defense baselines (§2.6 Çizelge 2.2)."""
from __future__ import annotations

import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from dashboard.server import make_handler
from iot50.hetero_data import make_synthetic_fleet
from iot50.literature_defenses import LITERATURE_METHODS, aggregate_literature_round
from iot50.net_trace import make_trace_50
from iot50.numpy_ae import NumPyAutoencoder, create_initial_weights
from iot50.simulator import run_50dev_experiment


def _make_round_fixture():
    w0 = create_initial_weights(42, 80)
    ae = NumPyAutoencoder(input_dim=80, optimizer="adam", lr=1e-3)
    ae.load_state(w0)
    g = np.random.default_rng(123)
    val_x = g.normal(0.0, 0.5, size=(32, 80)).astype(np.float32)

    # Create honest direction relative to w0
    ae_h = NumPyAutoencoder(input_dim=80, optimizer="adam", lr=1e-2)
    ae_h.load_state(w0)
    recon, cache = ae_h.forward_with_cache(val_x)
    grads, _ = ae_h.backward(val_x, recon, cache)
    ae_h.step(grads)
    w_honest = ae_h.get_state()
    w_prev = {k: (w0[k] - (w_honest[k] - w0[k])).astype(np.float32) for k in w0}

    # Honest peers with tiny orthogonal noise; attackers send opposite strong sign_flip
    incoming = []
    for src in range(4):
        wp = {k: (w_honest[k] + g.normal(0.0, 0.002, size=w0[k].shape).astype(np.float32)) for k in w0}
        incoming.append((src, wp))
    for src in (4, 5):
        wp = {k: (w0[k] - 12.0 * (w_honest[k] - w0[k])).astype(np.float32) for k in w0}
        incoming.append((src, wp))
    return w0, w_prev, incoming, ae, val_x


@pytest.mark.parametrize("method", LITERATURE_METHODS)
def test_literature_defense_contract_and_finite_output(method: str):
    w0, w_prev, incoming, ae, val_x = _make_round_fixture()
    lit_state: dict = {}
    ok, w_new, per_peer, r_sum = aggregate_literature_round(
        method=method,
        w_base=w0,
        w_prev_round=w_prev,
        incoming_peers=incoming,
        model_tpl=ae,
        accept_val_x=val_x,
        round_idx=2,
        lit_state=lit_state,
    )
    assert isinstance(ok, bool)
    assert len(per_peer) == len(incoming)
    assert set(w_new.keys()) == set(w0.keys())
    for v in w_new.values():
        assert bool(np.isfinite(v).all())
    assert "decision" in r_sum
    assert "accepted_srcs" in r_sum
    for p in per_peer:
        assert {"src", "accepted", "reason", "evidence", "cos", "rel_delta"}.issubset(p.keys())


def test_fltrust_balance_ubar_krum_reject_strong_sign_flip():
    w0, w_prev, incoming, ae, val_x = _make_round_fixture()
    for method in ("fltrust", "balance", "ubar", "krum"):
        ok, _, per_peer, _ = aggregate_literature_round(
            method=method,
            w_base=w0,
            w_prev_round=w_prev,
            incoming_peers=incoming,
            model_tpl=ae,
            accept_val_x=val_x,
            round_idx=2,
            rel_tol=0.05,
        )
        assert ok is True
        atk_decs = [p for p in per_peer if p["src"] in (4, 5)]
        assert all(p["accepted"] is False for p in atk_decs), f"{method} failed to reject sign_flip: {atk_decs}"

    # Bulyan requires m >= 4f + 3 (El-Mhamdi et al., 2018); test f=1 with 6 honest + 1 attacker (m=7)
    g = np.random.default_rng(77)
    honest_base = incoming[0][1]
    peers_b = [(i, {k: (honest_base[k] + g.normal(0.0, 0.002, size=w0[k].shape).astype(np.float32)) for k in w0}) for i in range(6)]
    peers_b.append((6, incoming[4][1]))
    ok_b, _, per_b, _ = aggregate_literature_round(
        "bulyan", w0, w_prev, peers_b, ae, val_x, round_idx=2, rel_tol=0.05
    )
    assert ok_b is True
    assert next(p for p in per_b if p["src"] == 6)["accepted"] is False


def test_foolsgold_downweights_identical_colluders():
    w0, w_prev, incoming, ae, val_x = _make_round_fixture()
    # Replace attackers with exact identical colluding vectors across 3 rounds
    coll = {k: (w0[k] - 5.0 * (incoming[0][1][k] - w0[k])).astype(np.float32) for k in w0}
    peers = incoming[:3] + [(4, coll), (5, coll)]
    st: dict = {}
    for r in range(3):
        _, _, per_peer, _ = aggregate_literature_round(
            "foolsgold", w0, w_prev, peers, ae, val_x, round_idx=r, lit_state=st
        )
    atk_ev = [p["evidence"] for p in per_peer if p["src"] in (4, 5)]
    hon_ev = [p["evidence"] for p in per_peer if p["src"] in (0, 1, 2)]
    assert max(atk_ev) < min(hon_ev)


def test_simulator_runs_all_literature_methods():
    manifest, bundle = make_synthetic_fleet(n_devices=8, data_seed=55, n_train=64, n_eval=32)
    trace = make_trace_50(77, n=8, rounds=2, cfg={"area": 100.0, "range": 150.0, "step": 2.0, "frags": 2, "p_loss": 0.0, "mean_delay": 0.01})
    for method in LITERATURE_METHODS:
        res = run_50dev_experiment(
            manifest, bundle, trace, rounds=2, defense_method=method,
            attack_type="sign_flip", attacker_ratio=0.25, k_select=4,
        )
        assert res["defense_method"] == method
        assert np.isfinite(res["overall"]["test_benign_mse"])
        assert 0.0 <= res["overall"]["auroc"] <= 1.0


def test_dashboard_literature_route_exists():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/literature-defenses", timeout=5) as resp:
            assert resp.status == 200
    finally:
        srv.shutdown()
        srv.server_close()
