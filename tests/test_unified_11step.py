"""Integration tests for the unified 11-step End-of-Semester Jury Prototype."""
from __future__ import annotations

import ast
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from dashboard.server import make_handler
from device_core.schema_views import (
    ACTIVE_SCHEMA_ID,
    ACTIVE_SCHEMA_SHA256,
    load_schema_manifest,
    verify_active_schema,
)
from iot50.hetero_data import make_synthetic_fleet
from unified.ae_adapter import NumPyAEAdapter, make_ae_spec
from unified.node import UnifiedIoTNode
from unified.prototype_demo import run_11_step_jury_demo

ROOT = Path(__file__).resolve().parent.parent


def test_aligned_80_jit_locked_and_h_rejected():
    manifest = load_schema_manifest()
    jit_cols = manifest["schemas"]["aligned_80_jit"]["columns"]
    h_cols = manifest["schemas"]["aligned_80_h"]["columns"]
    assert verify_active_schema(jit_cols, ACTIVE_SCHEMA_ID) == ACTIVE_SCHEMA_SHA256
    with pytest.raises(ValueError):
        verify_active_schema(h_cols, "aligned_80_h")
    with pytest.raises(ValueError):
        verify_active_schema(list(reversed(jit_cols)), ACTIVE_SCHEMA_ID)

    adapter = NumPyAEAdapter(profile="zeynep_relu_adam_asinh")
    with pytest.raises(ValueError):
        make_ae_spec(adapter, schema_id="aligned_80_h")


def test_numpy_ae_adapter_sqlite_history_and_rollback():
    manifest, bundle = make_synthetic_fleet(n_devices=2, data_seed=7, n_train=80, n_eval=40)
    sp = bundle[manifest[0]["device_id"]]
    node = UnifiedIoTNode(0, manifest[0]["device_id"], profile="zeynep_relu_adam_asinh")
    try:
        node.warmup(sp["train"], sp["accept_val"], epochs=1, batch_size=16)
        obs = node.observe_event("e0", sp["test_benign"][0])
        assert obs["online_version"] == 0
        c1 = node.confirm_event("e0", "normal")
        assert c1["online_result"] == "UPDATED"
        assert node.online_version == 1
        assert node.frozen_version == 0

        node.observe_event("e1", sp["test_benign"][1])
        node.confirm_event("e1", "normal")
        assert node.online_version == 2

        rb = node.rollback_online(0, "test_restore", "rb-unit-1")
        assert rb["chain_valid"] is True
        assert rb["new_version"] == 3
        assert node.online_version == 3
        audit = node.audit_snapshot()
        assert audit["chain_valid"] is True
        assert audit["version_kinds"]["learn"] == 2
        assert audit["version_kinds"]["rollback"] == 1
    finally:
        node.close()


@pytest.mark.parametrize("profile", ["zeynep_relu_adam_asinh", "kerem_tanh_sgd_asinh"])
def test_ledger_dual_phase_training_and_merge_uygun(profile: str):
    manifest, bundle = make_synthetic_fleet(n_devices=2, data_seed=11, n_train=80, n_eval=40)
    rx = UnifiedIoTNode(0, manifest[0]["device_id"], profile=profile)
    peer = UnifiedIoTNode(1, manifest[1]["device_id"], profile=profile)
    try:
        rx.warmup(bundle[rx.device_id]["train"], bundle[rx.device_id]["accept_val"], epochs=1)
        peer.warmup(bundle[peer.device_id]["train"], bundle[peer.device_id]["accept_val"], epochs=1)
        peer.observe_event("p0", bundle[peer.device_id]["test_benign"][0])
        peer.confirm_event("p0", "normal")

        pkt = peer.create_gossip_packet(1, dst_idx=0, base_weights=rx.active_weights(), base_version=0)
        res = rx.process_gossip_round(1, [pkt], expected_base_version=0)
        led = res["ledger"]
        assert led["status"] == "UYGUN"
        assert led["device_peak"] is not None
        assert led["device_peak"] <= 512 * 1024
        assert led["evidence"]["training"]["covered"] is True
        assert led["evidence"]["merge"]["covered"] is True
    finally:
        rx.close()
        peer.close()


def test_single_writer_rejects_stale_gossip_delta():
    manifest, bundle = make_synthetic_fleet(n_devices=2, data_seed=19, n_train=80, n_eval=40)
    rx = UnifiedIoTNode(0, manifest[0]["device_id"])
    peer = UnifiedIoTNode(1, manifest[1]["device_id"])
    try:
        rx.warmup(bundle[rx.device_id]["train"], bundle[rx.device_id]["accept_val"], epochs=1)
        peer.warmup(bundle[peer.device_id]["train"], bundle[peer.device_id]["accept_val"], epochs=1)
        # Local continuous learning bumps version 0 -> 1
        rx.observe_event("e0", bundle[rx.device_id]["test_benign"][0])
        rx.confirm_event("e0", "normal")
        assert rx.online_version == 1
        sha_before = rx.active_state_sha256

        # Peer sends stale delta built against base_version=0
        pkt = peer.create_gossip_packet(1, dst_idx=0, base_weights=rx.active_weights(), base_version=0)
        res = rx.process_gossip_round(1, [pkt], expected_base_version=0)
        assert res["committed"] is False
        assert res["reason"] == "stale_base_rejected"
        assert rx.stale_base_rejected == 1
        assert rx.online_version == 1
        assert rx.active_state_sha256 == sha_before
    finally:
        rx.close()
        peer.close()


def test_full_11_step_jury_demo_synthetic():
    result = run_11_step_jury_demo(synthetic=True, n_devices=7, seed=42)
    assert result["steps_total"] == 11
    assert result["all_passed"] is True, [s for s in result["steps"] if s["status"] != "PASS"]
    assert result["schema_id"] == ACTIVE_SCHEMA_ID
    assert result["order_sha256"] == ACTIVE_SCHEMA_SHA256
    audit = result["rx_node_audit"]
    assert audit["ledger_status"] == "UYGUN"
    assert audit["ledger_peak_bytes"] <= 512 * 1024
    assert audit["chain_valid"] is True
    assert len(audit["quarantined_peers"]) >= 1
    assert audit["stale_base_rejected"] >= 1


def test_dashboard_unified_demo_endpoints(tmp_path: Path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        for path in ("/", "/api/scenarios", "/api/stream-state"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                assert resp.status == 200
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/unified-demo/run",
            data=json.dumps({"mode": "synthetic", "n_devices": 6}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["all_passed"] is True
            assert payload["steps_total"] == 11
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/unified-demo", timeout=5) as resp:
            assert resp.status == 200
            cached = json.loads(resp.read().decode("utf-8"))
            assert cached["all_passed"] is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_ast_rng_hygiene_all_packages():
    violations = []
    for pkg in ("device_core", "iot50", "unified"):
        for py_file in sorted((ROOT / pkg).rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "random":
                            violations.append(f"{py_file.name}:{node.lineno}: import random")
                elif isinstance(node, ast.ImportFrom) and node.module == "random":
                    violations.append(f"{py_file.name}:{node.lineno}: from random import ...")
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id == "hash":
                        violations.append(f"{py_file.name}:{node.lineno}: builtin hash()")
                    elif isinstance(node.func, ast.Attribute) and node.func.attr == "manual_seed":
                        violations.append(f"{py_file.name}:{node.lineno}: manual_seed()")
                    elif (
                        isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Attribute)
                        and node.func.value.attr == "random"
                        and isinstance(node.func.value.value, ast.Name)
                        and node.func.value.value.id == "np"
                        and node.func.attr not in ("default_rng", "SeedSequence")
                    ):
                        violations.append(f"{py_file.name}:{node.lineno}: np.random.{node.func.attr}()")
    assert violations == [], f"AST hygiene violations: {violations}"
