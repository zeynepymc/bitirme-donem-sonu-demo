"""Ported contract tests from Kerem's bitirme-demo-kerem-main targeting `device_core`."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import replace

import pytest

from device_core.engine import Engine, validate_engine
from device_core.ledger import LIMIT, TARGET, BudgetRejected, Identity, Ledger
from device_core.local_handoff import LocalInbox, notices
from device_core.schema_views import map_views
from device_core.synthetic_schema import synthetic_contract
from device_core.versions import VerdictConflict

DEVICE = "demo"
RUN_ID = "unit-kerem"
LINEAGE = "unit-lineage"


@contextmanager
def _tx(db: sqlite3.Connection):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except BaseException:
        if db.in_transaction:
            db.rollback()
        raise


def _make_engine(db: sqlite3.Connection):
    manifest = synthetic_contract()
    core = Engine(db, manifest, [DEVICE], run_id=RUN_ID, adapter="bridge")
    header = manifest["schemas"]["original_115"]["columns"]
    return core, manifest, header


def test_kerem_separate_review_and_duplicate():
    db = sqlite3.connect(":memory:")
    try:
        core, manifest, header = _make_engine(db)
        views = map_views(manifest, header, (1.0,) * 115)
        with _tx(db):
            core.score(DEVICE, "one", views)
        assert core.versions(DEVICE)["aligned_80_jit"] == {"frozen": 0, "online": 0}
        with _tx(db):
            assert core.confirm(DEVICE, "one", "normal") == "UPDATED"
            assert core.confirm(DEVICE, "one", "normal") == "DUPLICATE"
        assert core.versions(DEVICE)["aligned_80_jit"] == {"frozen": 0, "online": 1}
        validate_engine(db, manifest, [DEVICE], RUN_ID, "bridge")
    finally:
        db.close()


def test_kerem_new_score_preserves_history():
    db = sqlite3.connect(":memory:")
    try:
        core, manifest, header = _make_engine(db)
        v1 = map_views(manifest, header, (1.0,) * 115)
        with _tx(db):
            core.score(DEVICE, "one", v1)
            core.confirm(DEVICE, "one", "normal")
            core.score(DEVICE, "two", v1)
        for name, spec in manifest["schemas"].items():
            initial = (float(spec["width"]), 0)
            for arm in ("frozen", "online"):
                st = core._streams[DEVICE][name][arm]
                row = db.execute("SELECT score, scored_at FROM records WHERE stream=? AND rid='one'", (st.key,)).fetchone()
                assert row == initial
            st_f = core._streams[DEVICE][name]["frozen"]
            st_o = core._streams[DEVICE][name]["online"]
            assert db.execute("SELECT score, scored_at FROM records WHERE stream=? AND rid='two'", (st_f.key,)).fetchone() == initial
            sc2, ver2 = db.execute("SELECT score, scored_at FROM records WHERE stream=? AND rid='two'", (st_o.key,)).fetchone()
            assert ver2 == 1
            assert sc2 != initial[0]
    finally:
        db.close()


def test_kerem_review_before_event_and_conflict():
    db = sqlite3.connect(":memory:")
    try:
        core, manifest, header = _make_engine(db)
        with pytest.raises(KeyError):
            with _tx(db):
                core.confirm(DEVICE, "missing", "normal")
        v1 = map_views(manifest, header, (1.0,) * 115)
        with _tx(db):
            core.score(DEVICE, "one", v1)
            assert core.confirm(DEVICE, "one", "suspicious") == "NO_UPDATE"
        with pytest.raises(VerdictConflict):
            with _tx(db):
                core.confirm(DEVICE, "one", "normal")
        assert core.versions(DEVICE)["aligned_80_jit"] == {"frozen": 0, "online": 0}
    finally:
        db.close()


def test_kerem_duplicate_event_and_content_change():
    db = sqlite3.connect(":memory:")
    try:
        core, manifest, header = _make_engine(db)
        v1 = map_views(manifest, header, (1.0,) * 115)
        v2 = map_views(manifest, header, (0.0,) * 115)
        with _tx(db):
            core.score(DEVICE, "one", v1)
            core.confirm(DEVICE, "one", "normal")
            core.score(DEVICE, "one", v1)
        with pytest.raises(ValueError):
            with _tx(db):
                core.score(DEVICE, "one", v2)
        assert db.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 6
    finally:
        db.close()


def test_kerem_rollback_reactivates_previous_version():
    db = sqlite3.connect(":memory:")
    try:
        core, manifest, header = _make_engine(db)
        v1 = map_views(manifest, header, (1.0,) * 115)
        with _tx(db):
            core.score(DEVICE, "one", v1)
            core.confirm(DEVICE, "one", "normal")
            core.score(DEVICE, "two", v1)
            core.confirm(DEVICE, "two", "normal")
            assert core.rollback(DEVICE, 0, "test_rollback", "req-001") == "ROLLED_BACK"
            assert core.rollback(DEVICE, 0, "test_rollback", "req-001") == "DUPLICATE"
        assert core.versions(DEVICE)["aligned_80_jit"]["online"] == 3
        validate_engine(db, manifest, [DEVICE], RUN_ID, "bridge")
    finally:
        db.close()


def test_kerem_local_receipts_only_and_conflict():
    db = sqlite3.connect(":memory:")
    try:
        core, manifest, header = _make_engine(db)
        v1 = map_views(manifest, header, (1.0,) * 115)
        with _tx(db):
            core.score(DEVICE, "one", v1)
        assert list(notices(db, LINEAGE)) == []
        with _tx(db):
            core.confirm(DEVICE, "one", "normal")
        inbox = LocalInbox()
        batch = list(notices(db, LINEAGE))
        assert len(batch) == 3
        for upd in batch:
            assert (upd.base_version, upd.new_version) == (0, 1)
            assert inbox.submit(upd)["status"] == "NEW"
            assert inbox.submit(upd)["status"] == "DUPLICATE"
        with pytest.raises(ValueError):
            inbox.submit(replace(batch[0], state_sha256="0" * 64))
        assert len(inbox.receipts) == 3
    finally:
        db.close()


def test_kerem_ledger_budget_and_limit_rejection():
    ident = Identity(run_id="r1", device="dev_00", experiment="A02_aligned_80_jit", arm="online")
    ledger = Ledger(ident, version=0)
    h1 = ledger.reserve("model", "m0", 60_512, "float32", "active")
    h2 = ledger.reserve("optimizer", "o0", 121_024, "float32", "active")
    ledger.complete_phase(covered=True)
    handoff = ledger.transition()
    assert len(handoff) == 2
    h3 = ledger.reserve("reassembly_buf", "b0", 92_160, "uint8", "merge")
    ledger.complete_phase(covered=True)
    s = ledger.summary()
    assert s["status"] == "UYGUN"
    assert s["device_peak"] <= TARGET
    ledger.release(h3)
    ledger.release(h2)
    ledger.release(h1)

    over = Ledger(ident, version=0)
    with pytest.raises(BudgetRejected):
        over.reserve("model", "huge", LIMIT + 1, "float32", "active")
