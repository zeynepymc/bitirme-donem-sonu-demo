"""Tek yazıcılı yerel akış için başlangıç modülü. Dosya açmaz, ağa erişmez.

Bağlantı, model ve kimliği denetlenmiş onay kaynağı çağırana aittir.
Model işlemleri saf olmalıdır. Durum metni bir test durumu veya değişmez,
önceden kaydedilmiş bir model sürümünün kimliği olabilir.
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Protocol

from .model_contract import Adapter, Bridge, check_adapter
from .versions import History, ModelError, VerdictConflict


class _Standalone(Protocol):
    """Yalnız sürümsüz A-01 örneklerinin eski arayüzü."""
    def score(self, state: str, features: tuple[float, ...]) -> float: ...
    def learn(self, state: str, features: tuple[float, ...]) -> str: ...


@dataclass(frozen=True)
class Observation:
    score: float
    version: int
    duplicate: bool


@contextmanager
def atomic_step(db: sqlite3.Connection):
    """Bağımsız kullanımda işlemi tamamla, üst işlem varsa kararı ona bırak."""
    db.execute("SAVEPOINT local_step")
    try:
        yield
        db.execute("RELEASE local_step")
    except BaseException:
        # SQLITE_FULL gibi hatalar bütün işlemi zaten geri almış olabilir.
        if db.in_transaction:
            db.execute("ROLLBACK TO local_step")
            db.execute("RELEASE local_step")
        raise


def create_streams(db):
    db.execute("""CREATE TABLE streams (
        stream TEXT PRIMARY KEY, contract TEXT, width INTEGER,
        initial TEXT, state TEXT, version INTEGER, threshold_id TEXT NOT NULL)""")
    db.execute("""CREATE TABLE records (
        stream TEXT, rid TEXT, features TEXT, score REAL,
        scored_at INTEGER, verdict TEXT, learned_at INTEGER,
        score_order INTEGER NOT NULL, threshold_id TEXT NOT NULL,
        PRIMARY KEY(stream, rid), UNIQUE(stream, score_order))""")


class DeviceStream:
    """Bir (deney, cihaz, kol) için sabit girdi sözleşmesi ve yerel olay kaydı."""

    def __init__(self, db: sqlite3.Connection, model: Adapter | _Standalone, *, run: str,
                 device: str, arm: str, contract: str, width: int, initial: str,
                 threshold: str = "toy-threshold-v1", create: bool | None = None,
                 history: History | None = None):
        if arm not in ('frozen', 'online') or type(width) is not int or width < 1:
            raise ValueError("Geçersiz kol veya girdi boyutu")
        if not all(isinstance(x, str) and x.strip()
                   for x in (run, device, contract, initial, threshold)):
            raise ValueError("Kimlik veya başlangıç durumu eksik")
        if db.isolation_level is None or getattr(db, 'autocommit', None) is True:
            raise ValueError("İşlem destekleyen bir bağlantı gerekli")
        if history is not None:
            check_adapter(model, history.spec)
        self.db, self.model, self.arm = db, model, arm
        self.key = json.dumps([run, device, arm], ensure_ascii=False)
        self.contract, self.width, self.history = contract, width, history
        with atomic_step(db) if create is None else nullcontext():
            if create is None:
                # Yalnız bağımsız çekirdek örneklerinin sürümsüz veritabanı.
                if history is not None or db.execute(
                        "SELECT 1 FROM sqlite_master WHERE name='versions'").fetchone():
                    raise ValueError("Sürümlü koşuda açılış türü belirtilmeli")
                if not db.execute("SELECT 1 FROM sqlite_master WHERE name='streams'").fetchone():
                    create_streams(db)
                create = not db.execute("SELECT 1 FROM streams WHERE stream=?", (self.key,)).fetchone()
            if create:
                db.execute("INSERT INTO streams VALUES (?, ?, ?, ?, ?, 0, ?)",
                           (self.key, contract, width, initial, initial, threshold))
                if history is not None:
                    history.initialize()
        saved = db.execute("""SELECT contract, width, initial, threshold_id
                              FROM streams WHERE stream=?""", (self.key,)).fetchone()
        if not saved or tuple(saved[:3]) != (contract, width, initial) or (
                history is None and saved[3] != threshold):
            raise ValueError("Eksik veya uyumsuz akış")

    @property
    def snapshot(self) -> tuple[str, int]:
        state, version = self.db.execute(
            "SELECT state, version FROM streams WHERE stream=?", (self.key,)).fetchone()
        return state, version

    @property
    def threshold(self) -> str:
        return self.db.execute("SELECT threshold_id FROM streams WHERE stream=?",
                               (self.key,)).fetchone()[0]

    def observe(self, rid: str, features: tuple[float, ...], *,
                contract: str, role: str) -> Observation:
        # rol ve rid, güvenilir yerel kayıt listesinden gelmeli.
        if role != 'stream' or contract != self.contract:
            raise ValueError("Bu veri rolü veya şema akışa uygun değil")
        if not isinstance(rid, str) or not rid.strip() or len(features) != self.width:
            raise ValueError("Kimlik veya girdi boyutu geçersiz")
        if not all(type(v) in (float, int) and math.isfinite(v) for v in features):
            raise ValueError("Sonlu sayılar gerekli")
        values = tuple(float(v) for v in features)
        payload = json.dumps(values, allow_nan=False)
        with atomic_step(self.db):
            old = self.db.execute(
                "SELECT features, score, scored_at FROM records WHERE stream=? AND rid=?",
                (self.key, rid)).fetchone()
            if old:
                if old[0] != payload:
                    raise ValueError("Aynı kayıt kimliğinde içerik değişmiş")
                return Observation(old[1], old[2], True)
            state, version, threshold = self.db.execute(
                "SELECT state,version,threshold_id FROM streams WHERE stream=?", (self.key,)
            ).fetchone()
            try:
                if self.history is not None:
                    check_adapter(self.model, self.history.spec)
                    if type(self.model) is Bridge:
                        self.history.active()
                raw = self.model.score(state, values)
                if type(raw) not in (float, int) or not math.isfinite(raw):
                    raise ValueError("Geçersiz model puanı")
                score = float(raw)
            except Exception as exc:
                raise ModelError(f"score {self.key} {rid}: {exc}") from exc
            self.db.execute("""INSERT INTO records
                (stream, rid, features, score, scored_at, score_order, threshold_id)
                SELECT ?, ?, ?, ?, ?, COALESCE(MAX(score_order), 0) + 1, ?
                FROM records WHERE stream=?""",
                (self.key, rid, payload, score, version, threshold, self.key))
            return Observation(score, version, False)

    def confirm(self, rid: str, verdict: str, *, activation=None) -> str:
        """Sadece yetkili dış onay işleyicisi çağırır. Puan kendi kendini onaylamaz."""
        if verdict not in ('normal', 'attack', 'suspicious'):
            raise ValueError("Onay türü bilinmiyor")
        with atomic_step(self.db):
            row = self.db.execute(
                "SELECT features, verdict FROM records WHERE stream=? AND rid=?",
                (self.key, rid)).fetchone()
            if row is None:
                raise KeyError("Puanlanmamış veya başka cihaza ait kayıt")
            if row[1] is not None:
                if row[1] != verdict:
                    raise VerdictConflict("Önceki onayla çelişiyor")
                return 'DUPLICATE'
            self.db.execute("UPDATE records SET verdict=? WHERE stream=? AND rid=?",
                            (verdict, self.key, rid))
            if verdict != 'normal' or self.arm == 'frozen':
                return 'NO_UPDATE'
            features = tuple(json.loads(row[0]))
            if self.history is not None:
                learned = self.history.learn(self.model, features, rid, activation)
            else:
                state, version = self.snapshot
                updated = self.model.learn(state, features)
                if not isinstance(updated, str) or not updated.strip() or updated == state:
                    raise ValueError("Ayrı, geçerli bir aday sürümü gerekli")
                learned = version + 1
                self.db.execute("UPDATE streams SET state=?, version=? WHERE stream=?",
                                (updated, learned, self.key))
            self.db.execute("UPDATE records SET learned_at=? WHERE stream=? AND rid=?",
                            (learned, self.key, rid))
            return 'UPDATED'
