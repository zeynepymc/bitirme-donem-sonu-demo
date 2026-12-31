"""A-07. Sürümlü yerel model sözleşmesine bağlı eklemeli sürüm geçmişi."""
from __future__ import annotations

import json

from .model_contract import (
    API,
    Bridge,
    Counter,
    Ordered,
    Pair,
    check_adapter,
    digest,
    model_factory,
    pair,
    require,
)


class ModelError(RuntimeError):
    """Uyarlayıcı çalışmadı veya geçersiz bir sonuç verdi."""


class VerdictConflict(ValueError):
    """Daha önce aynı olaya farklı bir karar kaydedildi."""


class InvalidRollback(ValueError):
    """Yerel isteğin hedefi, alanları veya daha önce kullanılan kimliği uyumsuz."""


def specification(schema, order, adapter):
    model = model_factory(adapter)
    spec = dict(experiment=f"A02-{schema}", schema_id=schema, order_sha256=order,
                preprocessing="synthetic-identity-v1", model=model.model,
                optimizer=model.optimizer, initial=model.initial)
    if adapter == "bridge":
        spec.update(api=API, representation="float64", method=spec["preprocessing"])
    spec["threshold"] = pair(spec, spec["initial"], model.initial_optimizer).threshold_id
    return spec


def create_history(db):
    db.execute("""CREATE TABLE versions (
        stream TEXT NOT NULL, version INTEGER NOT NULL, previous INTEGER,
        activation INTEGER NOT NULL, kind TEXT NOT NULL, reason TEXT NOT NULL,
        rid TEXT, target INTEGER, request_id TEXT, run_id TEXT NOT NULL,
        experiment TEXT NOT NULL, device TEXT NOT NULL, arm TEXT NOT NULL,
        software TEXT NOT NULL, schema_id TEXT NOT NULL, order_sha256 TEXT NOT NULL,
        contract TEXT NOT NULL, data_sha256 TEXT, initial_id TEXT NOT NULL,
        model TEXT NOT NULL, state TEXT NOT NULL, optimizer TEXT NOT NULL,
        optimizer_state TEXT NOT NULL, preprocessing TEXT NOT NULL,
        threshold_id TEXT NOT NULL, calibration TEXT NOT NULL,
        scored_count INTEGER NOT NULL, digest TEXT NOT NULL,
        PRIMARY KEY(stream,version), UNIQUE(stream,request_id), UNIQUE(stream,rid))""")
    db.execute("CREATE INDEX version_order ON versions(activation)")
    db.execute("CREATE INDEX scored_before ON versions(stream,scored_count,version)")
    db.execute("""CREATE UNIQUE INDEX one_rollback ON versions(request_id,schema_id)
                  WHERE request_id IS NOT NULL""")
    db.execute("""CREATE TABLE score_proofs (
        device TEXT NOT NULL, rid TEXT NOT NULL, score_order INTEGER NOT NULL,
        digest TEXT NOT NULL, PRIMARY KEY(device,rid), UNIQUE(device,score_order))""")


def next_activation(db):
    val = db.execute("SELECT max(activation)+1 FROM versions").fetchone()[0]
    return 1 if val is None else val


def check_request(target, reason, request_id):
    if type(target) is not int or not 0 <= target < (1 << 63) - 1:
        raise InvalidRollback("Geçersiz hedef sürümü")
    for name, field in (("Gerekçe", reason), ("İstek kimliği", request_id)):
        if (not isinstance(field, str) or not field.strip() or len(field) > 240
                or not field.isprintable()):
            raise InvalidRollback(name + " boş veya geçersiz")


class History:
    """Tek bir akışın geçmişi. Yalnız çağıranın işlemi içinde ekleme yapar."""

    def __init__(self, db, run_id, device, arm, spec, adapter):
        self.db, self.spec = db, spec
        self.key = json.dumps([spec["experiment"], device, arm], ensure_ascii=False)
        self.model = model_factory(adapter) if isinstance(adapter, str) else adapter
        check_adapter(self.model, spec)
        self.initial = self.model.restore(spec, pair(spec, spec["initial"], self.model.initial_optimizer))
        require(self.initial.threshold_id == spec["threshold"], "Başlangıç eşik kimliği farklı")
        self.identity = dict(
            stream=self.key, run_id=run_id, device=device, arm=arm, software="A03-v1",
            contract=json.dumps(spec, sort_keys=True), calibration="inactive-synthetic",
            initial_id=digest([spec, self.initial.optimizer_state]),
            **{k: spec[k] for k in ("experiment", "schema_id", "order_sha256",
                                    "model", "optimizer", "preprocessing")},
        )

    def _row(self, version, activation, kind, reason, content, scored_count,
             *, rid=None, data_sha256=None, target=None, request_id=None):
        fields = dict(self.identity, version=version, previous=version - 1 if version else None,
                      activation=activation, kind=kind, reason=reason, rid=rid, target=target,
                      request_id=request_id, data_sha256=data_sha256, state=content.state,
                      optimizer_state=content.optimizer_state, threshold_id=content.threshold_id,
                      scored_count=scored_count)
        return dict(fields, digest=digest(fields))

    def _initial_row(self):
        return self._row(0, 0, "initial", "Başlangıç", self.initial, 0)

    def _insert(self, row):
        # İsimler yalnız _row içindeki sabit alanlardan gelir.
        columns = ",".join(row)
        parameters = ",".join(":" + k for k in row)
        self.db.execute(f"INSERT INTO versions ({columns}) VALUES ({parameters})", row)

    def initialize(self):
        self._insert(self._initial_row())

    def _read(self, version):
        cur = self.db.execute("SELECT * FROM versions WHERE stream=? AND version=?",
                              (self.key, version))
        values = cur.fetchone()
        require(values is not None, "Eksik sürüm")
        row = dict(zip((d[0] for d in cur.description), values))
        require(row["digest"] == digest({k: v for k, v in row.items() if k != "digest"})
                and all(row[k] == v for k, v in self.identity.items()),
                "Sürüm özeti veya sözleşmesi uyuşmuyor")
        self._check_pair(self._content(row))
        return row

    @staticmethod
    def _content(row):
        return Pair(row["state"], row["optimizer_state"], row["preprocessing"], row["threshold_id"])

    def _check_pair(self, content):
        require(self.model.restore(self.spec, content) == content,
                "Geri yüklenen durum kayıtla uyuşmuyor")

    def _check_step(self, previous, content, features):
        self._check_pair(content)
        self.model.check_step(self.spec, self._content(previous), content, features)

    def _count(self):
        return self.db.execute("SELECT coalesce(max(score_order),0) FROM records WHERE stream=?",
                               (self.key,)).fetchone()[0]

    def active(self):
        saved = self.db.execute("SELECT version,state,threshold_id FROM streams WHERE stream=?",
                                (self.key,)).fetchone()
        require(saved is not None, "Eksik etkin akış")
        row = self._read(saved[0])
        require(not self.db.execute("SELECT 1 FROM versions WHERE stream=? AND version>? LIMIT 1",
                                    (self.key, saved[0])).fetchone(), "Eski temel sürüm")
        require(tuple(saved) == (row["version"], row["state"], row["threshold_id"]),
                "Etkin model ve eşik sürümle eşleşmiyor")
        return row

    def _activate(self, row):
        self._insert(row)
        cursor = self.db.execute("""UPDATE streams SET version=:version,state=:state,
            threshold_id=:threshold_id WHERE stream=:stream AND version=:previous""", row)
        require(cursor.rowcount == 1, "Etkin sürüm değişti")

    def learn(self, model, features, rid, activation):
        old = self.active()
        try:
            check_adapter(model, self.spec)
            candidate = model.candidate(self.spec.copy(), old["state"], old["optimizer_state"], features)
            self._check_step(old, candidate, features)
        except Exception as exc:
            raise ModelError(f"learn {self.key} {rid}: {exc}") from exc
        row = self._row(old["version"] + 1, activation, "learn", "normal",
                        candidate, self._count(), rid=rid, data_sha256=digest(features))
        self._activate(row)
        return row["version"]

    def apply_gossip_merge(self, content: Pair, reason: str, activation: int, data_sha256: str) -> int:
        """Append a validated gossip-merged state and atomically advance active stream version."""
        require(isinstance(reason, str) and reason.strip() != "", "Gossip gerekçesi boş olamaz")
        require(isinstance(data_sha256, str) and len(data_sha256) == 64, "Geçersiz gossip özet kimliği")
        old = self.active()
        self._check_pair(content)
        row = self._row(
            old["version"] + 1,
            activation,
            "gossip_merge",
            reason,
            content,
            self._count(),
            data_sha256=data_sha256,
        )
        self._activate(row)
        return row["version"]

    def restore(self, target, reason, request_id, activation):
        old = self.active()
        if target >= old["version"]:
            raise InvalidRollback("Hedef geçmiş bir sürüm olmalı")
        source = self._read(target)
        row = self._row(old["version"] + 1, activation, "rollback", reason,
                        self._content(source), self._count(), target=target,
                        request_id=request_id, data_sha256=source["data_sha256"])
        self._activate(row)

    def validate(self):
        """İlk puanları veya öğrenmeyi tekrar çalıştırmadan zinciri denetle."""
        active = self.active()
        count = self.db.execute("SELECT count(*) FROM versions WHERE stream=?",
                                (self.key,)).fetchone()[0]
        require(count == active["version"] + 1 and
                (self.identity["arm"] == "online" or count == 1), "Kopuk sürüm zinciri")
        old = self._read(0)
        require(old == self._initial_row(), "Başlangıç sürümü değişmiş")
        scored = self._count()
        for version in range(1, count):
            row = self._read(version)
            step, n = row["activation"], row["scored_count"]
            require(type(step) is int and step > old["activation"] and type(n) is int
                    and old["scored_count"] <= n <= scored, "Etkinleştirme sırası hatalı")
            if row["kind"] == "learn":
                saved = self.db.execute("""SELECT features FROM records WHERE stream=?
                    AND rid=? AND verdict='normal' AND learned_at=? AND score_order<=?""",
                    (self.key, row["rid"], version, n)).fetchone()
                require(saved is not None, "Kararsız veya yanlış olayla öğrenme")
                features = tuple(json.loads(saved[0]))
                self._check_step(old, self._content(row), features)
                expected = self._row(version, step, "learn", "normal", self._content(row), n,
                                     rid=row["rid"], data_sha256=digest(features))
            elif row["kind"] == "gossip_merge":
                self._check_pair(self._content(row))
                require(isinstance(row["data_sha256"], str) and len(row["data_sha256"]) == 64,
                        "Gossip sürüm özeti eksik")
                expected = self._row(version, step, "gossip_merge", row["reason"],
                                     self._content(row), n, data_sha256=row["data_sha256"])
            elif row["kind"] == "rollback":
                check_request(row["target"], row["reason"], row["request_id"])
                require(row["target"] < version - 1, "Geri alma hedefi geçersiz")
                source = self._read(row["target"])
                expected = self._row(version, step, "rollback", row["reason"],
                                     self._content(source), n, target=row["target"],
                                     request_id=row["request_id"], data_sha256=source["data_sha256"])
            else:
                raise ValueError(f"Bilinmeyen sürüm türü: {row['kind']}")
            require(row == expected, "Sürümün gerekçesi veya içeriği hatalı")
            old = row
        return count
