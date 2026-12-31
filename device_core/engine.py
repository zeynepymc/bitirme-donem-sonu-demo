"""A-02. Üç deneyde, ikişer kolda puan, onay, sürüm ve bütünlük."""
from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import groupby
from typing import Protocol

from .model_contract import Bridge, bridge_score, check_adapter, verify_fit
from .schema_views import FeatureView, _validated_columns, require_compatible
from .stream_core import DeviceStream, atomic_step, create_streams
from .versions import (
    Counter,
    History,
    InvalidRollback,
    ModelError,
    VerdictConflict,
    check_request,
    create_history,
    digest,
    model_factory,
    next_activation,
    pair,
    require,
    specification,
)


def contracts(manifest: dict, adapter="counter") -> dict[str, dict[str, str]]:
    """Kimlikler sabittir. Sütun özetleri paket sözleşmesinden doğrulanır."""
    return {
        schema: specification(schema, manifest["schemas"][schema]["ordered_columns_sha256"],
                              adapter)
        for schema in _validated_columns(manifest)
    }


class Engine:
    """Çağıran, kuyruk kaydıyla puanları veya onayı aynı işlemde kaydeder."""

    def __init__(self, db: sqlite3.Connection, manifest: dict, devices: list[str], *,
                 fault: Callable[[str], None] = lambda point: None, create=True,
                 run_id="unit", adapter="counter", fit=None):
        if not devices or len(set(devices)) != len(devices):
            raise ValueError("Boş veya yinelenen cihaz planı")
        self.db, self.fault = db, fault
        self.contracts = contracts(manifest, adapter)
        prototype = model_factory(adapter)
        check_adapter(prototype, self.contracts["original_115"])
        if adapter == "bridge" and fit is not None:
            verify_fit(fit)
        columns = _validated_columns(manifest)
        indices = {name: i for i, name in enumerate(columns["original_115"])}
        self._projection = {
            schema: tuple(indices[name] for name in names)
            for schema, names in columns.items()
        }
        self._streams = {}
        with atomic_step(db) if create else nullcontext():
            if create:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='streams'").fetchone():
                    raise ValueError("Yeni motor için boş şema gerekli")
                create_streams(db)
                create_history(db)
            for device in devices:
                self._streams[device] = {}
                for schema, spec in self.contracts.items():
                    if fit is not None:
                        proof = fit[device][schema]["digest"]
                        spec = dict(spec, preprocessing="warmup-witness-" + proof)
                        spec["threshold"] = pair(spec, spec["initial"],
                                                 prototype.initial_optimizer).threshold_id
                    self._streams[device][schema] = {
                        arm: DeviceStream(
                            db, model_factory(adapter), run=spec["experiment"], device=device, arm=arm,
                            contract=json.dumps(spec, sort_keys=True), width=len(columns[schema]),
                            initial=spec["initial"], threshold=spec["threshold"],
                            create=create, history=History(db, run_id, device, arm, spec, adapter),
                        )
                        for arm in ("frozen", "online")
                    }
        if not create:
            try:
                self._validate()
            except (KeyError, TypeError, IndexError, OverflowError, RecursionError) as exc:
                raise ValueError("Sürüm veya puan biçimi hatalı") from exc

    def _active(self, device: str) -> dict[str, dict[str, DeviceStream]]:
        if not self.db.in_transaction:
            raise RuntimeError("Puan ve onay kuyruk işlemi içinde kaydedilmeli")
        return self._streams[device]

    def score(self, device: str, rid: str, views: dict[str, FeatureView]) -> None:
        streams = self._active(device)
        if not isinstance(views, dict) or views.keys() != streams.keys():
            raise ValueError("Birlikte üç adlandırılmış görünüm gerekli")
        for schema, view in views.items():
            require_compatible(view, schema, self.contracts[schema]["order_sha256"])
        original = views["original_115"].values
        for schema, indices in self._projection.items():
            if views[schema].values != tuple(original[i] for i in indices):
                raise ValueError("Görünümler aynı olaya ait değil")
        with atomic_step(self.db):
            duplicates = set()
            for schema, arms in streams.items():
                for client in arms.values():
                    result = client.observe(rid, views[schema].values,
                                            contract=client.contract, role="stream")
                    duplicates.add(result.duplicate)
            if len(duplicates) != 1:
                raise ValueError("Eksik puan kaydı bulunan olay")
            if duplicates == {False}:
                rows = self._scores(device, rid)
                self.db.execute("INSERT INTO score_proofs VALUES (?,?,?,?)",
                                (device, rid, rows[0][2], self._proof(rows)))

    def confirm(self, device: str, rid: str, verdict: str) -> str:
        streams = self._active(device)
        with atomic_step(self.db):
            activation = next_activation(self.db)
            results = set()
            for i, arms in enumerate(streams.values()):
                fixed = arms["frozen"].confirm(rid, verdict)
                online = arms["online"].confirm(rid, verdict, activation=activation)
                if i == 0:
                    self.fault("during_confirmation")
                results.add((fixed, online))
            if results == {("DUPLICATE", "DUPLICATE")}:
                return "DUPLICATE"
            expected = "UPDATED" if verdict == "normal" else "NO_UPDATE"
            if results != {("NO_UPDATE", expected)}:
                raise ValueError("Kolların onay geçmişi tutarsız")
            return expected

    def rollback(self, device: str, target: int, reason: str, request_id: str) -> str:
        check_request(target, reason, request_id)
        if not isinstance(device, str) or device not in self._streams:
            raise InvalidRollback("Bilinmeyen cihaz")
        streams = self._active(device)
        with atomic_step(self.db):
            seen = self.db.execute("""SELECT device,target,reason FROM versions
                                      WHERE request_id=?""", (request_id,)).fetchall()
            if seen:
                require(len(seen) == 3 and all(tuple(row) == tuple(seen[0]) for row in seen),
                        "Geri alma geçmişi tutarsız")
                if tuple(seen[0]) != (device, target, reason):
                    raise InvalidRollback("Geri alma isteği çelişkili")
                return "DUPLICATE"
            activation = next_activation(self.db)
            for i, arms in enumerate(streams.values()):
                arms["online"].history.restore(target, reason, request_id, activation)
                if i == 0:
                    self.fault("during_rollback")
            return "ROLLED_BACK"

    def _scores(self, device, rid):
        result = []
        for arms in self._streams[device].values():
            for stream in arms.values():
                row = self.db.execute("""SELECT stream,rid,score_order,features,score,
                    scored_at,threshold_id,verdict,learned_at FROM records
                    WHERE stream=? AND rid=?""", (stream.key, rid)).fetchone()
                require(row is not None, "Eksik puan kaydı")
                result.append(tuple(row))
        return result

    @staticmethod
    def _proof(rows):
        # Onay ve learned_at daha sonra değişebilir. İlk yedi alan değişmemeli.
        return digest([row[:7] for row in rows])

    def _validate_scores(self, device, rid, order, proof):
        rows = self._scores(device, rid)
        require(self._proof(rows) == proof, "İlk puan özeti uyuşmuyor")
        original = json.loads(rows[0][3])
        require(isinstance(original, list) and len(original) == 115
                and all(type(x) is float and math.isfinite(x) for x in original),
                "Kayıtlı öznitelik geçersiz")
        decision = rows[0][7]
        require(decision in (None, "normal", "attack", "suspicious"), "Bilinmeyen karar")
        for key, _, position, payload, score, version, threshold, verdict, update in rows:
            schema, arm = self._coordinates[key]
            projection = self._projection[schema]
            require(position == order and verdict == decision and math.isfinite(score)
                    and payload == json.dumps([original[j] for j in projection]),
                    "Ayrışan puan sırası, karar veya olay içeriği")
            active = self.db.execute("""SELECT version,threshold_id FROM versions
                WHERE stream=? AND scored_count<? ORDER BY scored_count DESC,version DESC LIMIT 1""",
                (key, order)).fetchone()
            require(active is not None and tuple(active) == (version, threshold),
                    "Puan anındaki sürüm ve eşik uyuşmuyor")
            if self.contracts[schema]["model"] == Bridge.model:
                state, = self.db.execute("SELECT state FROM versions WHERE stream=? AND version=?",
                                         (key, version)).fetchone()
                require(score == bridge_score(state, tuple(json.loads(payload))),
                        "Köprü puanı kayıtlı durumdan üretilemiyor")
            if arm == "online" and decision == "normal":
                learned = self.db.execute("""SELECT version FROM versions WHERE stream=?
                    AND rid=? AND kind='learn'""", (key, rid)).fetchone()
                require(learned is not None and learned[0] == update and update > version,
                        "Öğrenme sürümü ile karar uyuşmuyor")
            else:
                require(update is None, "Yetkisiz güncelleme")

    def _validate(self):
        db = self.db
        stream_count = version_count = records = 0
        self._coordinates = {}
        for device, schemas in self._streams.items():
            for schema, arms in schemas.items():
                for arm, stream in arms.items():
                    self._coordinates[stream.key] = (schema, arm)
                    stream_count += 1
                    version_count += stream.history.validate()
            proofs = db.execute("""SELECT rid,score_order,digest FROM score_proofs
                                   WHERE device=? ORDER BY score_order""", (device,))
            for expected, (rid, order, proof) in enumerate(proofs, 1):
                require(order == expected, "Kesintili puan sırası")
                self._validate_scores(device, rid, order, proof)
                records += 6
        for table, count in (("streams", stream_count), ("versions", version_count),
                             ("records", records), ("score_proofs", records // 6)):
            require(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == count,
                    f"Eksik veya plansız kayıt ({table})")
        changes = db.execute("""SELECT activation,device,version,kind,reason,rid,target,
            request_id,scored_count FROM versions WHERE activation>0 ORDER BY activation""")
        for index, (activation, group) in enumerate(groupby(changes, lambda row: row[0]), 1):
            first = tuple(next(group))
            require(activation == index and tuple(next(group, ())) == first
                    and tuple(next(group, ())) == first and next(group, None) is None,
                    "Üç görünümün sürüm adımları tutarsız")

    def versions(self, device: str) -> dict[str, dict[str, int]]:
        return {
            schema: {arm: client.snapshot[1] for arm, client in arms.items()}
            for schema, arms in self._streams[device].items()
        }


def validate_engine(db, manifest, devices, run_id, adapter, *, fault=lambda point: None, fit=None):
    """Salt okunur mantıksal kontrol. Şema, tablo veya sürüm oluşturmaz."""
    return Engine(db, manifest, devices, run_id=run_id, adapter=adapter, create=False, fault=fault, fit=fit)


class PacketExtractor(Protocol):
    def rows(self, capture_id: str) -> Iterable[tuple[int, FeatureView]]:
        """Özgün konum ve başvuru şemasındaki görünüm."""
        ...


@dataclass(frozen=True, slots=True)
class VersionedUpdate:
    """İzinli üstveri. Doğrulanan kesimin kimliği yerel gönderim kaydında kalır."""
    update_id: str
    experiment: str
    device: str
    contract: str
    base_version: int
    new_version: int
    kind: str
    state_sha256: str


class UpdateSink(Protocol):
    def submit(self, update: VersionedUpdate) -> dict[str, str]: ...


class LossEvaluator(Protocol):
    def losses(self, *, experiment: str, device: str, contract: str,
               current_checkpoint: str, candidate_checkpoint: str,
               acceptance_split: str) -> tuple[float, float]:
        """Aynı ayrılmış girdide sırasıyla mevcut ve aday kaybı."""
        ...
