"""A-07 devir akışının tek süreç ve RAM ile sınırlı uyarlaması."""
from __future__ import annotations

from dataclasses import asdict
import json
import re

from .engine import UpdateSink, VersionedUpdate
from .model_contract import digest, require


def notices(db, lineage):
    """Online geçmişten kimlik ve özet çıkar. Parametre veya girdi taşıma."""
    query = """SELECT experiment, device, contract, previous, version, kind, state
               FROM versions WHERE arm='online' AND version>0
               ORDER BY activation, schema_id"""
    for experiment, device, contract, base, version, kind, state in db.execute(query):
        spec = json.loads(contract)
        shared = {k: spec[k] for k in
                  ("api", "model", "schema_id", "order_sha256", "representation", "method")}
        identity = digest(["A07-v1", lineage, experiment, device, version])
        yield VersionedUpdate(identity, experiment, device, digest(shared),
                              base, version, kind, digest(state))


class LocalInbox(UpdateSink):
    """Yalnız aynı süreçte tekil üstveri makbuzu tutar."""

    def __init__(
        self,
        *,
        allowed_devices: set[str] | None = None,
        allow_gossip: bool = False,
        allow_rollback: bool = False,
    ):
        self.receipts: dict[str, str] = {}
        self.allowed_devices = allowed_devices if allowed_devices is not None else {"demo"}
        self.allowed_kinds = {"learn"}
        if allow_gossip:
            self.allowed_kinds.add("gossip_merge")
        if allow_rollback:
            self.allowed_kinds.add("rollback")

    def submit(self, update: VersionedUpdate) -> dict[str, str]:
        device_ok = (self.allowed_devices == {"*"} or update.device in self.allowed_devices)
        require(type(update) is VersionedUpdate and update.kind in self.allowed_kinds
                and device_ok
                and update.experiment in {"A02-original_115", "A02-aligned_80_h",
                                          "A02-aligned_80_jit"}
                and type(update.base_version) is int and type(update.new_version) is int
                and 0 <= update.base_version < update.new_version == update.base_version + 1
                and all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v)
                        for v in (update.update_id, update.contract, update.state_sha256)),
                "Geçersiz yerel bildirim")
        fingerprint = digest(asdict(update))
        old = self.receipts.get(update.update_id)
        require(old is None or old == fingerprint, "Aynı kimlikte farklı bildirim")
        self.receipts[update.update_id] = fingerprint
        return {"id": update.update_id, "status": "NEW" if old is None else "DUPLICATE"}
