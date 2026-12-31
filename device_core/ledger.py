"""A-03.1. Tek bir mantıksal cihaz, deney ve kolun canlı depolama hesabı.

Boyutlar çağıranın bildirdiği temsile aittir. Ayırıcı gerçek bir tampon veya
testte küçük bir nesne döndürebilir. Python ve SQLite ek yükü bu hesaba girmez.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


TARGET = 512 * 1024
LIMIT = 1024 * 1024
# Dış sözleşmede tam olarak bu dizgeler kullanılır. Serbest metni dönüştürme.
LIFETIMES = frozenset({"active", "step", "phase", "handoff", "training", "merge"})
REPRESENTATIONS = frozenset({"float32", "float64", "uint8", "uint64", "digest256"})


class BudgetRejected(RuntimeError):
    """İşlemin sınır içinde tamamlanacağı doğrulanamadı."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def _token(value):
    return (type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value)
            is not None and value.lower() not in {"unknown", "none", "null", "belirsiz",
                                                   "bilinmiyor", "tbd"})


def _choice(value, options):
    return value if type(value) is str and value in options else None


@dataclass(frozen=True)
class Identity:
    run_id: str
    device: str
    experiment: str
    arm: str

    def __post_init__(self):
        if (not isinstance(self.run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", self.run_id)
                or not _token(self.device) or not _token(self.experiment)):
            raise ValueError("Koşu, cihaz ve deney için yerel kimlik gerekli")
        if self.arm not in ("frozen", "online"):
            raise ValueError("Bilinmeyen deney kolu")


@dataclass
class _Storage:
    size: int
    representation: str
    payload: object
    owner: str
    references: int = 1


@dataclass(frozen=True)
class _View:
    start: int
    component: str
    storage_id: str
    lifetime: str


class Ledger:
    """Birlikte yaşayan her kalem aynı hesaba eklenir. Her görünümün ömrü ayrıdır."""

    def __init__(self, identity, version=0, allocator=bytearray, prior_peak=0):
        if not isinstance(identity, Identity) or not callable(allocator):
            raise ValueError("Geçerli bir akış kimliği ve ayırıcı gerekli")
        if type(prior_peak) is not int or not 0 <= prior_peak <= LIMIT:
            raise ValueError("Kayıtlı eğitim tepesi geçersiz")
        self.identity, self.version = identity, version
        self._allocator = allocator
        self._stores: dict[str, _Storage] = {}
        self._views: dict[object, _View] = {}
        self._phase = "training"
        self._peaks = {"training": prior_peak, "merge": None}
        # None açık veya hiç başlanmamış faz, False kapatılmış fakat eksik kapsam.
        self._coverage = {"training": None, "merge": None}
        self._live = self._seq = 0
        self._last_rejected = self._last_total = None
        self._unknown = self._failed = False
        # Kalıcı yazıdan sonra events.clear() sıra numarasını veya canlı kümesini etkilemez.
        self.events = []

    @property
    def version(self):
        return self._version

    @version.setter
    def version(self, value):
        if type(value) is not int or value < 0:
            raise ValueError("Model sürümü negatif olmayan tamsayı olmalı")
        self._version = value

    @property
    def live(self):
        return self._live

    @property
    def peak(self):
        return max(self._peaks["training"], self._peaks["merge"] or 0)

    def _record(self, action, *, component=None, storage_id=None, size=None,
                representation=None, lifetime=None, start=None, reason=None, requested_total=None):
        self._seq += 1
        who = self.identity
        self.events.append(dict(
            run_id=who.run_id, device=who.device, experiment=who.experiment, arm=who.arm,
            version=self.version, phase=self._phase, seq=self._seq, action=action,
            component=component, storage_id=storage_id, bytes=size, representation=representation,
            lifetime=lifetime, handle=start, start=start,
            end=self._seq if action == "release" else None,
            reason=reason, live=self.live, peak=self.peak, requested_total=requested_total,
        ))

    def _reject(self, reason, *, unknown=False, **fields):
        self._unknown |= unknown
        self._failed = True
        self._last_rejected = fields.get("size")
        self._last_total = fields.get("requested_total")
        self._record("reject", reason=reason, **fields)
        raise BudgetRejected(reason)

    def reserve(self, component, storage_id, size, representation, lifetime):
        """Aynı depolama kimliği tam boy ve temsil eşleştiğinde bir görünüm açar."""
        if self._coverage[self._phase] is not None:
            raise BudgetRejected("Kapatılan fazda yeni tahsis yapılamaz")
        fields = dict(component=component if _token(component) else None,
                      storage_id=storage_id if _token(storage_id) else None,
                      size=size if type(size) is int and 0 <= size < 2**63 else None,
                      representation=_choice(representation, REPRESENTATIONS),
                      lifetime=_choice(lifetime, LIFETIMES))
        for key, name in (("component", "Bileşen"), ("storage_id", "Depolama kimliği"),
                          ("size", "Boyut"), ("representation", "Temsil"),
                          ("lifetime", "Yaşam süresi")):
            if fields[key] is None:
                self._reject(f"{name} bilinmiyor veya geçersiz", unknown=True, **fields)

        store = self._stores.get(storage_id)
        if store is not None and (store.size != size or store.representation != representation):
            self._reject("Aynı depolamada farklı boyut veya temsil", unknown=True, **fields)
        total = self.live + (size if store is None else 0)
        fields["requested_total"] = total
        if total > LIMIT:
            self._reject("1 MiB üst sınırı aşıldı", **fields)

        if store is None:
            try:
                payload = self._allocator(size)
            except Exception as exc:
                self._reject(f"Ayırıcı hatası ({type(exc).__name__})", **fields)
            if payload is None:
                self._reject("Ayırıcı bir nesne döndürmedi", **fields)
            self._stores[storage_id] = _Storage(size, representation, payload, component)
            self._live = total
            self._peaks[self._phase] = max(total, self._peaks[self._phase])
        else:
            store.references += 1
        handle = object()
        start = self._seq + 1
        self._views[handle] = _View(start, component, storage_id, lifetime)
        self._record("reserve" if store is None else "view", start=start, **fields)
        return handle

    def release(self, handle):
        """Son görünüm kapandığında depolamanın tutulan tek fiziksel başvurusu da düşer."""
        if type(handle) is not object or handle not in self._views:
            self._reject("Bilinmeyen veya önceden bırakılmış tutamaç")
        view = self._views.pop(handle)
        store = self._stores[view.storage_id]
        store.references -= 1
        if not store.references:
            del self._stores[view.storage_id]
            self._live -= store.size
        self._record("release", component=view.component, storage_id=view.storage_id,
                     size=store.size, representation=store.representation,
                     lifetime=view.lifetime, start=view.start)

    def release_all(self):
        """Hata veya deney sonu temizliği. Başka hesapların kaynaklarına dokunmaz."""
        while self._views:
            self.release(next(reversed(self._views)))

    def handoff(self):
        """Yalnız model ve optimizer üstverisi. Görünüm yerel deponun rolünü değiştirmez."""
        return [{"storage_id": name, "bytes": store.size}
                for name, store in sorted(self._stores.items())
                if store.owner in ("model", "weights", "optimizer")]

    def complete_phase(self, *, covered: bool):
        """Ölçen bileşen işlem sonunda bu fazdaki bütün canlı kalemleri kapsadığını bildirir."""
        if type(covered) is not bool:
            raise ValueError("Kapsam açıkça True veya False olmalı")
        if self._coverage[self._phase] is not None:
            raise RuntimeError("Faz ölçümü daha önce kapatılmış")
        self._coverage[self._phase] = covered
        self._record("complete")
        self.events[-1]["covered"] = covered

    def transition(self):
        """Önceden bırakılanlar dışında tüm kalemler yeni fazın başlangıcında canlıdır."""
        if self._phase != "training":
            raise BudgetRejected("Birleştirme fazına zaten geçildi")
        self._phase = "merge"
        self._peaks["merge"] = self.live
        self._record("transition")
        return self.handoff()

    def summary(self):
        training, merge = self._peaks["training"], self._peaks["merge"]
        evidence = {
            phase: dict(started=self._peaks[phase] is not None,
                        closed=covered is not None, covered=covered)
            for phase, covered in self._coverage.items()
        }
        complete = all(self._coverage.values()) and not self._unknown
        return dict(training_peak=training, merge_peak=merge,
                    evidence=evidence, device_peak=self.peak if complete else None,
                    live=self.live, peak=self.peak,
                    rejected_bytes=self._last_rejected, rejected_total=self._last_total,
                    target_exceeded=self.peak > TARGET,
                    status=("DOĞRULANAMADI" if not complete else
                            "REDDEDİLDİ" if self._failed else "UYGUN"))
