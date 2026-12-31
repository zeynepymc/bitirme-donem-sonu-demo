"""A-07. Sürümlü yerel uyarlayıcılar. Kalıcı biçim yalnız JSON uyumlu metindir."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re
from typing import Protocol

from .schema_views import _V1


API = "local-model-v1"


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True)
class Pair:
    state: str
    optimizer_state: str
    preprocessing: str
    threshold_id: str


def pair(spec, state, optimizer_state):
    # Bu kimlik sayı veya alarm eşiği değildir. Aynı içerik aynı eşleşmeyi verir.
    identity = [spec[k] for k in ("model", "optimizer", "order_sha256", "preprocessing")]
    return Pair(state, optimizer_state, spec["preprocessing"],
                "pair-" + digest([identity, state, optimizer_state]))


class Adapter(Protocol):
    """Sürümlü akış için saf çağrılar. Kalıcılık ve onay yetkisi çağırandadır."""
    api: str
    model: str
    optimizer: str
    initial: str
    initial_optimizer: str

    def score(self, state: str, features: tuple[float, ...]) -> float: ...
    def candidate(self, spec: dict, state: str, optimizer: str,
                  features: tuple[float, ...]) -> Pair: ...
    def restore(self, spec: dict, content: Pair) -> Pair: ...
    def check_step(self, spec: dict, previous: Pair, content: Pair,
                   features: tuple[float, ...]) -> None: ...


def _uint(value, bits):
    require(type(value) is str and value.isascii() and value.isdecimal()
            and len(value) <= 20 and value == str(int(value)) and int(value) < 1 << bits,
            "Geçersiz işaretsiz durum veya optimizer adımı")
    return int(value)


class _Local:
    api = API
    initial = "0"

    def restore(self, spec, content):
        require(type(content) is Pair and type(content.state) is str
                and type(content.optimizer_state) is str
                and spec["model"] == self.model and spec["optimizer"] == self.optimizer
                and content == pair(spec, content.state, content.optimizer_state),
                "Model, optimizer, dönüşüm veya eşik eşleşmiyor")
        self._validate(content.state, content.optimizer_state)
        return content


class Counter(_Local):
    model = "counter-v1"
    optimizer = "inactive"
    initial_optimizer = "inactive"

    def score(self, state, features):
        return sum(features) + int(state)

    def learn(self, state, features):
        return str(int(state) + 1)

    def candidate(self, spec, state, optimizer, features):
        return pair(spec, self.learn(state, features), optimizer)

    @staticmethod
    def _validate(state, step):
        _uint(state, 64)
        require(step == "inactive", "Sayaç için optimizer kullanılamaz")

    def check_step(self, spec, previous, content, features):
        require(content.state == str(int(previous.state) + 1), "Sayaç adayı geçersiz")


class Ordered(_Local):
    model = "ordered-v1"
    optimizer = "step-v1"
    initial_optimizer = "0"

    def score(self, state, features):
        return sum(features) + int(state)

    def learn(self, state, features, step):
        return str(int(digest([state, step, features])[:10], 16))

    def candidate(self, spec, state, optimizer, features):
        step = int(optimizer) + 1
        return pair(spec, self.learn(state, features, step), str(step))

    @staticmethod
    def _validate(state, step):
        _uint(state, 40)
        _uint(step, 64)

    def check_step(self, spec, previous, content, features):
        step = int(previous.optimizer_state) + 1
        require(content.optimizer_state == str(step) and content.state != previous.state
                and content.state == str(int(digest([previous.state, step, features])[:10], 16)),
                "Sıralı model veya optimizer adayı geçersiz")


def _words(state):
    require(type(state) is str and re.fullmatch("[0-9a-f]{8}:[0-9a-f]{8}", state),
            "İki adet 32 bitlik sentetik sözcük gerekli")
    return int(state[:8], 16), int(state[9:], 16)


def _features(features, schema=None):
    require(isinstance(features, tuple) and len(features) in (80, 115)
            and (schema is None or len(features) == _V1[schema][0])
            and all(type(v) in (int, float) and math.isfinite(v) for v in features),
            "Sonlu sayılardan oluşan sıralı bir görünüm gerekli")


def bridge_score(state, features):
    x, y = _words(state)
    _features(features)
    result = sum(features) + x + y % 256
    require(math.isfinite(result), "Sonlu puan gerekli")
    return result


class Bridge(_Local):
    """İki uint32 ve bir uint64 adım. Sentetik düzen tanığı, sayısal eşik yok."""
    model = "bridge-v1"
    optimizer = "step-v1"
    initial = "00000000:00000000"
    initial_optimizer = "0"

    @staticmethod
    def _validate(state, step):
        x, _ = _words(state)
        k = _uint(step, 64)
        require(x == k % (1 << 32) and (k or state == Bridge.initial),
                "Durum ve optimizer ayrı adımlara ait")

    def score(self, state, features):
        return bridge_score(state, features)

    def restore(self, spec, content):
        check_adapter(self, spec)
        return super().restore(spec, content)

    def candidate(self, spec, state, optimizer, features):
        self.restore(spec, pair(spec, state, optimizer))
        _features(features, spec["schema_id"])
        x, _ = _words(state)
        k = int(optimizer) + 1
        require(k < 1 << 64, "Optimizer adım sınırı")
        new = f"{(x+1) % (1 << 32):08x}:" + digest([state, k, features])[:8]
        return pair(spec, new, str(k))

    def check_step(self, spec, previous, content, features):
        _features(features, spec["schema_id"])
        step = int(previous.optimizer_state) + 1
        x, y = _words(content.state)
        require(content.optimizer_state == str(step) and x == step % (1 << 32)
                and y == int(digest([previous.state, step, features])[:8], 16),
                "Adayın temel durumu, girdisi veya adımı uyuşmuyor")


_MODELS = {"counter": Counter, "ordered": Ordered, "bridge": Bridge}


def register_adapter(key: str, cls: type) -> None:
    """Register an additional compliant Adapter class for unified integration."""
    require(isinstance(key, str) and key.strip() != "", "Geçersiz uyarlayıcı anahtarı")
    for name in ("score", "candidate", "restore", "check_step"):
        require(callable(getattr(cls, name, None)), f"Uyarlayıcıda {name} çağrısı eksik")
    _MODELS[key] = cls


def check_adapter(model, spec):
    for name in ("score", "candidate", "restore", "check_step"):
        require(callable(getattr(model, name, None)), f"Uyarlayıcıda {name} çağrısı eksik")
    require(type(model) in _MODELS.values() and model.api == API
            and (model.model, model.optimizer, model.initial)
            == (spec["model"], spec["optimizer"], spec["initial"]),
            "Uyarlayıcı kimliği veya sürümü uyuşmuyor")
    if type(model) is Bridge:
        name = spec["schema_id"]
        require(name in _V1 and _V1[name][1] == spec["order_sha256"]
                and spec["experiment"] == "A02-" + name
                and spec.get("api") == API and spec.get("representation") == "float64"
                and spec.get("method") == "synthetic-identity-v1"
                and spec.get("threshold") == pair(spec, model.initial, model.initial_optimizer).threshold_id
                and (spec["preprocessing"] == spec["method"] or
                     re.fullmatch("warmup-witness-[0-9a-f]{64}", spec["preprocessing"])),
                "Köprü şema sırası veya dönüşüm sözleşmesi geçersiz")


def model_factory(adapter) -> Adapter:
    require(type(adapter) is str and adapter in _MODELS, "Bilinmeyen yerel test uyarlayıcısı")
    return _MODELS[adapter]()


def verify_fit(fit):
    """Bu taşınabilir demoda dış fit kayıtları yüklenmez."""
    raise ValueError("Demo yalnız kendi sentetik başlangıcını destekler.")
