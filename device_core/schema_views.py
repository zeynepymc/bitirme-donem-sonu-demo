"""Bellek içi, başlıklı 115 alanlı satır için A planı şema eşlemesi.

Birleşik dönem sonu prototipi `aligned_80_jit` sözleşmesine kilitlenir.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path

ACTIVE_SCHEMA_ID = "aligned_80_jit"
ACTIVE_SCHEMA_SHA256 = "210354d0b70be223593708effc315a1f54a4119f78f9d7a13a252a7346b9d10a"

_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "sema_adaylari.json"

# Aynı genişlikteki adayların sırasını ayrı sabitle. Liste ve özeti birlikte
# değiştirilse de farklı bir sözleşme bu sürümün yerine sessizce geçmesin.
_V1 = {
    "original_115": (115, "63d8217ee933e38ad9dabbd5e94e08ae92bae0acc505b3e2cc35d20ffdf768cb"),
    "aligned_80_h": (80, "8dc9600bb4c6ae75868a8ff300631dfd4db9a75a77711052514b6656ec067f58"),
    "aligned_80_jit": (80, "210354d0b70be223593708effc315a1f54a4119f78f9d7a13a252a7346b9d10a"),
}


def load_schema_manifest() -> dict:
    """Load the bundled schema manifest JSON (`device_core/configs/sema_adaylari.json`)."""
    with _CONFIG_PATH.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    _validated_columns(manifest)
    return manifest


def verify_active_schema(
    columns: Sequence[str],
    schema_id: str = ACTIVE_SCHEMA_ID,
) -> str:
    """Validate that `schema_id` and ordered `columns` strictly match `aligned_80_jit`.

    Explicitly rejects `aligned_80_h`, wrong widths, unknown columns, or reordered columns.
    Returns the verified SHA-256 hex digest.
    """
    if schema_id != ACTIVE_SCHEMA_ID:
        raise ValueError(
            f"Aktif şema '{ACTIVE_SCHEMA_ID}' olmalı; verilen: '{schema_id}'"
        )
    manifest = load_schema_manifest()
    expected = manifest["schemas"][ACTIVE_SCHEMA_ID]["columns"]
    names = _names(columns, 80)
    if list(names) != list(expected):
        raise ValueError(
            f"Sütun listesi veya sırası '{ACTIVE_SCHEMA_ID}' sözleşmesiyle uyuşmuyor."
        )
    actual = sha256("\n".join(names).encode("utf-8")).hexdigest()
    if actual != ACTIVE_SCHEMA_SHA256:
        raise ValueError(
            f"Şema SHA-256 uyuşmazlığı: beklenen {ACTIVE_SCHEMA_SHA256}, alınan {actual}"
        )
    return actual


@dataclass(frozen=True)
class FeatureView:
    schema_id: str
    ordered_columns_sha256: str
    values: tuple[float, ...]

    @property
    def provisional(self) -> bool:
        return self.schema_id == "aligned_80_jit"


def _names(columns: Sequence[str], width: int) -> tuple[str, ...]:
    if not isinstance(columns, (tuple, list)) or len(columns) != width:
        raise ValueError(f"Başlıkta tam {width} alan bekleniyor.")
    if any(not isinstance(c, str) or not c or "\n" in c or "\r" in c for c in columns):
        raise ValueError("Geçersiz sütun adı.")
    if len(set(columns)) != width:
        raise ValueError("Yinelenen sütun adı.")
    return tuple(columns)


def _validated_columns(manifest: Mapping) -> dict[str, tuple[str, ...]]:
    if not isinstance(manifest, Mapping) or manifest.get("version") != 1:
        raise ValueError("Şema sözleşmesi v1 bekleniyor.")
    specs = manifest.get("schemas")
    if not isinstance(specs, Mapping) or set(specs) != set(_V1):
        raise ValueError("Eksik veya bilinmeyen şema.")
    result = {}
    for key, (width, digest_hex) in _V1.items():
        spec = specs[key]
        if not isinstance(spec, Mapping) or spec.get("schema_id") != key or spec.get("width") != width:
            raise ValueError(f"{key} kimliği veya genişliği geçersiz.")
        names = _names(spec.get("columns"), width)
        actual = sha256("\n".join(names).encode("utf-8")).hexdigest()
        if spec.get("ordered_columns_sha256") != digest_hex or actual != digest_hex:
            raise ValueError(f"{key} sütun sırası sözleşmeyle uyuşmuyor.")
        result[key] = names
    return result


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"{name} sayısal olmalı.")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} sayıya dönüştürülemedi.") from exc
    if not isfinite(number):
        raise ValueError(f"{name} sonlu olmalı.")
    return number


def map_views(manifest: Mapping, header: Sequence[str],
              values: Sequence[object]) -> dict[str, FeatureView]:
    """CSV okuyucusundan alınan başlık ve tek satırı üç sabit sıraya eşle."""
    schemas = _validated_columns(manifest)
    names = _names(header, 115)
    if set(names) != set(schemas["original_115"]):
        raise ValueError("Beklenmeyen veya eksik öznitelik.")
    if not isinstance(values, (tuple, list)) or len(values) != len(names):
        raise ValueError("Satır genişliği başlıkla uyuşmuyor.")
    row = {name: _number(v, name) for name, v in zip(names, values)}
    return {
        key: FeatureView(key, _V1[key][1], tuple(row[name] for name in columns))
        for key, columns in schemas.items()
    }


def require_compatible(view: FeatureView, schema_id: str, ordered_columns_sha256: str) -> None:
    """Yalnız girdi kimliği ve sırasını sınar. Model ve ölçekleyici ayrıca eşleşmeli."""
    if not isinstance(schema_id, str) or schema_id not in _V1:
        raise ValueError("Bilinmeyen şema kimliği.")
    width, digest_hex = _V1[schema_id]
    if (not isinstance(view, FeatureView) or view.schema_id != schema_id
            or view.ordered_columns_sha256 != digest_hex or ordered_columns_sha256 != digest_hex
            or len(view.values) != width):
        raise ValueError("Öznitelik şeması uyuşmuyor.")
