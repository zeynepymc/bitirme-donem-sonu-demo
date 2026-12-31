"""Şema sözleşmesi yükleyici (`device_core/configs/sema_adaylari.json`)."""
from __future__ import annotations

from hashlib import sha256

from .schema_views import load_schema_manifest


def digest(names):
    return sha256("\n".join(names).encode("utf-8")).hexdigest()


def synthetic_contract():
    """Return the verified v1 schema manifest bundled under `device_core/configs/`."""
    return load_schema_manifest()
