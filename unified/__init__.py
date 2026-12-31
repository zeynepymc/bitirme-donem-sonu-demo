"""Unified integration layer bridging Kerem's device_core and Zeynep's iot50 mesh."""
from .ae_adapter import PROFILES, NumPyAEAdapter, make_ae_spec
from .node import UnifiedIoTNode
from .prototype_demo import run_11_step_jury_demo

__all__ = [
    "PROFILES",
    "NumPyAEAdapter",
    "UnifiedIoTNode",
    "make_ae_spec",
    "run_11_step_jury_demo",
]
