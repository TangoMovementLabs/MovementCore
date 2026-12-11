"""Landmark reliability gating primitives routed to Rust ``movement_core._native``."""

from __future__ import annotations

from movement_core._backend import load_native
from movement_core.contracts import Landmark

_NATIVE = load_native()


def reliable(p: Landmark | None, confidence: float) -> bool:
    """Return whether landmark ``p`` has finite [0, 1] coordinates and confidence >= floor."""
    if p is None:
        return False
    return bool(
        _NATIVE.reliable_landmark(
            float(p.x),
            float(p.y),
            None if p.visibility is None else float(p.visibility),
            None if p.presence is None else float(p.presence),
            float(confidence),
        )
    )
