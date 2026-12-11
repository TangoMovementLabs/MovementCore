"""Strict loader for the compiled Rust PyO3 extension ``movement_core._native``.

Never falls back to a pure-Python numerical engine when the native extension is missing.
"""

from __future__ import annotations

from types import ModuleType


def load_native() -> ModuleType:
    """Import and return ``movement_core._native`` or raise an actionable ``ImportError``."""
    try:
        from movement_core import _native
    except ImportError as exc:
        raise ImportError(
            "MovementCore requires the compiled Rust native extension 'movement_core._native'. "
            "Install a prebuilt 'movement-core' wheel for your platform/Python version, or build "
            "locally with 'maturin develop --release'."
        ) from exc
    return _native


_NATIVE = load_native()
engine_backend: str = _NATIVE.ENGINE_BACKEND
native_version: str = _NATIVE.NATIVE_VERSION
NativeLandmark = _NATIVE.NativeLandmark

__all__ = ["NativeLandmark", "engine_backend", "load_native", "native_version"]
