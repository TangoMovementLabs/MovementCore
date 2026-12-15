"""Built-in generic movement metrics, implemented natively in Rust (``MC-RUST-001`` Stage R4)."""

from __future__ import annotations

from .registry import MetricRegistry

BUILTIN_METRIC_IDS: tuple[str, ...] = (
    "head_forward",
    "head_inclination",
    "knee_flexion",
    "torso_axis_tilt",
    "trunk_inclination",
)


def create_default_registry() -> MetricRegistry:
    """Create a fresh ``MetricRegistry`` populated with Rust-native built-in Core metrics."""
    registry = MetricRegistry()
    registry._native.register_builtins()
    return registry
