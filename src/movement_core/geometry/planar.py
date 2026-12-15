"""Pure 2D landmark geometry and angle primitives routed to Rust ``movement_core._native``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import SupportsIndex, cast, overload

import numpy as np

from movement_core._backend import load_native
from movement_core.contracts import Landmark

_NATIVE = load_native()


def pixel(p: Landmark, width: int, height: int) -> np.ndarray:
    """Map normalized image landmark ``p`` to y-up pixel coordinates ``(x * width, -y * height)``."""
    px, py = _NATIVE.pixel_xy(float(p.x), float(p.y), float(width), float(height))
    return np.array([px, py], dtype=float)


@overload
def wrapped(angle: SupportsIndex) -> int: ...


@overload
def wrapped(angle: float) -> float: ...


def wrapped(angle: SupportsIndex | float) -> int | float:
    """Normalize ``angle`` in degrees into ``[-180, 180)`` (IEEE-754 boundary rounding may yield ``180.0``)."""
    return cast(int | float, _NATIVE.wrapped_deg(angle))


def _as_2d_point(point: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(point, dtype=float)
    if arr.ndim != 1 or arr.shape[0] != 2 or not bool(np.isfinite(arr).all()):
        raise ValueError("Nonfinite or degenerate geometry")
    return (float(arr[0]), float(arr[1]))


def calculate(
    ear: np.ndarray, shoulder: np.ndarray, hip: np.ndarray, facing: str
) -> dict[str, float]:
    """Compute head-forward ratio, head inclination, and trunk inclination from 2D y-up vectors."""
    ear_xy = _as_2d_point(ear)
    shoulder_xy = _as_2d_point(shoulder)
    hip_xy = _as_2d_point(hip)
    head_forward, head_inclination, trunk_inclination = _NATIVE.calculate_angles(
        ear_xy, shoulder_xy, hip_xy, str(facing)
    )
    return {
        "head_forward": float(head_forward),
        "head_inclination": float(head_inclination),
        "trunk_inclination": float(trunk_inclination),
    }


def _pack_landmark(lm: Landmark | None) -> tuple[float, float, float | None, float | None] | None:
    if lm is None:
        return None
    return (
        float(lm.x),
        float(lm.y),
        None if lm.visibility is None else float(lm.visibility),
        None if lm.presence is None else float(lm.presence),
    )


def torso_axis_alignment(
    pose: Mapping[str, Landmark],
    width: int,
    height: int,
    confidence: float = 0.5,
) -> tuple[float, Landmark, Landmark] | None:
    """Return (tilt_degrees, shoulder_midpoint, hip_midpoint) for the visible torso.

    Tilt is measured in pixel space from image-up, positive toward camera-right.
    This is a projected torso orientation, not a centre-of-mass or balance estimate.
    All four landmarks must be reliable; do not substitute a limb or the head when
    a shoulder/hip is occluded during a turn.
    """
    res = _NATIVE.torso_axis_alignment_xy(
        _pack_landmark(pose.get("left_shoulder")),
        _pack_landmark(pose.get("right_shoulder")),
        _pack_landmark(pose.get("left_hip")),
        _pack_landmark(pose.get("right_hip")),
        float(width),
        float(height),
        float(confidence),
    )
    if res is None:
        return None
    tilt_deg, sh_x, sh_y, hip_x, hip_y = res
    return float(tilt_deg), Landmark(float(sh_x), float(sh_y)), Landmark(float(hip_x), float(hip_y))
