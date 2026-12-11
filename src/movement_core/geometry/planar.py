"""Pure 2D landmark geometry and angle primitives.

Extracted under Apache-2.0 from TangoPostureOpenCommunity (`geometry.py`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import cast

import numpy as np

from movement_core._backend import load_native
from movement_core.contracts import Landmark
from movement_core.quality import reliable

_NATIVE = load_native()


def pixel(p: Landmark, width: int, height: int) -> np.ndarray:
    """Map normalized image landmark ``p`` to y-up pixel coordinates ``(x * width, -y * height)``."""
    px, py = _NATIVE.pixel_xy(float(p.x), float(p.y), float(width), float(height))
    return np.array([px, py], dtype=float)


def wrapped(angle: float) -> float:
    """Normalize ``angle`` in degrees into ``[-180, 180)`` (IEEE-754 boundary rounding may yield ``180.0``)."""
    return cast(float, _NATIVE.wrapped_deg(angle))


def calculate(
    ear: np.ndarray, shoulder: np.ndarray, hip: np.ndarray, facing: str
) -> dict[str, float]:
    """Compute head-forward ratio, head inclination, and trunk inclination from 2D y-up vectors."""
    length = float(np.linalg.norm(shoulder - hip))
    if not np.isfinite([ear, shoulder, hip]).all() or length <= 0:
        raise ValueError("Nonfinite or degenerate geometry")
    t = (shoulder - hip) / length
    f = 1 if facing == "right" else -1
    n = f * np.array([t[1], -t[0]])
    h = ear - shoulder
    if np.linalg.norm(h) <= 0:
        raise ValueError("Degenerate shoulder-to-ear segment")
    return {
        "head_forward": float(h @ n / length),
        "head_inclination": math.degrees(math.atan2(float(h @ n), float(h @ t))),
        "trunk_inclination": math.degrees(math.atan2(f * t[0], t[1])),
    }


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
    names = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    if width <= 1 or height <= 1 or not all(reliable(pose.get(k), confidence) for k in names):
        return None
    ls, rs, lh, rh = (pose[k] for k in names)
    shoulder = Landmark((ls.x + rs.x) / 2, (ls.y + rs.y) / 2)
    hip = Landmark((lh.x + rh.x) / 2, (lh.y + rh.y) / 2)
    # Match the pixel mapping used by screen-space rendering, including non-square frames.
    dx = (shoulder.x - hip.x) * (width - 1)
    dy = (hip.y - shoulder.y) * (height - 1)
    if math.hypot(dx, dy) < 1.0:
        return None
    return math.degrees(math.atan2(dx, dy)), shoulder, hip
