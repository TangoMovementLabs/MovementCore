"""Versioned pose observation and quality contracts for MovementCore.

Extracted under Apache-2.0 from TangoPostureOpenCommunity (`domain.py`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

CONTRACT_VERSION: Literal["1.0"] = "1.0"

PoseOrigin = Literal["detected", "crop_detected", "propagated", "display_interpolated"]
VALID_POSE_ORIGINS: frozenset[str] = frozenset(
    {"detected", "crop_detected", "propagated", "display_interpolated"}
)


def normalize_pose_origin(value: Any, default: PoseOrigin = "detected") -> PoseOrigin:
    """Return a valid ``PoseOrigin`` string, falling back cleanly for legacy values."""
    if isinstance(value, str) and value in VALID_POSE_ORIGINS:
        return value  # type: ignore[return-value]
    return default


@dataclass(frozen=True)
class Landmark:
    """Single 2D/3D pose landmark with confidence and epistemic origin."""

    x: float
    y: float
    visibility: float | None = None
    presence: float | None = None
    z: float | None = None
    origin: PoseOrigin = "detected"


def infer_pose_origin(
    pose: Mapping[str, Landmark] | None,
    default: PoseOrigin = "detected",
) -> PoseOrigin:
    """Infer pose-level origin from constituent landmarks without mutating geometry."""
    if not pose:
        return default
    origins = {
        lm.origin
        for lm in pose.values()
        if getattr(lm, "origin", None) in VALID_POSE_ORIGINS
    }
    if not origins:
        return default
    if origins == {"display_interpolated"}:
        return "display_interpolated"
    for cand in ("propagated", "crop_detected", "detected", "display_interpolated"):
        if cand in origins:
            return cand
    return default


def tag_pose_origin(pose: Mapping[str, Landmark], origin: PoseOrigin) -> dict[str, Landmark]:
    """Return a shallow copy of ``pose`` with every landmark stamped with ``origin``."""
    return {name: replace(lm, origin=origin) for name, lm in pose.items()}


@dataclass(frozen=True)
class FrameObservation:
    """Single video/camera frame observation containing zero or more detected poses."""

    timestamp: float
    width: int
    height: int
    poses: list[dict[str, Landmark]]
    world_poses: list[dict[str, Landmark]] = field(default_factory=list)
    pose_origins: list[PoseOrigin] = field(default_factory=list)

    def pose_origin_at(self, index: int) -> PoseOrigin:
        """Return explicit pose origin at ``index``, or infer from landmarks if omitted."""
        if 0 <= index < len(self.pose_origins):
            return normalize_pose_origin(self.pose_origins[index])
        if 0 <= index < len(self.poses):
            return infer_pose_origin(self.poses[index])
        return "detected"


@dataclass(frozen=True)
class QualityResult:
    """Validity flag, diagnostic reason, and optional view-width ratio for a metric."""

    valid: bool
    reason: str = ""
    view_width: float | None = None
