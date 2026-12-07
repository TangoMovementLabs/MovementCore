"""Built-in generic movement metrics registered onto a ``MetricRegistry``."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from movement_core.contracts import QualityResult
from movement_core.geometry import calculate, pixel, torso_axis_alignment

from .models import MetricDefinition, MetricEvaluationContext, MetricValue
from .registry import MetricRegistry

BUILTIN_METRIC_IDS: tuple[str, ...] = (
    "head_forward",
    "head_inclination",
    "knee_flexion",
    "torso_axis_tilt",
    "trunk_inclination",
)

_SAGITTAL_BUNDLE_ID = "sagittal_posture_bundle"
_SAGITTAL_BUNDLE_DEF = MetricDefinition(
    metric_id=_SAGITTAL_BUNDLE_ID,
    version="1.0",
    unit="bundle",
    required_landmark_sets=(
        ("left_ear", "left_shoulder", "left_hip"),
        ("right_ear", "right_shoulder", "right_hip"),
    ),
    intermediate=True,
    description="Shared 2D sagittal ear-shoulder-hip posture vector bundle.",
)

_HEAD_FORWARD_DEF = MetricDefinition(
    metric_id="head_forward",
    version="1.0",
    unit="torso_lengths",
    dependencies=(_SAGITTAL_BUNDLE_ID,),
    description="Projected anterior head displacement normalized by torso length.",
)
_HEAD_INCLINATION_DEF = MetricDefinition(
    metric_id="head_inclination",
    version="1.0",
    unit="degrees",
    dependencies=(_SAGITTAL_BUNDLE_ID,),
    description="Head-to-torso sagittal inclination angle in degrees.",
)
_TRUNK_INCLINATION_DEF = MetricDefinition(
    metric_id="trunk_inclination",
    version="1.0",
    unit="degrees",
    dependencies=(_SAGITTAL_BUNDLE_ID,),
    description="Shoulder-hip trunk inclination from vertical in degrees.",
)
_TORSO_AXIS_TILT_DEF = MetricDefinition(
    metric_id="torso_axis_tilt",
    version="1.0",
    unit="degrees",
    required_landmark_sets=(("left_shoulder", "right_shoulder", "left_hip", "right_hip"),),
    description="Projected coronal/frontal torso tilt relative to image-up in degrees.",
)
_KNEE_FLEXION_DEF = MetricDefinition(
    metric_id="knee_flexion",
    version="1.0",
    unit="degrees",
    required_landmark_sets=(
        ("left_hip", "left_knee", "left_ankle"),
        ("right_hip", "right_knee", "right_ankle"),
    ),
    description="Generic 2D planar knee flexion angle (0 deg straight leg, positive flexed).",
)


def _compute_sagittal_bundle(
    ctx: MetricEvaluationContext,
    _deps: Mapping[str, MetricValue],
) -> MetricValue:
    assert ctx.selected_landmark_set is not None
    ear_k, sh_k, hip_k = ctx.selected_landmark_set
    vals = calculate(
        pixel(ctx.pose[ear_k], ctx.width, ctx.height),
        pixel(ctx.pose[sh_k], ctx.width, ctx.height),
        pixel(ctx.pose[hip_k], ctx.width, ctx.height),
        ctx.facing,
    )
    return MetricValue(
        metric_id=_SAGITTAL_BUNDLE_ID,
        version=_SAGITTAL_BUNDLE_DEF.version,
        unit=_SAGITTAL_BUNDLE_DEF.unit,
        value=vals,
        quality=QualityResult(True),
        landmark_set_used=ctx.selected_landmark_set,
        pose_origin=ctx.pose_origin,
    )


def _extract_sagittal_scalar(defn: MetricDefinition, key: str) -> tuple[
    MetricDefinition,
    object,
]:
    def _compute(
        ctx: MetricEvaluationContext,
        deps: Mapping[str, MetricValue],
    ) -> MetricValue:
        bundle = deps[_SAGITTAL_BUNDLE_ID]
        assert isinstance(bundle.value, dict)
        return MetricValue(
            metric_id=defn.metric_id,
            version=defn.version,
            unit=defn.unit,
            value=float(bundle.value[key]),
            quality=QualityResult(True),
            landmark_set_used=bundle.landmark_set_used,
            pose_origin=ctx.pose_origin,
        )

    return defn, _compute


def _compute_torso_axis_tilt(
    ctx: MetricEvaluationContext,
    _deps: Mapping[str, MetricValue],
) -> MetricValue:
    aligned = torso_axis_alignment(ctx.pose, ctx.width, ctx.height, ctx.confidence)
    if aligned is None:
        return MetricValue(
            metric_id=_TORSO_AXIS_TILT_DEF.metric_id,
            version=_TORSO_AXIS_TILT_DEF.version,
            unit=_TORSO_AXIS_TILT_DEF.unit,
            value=None,
            quality=QualityResult(False, "degenerate_or_unreliable_torso"),
            landmark_set_used=ctx.selected_landmark_set,
            pose_origin=ctx.pose_origin,
        )
    return MetricValue(
        metric_id=_TORSO_AXIS_TILT_DEF.metric_id,
        version=_TORSO_AXIS_TILT_DEF.version,
        unit=_TORSO_AXIS_TILT_DEF.unit,
        value=float(aligned[0]),
        quality=QualityResult(True),
        landmark_set_used=ctx.selected_landmark_set,
        pose_origin=ctx.pose_origin,
    )


def _compute_knee_flexion(
    ctx: MetricEvaluationContext,
    _deps: Mapping[str, MetricValue],
) -> MetricValue:
    assert ctx.selected_landmark_set is not None
    hip_k, knee_k, ankle_k = ctx.selected_landmark_set
    hp = pixel(ctx.pose[hip_k], ctx.width, ctx.height)
    kp = pixel(ctx.pose[knee_k], ctx.width, ctx.height)
    ap = pixel(ctx.pose[ankle_k], ctx.width, ctx.height)
    u = hp - kp
    v = ap - kp
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if not (np.isfinite(u).all() and np.isfinite(v).all()) or nu < 1e-6 or nv < 1e-6:
        return MetricValue(
            metric_id=_KNEE_FLEXION_DEF.metric_id,
            version=_KNEE_FLEXION_DEF.version,
            unit=_KNEE_FLEXION_DEF.unit,
            value=None,
            quality=QualityResult(False, "degenerate_knee_segment"),
            landmark_set_used=ctx.selected_landmark_set,
            pose_origin=ctx.pose_origin,
        )
    cosine = float(np.clip(float(u @ v) / (nu * nv), -1.0, 1.0))
    flexion_deg = max(0.0, min(180.0, 180.0 - math.degrees(math.acos(cosine))))
    return MetricValue(
        metric_id=_KNEE_FLEXION_DEF.metric_id,
        version=_KNEE_FLEXION_DEF.version,
        unit=_KNEE_FLEXION_DEF.unit,
        value=flexion_deg,
        quality=QualityResult(True),
        landmark_set_used=ctx.selected_landmark_set,
        pose_origin=ctx.pose_origin,
    )


def create_default_registry() -> MetricRegistry:
    """Create a fresh ``MetricRegistry`` populated with built-in Core metrics."""
    registry = MetricRegistry()
    registry.register(_SAGITTAL_BUNDLE_DEF, _compute_sagittal_bundle)
    for defn, key in (
        (_HEAD_FORWARD_DEF, "head_forward"),
        (_HEAD_INCLINATION_DEF, "head_inclination"),
        (_TRUNK_INCLINATION_DEF, "trunk_inclination"),
    ):
        d, fn = _extract_sagittal_scalar(defn, key)
        registry.register(d, fn)  # type: ignore[arg-type]
    registry.register(_TORSO_AXIS_TILT_DEF, _compute_torso_axis_tilt)
    registry.register(_KNEE_FLEXION_DEF, _compute_knee_flexion)
    return registry
