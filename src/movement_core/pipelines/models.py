"""Configuration and output contracts for unified Stage 9A analysis pipelines."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from movement_core.contracts import (
    VALID_EXTERNAL_TRACK_ID_POLICIES,
    ExternalTrackIdPolicy,
    IdentityRecord,
    PoseOrigin,
)
from movement_core.metrics import BUILTIN_METRIC_IDS, MetricExecutionConfig, MetricExecutionResult
from movement_core.temporal import TemporalConfig, TemporalSample, TemporalThreshold
from movement_core.tracking import TrackingConfig


def _validate_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a finite float")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite")
    return fval


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an int >= 1")
    return value


@dataclass(frozen=True)
class PipelineConfig:
    """Session-scoped pipeline configuration uniting tracking, metrics, and temporal analysis."""

    session_id: str = "session"
    metric_config: MetricExecutionConfig = field(
        default_factory=lambda: MetricExecutionConfig(requested_metrics=BUILTIN_METRIC_IDS)
    )
    tracking_config: TrackingConfig | None = None
    tracking_policy: ExternalTrackIdPolicy = "validate_and_preserve"
    temporal_configs: Mapping[str, TemporalConfig] = field(default_factory=dict)
    temporal_thresholds: Mapping[str, TemporalThreshold] = field(default_factory=dict)
    temporal_bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    temporal_baselines: Mapping[str, float] = field(default_factory=dict)
    angular_metrics: frozenset[str] = frozenset(
        {"head_inclination", "trunk_inclination", "torso_axis_tilt", "knee_flexion"}
    )
    signed_positive_metrics: frozenset[str] = frozenset({"head_forward"})
    max_history: int = 256
    max_track_evaluators: int = 32
    owns_provider: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("PipelineConfig.session_id must be a non-empty string")
        if not isinstance(self.metric_config, MetricExecutionConfig):
            raise TypeError("PipelineConfig.metric_config must be a MetricExecutionConfig")
        if self.tracking_config is not None and not isinstance(
            self.tracking_config, TrackingConfig
        ):
            raise TypeError("PipelineConfig.tracking_config must be a TrackingConfig or None")
        if self.tracking_policy not in VALID_EXTERNAL_TRACK_ID_POLICIES:
            raise ValueError(
                f"PipelineConfig.tracking_policy must be one of "
                f"{sorted(VALID_EXTERNAL_TRACK_ID_POLICIES)}"
            )
        _validate_positive_int(self.max_history, "PipelineConfig.max_history")
        _validate_positive_int(
            self.max_track_evaluators, "PipelineConfig.max_track_evaluators"
        )
        if not isinstance(self.owns_provider, bool):
            raise TypeError("PipelineConfig.owns_provider must be a bool")

        copied_configs: dict[str, TemporalConfig] = {}
        for mid, cfg in self.temporal_configs.items():
            if not isinstance(cfg, TemporalConfig):
                raise TypeError(f"temporal_configs[{mid!r}] must be TemporalConfig")
            copied_configs[str(mid)] = cfg

        copied_thresholds: dict[str, TemporalThreshold] = {}
        for mid, thresh in self.temporal_thresholds.items():
            if not isinstance(thresh, TemporalThreshold):
                raise TypeError(f"temporal_thresholds[{mid!r}] must be TemporalThreshold")
            copied_thresholds[str(mid)] = thresh

        copied_bounds: dict[str, tuple[float, float]] = {}
        for mid, lim in self.temporal_bounds.items():
            if len(lim) != 2:
                raise ValueError(f"temporal_bounds[{mid!r}] must be (lower, upper)")
            lo = _validate_finite_float(lim[0], f"temporal_bounds[{mid!r}][0]")
            hi = _validate_finite_float(lim[1], f"temporal_bounds[{mid!r}][1]")
            if lo > hi:
                raise ValueError(f"temporal_bounds[{mid!r}] must be ordered")
            copied_bounds[str(mid)] = (lo, hi)

        copied_baselines: dict[str, float] = {
            str(mid): _validate_finite_float(val, f"temporal_baselines[{mid!r}]")
            for mid, val in self.temporal_baselines.items()
        }

        object.__setattr__(self, "temporal_configs", MappingProxyType(copied_configs))
        object.__setattr__(self, "temporal_thresholds", MappingProxyType(copied_thresholds))
        object.__setattr__(self, "temporal_bounds", MappingProxyType(copied_bounds))
        object.__setattr__(self, "temporal_baselines", MappingProxyType(copied_baselines))
        object.__setattr__(self, "angular_metrics", frozenset(self.angular_metrics))
        object.__setattr__(
            self, "signed_positive_metrics", frozenset(self.signed_positive_metrics)
        )


@dataclass(frozen=True)
class TrackAnalysisResult:
    """Metric and temporal output for a single person/track within one frame."""

    track_id: str | None
    slot: str | None
    identity: IdentityRecord
    pose_origin: PoseOrigin
    metrics: MetricExecutionResult
    temporal: Mapping[str, TemporalSample]
    display_only: bool


@dataclass(frozen=True)
class FrameAnalysisResult:
    """Per-frame session output across tracks, lost track IDs, and cancellation status."""

    session_id: str
    frame_index: int
    timestamp: float
    width: int
    height: int
    tracks: tuple[TrackAnalysisResult, ...]
    lost_track_ids: tuple[str, ...] = ()
    cancelled: bool = False
    error: str | None = None
