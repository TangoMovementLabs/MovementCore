"""Data contracts and errors for configurable metric definitions and deterministic execution."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from movement_core.contracts import (
    VALID_COORDINATE_SYSTEMS,
    VALID_POSE_ORIGINS,
    CoordinateSystem,
    Landmark,
    PoseOrigin,
    QualityResult,
)


class MetricRegistryError(ValueError):
    """Base error raised for metric registry or execution-plan failures."""


class UnknownMetricError(MetricRegistryError):
    """Raised when a requested metric or transitive dependency is not registered."""


class MetricDependencyCycleError(MetricRegistryError):
    """Raised when metric definitions form a dependency cycle."""


def _require_nonempty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_finite_nonneg(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{field_name} must be a finite number")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0.0")
    return fval


@dataclass(frozen=True)
class MetricValidityPolicy:
    """Per-metric quality gating policy for landmark reliability and epistemic origin."""

    confidence: float = 0.5
    allow_propagated: bool = False
    min_torso_pixels: float = 0.0

    def __post_init__(self) -> None:
        conf = _require_finite_nonneg(self.confidence, "MetricValidityPolicy.confidence")
        if conf > 1.0:
            raise ValueError("MetricValidityPolicy.confidence must be <= 1.0")
        if not isinstance(self.allow_propagated, bool):
            raise TypeError("MetricValidityPolicy.allow_propagated must be bool")
        _require_finite_nonneg(self.min_torso_pixels, "MetricValidityPolicy.min_torso_pixels")


@dataclass(frozen=True)
class MetricDefinition:
    """Declarative metadata and dependency specification for one registered metric."""

    metric_id: str
    version: str
    unit: str
    coordinate_system: CoordinateSystem = "image_normalized"
    required_landmark_sets: tuple[tuple[str, ...], ...] = ()
    dependencies: tuple[str, ...] = ()
    intermediate: bool = False
    description: str = ""
    validity_policy: MetricValidityPolicy = field(default_factory=MetricValidityPolicy)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.metric_id, "MetricDefinition.metric_id")
        _require_nonempty_str(self.version, "MetricDefinition.version")
        _require_nonempty_str(self.unit, "MetricDefinition.unit")
        if self.coordinate_system not in VALID_COORDINATE_SYSTEMS:
            raise ValueError(
                f"MetricDefinition.coordinate_system must be one of {sorted(VALID_COORDINATE_SYSTEMS)}"
            )
        if not isinstance(self.intermediate, bool):
            raise TypeError("MetricDefinition.intermediate must be bool")
        if not isinstance(self.description, str):
            raise TypeError("MetricDefinition.description must be str")
        if not isinstance(self.validity_policy, MetricValidityPolicy):
            raise TypeError("MetricDefinition.validity_policy must be MetricValidityPolicy")
        for idx, lset in enumerate(self.required_landmark_sets):
            if not isinstance(lset, tuple) or not lset:
                raise ValueError(
                    f"MetricDefinition.required_landmark_sets[{idx}] must be a non-empty tuple"
                )
            for lm_name in lset:
                _require_nonempty_str(lm_name, "MetricDefinition landmark name")
        for dep in self.dependencies:
            _require_nonempty_str(dep, "MetricDefinition dependency")
        if self.metric_id in self.dependencies:
            raise MetricDependencyCycleError(
                f"Metric dependency cycle detected: {self.metric_id} -> {self.metric_id}"
            )


@dataclass(frozen=True)
class MetricValue:
    """Calculated metric output or explicit unavailability record."""

    metric_id: str
    version: str
    unit: str
    value: Any | None
    quality: QualityResult
    landmark_set_used: tuple[str, ...] | None = None
    pose_origin: PoseOrigin = "detected"

    def __post_init__(self) -> None:
        _require_nonempty_str(self.metric_id, "MetricValue.metric_id")
        _require_nonempty_str(self.version, "MetricValue.version")
        _require_nonempty_str(self.unit, "MetricValue.unit")
        if not isinstance(self.quality, QualityResult):
            raise TypeError("MetricValue.quality must be QualityResult")
        if self.pose_origin not in VALID_POSE_ORIGINS:
            raise ValueError(
                f"MetricValue.pose_origin must be one of {sorted(VALID_POSE_ORIGINS)}"
            )


@dataclass(frozen=True)
class MetricEvaluationContext:
    """Immutable per-execution inputs passed to metric compute callables."""

    pose: Mapping[str, Landmark]
    width: int
    height: int
    facing: Literal["right", "left"] = "right"
    confidence: float = 0.5
    pose_origin: PoseOrigin = "detected"
    world_pose: Mapping[str, Landmark] | None = None
    coordinate_system: CoordinateSystem = "image_normalized"
    params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    selected_landmark_set: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.pose, MappingProxyType):
            object.__setattr__(self, "pose", MappingProxyType(dict(self.pose)))
        if self.world_pose is not None and not isinstance(self.world_pose, MappingProxyType):
            object.__setattr__(self, "world_pose", MappingProxyType(dict(self.world_pose)))
        if not isinstance(self.params, MappingProxyType):
            object.__setattr__(self, "params", MappingProxyType(dict(self.params)))


@dataclass(frozen=True)
class MetricExecutionConfig:
    """Host-supplied configuration selecting metrics and evaluation policies."""

    requested_metrics: tuple[str, ...]
    confidence: float = 0.5
    facing: Literal["right", "left"] = "right"
    allow_propagated: bool = False
    include_intermediates: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.requested_metrics, tuple) or not self.requested_metrics:
            raise MetricRegistryError(
                "MetricExecutionConfig.requested_metrics must be a non-empty tuple"
            )
        for mid in self.requested_metrics:
            _require_nonempty_str(mid, "MetricExecutionConfig.requested_metrics entry")
        conf = _require_finite_nonneg(self.confidence, "MetricExecutionConfig.confidence")
        if conf > 1.0:
            raise ValueError("MetricExecutionConfig.confidence must be <= 1.0")
        if self.facing not in ("right", "left"):
            raise ValueError("MetricExecutionConfig.facing must be 'right' or 'left'")
        if not isinstance(self.allow_propagated, bool):
            raise TypeError("MetricExecutionConfig.allow_propagated must be bool")
        if not isinstance(self.include_intermediates, bool):
            raise TypeError("MetricExecutionConfig.include_intermediates must be bool")


@dataclass(frozen=True)
class MetricExecutionPlan:
    """Resolved topological execution plan restricted to requested metrics and dependencies."""

    requested_metrics: tuple[str, ...]
    execution_order: tuple[str, ...]
    required_intermediates: tuple[str, ...]


@dataclass(frozen=True)
class MetricExecutionResult:
    """Deterministic outputs and per-node execution counts for an evaluation run."""

    plan: MetricExecutionPlan
    results: dict[str, MetricValue]
    execution_counts: dict[str, int]
