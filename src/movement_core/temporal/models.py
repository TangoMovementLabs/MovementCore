"""Data models and configuration contracts for timestamp-driven temporal processing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

TemporalState = Literal["UNKNOWN", "WITHIN_REFERENCE", "PENDING", "DEVIATION"]
TemporalSemantics = Literal["causal", "batch"]


def _require_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a finite float")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite")
    return fval


@dataclass(frozen=True)
class TemporalThreshold:
    """Entry and hysteresis clear thresholds for scalar/angular metric deviations."""

    entry: float
    clear: float

    def __post_init__(self) -> None:
        entry = _require_finite_float(self.entry, "TemporalThreshold.entry")
        clear = _require_finite_float(self.clear, "TemporalThreshold.clear")
        if clear < 0.0:
            raise ValueError("TemporalThreshold.clear must be >= 0")
        if entry < clear:
            raise ValueError("TemporalThreshold.entry must be >= clear")


@dataclass(frozen=True)
class TemporalConfig:
    """Configuration for timestamp-driven exponential smoothing and event hysteresis."""

    smoothing_seconds: float = 0.25
    max_gap_seconds: float = 0.5
    entry_duration_seconds: float = 0.7
    clear_duration_seconds: float = 0.5
    max_events: int | None = 1000

    def __post_init__(self) -> None:
        smoothing = _require_finite_float(
            self.smoothing_seconds, "TemporalConfig.smoothing_seconds"
        )
        max_gap = _require_finite_float(self.max_gap_seconds, "TemporalConfig.max_gap_seconds")
        entry_dur = _require_finite_float(
            self.entry_duration_seconds, "TemporalConfig.entry_duration_seconds"
        )
        clear_dur = _require_finite_float(
            self.clear_duration_seconds, "TemporalConfig.clear_duration_seconds"
        )
        if smoothing <= 0.0:
            raise ValueError("TemporalConfig.smoothing_seconds must be > 0")
        if max_gap <= 0.0:
            raise ValueError("TemporalConfig.max_gap_seconds must be > 0")
        if entry_dur < 0.0:
            raise ValueError("TemporalConfig.entry_duration_seconds must be >= 0")
        if clear_dur < 0.0:
            raise ValueError("TemporalConfig.clear_duration_seconds must be >= 0")
        if self.max_events is not None and (
            isinstance(self.max_events, bool)
            or not isinstance(self.max_events, int)
            or self.max_events < 1
        ):
            raise ValueError("TemporalConfig.max_events must be an int >= 1 or None")


@dataclass(frozen=True)
class TemporalEvent:
    """Recorded sustained deviation interval produced by a ``TemporalEvaluator``."""

    metric_id: str
    start_timestamp: float
    confirmed_timestamp: float
    peak_deviation: float
    end_timestamp: float | None = None
    end_reason: str | None = None


@dataclass(frozen=True)
class TemporalSample:
    """Per-frame output produced by causal temporal smoothing and state evaluation."""

    timestamp: float
    metric_id: str
    raw: float | None
    smoothed: float | None
    delta: float | None
    state: TemporalState
    semantics: TemporalSemantics = "causal"
    gap_reset: bool = False
