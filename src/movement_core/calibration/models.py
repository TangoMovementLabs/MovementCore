"""Typed data contracts for generic baseline calibration and passage statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _require_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a finite float")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite")
    return fval


@dataclass(frozen=True)
class TimeInterval:
    """Half-open ``[start, end)`` timestamp interval used for passage summaries."""

    start: float
    end: float

    def __post_init__(self) -> None:
        start = _require_finite_float(self.start, "TimeInterval.start")
        end = _require_finite_float(self.end, "TimeInterval.end")
        if start >= end:
            raise ValueError("TimeInterval.start must be strictly less than TimeInterval.end")

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class BaselineConfig:
    """Parameters governing baseline calibration windowing, gap handling, and stability."""

    window_duration_seconds: float = 3.0
    min_valid_duration_seconds: float = 2.0
    min_samples: int = 10
    max_gap_seconds: float = 0.5
    max_mad: float | None = None
    angular: bool = False

    def __post_init__(self) -> None:
        win = _require_finite_float(
            self.window_duration_seconds, "BaselineConfig.window_duration_seconds"
        )
        min_dur = _require_finite_float(
            self.min_valid_duration_seconds, "BaselineConfig.min_valid_duration_seconds"
        )
        max_gap = _require_finite_float(self.max_gap_seconds, "BaselineConfig.max_gap_seconds")
        if win <= 0.0:
            raise ValueError("BaselineConfig.window_duration_seconds must be > 0")
        if min_dur < 0.0:
            raise ValueError("BaselineConfig.min_valid_duration_seconds must be >= 0")
        if max_gap <= 0.0:
            raise ValueError("BaselineConfig.max_gap_seconds must be > 0")
        if (
            isinstance(self.min_samples, bool)
            or not isinstance(self.min_samples, int)
            or self.min_samples < 1
        ):
            raise ValueError("BaselineConfig.min_samples must be an int >= 1")
        if self.max_mad is not None:
            mad = _require_finite_float(self.max_mad, "BaselineConfig.max_mad")
            if mad < 0.0:
                raise ValueError("BaselineConfig.max_mad must be >= 0")


@dataclass(frozen=True)
class BaselineEstimate:
    """Estimated robust median baseline, MAD dispersion, and valid coverage statistics."""

    metric_id: str
    baseline: float
    mad: float
    valid_duration: float
    valid_coverage: float
    sample_count: int
    angular: bool


@dataclass(frozen=True)
class IntervalSummary:
    """Distribution and continuous-duration summary over one or more ``TimeInterval``s."""

    median: float
    lower_quantile: float
    upper_quantile: float
    lower: float
    upper: float
    valid_duration: float
    selected_duration: float
    sample_count: int
    inside_fraction: float
    minimum_time: float
    maximum_time: float


@dataclass(frozen=True)
class RepeatabilityResult:
    """Outcome of the four-hold repeatability check."""

    passed: bool
    reason: str
    medians: tuple[float, ...] = ()
    noise: float | None = None
