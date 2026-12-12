"""Generic robust baseline calibration, interval summaries, and repeatability checks routed to Rust."""

from __future__ import annotations

import math
from collections.abc import Sequence

from movement_core._backend import load_native

from .models import (
    BaselineConfig,
    BaselineEstimate,
    IntervalSummary,
    RepeatabilityResult,
    TimeInterval,
    _require_finite_float,
)

_NATIVE = load_native()


def _validate_monotonic_timestamps(
    samples: Sequence[tuple[float, float | None]],
) -> list[float]:
    timestamps: list[float] = []
    prev_t: float | None = None
    for idx, (ts, _val) in enumerate(samples):
        fts = _require_finite_float(ts, f"samples[{idx}][0]")
        if prev_t is not None and fts <= prev_t:
            raise ValueError("Sample timestamps must be finite and strictly increasing")
        prev_t = fts
        timestamps.append(fts)
    return timestamps


def _coerce_optional_float(val: float | None) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    raw_f = float(val)
    return raw_f if math.isfinite(raw_f) else None


def _require_raw_float_or_none(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a finite float")
    return float(value)


def _prepare_disjoint_intervals(
    intervals: Sequence[TimeInterval],
) -> list[tuple[float, float]]:
    if not intervals:
        raise ValueError("At least one interval is required")
    raw: list[tuple[float, float]] = []
    for iv in intervals:
        if not isinstance(iv, TimeInterval):
            raise TypeError("intervals entries must be TimeInterval instances")
        start = _require_finite_float(iv.start, "TimeInterval.start")
        end = _require_finite_float(iv.end, "TimeInterval.end")
        if start >= end:
            raise ValueError("TimeInterval.start must be strictly less than TimeInterval.end")
        raw.append((start, end))
    ordered = sorted(raw, key=lambda item: item[0])
    for idx in range(1, len(ordered)):
        if ordered[idx - 1][1] > ordered[idx][0]:
            raise ValueError("Example intervals must not overlap")
    return ordered


def _select_samples_in_intervals(
    samples: Sequence[tuple[float, float | None]],
    timestamps: Sequence[float],
    intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float | None]]:
    return [
        (ts, _coerce_optional_float(samples[idx][1]))
        for idx, ts in enumerate(timestamps)
        if any(start <= ts < end for start, end in intervals)
    ]


def estimate_baseline(
    metric_id: str,
    samples: Sequence[tuple[float, float | None]],
    *,
    start_timestamp: float,
    config: BaselineConfig | None = None,
) -> BaselineEstimate:
    """Estimate a robust median + MAD baseline over a finite time window via Rust."""
    if not isinstance(metric_id, str) or not metric_id.strip():
        raise ValueError("metric_id must be a non-empty string")
    cfg = config if config is not None else BaselineConfig()
    if not isinstance(cfg, BaselineConfig):
        raise TypeError("config must be a BaselineConfig or None")
    start = _require_finite_float(start_timestamp, "start_timestamp")
    timestamps = _validate_monotonic_timestamps(samples)
    end = start + float(cfg.window_duration_seconds)
    window: list[tuple[float, float | None]] = [
        (ts, _coerce_optional_float(samples[idx][1]))
        for idx, ts in enumerate(timestamps)
        if start <= ts <= end
    ]
    eff_min_samples = max(0, min(cfg.min_samples, len(window) + 1))
    res = _NATIVE.estimate_baseline_py(
        metric_id,
        window,
        start,
        float(cfg.window_duration_seconds),
        float(cfg.min_valid_duration_seconds),
        eff_min_samples,
        float(cfg.max_gap_seconds),
        None if cfg.max_mad is None else float(cfg.max_mad),
        bool(cfg.angular),
    )
    return BaselineEstimate(
        metric_id=res[0],
        baseline=float(res[1]),
        mad=float(res[2]),
        valid_duration=float(res[3]),
        valid_coverage=float(res[4]),
        sample_count=int(res[5]),
        angular=bool(res[6]),
    )


def summarize_intervals(
    samples: Sequence[tuple[float, float | None]],
    intervals: Sequence[TimeInterval],
    *,
    max_gap_seconds: float,
    lower: float | None = None,
    upper: float | None = None,
    lower_percentile: float = 10.0,
    upper_percentile: float = 90.0,
    min_usable_samples: int = 2,
) -> IntervalSummary:
    """Summarize quantile bounds and reliable coverage across non-overlapping intervals via Rust."""
    max_gap = _require_finite_float(max_gap_seconds, "max_gap_seconds")
    if max_gap <= 0.0:
        raise ValueError("Maximum tracking gap must be finite and positive")
    lo_pct = _require_finite_float(lower_percentile, "lower_percentile")
    hi_pct = _require_finite_float(upper_percentile, "upper_percentile")
    if not (0.0 <= lo_pct < hi_pct <= 100.0):
        raise ValueError("Suggested percentiles must satisfy 0 <= lower < upper <= 100")
    if isinstance(min_usable_samples, bool) or not isinstance(min_usable_samples, int):
        raise TypeError("min_usable_samples must be an int")
    lo = _require_raw_float_or_none(lower, "lower")
    hi = _require_raw_float_or_none(upper, "upper")
    timestamps = _validate_monotonic_timestamps(samples)
    ordered = _prepare_disjoint_intervals(intervals)
    selected = _select_samples_in_intervals(samples, timestamps, ordered)
    eff_min_usable = max(2, min(min_usable_samples, len(selected) + 1))
    res = _NATIVE.summarize_intervals_py(
        selected,
        ordered,
        max_gap,
        lo,
        hi,
        lo_pct,
        hi_pct,
        eff_min_usable,
    )
    return IntervalSummary(
        median=float(res[0]),
        lower_quantile=float(res[1]),
        upper_quantile=float(res[2]),
        lower=float(res[3]),
        upper=float(res[4]),
        valid_duration=float(res[5]),
        selected_duration=float(res[6]),
        sample_count=int(res[7]),
        inside_fraction=float(res[8]),
        minimum_time=float(res[9]),
        maximum_time=float(res[10]),
    )


def check_repeatability(
    samples: Sequence[tuple[float, float | None]],
    holds: Sequence[TimeInterval],
    *,
    max_gap_seconds: float,
    min_hold_valid_duration: float = 0.5,
    min_hold_valid_fraction: float = 0.6,
) -> RepeatabilityResult:
    """Verify repeated change and return exceed within-hold variation across 4 holds via Rust."""
    if len(holds) != 4:
        return RepeatabilityResult(
            False, "Capture neutral, change, return, and a fresh repetition"
        )
    min_dur = _require_finite_float(min_hold_valid_duration, "min_hold_valid_duration")
    min_frac = _require_finite_float(min_hold_valid_fraction, "min_hold_valid_fraction")
    if isinstance(max_gap_seconds, bool) or not isinstance(max_gap_seconds, int | float):
        raise TypeError("max_gap_seconds must be a finite float")
    for iv in holds:
        if not isinstance(iv, TimeInterval):
            raise TypeError("holds entries must be TimeInterval instances")
    try:
        timestamps = _validate_monotonic_timestamps(samples)
        ivs = [
            (
                _require_finite_float(iv.start, "TimeInterval.start"),
                _require_finite_float(iv.end, "TimeInterval.end"),
            )
            for iv in holds
        ]
        selected = _select_samples_in_intervals(samples, timestamps, ivs)
        passed, reason, medians, noise = _NATIVE.check_repeatability_py(
            selected,
            ivs,
            float(max_gap_seconds),
            min_dur,
            min_frac,
        )
    except ValueError as error:
        return RepeatabilityResult(False, str(error))
    return RepeatabilityResult(
        passed=bool(passed),
        reason=str(reason),
        medians=tuple(float(m) for m in medians),
        noise=None if noise is None else float(noise),
    )
