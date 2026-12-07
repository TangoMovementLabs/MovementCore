"""Generic robust baseline calibration, interval summaries, and repeatability checks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np

from movement_core.geometry import wrapped

from .models import (
    BaselineConfig,
    BaselineEstimate,
    IntervalSummary,
    RepeatabilityResult,
    TimeInterval,
    _require_finite_float,
)


def _validate_monotonic_samples(samples: Sequence[tuple[float, float | None]]) -> None:
    prev_t: float | None = None
    for idx, (ts, _val) in enumerate(samples):
        fts = _require_finite_float(ts, f"samples[{idx}][0]")
        if prev_t is not None and fts <= prev_t:
            raise ValueError("Sample timestamps must be finite and strictly increasing")
        prev_t = fts


def estimate_baseline(
    metric_id: str,
    samples: Sequence[tuple[float, float | None]],
    *,
    start_timestamp: float,
    config: BaselineConfig | None = None,
) -> BaselineEstimate:
    """Estimate a robust median + MAD baseline over a finite time window."""
    if not isinstance(metric_id, str) or not metric_id.strip():
        raise ValueError("metric_id must be a non-empty string")
    cfg = config if config is not None else BaselineConfig()
    start = _require_finite_float(start_timestamp, "start_timestamp")
    _validate_monotonic_samples(samples)

    end = start + cfg.window_duration_seconds
    window = [(float(ts), val) for ts, val in samples if start <= float(ts) <= end]
    valid = [
        (ts, float(val))
        for ts, val in window
        if val is not None and not isinstance(val, bool) and math.isfinite(float(val))
    ]
    duration = sum(
        b[0] - a[0]
        for a, b in pairwise(window)
        if a[1] is not None
        and b[1] is not None
        and not isinstance(a[1], bool)
        and not isinstance(b[1], bool)
        and math.isfinite(float(a[1]))
        and math.isfinite(float(b[1]))
        and 0.0 < b[0] - a[0] <= cfg.max_gap_seconds
    )
    if len(valid) < cfg.min_samples or duration + 1e-8 < cfg.min_valid_duration_seconds:
        raise ValueError(
            f"Calibration rejected for {metric_id}: {duration:.2f}s valid, {len(valid)} samples; "
            f"need {cfg.min_valid_duration_seconds}s and {cfg.min_samples}"
        )

    values = np.array([val for _, val in valid], dtype=float)
    if cfg.angular:
        anchor = float(values[0])
        values = np.array([anchor + wrapped(float(x) - anchor) for x in values], dtype=float)
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    baseline = wrapped(med) if cfg.angular else med
    if cfg.max_mad is not None and mad > cfg.max_mad:
        raise ValueError(f"Calibration rejected: unstable {metric_id} (MAD {mad:.3f})")

    return BaselineEstimate(
        metric_id=metric_id,
        baseline=baseline,
        mad=mad,
        valid_duration=duration,
        valid_coverage=duration / cfg.window_duration_seconds,
        sample_count=len(valid),
        angular=cfg.angular,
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
    """Summarize quantile bounds and reliable coverage across non-overlapping intervals."""
    max_gap = _require_finite_float(max_gap_seconds, "max_gap_seconds")
    if max_gap <= 0.0:
        raise ValueError("Maximum tracking gap must be finite and positive")
    lo_pct = _require_finite_float(lower_percentile, "lower_percentile")
    hi_pct = _require_finite_float(upper_percentile, "upper_percentile")
    if not (0.0 <= lo_pct < hi_pct <= 100.0):
        raise ValueError("Suggested percentiles must satisfy 0 <= lower < upper <= 100")
    if isinstance(min_usable_samples, bool) or not isinstance(min_usable_samples, int):
        raise TypeError("min_usable_samples must be an int")
    _validate_monotonic_samples(samples)
    if not intervals:
        raise ValueError("At least one interval is required")

    ordered = sorted(intervals, key=lambda interval: interval.start)
    if any(left.end > right.start for left, right in pairwise(ordered)):
        raise ValueError("Example intervals must not overlap")

    selected = [
        (float(ts), val)
        for ts, val in samples
        if any(interval.start <= float(ts) < interval.end for interval in ordered)
    ]
    valid = [
        (ts, float(val))
        for ts, val in selected
        if val is not None and not isinstance(val, bool) and math.isfinite(float(val))
    ]
    if len(valid) < max(2, min_usable_samples):
        raise ValueError("Not enough reliable samples; choose another passage or skip this metric")

    raw_values = [val for _, val in valid]
    p_lo, median, p_hi = map(
        float, np.quantile(raw_values, [lo_pct / 100.0, 0.5, hi_pct / 100.0])
    )
    lo = p_lo if lower is None else _require_finite_float(lower, "lower")
    hi = p_hi if upper is None else _require_finite_float(upper, "upper")
    if lo > hi:
        raise ValueError("Acceptable range must have finite, ordered limits")

    duration = sum(
        b[0] - a[0]
        for a, b in pairwise(selected)
        if a[1] is not None
        and b[1] is not None
        and not isinstance(a[1], bool)
        and not isinstance(b[1], bool)
        and math.isfinite(float(a[1]))
        and math.isfinite(float(b[1]))
        and 0.0 < b[0] - a[0] <= max_gap
        and any(interval.start <= a[0] <= b[0] < interval.end for interval in ordered)
    )
    if duration <= 0.0:
        raise ValueError("No continuous reliable footage; select a longer stable passage")

    selected_duration = sum(interval.duration for interval in ordered)
    return IntervalSummary(
        median=median,
        lower_quantile=p_lo,
        upper_quantile=p_hi,
        lower=lo,
        upper=hi,
        valid_duration=duration,
        selected_duration=selected_duration,
        sample_count=len(valid),
        inside_fraction=sum(lo <= value <= hi for value in raw_values) / len(raw_values),
        minimum_time=min(valid, key=lambda item: item[1])[0],
        maximum_time=max(valid, key=lambda item: item[1])[0],
    )


def check_repeatability(
    samples: Sequence[tuple[float, float | None]],
    holds: Sequence[TimeInterval],
    *,
    max_gap_seconds: float,
    min_hold_valid_duration: float = 0.5,
    min_hold_valid_fraction: float = 0.6,
) -> RepeatabilityResult:
    """Verify repeated change and return exceed within-hold variation across 4 holds."""
    if len(holds) != 4:
        return RepeatabilityResult(
            False, "Capture neutral, change, return, and a fresh repetition"
        )
    min_dur = _require_finite_float(min_hold_valid_duration, "min_hold_valid_duration")
    min_frac = _require_finite_float(min_hold_valid_fraction, "min_hold_valid_fraction")
    try:
        stats = [summarize_intervals(samples, [hold], max_gap_seconds=max_gap_seconds) for hold in holds]
    except ValueError as error:
        return RepeatabilityResult(False, str(error))

    medians = tuple(item.median for item in stats)
    if any(
        item.valid_duration < min_dur
        or (item.valid_duration / item.selected_duration) < min_frac
        for item in stats
    ):
        return RepeatabilityResult(
            False,
            "Too little reliable footage in a hold; adjust framing, then retry or skip",
            medians=medians,
        )

    noise = max(item.upper_quantile - item.lower_quantile for item in stats)
    change = medians[1] - medians[0]
    repeated = medians[3] - medians[2]
    if min(abs(change), abs(repeated)) <= max(2.0 * noise, 1e-6) or change * repeated <= 0.0:
        return RepeatabilityResult(
            False,
            "Changes were not distinguishable from hold variation; adjust framing and retry",
            medians=medians,
            noise=noise,
        )
    if abs(medians[2] - medians[0]) > max(noise * 2.0, abs(change) * 0.25, 1e-6):
        return RepeatabilityResult(
            False,
            "Return to neutral did not match the first hold; retry or skip this metric",
            medians=medians,
            noise=noise,
        )
    return RepeatabilityResult(
        True,
        "Repeated change and return distinguished from within-hold variation",
        medians=medians,
        noise=noise,
    )
