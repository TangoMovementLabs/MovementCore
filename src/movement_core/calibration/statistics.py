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


def _coerce_samples(
    samples: Sequence[tuple[float, float | None]],
    *,
    strict_finite_timestamps: bool = True,
) -> list[tuple[float, float | None]]:
    out: list[tuple[float, float | None]] = []
    for idx, (ts, val) in enumerate(samples):
        if strict_finite_timestamps:
            fts = _require_finite_float(ts, f"samples[{idx}][0]")
        elif isinstance(ts, bool) or not isinstance(ts, int | float):
            raise TypeError(f"samples[{idx}][0] must be a finite float")
        else:
            fts = float(ts)
        if val is None or isinstance(val, bool):
            fval = None
        else:
            raw_f = float(val)
            fval = raw_f if math.isfinite(raw_f) else None
        out.append((fts, fval))
    return out


def _coerce_intervals(intervals: Sequence[TimeInterval]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for iv in intervals:
        if not isinstance(iv, TimeInterval):
            raise TypeError("intervals entries must be TimeInterval instances")
        out.append((float(iv.start), float(iv.end)))
    return out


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
    clean = _coerce_samples(samples)
    eff_min_samples = min(cfg.min_samples, len(clean) + 1)
    res = _NATIVE.estimate_baseline_py(
        metric_id,
        clean,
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
    lo_pct = _require_finite_float(lower_percentile, "lower_percentile")
    hi_pct = _require_finite_float(upper_percentile, "upper_percentile")
    if isinstance(min_usable_samples, bool) or not isinstance(min_usable_samples, int):
        raise TypeError("min_usable_samples must be an int")
    clean = _coerce_samples(samples)
    ivs = _coerce_intervals(intervals)
    eff_min_usable = min(min_usable_samples, len(clean) + 1)
    lo = None if lower is None else _require_finite_float(lower, "lower")
    hi = None if upper is None else _require_finite_float(upper, "upper")
    res = _NATIVE.summarize_intervals_py(
        clean,
        ivs,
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
    clean = _coerce_samples(samples, strict_finite_timestamps=False)
    ivs = _coerce_intervals(holds)
    passed, reason, medians, noise = _NATIVE.check_repeatability_py(
        clean,
        ivs,
        float(max_gap_seconds),
        min_dur,
        min_frac,
    )
    return RepeatabilityResult(
        passed=bool(passed),
        reason=str(reason),
        medians=tuple(float(m) for m in medians),
        noise=None if noise is None else float(noise),
    )
