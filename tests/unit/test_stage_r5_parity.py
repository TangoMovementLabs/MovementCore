"""Stage R5 native Rust temporal and calibration parity and boundary tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from movement_core import (
    BaselineConfig,
    TemporalConfig,
    TemporalEvaluator,
    TemporalThreshold,
    TimeInterval,
    check_repeatability,
    estimate_baseline,
    exponential_smooth_step,
    smooth_series_batch,
    smooth_series_causal,
    summarize_intervals,
    wrapped,
)
from movement_core._backend import load_native


def test_stage_r5_native_temporal_backing_and_1e12_smoothing_parity() -> None:
    native = load_native()
    ev = TemporalEvaluator("head_forward")
    assert isinstance(ev._native, native.NativeTemporalEvaluator)

    # Empty series returns empty list.
    assert smooth_series_causal([]) == []
    assert smooth_series_batch([]) == []

    # Angular smoothing parity across +/-180 deg seam.
    samples: list[tuple[float, float | None]] = [
        (0.0, 178.0),
        (0.1, -179.0),
        (0.2, float("nan")),
        (0.3, True),
        (0.4, -175.0),
        (0.55, -172.0),
        (1.2, 10.0),  # gap > 0.5 resets segment
    ]
    causal = smooth_series_causal(samples, smoothing_seconds=0.2, max_gap_seconds=0.5, angular=True)
    batch = smooth_series_batch(samples, smoothing_seconds=0.2, max_gap_seconds=0.5, angular=True)

    # Reference calculation for segment 0 ([0.0, 0.1]):
    alpha = 1.0 - math.exp(-0.1 / 0.2)
    ref_t1 = 178.0 + alpha * float(wrapped(-179.0 - 178.0))
    assert causal[0] == pytest.approx(178.0, abs=1e-12)
    assert causal[1] == pytest.approx(ref_t1, abs=1e-12)
    assert causal[2] is None and causal[3] is None
    assert causal[4] == pytest.approx(-175.0, abs=1e-12)
    assert causal[6] == pytest.approx(10.0, abs=1e-12)
    assert batch[0] == pytest.approx(
        ref_t1 + alpha * float(wrapped(178.0 - ref_t1)), abs=1e-12
    )
    assert batch[2] is None and batch[3] is None


def test_stage_r5_temporal_evaluator_eviction_atomic_reject_and_isolation() -> None:
    cfg = TemporalConfig(
        smoothing_seconds=0.05,
        max_gap_seconds=0.5,
        entry_duration_seconds=0.0,
        clear_duration_seconds=0.0,
        max_events=2,
    )
    ev1 = TemporalEvaluator("m", baseline=0.0, config=cfg, threshold=TemporalThreshold(1.0, 0.5))
    ev2 = TemporalEvaluator("m", baseline=0.0, config=cfg, threshold=TemporalThreshold(1.0, 0.5))

    # Create 3 distinct events -> bounded deque retains latest 2 events.
    for idx, t_start in enumerate((0.0, 1.0, 2.0)):
        ev1.update(t_start, 2.0)
        assert ev1.active_event is not None
        ev1.update(t_start + 0.1, 2.5 + idx)  # updates peak_deviation on active_event and deque
        assert ev1.active_event is not None
        assert ev1.active_event.peak_deviation == pytest.approx(ev1.events[-1].peak_deviation)
        ev1.update(t_start + 0.2, 0.0)
        ev1.update(t_start + 0.3, 0.0)
        assert ev1.active_event is None

    assert len(ev1.events) == 2
    assert ev1.events[0].start_timestamp == pytest.approx(1.0)
    assert ev1.events[1].start_timestamp == pytest.approx(2.0)
    assert ev2.events == () and ev2.smoothed is None  # strictly session-isolated

    # Atomic rejection on non-increasing timestamp preserves smoothed and last_timestamp.
    prev_smoothed = ev1.smoothed
    prev_ts = ev1.last_timestamp
    with pytest.raises(ValueError, match="strictly increasing"):
        ev1.update(2.2, 5.0)
    assert ev1.smoothed == prev_smoothed
    assert ev1.last_timestamp == prev_ts

    # Huge max_events does not preallocate or OverflowError.
    huge_ev = TemporalEvaluator("m", config=TemporalConfig(max_events=10**30))
    assert huge_ev.update(0.0, 1.0).smoothed == 1.0


def test_stage_r5_calibration_numpy_quantile_parity_and_boundaries() -> None:
    # Odd and even counts + non-integer quantiles compared directly against NumPy.
    samples: list[tuple[float, float | None]] = [
        (0.0, 10.0),
        (0.1, 4.0),
        (0.2, 7.0),
        (0.3, 4.0),  # tie for minimum (should pick t=0.1)
        (0.4, 22.0),
        (0.5, 22.0),  # tie for maximum (should pick t=0.4)
        (0.6, float("nan")),
        (0.7, 13.0),
    ]
    iv = [TimeInterval(0.0, 0.8)]
    summary = summarize_intervals(
        samples,
        iv,
        max_gap_seconds=0.5,
        lower_percentile=15.0,
        upper_percentile=82.5,
        min_usable_samples=-5,  # negative clamps cleanly to 2
    )
    arr = np.array([10.0, 4.0, 7.0, 4.0, 22.0, 22.0, 13.0], dtype=float)
    q15, q50, q825 = np.quantile(arr, [0.15, 0.5, 0.825])
    assert summary.lower_quantile == pytest.approx(float(q15), abs=1e-12)
    assert summary.median == pytest.approx(float(q50), abs=1e-12)
    assert summary.upper_quantile == pytest.approx(float(q825), abs=1e-12)
    assert summary.minimum_time == pytest.approx(0.1, abs=1e-12)
    assert summary.maximum_time == pytest.approx(0.4, abs=1e-12)
    assert summary.sample_count == 7

    # Huge min_usable_samples and min_samples avoid OverflowError and raise clean ValueError.
    with pytest.raises(ValueError, match="Not enough reliable samples"):
        summarize_intervals(samples, iv, max_gap_seconds=0.5, min_usable_samples=10**40)
    with pytest.raises(ValueError, match="Calibration rejected for m"):
        estimate_baseline(
            "m",
            samples,
            start_timestamp=0.0,
            config=BaselineConfig(min_samples=10**40),
        )

    # Repeatability catches ValueError from bad max_gap_seconds into RepeatabilityResult(False, ...).
    holds = [
        TimeInterval(0.0, 0.2),
        TimeInterval(0.2, 0.4),
        TimeInterval(0.4, 0.6),
        TimeInterval(0.6, 0.8),
    ]
    nan_gap = check_repeatability(samples, holds, max_gap_seconds=float("nan"))
    assert nan_gap.passed is False
    assert "max_gap_seconds must be finite" in nan_gap.reason
    with pytest.raises(TypeError, match="max_gap_seconds"):
        check_repeatability(samples, holds, max_gap_seconds=True)

    # Exact float parity check on exponential_smooth_step edge input.
    assert exponential_smooth_step(None, 5.0, 0.1, 0.2) == 5.0
