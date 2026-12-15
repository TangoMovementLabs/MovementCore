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


def test_stage_r5_calibration_qa_regressions() -> None:
    # P1-01: extreme finite floats avoid subtraction/addition overflow to NaN/inf.
    extreme_cfg = BaselineConfig(
        window_duration_seconds=1.0,
        min_valid_duration_seconds=0.4,
        min_samples=2,
        max_gap_seconds=0.6,
        max_mad=None,
    )
    opp_est = estimate_baseline(
        "extreme",
        [(0.0, -1e308), (0.5, 1e308)],
        start_timestamp=0.0,
        config=extreme_cfg,
    )
    assert opp_est.baseline == 0.0
    assert opp_est.mad == 1e308

    same_est = estimate_baseline(
        "same_extreme",
        [(0.0, 1e308), (0.5, 1e308)],
        start_timestamp=0.0,
        config=extreme_cfg,
    )
    assert same_est.baseline == 1e308
    assert same_est.mad == 0.0

    opp_sum = summarize_intervals(
        [(0.0, -1e308), (0.5, 1e308)],
        [TimeInterval(0.0, 1.0)],
        max_gap_seconds=0.6,
    )
    assert opp_sum.median == 0.0
    assert math.isfinite(opp_sum.lower_quantile)
    assert math.isfinite(opp_sum.upper_quantile)

    # P2-01: huge negative min_usable_samples clamps to 2 cleanly without OverflowError.
    short_ok = summarize_intervals(
        [(0.0, 1.0), (0.2, 2.0)],
        [TimeInterval(0.0, 0.5)],
        max_gap_seconds=0.5,
        min_usable_samples=-(10**40),
    )
    assert short_ok.sample_count == 2
    with pytest.raises(ValueError, match="Not enough reliable samples"):
        summarize_intervals(
            [(0.0, 1.0), (0.2, None)],
            [TimeInterval(0.0, 0.5)],
            max_gap_seconds=0.5,
            min_usable_samples=-(10**40),
        )

    # P2-02: check_repeatability turns in-hold ValueError coercion failures into failed result.
    holds = [
        TimeInterval(0.0, 1.0),
        TimeInterval(1.0, 2.0),
        TimeInterval(2.0, 3.0),
        TimeInterval(3.0, 4.0),
    ]
    bad_val = check_repeatability(
        [(0.0, "bad"), (0.5, 1.0)],  # type: ignore[list-item]
        holds,
        max_gap_seconds=1.0,
    )
    assert bad_val.passed is False
    assert "could not convert string to float" in bad_val.reason
    with pytest.raises(TypeError):
        check_repeatability(
            [(0.0, object())],  # type: ignore[list-item]
            holds,
            max_gap_seconds=1.0,
        )

    # P2-03: lazy value coercion skips samples outside the selected window/intervals.
    out_of_window_bad: list[tuple[float, object]] = [
        (-1.0, "bad"),
        (0.0, 1.0),
        (0.2, 1.0),
        (0.4, 1.0),
        (0.6, 1.0),
        (0.8, 1.0),
        (5.0, 10**400),
    ]
    est_lazy = estimate_baseline(
        "m",
        out_of_window_bad,  # type: ignore[arg-type]
        start_timestamp=0.0,
        config=BaselineConfig(
            window_duration_seconds=1.0,
            min_valid_duration_seconds=0.5,
            min_samples=3,
            max_gap_seconds=0.5,
        ),
    )
    assert est_lazy.baseline == 1.0

    sum_lazy = summarize_intervals(
        out_of_window_bad,  # type: ignore[arg-type]
        [TimeInterval(0.0, 1.0)],
        max_gap_seconds=0.5,
    )
    assert sum_lazy.median == 1.0

    rep_samples: list[tuple[float, object]] = [(-1.0, "bad"), (5.0, 10**400)]
    for hold_idx in range(4):
        for step in range(4):
            t = hold_idx + step * 0.25
            val = 0.0 if hold_idx in (0, 2) else 10.0
            rep_samples.insert(-1, (t, val))
    rep_lazy = check_repeatability(
        rep_samples,  # type: ignore[arg-type]
        holds,
        max_gap_seconds=0.5,
        min_hold_valid_duration=0.5,
        min_hold_valid_fraction=0.6,
    )
    assert rep_lazy.passed is True

    # P2-03 sequential per-hold precedence: hold 0 insufficient data short-circuits before hold 3 coercion.
    later_overflow = check_repeatability(
        [(3.0, 10**400)],
        holds,
        max_gap_seconds=0.6,
    )
    assert later_overflow == check_repeatability([], holds, max_gap_seconds=0.6)
    assert later_overflow.passed is False
    assert "Not enough reliable samples" in later_overflow.reason

    later_obj = check_repeatability(
        [(3.0, object())],  # type: ignore[list-item]
        holds,
        max_gap_seconds=0.6,
    )
    assert later_obj.passed is False
    assert "Not enough reliable samples" in later_obj.reason

    with pytest.raises(ValueError, match="Not enough reliable samples"):
        summarize_intervals(
            [(0.0, 1.0)],
            [TimeInterval(0.0, 1.0)],
            max_gap_seconds=0.5,
            lower=True,
        )

    # P2-04: temporal timestamp/param precedence runs before coercing raw values.
    with pytest.raises(ValueError, match="Sample timestamps must be finite and strictly increasing"):
        smooth_series_causal([(0.0, 1.0), (0.0, 10**400)])
    with pytest.raises(ValueError, match="Sample timestamps must be finite and strictly increasing"):
        smooth_series_batch([(0.0, 1.0), (0.0, 10**400)])
    ev = TemporalEvaluator("m")
    ev.update(1.0, 2.0)
    with pytest.raises(
        ValueError,
        match="Observation timestamps must be finite and strictly increasing",
    ):
        ev.update(1.0, 10**400)
    with pytest.raises(ValueError, match="dt must be > 0"):
        exponential_smooth_step(True, 1.0, -1.0, 0.2)

    # P2-05: lower finiteness is checked before upper type once samples are sufficient.
    with pytest.raises(ValueError, match="lower must be finite"):
        summarize_intervals(
            [(0.0, 1.0), (0.2, 2.0)],
            [TimeInterval(0.0, 1.0)],
            max_gap_seconds=0.5,
            lower=float("nan"),
            upper=True,
        )

    # P3-03: baseline rejection diagnostic preserves configured min_samples (even huge ints).
    with pytest.raises(ValueError, match=r"need 2\.0s and 10$"):
        estimate_baseline("m", [], start_timestamp=0.0)
    with pytest.raises(ValueError, match=rf"need 2\.0s and {10**40}$"):
        estimate_baseline(
            "m",
            [(0.0, 1.0)],
            start_timestamp=0.0,
            config=BaselineConfig(min_samples=10**40),
        )

    # P2-06: extreme angular inputs wrap modulo 360 before unwrapping and respect max_mad.
    ang2 = estimate_baseline(
        "m",
        [(0.0, 1e308), (0.5, -1e308)],
        start_timestamp=0.0,
        config=BaselineConfig(
            angular=True,
            min_samples=2,
            min_valid_duration_seconds=0.25,
            max_mad=None,
        ),
    )
    assert math.isfinite(ang2.baseline)
    assert math.isfinite(ang2.mad) and ang2.mad > 0.0

    ang3_samples = [(0.0, 1e308), (0.25, -1e308), (0.5, 0.0)]
    ang3 = estimate_baseline(
        "m",
        ang3_samples,
        start_timestamp=0.0,
        config=BaselineConfig(
            angular=True,
            min_samples=2,
            min_valid_duration_seconds=0.25,
            max_mad=None,
        ),
    )
    assert math.isfinite(ang3.baseline)
    assert math.isfinite(ang3.mad) and ang3.mad > 0.0
    with pytest.raises(ValueError, match=r"Calibration rejected: unstable m"):
        estimate_baseline(
            "m",
            ang3_samples,
            start_timestamp=0.0,
            config=BaselineConfig(
                angular=True,
                min_samples=2,
                min_valid_duration_seconds=0.25,
                max_mad=0.0,
            ),
        )

    # P3-04: configured duration formatting preserves exact Python str(min_valid_duration_seconds).
    for dur, expected_text in (
        (2, "need 2s and 10"),
        (2.0, "need 2.0s and 10"),
        (1e-5, "need 1e-05s and 10"),
        (1e20, "need 1e+20s and 10"),
    ):
        with pytest.raises(ValueError) as exc_info:
            estimate_baseline(
                "m",
                [],
                start_timestamp=0.0,
                config=BaselineConfig(min_valid_duration_seconds=dur),
            )
        assert expected_text in str(exc_info.value)

    # P1-02: antipodal ordinary angles preserve exact baseline/MAD and max_mad rejection.
    antipodal_samples = [(0.0, -27.8), (0.25, 152.2), (0.5, 100.0)]
    antipodal_est = estimate_baseline(
        "m",
        antipodal_samples,
        start_timestamp=0.0,
        config=BaselineConfig(
            angular=True,
            min_samples=2,
            min_valid_duration_seconds=0.25,
            max_mad=None,
        ),
    )
    assert antipodal_est.baseline == pytest.approx(-27.8, abs=1e-12)
    assert antipodal_est.mad == pytest.approx(127.8, abs=1e-12)
    with pytest.raises(ValueError, match=r"Calibration rejected: unstable m"):
        estimate_baseline(
            "m",
            antipodal_samples,
            start_timestamp=0.0,
            config=BaselineConfig(
                angular=True,
                min_samples=2,
                min_valid_duration_seconds=0.25,
                max_mad=60.0,
            ),
        )

    # P2-06: linear median/MAD explicitly rejects infinite intermediate deviations.
    with pytest.raises(ValueError, match=r"median inputs must contain only finite values"):
        estimate_baseline(
            "m",
            [(0.0, -1e308), (0.25, 1e308), (0.5, 1e308)],
            start_timestamp=0.0,
            config=BaselineConfig(
                angular=False,
                min_samples=2,
                min_valid_duration_seconds=0.25,
                max_mad=0.0,
            ),
        )

    # P3-05: diagnostic reconstruction preserves delimiter substrings in metric_id.
    with pytest.raises(ValueError) as metric_id_exc:
        estimate_baseline(
            "m; need x",
            [],
            start_timestamp=0.0,
            config=BaselineConfig(min_valid_duration_seconds=2),
        )
    assert (
        str(metric_id_exc.value)
        == "Calibration rejected for m; need x: 0.00s valid, 0 samples; need 2s and 10"
    )
