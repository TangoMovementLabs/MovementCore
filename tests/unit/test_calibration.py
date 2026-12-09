"""Unit tests for Stage 9A generic calibration, interval summary, and repeatability."""

from __future__ import annotations

import pytest

from movement_core import (
    BaselineConfig,
    TimeInterval,
    check_repeatability,
    estimate_baseline,
    summarize_intervals,
)


def test_estimate_baseline_linear_angular_and_rejections() -> None:
    linear_samples = [(i * 0.25, 0.10 + (0.01 if i % 2 else -0.01)) for i in range(12)]
    est = estimate_baseline(
        "head_forward",
        linear_samples,
        start_timestamp=0.0,
        config=BaselineConfig(
            window_duration_seconds=3.0,
            min_valid_duration_seconds=2.0,
            min_samples=10,
            max_gap_seconds=0.5,
            max_mad=0.05,
        ),
    )
    assert est.baseline == pytest.approx(0.10)
    assert est.mad == pytest.approx(0.01)
    assert est.sample_count == 12
    assert est.valid_duration == pytest.approx(2.75)

    # Angular series straddling +/-180 deg unwraps around 179 -> median stays at 180 / -180.
    angles = [179.0 if i % 2 == 0 else -179.0 for i in range(12)]
    ang_samples = [(i * 0.25, a) for i, a in enumerate(angles)]
    ang_est = estimate_baseline(
        "torso_axis_tilt",
        ang_samples,
        start_timestamp=0.0,
        config=BaselineConfig(
            window_duration_seconds=3.0,
            min_valid_duration_seconds=2.0,
            min_samples=10,
            max_mad=5.0,
            angular=True,
        ),
    )
    assert abs(abs(ang_est.baseline) - 180.0) <= 1.0 + 1e-9
    assert ang_est.mad == pytest.approx(1.0)

    # Rejects unstable MAD.
    noisy = [(i * 0.2, float((-1) ** i * 5.0)) for i in range(12)]
    with pytest.raises(ValueError, match="unstable"):
        estimate_baseline(
            "trunk_inclination",
            noisy,
            start_timestamp=0.0,
            config=BaselineConfig(window_duration_seconds=2.5, max_mad=1.0),
        )


def test_summarize_intervals_and_repeatability() -> None:
    # Construct 4 clear holds: [0,1) ~ 0, [1,2) ~ 15, [2,3) ~ 0, [3,4) ~ 16
    samples: list[tuple[float, float | None]] = []
    for step in range(40):
        t = step * 0.1
        if t < 1.0 or (2.0 <= t < 3.0):
            val = 0.0 + (step % 2) * 0.2
        else:
            val = 15.0 + (step % 2) * 0.2
        samples.append((t, val))

    holds = [
        TimeInterval(0.0, 1.0),
        TimeInterval(1.0, 2.0),
        TimeInterval(2.0, 3.0),
        TimeInterval(3.0, 4.0),
    ]
    summary = summarize_intervals(samples, [holds[0], holds[2]], max_gap_seconds=0.5)
    assert summary.sample_count == 20
    assert summary.inside_fraction == pytest.approx(1.0)

    rep = check_repeatability(samples, holds, max_gap_seconds=0.5)
    assert rep.passed is True
    assert len(rep.medians) == 4

    # Fails if return hold stays elevated at +14 instead of returning near neutral.
    bad_samples = [
        (t, 14.0 if 2.0 <= t < 3.0 else val)
        for t, val in samples
    ]
    bad_rep = check_repeatability(bad_samples, holds, max_gap_seconds=0.5)
    assert bad_rep.passed is False
    assert "Return to neutral" in bad_rep.reason

    assert check_repeatability(samples, holds[:3], max_gap_seconds=0.5).passed is False
    with pytest.raises(ValueError, match="overlap"):
        summarize_intervals(
            samples, [TimeInterval(0.0, 1.5), TimeInterval(1.0, 2.0)], max_gap_seconds=0.5
        )
