"""Unit tests for Stage 9A causal/batch temporal filtering and hysteresis evaluation."""

from __future__ import annotations

import math

import pytest

from movement_core import (
    TemporalConfig,
    TemporalEvaluator,
    TemporalThreshold,
    exponential_smooth_step,
    smooth_series_batch,
    smooth_series_causal,
    wrapped,
)


def test_exponential_smoothing_angle_wrapping_and_validation() -> None:
    assert exponential_smooth_step(None, 42.0, 0.1, 0.25) == 42.0

    # Stepping across the +179 / -179 deg boundary wraps by +2 deg rather than -358 deg.
    stepped = exponential_smooth_step(179.0, -179.0, 0.25, 0.25, angular=True)
    alpha = 1.0 - math.exp(-1.0)
    assert stepped == pytest.approx(179.0 + alpha * 2.0, abs=1e-12)
    assert wrapped(stepped) == pytest.approx(-180.0 + (stepped - 180.0), abs=1e-12)

    with pytest.raises(ValueError, match="dt must be > 0"):
        exponential_smooth_step(0.0, 1.0, 0.0, 0.25)
    with pytest.raises(TypeError, match="raw must be a finite float"):
        exponential_smooth_step(0.0, True, 0.1, 0.25)  # type: ignore[arg-type]


def test_causal_vs_batch_semantics_and_gap_segmentation() -> None:
    samples: list[tuple[float, float | None]] = [
        (0.0, 0.0),
        (0.1, 0.0),
        (0.25, 10.0),
        (0.4, 10.0),
        (0.55, 10.0),
        # Large 1.5s gap > max_gap_seconds=0.5 triggers independent segment
        (2.1, 20.0),
        (2.2, None),
        (2.3, 30.0),
    ]
    causal = smooth_series_causal(
        samples, smoothing_seconds=0.2, max_gap_seconds=0.5, angular=False
    )
    batch = smooth_series_batch(
        samples, smoothing_seconds=0.2, max_gap_seconds=0.5, angular=False
    )

    assert causal[0] == 0.0
    # Batch looks ahead within segment 1, so t=0.1 already shifts upward unlike causal t=0.1.
    assert batch[1] is not None and causal[1] == 0.0
    assert batch[1] > causal[1]
    # Segment split across gap resets both causal and batch cleanly at t=2.1 (single-sample seg).
    assert causal[5] == 20.0
    assert batch[5] == 20.0
    assert causal[6] is None and batch[6] is None
    assert causal[7] == 30.0 and batch[7] == 30.0

    with pytest.raises(ValueError, match="strictly increasing"):
        smooth_series_causal([(1.0, 0.0), (1.0, 1.0)])


def test_temporal_evaluator_hysteresis_gaps_bounds_and_reset() -> None:
    cfg = TemporalConfig(
        smoothing_seconds=0.05,
        max_gap_seconds=0.5,
        entry_duration_seconds=0.3,
        clear_duration_seconds=0.2,
        max_events=2,
    )
    ev = TemporalEvaluator(
        "head_forward",
        baseline=0.10,
        config=cfg,
        threshold=TemporalThreshold(entry=0.20, clear=0.10),
        signed_positive_only=True,
    )

    assert ev.update(0.0, 0.12).state == "WITHIN_REFERENCE"
    assert ev.update(0.2, 0.45).state == "PENDING"
    assert ev.update(0.4, 0.45).state == "PENDING"
    confirm = ev.update(0.55, 0.48)
    assert confirm.state == "DEVIATION"
    assert ev.active_event is not None
    assert len(ev.events) == 1

    # Drops back below clear threshold and sustains clear_duration -> closes event.
    assert ev.update(0.7, 0.11).state == "DEVIATION"
    cleared = ev.update(0.95, 0.11)
    assert cleared.state == "WITHIN_REFERENCE"
    assert ev.active_event is None
    assert ev.events[-1].end_reason == "cleared"

    # Gap > max_gap_seconds triggers gap_reset and closes any open event cleanly.
    ev.update(1.0, 0.45)
    ev.update(1.35, 0.45)
    assert ev.active_event is not None
    gap_sample = ev.update(2.1, None)
    assert gap_sample.gap_reset is True
    assert gap_sample.state == "UNKNOWN"
    assert ev.active_event is None
    assert ev.events[-1].end_reason == "tracking_lost"

    # Reset clears all state so replay matches identically.
    ev.reset()
    assert ev.events == ()
    assert ev.smoothed is None
    assert ev.update(0.0, 0.12).state == "WITHIN_REFERENCE"

    # Bounds-based hysteresis flags excursion outside [lower, upper].
    bounded = TemporalEvaluator(
        "torso_axis_tilt",
        config=TemporalConfig(
            smoothing_seconds=0.01, entry_duration_seconds=0.0, clear_duration_seconds=0.0
        ),
        bounds=(-5.0, 5.0),
    )
    inside = bounded.update(0.0, 3.0)
    assert inside.state == "WITHIN_REFERENCE" and inside.delta == 0.0
    outside = bounded.update(0.1, 8.0)
    assert outside.state == "DEVIATION" and outside.delta > 2.5
    bounded.close("session_ended")
    assert bounded.events[-1].end_reason == "session_ended"

    # F-04: Angular bounds compare circularly across +/-180 deg seam.
    ang_full = TemporalEvaluator(
        "torso_axis_tilt",
        config=TemporalConfig(smoothing_seconds=0.05, entry_duration_seconds=0.0),
        bounds=(-180.0, 180.0),
        angular=True,
    )
    assert ang_full.update(0.0, 179.0).state == "WITHIN_REFERENCE"
    cross_neg = ang_full.update(0.2, -179.0)
    assert cross_neg.delta == 0.0
    assert cross_neg.state == "WITHIN_REFERENCE"

    ang_seam = TemporalEvaluator(
        "torso_axis_tilt",
        config=TemporalConfig(smoothing_seconds=0.01, entry_duration_seconds=0.0),
        bounds=(170.0, 190.0),
        angular=True,
    )
    assert ang_seam.update(0.0, -175.0).delta == 0.0
    assert ang_seam.update(0.2, -165.0).delta == pytest.approx(5.0, abs=0.05)

    # F-05: TemporalConfig requires positive bounded max_events (rejects None / 0 / bool).
    with pytest.raises(ValueError, match="max_events"):
        TemporalConfig(max_events=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_events"):
        TemporalConfig(max_events=0)
