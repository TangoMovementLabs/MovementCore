"""Causal vs batch timestamp-driven exponential smoothing and hysteresis evaluation."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import replace

from movement_core.geometry import wrapped

from .models import (
    TemporalConfig,
    TemporalEvent,
    TemporalSample,
    TemporalState,
    TemporalThreshold,
    _require_finite_float,
)


def exponential_smooth_step(
    prev: float | None,
    raw: float,
    dt: float,
    smoothing_seconds: float,
    *,
    angular: bool = False,
) -> float:
    """Advance an exponential filter by ``dt`` seconds with optional angle wrapping."""
    fraw = _require_finite_float(raw, "raw")
    fdt = _require_finite_float(dt, "dt")
    fsmooth = _require_finite_float(smoothing_seconds, "smoothing_seconds")
    if fdt <= 0.0:
        raise ValueError("dt must be > 0")
    if fsmooth <= 0.0:
        raise ValueError("smoothing_seconds must be > 0")
    if prev is None:
        return fraw
    fprev = _require_finite_float(prev, "prev")
    alpha = 1.0 - math.exp(-fdt / fsmooth)
    step = wrapped(fraw - fprev) if angular else (fraw - fprev)
    return fprev + alpha * step


def _validate_series(
    samples: Sequence[tuple[float, float | None]],
    *,
    smoothing_seconds: float,
    max_gap_seconds: float,
) -> tuple[float, float]:
    fsmooth = _require_finite_float(smoothing_seconds, "smoothing_seconds")
    fmax_gap = _require_finite_float(max_gap_seconds, "max_gap_seconds")
    if fsmooth <= 0.0:
        raise ValueError("smoothing_seconds must be > 0")
    if fmax_gap <= 0.0:
        raise ValueError("max_gap_seconds must be > 0")
    prev_t: float | None = None
    for idx, (ts, _val) in enumerate(samples):
        fts = _require_finite_float(ts, f"samples[{idx}][0]")
        if prev_t is not None and fts <= prev_t:
            raise ValueError("Sample timestamps must be finite and strictly increasing")
        prev_t = fts
    return fsmooth, fmax_gap


def _split_valid_segments(
    samples: Sequence[tuple[float, float | None]],
    max_gap_seconds: float,
) -> list[list[tuple[int, float, float]]]:
    segments: list[list[tuple[int, float, float]]] = []
    current: list[tuple[int, float, float]] = []
    last_valid_t: float | None = None
    for idx, (ts, val) in enumerate(samples):
        fts = float(ts)
        if val is None or isinstance(val, bool) or not math.isfinite(float(val)):
            if current:
                segments.append(current)
                current = []
            continue
        fval = float(val)
        if current and last_valid_t is not None and (fts - last_valid_t) > max_gap_seconds:
            segments.append(current)
            current = []
        current.append((idx, fts, fval))
        last_valid_t = fts
    if current:
        segments.append(current)
    return segments


def smooth_series_causal(
    samples: Sequence[tuple[float, float | None]],
    *,
    smoothing_seconds: float = 0.25,
    max_gap_seconds: float = 0.5,
    angular: bool = False,
) -> list[float | None]:
    """Smooth ``(timestamp, value)`` strictly causally, resetting after ``max_gap_seconds``."""
    fsmooth, fmax_gap = _validate_series(
        samples, smoothing_seconds=smoothing_seconds, max_gap_seconds=max_gap_seconds
    )
    out: list[float | None] = [None] * len(samples)
    for segment in _split_valid_segments(samples, fmax_gap):
        smoothed: float | None = None
        last_t: float | None = None
        for idx, ts, val in segment:
            if smoothed is None or last_t is None:
                smoothed = val
            else:
                smoothed = exponential_smooth_step(
                    smoothed, val, ts - last_t, fsmooth, angular=angular
                )
            last_t = ts
            out[idx] = smoothed
    return out


def smooth_series_batch(
    samples: Sequence[tuple[float, float | None]],
    *,
    smoothing_seconds: float = 0.25,
    max_gap_seconds: float = 0.5,
    angular: bool = False,
) -> list[float | None]:
    """Bidirectional (forward-then-backward) exponential smoothing per contiguous segment.

    This offline acausal filter uses future samples inside each valid segment and is distinct
    from causal live filtering; finite-segment endpoints and irregular sample spacing can still
    introduce directional asymmetry.
    """
    fsmooth, fmax_gap = _validate_series(
        samples, smoothing_seconds=smoothing_seconds, max_gap_seconds=max_gap_seconds
    )
    out: list[float | None] = [None] * len(samples)
    for segment in _split_valid_segments(samples, fmax_gap):
        fwd: list[float] = []
        smoothed: float | None = None
        last_t: float | None = None
        for _idx, ts, val in segment:
            if smoothed is None or last_t is None:
                smoothed = val
            else:
                smoothed = exponential_smooth_step(
                    smoothed, val, ts - last_t, fsmooth, angular=angular
                )
            last_t = ts
            fwd.append(smoothed)

        bwd: list[float] = [0.0] * len(segment)
        back_val: float | None = None
        next_t: float | None = None
        for pos in range(len(segment) - 1, -1, -1):
            _idx, ts, _raw = segment[pos]
            fval = fwd[pos]
            if back_val is None or next_t is None:
                back_val = fval
            else:
                back_val = exponential_smooth_step(
                    back_val, fval, next_t - ts, fsmooth, angular=angular
                )
            next_t = ts
            bwd[pos] = back_val

        for pos, (orig_idx, _ts, _raw) in enumerate(segment):
            out[orig_idx] = bwd[pos]
    return out


class TemporalEvaluator:
    """Instance-scoped causal smoother and hysteresis state machine for one metric stream."""

    def __init__(
        self,
        metric_id: str,
        *,
        baseline: float = 0.0,
        config: TemporalConfig | None = None,
        threshold: TemporalThreshold | None = None,
        bounds: tuple[float, float] | None = None,
        angular: bool = False,
        signed_positive_only: bool = False,
    ) -> None:
        if not isinstance(metric_id, str) or not metric_id.strip():
            raise ValueError("metric_id must be a non-empty string")
        self._metric_id = metric_id
        self._baseline = _require_finite_float(baseline, "baseline")
        self._config = config if config is not None else TemporalConfig()
        if threshold is not None and not isinstance(threshold, TemporalThreshold):
            raise TypeError("threshold must be a TemporalThreshold or None")
        self._threshold = threshold
        if bounds is not None:
            if len(bounds) != 2:
                raise ValueError("bounds must contain exactly (lower, upper)")
            lo = _require_finite_float(bounds[0], "bounds[0]")
            hi = _require_finite_float(bounds[1], "bounds[1]")
            if lo > hi:
                raise ValueError("Approved range limits must be finite and ordered")
            self._bounds: tuple[float, float] | None = (lo, hi)
        else:
            self._bounds = None
        self._angular = bool(angular)
        self._signed_positive_only = bool(signed_positive_only)

        self._smoothed: float | None = None
        self._last_valid: float | None = None
        self._last_timestamp: float | None = None
        self._pending: float | None = None
        self._clearing: float | None = None
        self._pending_peak: float = 0.0
        self._active_event: TemporalEvent | None = None
        self._events: deque[TemporalEvent] = deque(maxlen=self._config.max_events)

    @property
    def metric_id(self) -> str:
        return self._metric_id

    @property
    def smoothed(self) -> float | None:
        return self._smoothed

    @property
    def last_timestamp(self) -> float | None:
        return self._last_timestamp

    @property
    def active_event(self) -> TemporalEvent | None:
        return self._active_event

    @property
    def events(self) -> tuple[TemporalEvent, ...]:
        return tuple(self._events)

    def close(self, reason: str, *, reset_filter: bool = False) -> None:
        """Close any active deviation event and optionally reset the smoothing state."""
        if self._active_event is not None:
            closed = replace(
                self._active_event,
                end_timestamp=self._last_valid,
                end_reason=reason,
            )
            if self._events and self._events[-1] == self._active_event:
                self._events[-1] = closed
            self._active_event = None
        self._pending = None
        self._clearing = None
        self._pending_peak = 0.0
        if reset_filter:
            self._smoothed = None
            self._last_valid = None

    def reset(self) -> None:
        """Reset all temporal filter, hysteresis, timestamp, and event state cleanly."""
        self.close("reset", reset_filter=True)
        self._last_timestamp = None
        self._events.clear()

    def update(self, timestamp: float, raw: float | None) -> TemporalSample:
        """Process one timestamped observation strictly causally."""
        ts = _require_finite_float(timestamp, "timestamp")
        if self._last_timestamp is not None and ts <= self._last_timestamp:
            raise ValueError("Observation timestamps must be finite and strictly increasing")
        self._last_timestamp = ts

        gap_reset = False
        if (
            self._last_valid is not None
            and ts - self._last_valid > self._config.max_gap_seconds
        ):
            self.close("tracking_lost", reset_filter=True)
            gap_reset = True

        if raw is None or isinstance(raw, bool) or not math.isfinite(float(raw)):
            self.close("tracking_lost")
            return TemporalSample(
                timestamp=ts,
                metric_id=self._metric_id,
                raw=None,
                smoothed=None,
                delta=None,
                state="UNKNOWN",
                semantics="causal",
                gap_reset=gap_reset,
            )

        fraw = float(raw)
        if self._smoothed is None or self._last_valid is None:
            self._smoothed = fraw
        else:
            self._smoothed = exponential_smooth_step(
                self._smoothed,
                fraw,
                ts - self._last_valid,
                self._config.smoothing_seconds,
                angular=self._angular,
            )
        self._last_valid = ts

        if self._bounds is not None:
            lower, upper = self._bounds
            if self._angular:
                span = upper - lower
                if span >= 360.0 - 1e-12:
                    delta = 0.0
                else:
                    mid = 0.5 * (lower + upper)
                    half_span = 0.5 * span
                    rel = wrapped(self._smoothed - mid)
                    if abs(rel) <= half_span:
                        delta = 0.0
                    elif rel > 0.0:
                        delta = rel - half_span
                    else:
                        delta = rel + half_span
            else:
                delta = self._smoothed - min(upper, max(lower, self._smoothed))
            magnitude = abs(delta)
            entry, clearing = 0.0, magnitude == 0.0
            hysteresis_enabled = True
        elif self._threshold is not None:
            delta = self._smoothed - self._baseline
            if self._angular:
                delta = wrapped(delta)
            magnitude = delta if self._signed_positive_only else abs(delta)
            entry = self._threshold.entry
            clearing = magnitude < self._threshold.clear
            hysteresis_enabled = True
        else:
            delta = self._smoothed - self._baseline
            if self._angular:
                delta = wrapped(delta)
            magnitude = 0.0
            entry, clearing = 0.0, True
            hysteresis_enabled = False

        if hysteresis_enabled:
            if self._active_event is not None:
                updated = replace(
                    self._active_event,
                    peak_deviation=max(self._active_event.peak_deviation, magnitude),
                )
                if self._events and self._events[-1] == self._active_event:
                    self._events[-1] = updated
                self._active_event = updated
                if clearing:
                    if self._clearing is None:
                        self._clearing = ts
                    if ts - self._clearing + 1e-9 >= self._config.clear_duration_seconds:
                        self.close("cleared")
                else:
                    self._clearing = None
            elif magnitude > entry:
                if self._pending is None:
                    self._pending = ts
                self._pending_peak = max(self._pending_peak, magnitude)
                if ts - self._pending + 1e-9 >= self._config.entry_duration_seconds:
                    event = TemporalEvent(
                        metric_id=self._metric_id,
                        start_timestamp=self._pending,
                        confirmed_timestamp=ts,
                        peak_deviation=self._pending_peak,
                    )
                    self._active_event = event
                    self._events.append(event)
                    self._pending = None
            else:
                self._pending = None
                self._pending_peak = 0.0

        state: TemporalState = (
            "DEVIATION"
            if self._active_event is not None
            else "PENDING"
            if self._pending is not None
            else "WITHIN_REFERENCE"
        )
        return TemporalSample(
            timestamp=ts,
            metric_id=self._metric_id,
            raw=fraw,
            smoothed=self._smoothed,
            delta=delta,
            state=state,
            semantics="causal",
            gap_reset=gap_reset,
        )
