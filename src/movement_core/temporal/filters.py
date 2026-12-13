"""Causal vs batch timestamp-driven exponential smoothing routed to Rust ``movement_core._native``."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

from movement_core._backend import load_native

from .models import (
    TemporalConfig,
    TemporalEvent,
    TemporalSample,
    TemporalSemantics,
    TemporalState,
    TemporalThreshold,
    _require_finite_float,
)

_NATIVE = load_native()


def _prepare_series(
    samples: Sequence[tuple[float, float | None]],
    *,
    smoothing_seconds: float,
    max_gap_seconds: float,
) -> tuple[list[tuple[float, float | None]], float, float]:
    fsmooth = _require_finite_float(smoothing_seconds, "smoothing_seconds")
    fmax_gap = _require_finite_float(max_gap_seconds, "max_gap_seconds")
    if fsmooth <= 0.0:
        raise ValueError("smoothing_seconds must be > 0")
    if fmax_gap <= 0.0:
        raise ValueError("max_gap_seconds must be > 0")
    timestamps: list[float] = []
    prev_t: float | None = None
    for idx, (ts, _val) in enumerate(samples):
        fts = _require_finite_float(ts, f"samples[{idx}][0]")
        if prev_t is not None and fts <= prev_t:
            raise ValueError("Sample timestamps must be finite and strictly increasing")
        prev_t = fts
        timestamps.append(fts)
    clean: list[tuple[float, float | None]] = []
    for idx, fts in enumerate(timestamps):
        val = samples[idx][1]
        if val is None or isinstance(val, bool):
            fval = None
        else:
            raw_f = float(val)
            fval = raw_f if math.isfinite(raw_f) else None
        clean.append((fts, fval))
    return clean, fsmooth, fmax_gap


def exponential_smooth_step(
    prev: float | None,
    raw: float,
    dt: float,
    smoothing_seconds: float,
    *,
    angular: bool = False,
) -> float:
    """Advance an exponential filter by ``dt`` seconds with optional angle wrapping via Rust."""
    fraw = _require_finite_float(raw, "raw")
    fdt = _require_finite_float(dt, "dt")
    fsmooth = _require_finite_float(smoothing_seconds, "smoothing_seconds")
    if fdt <= 0.0:
        raise ValueError("dt must be > 0")
    if fsmooth <= 0.0:
        raise ValueError("smoothing_seconds must be > 0")
    fprev = None if prev is None else _require_finite_float(prev, "prev")
    return float(
        _NATIVE.exponential_smooth_step_py(fprev, fraw, fdt, fsmooth, bool(angular))
    )


def smooth_series_causal(
    samples: Sequence[tuple[float, float | None]],
    *,
    smoothing_seconds: float = 0.25,
    max_gap_seconds: float = 0.5,
    angular: bool = False,
) -> list[float | None]:
    """Smooth ``(timestamp, value)`` strictly causally via Rust, resetting after ``max_gap_seconds``."""
    clean, fsmooth, fmax_gap = _prepare_series(
        samples,
        smoothing_seconds=smoothing_seconds,
        max_gap_seconds=max_gap_seconds,
    )
    return list(_NATIVE.smooth_series_causal_py(clean, fsmooth, fmax_gap, bool(angular)))


def smooth_series_batch(
    samples: Sequence[tuple[float, float | None]],
    *,
    smoothing_seconds: float = 0.25,
    max_gap_seconds: float = 0.5,
    angular: bool = False,
) -> list[float | None]:
    """Bidirectional (forward-then-backward) exponential smoothing per contiguous segment via Rust."""
    clean, fsmooth, fmax_gap = _prepare_series(
        samples,
        smoothing_seconds=smoothing_seconds,
        max_gap_seconds=max_gap_seconds,
    )
    return list(_NATIVE.smooth_series_batch_py(clean, fsmooth, fmax_gap, bool(angular)))


def _event_from_native(
    raw: tuple[str, float, float, float, float | None, str | None],
) -> TemporalEvent:
    return TemporalEvent(
        metric_id=raw[0],
        start_timestamp=float(raw[1]),
        confirmed_timestamp=float(raw[2]),
        peak_deviation=float(raw[3]),
        end_timestamp=None if raw[4] is None else float(raw[4]),
        end_reason=raw[5],
    )


class TemporalEvaluator:
    """Instance-scoped causal smoother and hysteresis state machine backed by Rust."""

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
        clean_baseline = _require_finite_float(baseline, "baseline")
        cfg = config if config is not None else TemporalConfig()
        if not isinstance(cfg, TemporalConfig):
            raise TypeError("config must be a TemporalConfig or None")
        if threshold is not None and not isinstance(threshold, TemporalThreshold):
            raise TypeError("threshold must be a TemporalThreshold or None")
        clean_bounds: tuple[float, float] | None = None
        if bounds is not None:
            if len(bounds) != 2:
                raise ValueError("bounds must contain exactly (lower, upper)")
            lo = _require_finite_float(bounds[0], "bounds[0]")
            hi = _require_finite_float(bounds[1], "bounds[1]")
            clean_bounds = (lo, hi)

        th_arg = None if threshold is None else (float(threshold.entry), float(threshold.clear))
        cap = min(cfg.max_events, (1 << 63) - 1)
        self._metric_id = metric_id
        self._native = _NATIVE.NativeTemporalEvaluator(
            metric_id,
            clean_baseline,
            float(cfg.smoothing_seconds),
            float(cfg.max_gap_seconds),
            float(cfg.entry_duration_seconds),
            float(cfg.clear_duration_seconds),
            cap,
            th_arg,
            clean_bounds,
            bool(angular),
            bool(signed_positive_only),
        )

    @property
    def metric_id(self) -> str:
        return str(self._native.metric_id)

    @property
    def smoothed(self) -> float | None:
        val = self._native.smoothed
        return None if val is None else float(val)

    @property
    def last_timestamp(self) -> float | None:
        val = self._native.last_timestamp
        return None if val is None else float(val)

    @property
    def active_event(self) -> TemporalEvent | None:
        ev = self._native.active_event
        return None if ev is None else _event_from_native(ev)

    @property
    def events(self) -> tuple[TemporalEvent, ...]:
        return tuple(_event_from_native(ev) for ev in self._native.events)

    def close(self, reason: str, *, reset_filter: bool = False) -> None:
        """Close any active deviation event and optionally reset the smoothing state."""
        self._native.close(reason, bool(reset_filter))

    def reset(self) -> None:
        """Reset all temporal filter, hysteresis, timestamp, and event state cleanly."""
        self._native.reset()

    def update(self, timestamp: float, raw: float | None) -> TemporalSample:
        """Process one timestamped observation strictly causally via Rust."""
        ts = _require_finite_float(timestamp, "timestamp")
        last_ts = self.last_timestamp
        if last_ts is not None and ts <= last_ts:
            raise ValueError("Observation timestamps must be finite and strictly increasing")
        if raw is None or isinstance(raw, bool):
            clean_raw = None
        else:
            fraw = float(raw)
            clean_raw = fraw if math.isfinite(fraw) else None
        out = self._native.update(ts, clean_raw)
        return TemporalSample(
            timestamp=float(out[0]),
            metric_id=out[1],
            raw=None if out[2] is None else float(out[2]),
            smoothed=None if out[3] is None else float(out[3]),
            delta=None if out[4] is None else float(out[4]),
            state=cast(TemporalState, out[5]),
            semantics=cast(TemporalSemantics, out[6]),
            gap_reset=bool(out[7]),
        )


__all__ = [
    "TemporalEvaluator",
    "TemporalSemantics",
    "TemporalState",
    "exponential_smooth_step",
    "smooth_series_batch",
    "smooth_series_causal",
]
