"""Session-scoped 1-to-1 persistent identity tracker routed to Rust ``movement_core._native``."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from movement_core._backend import load_native
from movement_core.contracts import FrameObservation, IdentityState

from .models import (
    AssignmentTrace,
    TrackAnchor,
    TrackCandidate,
    TrackedFrame,
    TrackingConfig,
    TrackingResult,
    _analysis_region_to_json,
    _anchor_from_raw,
    _anchor_to_raw,
    _candidate_to_raw,
    _clamp_optional_cap,
    _config_to_json,
    _dumps_tracking,
    _frame_obs_to_raw,
    _trace_from_raw,
    _tracked_frame_from_raw,
    filter_and_deduplicate_candidates,
)

_NATIVE = load_native()


@dataclass(frozen=True)
class _TrackStateView:
    """Read-only diagnostic snapshot of an active Rust track state."""

    track_id: str
    slot: str | None
    status: IdentityState
    last_time: float | None
    last_hip_px: tuple[float, float] | None
    vel_px: tuple[float, float]
    scale_history: list[float]
    gap_broken: bool
    gap_seconds: float | None
    reset_reason: str | None


class SessionTracker:
    """Strictly session-scoped persistent 1-to-1 tracker backed by Rust ``NativeSessionTracker``."""

    def __init__(
        self,
        session_id: str,
        config: TrackingConfig | None = None,
        *,
        anchors: Iterable[TrackAnchor] = (),
    ) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("SessionTracker.session_id must be a non-empty string")
        self.session_id = session_id
        self.config = config or TrackingConfig()
        anchors_list = list(anchors)
        self._native = _NATIVE.NativeSessionTracker(
            session_id,
            _config_to_json(self.config),
            _dumps_tracking([_anchor_to_raw(a) for a in anchors_list]),
        )

    @staticmethod
    def validate_anchors(
        anchors: Iterable[TrackAnchor],
        *,
        max_history_frames: int | None = 4096,
    ) -> list[TrackAnchor]:
        """Validate anchor ordering, target consistency, and finite-history cap via Rust."""
        items = list(anchors)
        if (
            max_history_frames is not None
            and not isinstance(max_history_frames, bool)
            and isinstance(max_history_frames, int)
            and max_history_frames >= 0
        ):
            max_history_frames = _clamp_optional_cap(max_history_frames)
        raw = _NATIVE.validate_anchors_json(
            _dumps_tracking([_anchor_to_raw(a) for a in items]),
            max_history_frames,
        )
        return [_anchor_from_raw(item) for item in json.loads(raw)]

    def add_anchors(self, anchors: Iterable[TrackAnchor]) -> None:
        """Append, validate, and cap pending manual anchors for upcoming frames via Rust."""
        incoming = list(anchors)
        if not incoming:
            return
        self._native.add_anchors_json(_dumps_tracking([_anchor_to_raw(a) for a in incoming]))

    @property
    def _pending_anchors(self) -> list[TrackAnchor]:
        """Read-only snapshot of pending anchors held inside the Rust tracker."""
        raw = self._native.pending_anchors_json()
        return [_anchor_from_raw(item) for item in json.loads(raw)]

    @property
    def _active_tracks(self) -> dict[str, _TrackStateView]:
        """Read-only snapshot of active track states held inside the Rust tracker."""
        data = json.loads(self._native.active_tracks_json())
        out: dict[str, _TrackStateView] = {}
        for tid, item in data.items():
            hip_raw = item.get("last_hip_px")
            vel_raw = item["vel_px"]
            out[str(tid)] = _TrackStateView(
                track_id=str(item["track_id"]),
                slot=item.get("slot"),
                status=cast(IdentityState, item["status"]),
                last_time=None if item.get("last_time") is None else float(item["last_time"]),
                last_hip_px=None if hip_raw is None else (float(hip_raw[0]), float(hip_raw[1])),
                vel_px=(float(vel_raw[0]), float(vel_raw[1])),
                scale_history=[float(x) for x in item["scale_history"]],
                gap_broken=bool(item["gap_broken"]),
                gap_seconds=(
                    None if item.get("gap_seconds") is None else float(item["gap_seconds"])
                ),
                reset_reason=item.get("reset_reason"),
            )
        return out

    @property
    def terminated_track_ids(self) -> tuple[str, ...]:
        """Track IDs retired within this session (never recycled)."""
        return tuple(self._native.terminated_track_ids())

    @property
    def diagnostics(self) -> tuple[dict[str, Any], ...]:
        """All diagnostic events accumulated in this session."""
        return tuple(dict(d) for d in json.loads(self._native.diagnostics_json()))

    @property
    def traces(self) -> tuple[AssignmentTrace, ...]:
        """All per-frame assignment audit traces accumulated in this session."""
        return tuple(_trace_from_raw(t) for t in json.loads(self._native.traces_json()))

    def process_candidates(
        self,
        frame_index: int,
        timestamp: float,
        width: int,
        height: int,
        candidates: Sequence[TrackCandidate],
        *,
        anchors: Iterable[TrackAnchor] = (),
    ) -> TrackedFrame:
        """Process pre-extracted, deduplicated candidates for one video frame via Rust."""
        anchors_list = list(anchors)
        raw = self._native.process_candidates_json(
            int(frame_index),
            float(timestamp),
            int(width),
            int(height),
            _dumps_tracking([_candidate_to_raw(c) for c in candidates]),
            _dumps_tracking([_anchor_to_raw(a) for a in anchors_list]),
        )
        return _tracked_frame_from_raw(json.loads(raw))

    def process_observation(
        self,
        frame_index: int,
        observation: FrameObservation,
        *,
        analysis_region: Mapping[str, float] | None = None,
        anchors: Iterable[TrackAnchor] = (),
    ) -> TrackedFrame:
        """Filter, deduplicate, and track poses from a ``FrameObservation`` via Rust."""
        anchors_list = list(anchors)
        raw = self._native.process_observation_json(
            int(frame_index),
            _dumps_tracking(_frame_obs_to_raw(observation)),
            _analysis_region_to_json(analysis_region),
            _dumps_tracking([_anchor_to_raw(a) for a in anchors_list]),
        )
        return _tracked_frame_from_raw(json.loads(raw))

    def result(self) -> TrackingResult:
        """Return the immutable ``TrackingResult`` accumulated so far."""
        data = json.loads(self._native.result_json())
        return TrackingResult(
            session_id=str(data["session_id"]),
            frames=tuple(_tracked_frame_from_raw(f) for f in data["frames"]),
            diagnostics=tuple(dict(d) for d in data["diagnostics"]),
            traces=tuple(_trace_from_raw(t) for t in data["traces"]),
            terminated_track_ids=tuple(str(x) for x in data["terminated_track_ids"]),
        )


def track_sequence(
    observations: Sequence[tuple[int, FrameObservation]],
    *,
    session_id: str = "tracking-session",
    config: TrackingConfig | None = None,
    anchors: Iterable[TrackAnchor] = (),
    analysis_region: Mapping[str, float] | None = None,
    preextracted_candidates: Sequence[tuple[int, float, int, int, Sequence[TrackCandidate]]]
    | None = None,
) -> TrackingResult:
    """Track persistent identities across an ordered sequence of frames via Rust."""
    seq_config = config or TrackingConfig()
    tracker = SessionTracker(session_id=session_id, config=seq_config, anchors=anchors)
    frames_acc: list[TrackedFrame] = []
    diags_acc: list[dict[str, Any]] = []
    traces_acc: list[AssignmentTrace] = []
    seen_track_order: list[str] = []
    seen_track_set: set[str] = set()

    def _record(fr: TrackedFrame) -> None:
        frames_acc.append(fr)
        diags_acc.extend(fr.diagnostics)
        if fr.trace is not None:
            traces_acc.append(fr.trace)
        for tr in fr.tracks:
            if tr.track_id not in seen_track_set:
                seen_track_set.add(tr.track_id)
                seen_track_order.append(tr.track_id)

    if preextracted_candidates is not None:
        sorted_cands = sorted(preextracted_candidates, key=lambda item: (float(item[1]), item[0]))
        for frame_index, ts, w, h, cands in sorted_cands:
            filtered = filter_and_deduplicate_candidates(
                cands,
                w,
                h,
                confidence=tracker.config.confidence,
                duplicate_max_distance_torso_lengths=tracker.config.duplicate_max_distance_torso_lengths,
                analysis_region=analysis_region,
            )
            _record(tracker.process_candidates(frame_index, ts, w, h, filtered))
    else:
        sorted_obs = sorted(observations, key=lambda item: (float(item[1].timestamp), item[0]))
        for frame_index, obs in sorted_obs:
            _record(tracker.process_observation(frame_index, obs, analysis_region=analysis_region))

    active_at_end = set(tracker._native.active_track_ids())
    terminated = tuple(tid for tid in seen_track_order if tid not in active_at_end)
    return TrackingResult(
        session_id=tracker.session_id,
        frames=tuple(frames_acc),
        diagnostics=tuple(diags_acc),
        traces=tuple(traces_acc),
        terminated_track_ids=terminated,
    )
