"""Session-scoped 1-to-1 persistent identity tracker with safe cut/ambiguity handling."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from movement_core.contracts import (
    VISUAL_EVIDENCE_METHODS,
    FrameObservation,
    IdentityRecord,
    IdentityState,
)

from .models import (
    AssignmentTrace,
    TrackAnchor,
    TrackCandidate,
    TrackedFrame,
    TrackedObservation,
    TrackingConfig,
    TrackingResult,
    filter_and_deduplicate_candidates,
    filter_and_deduplicate_poses,
)


@dataclass
class _TrackState:
    """Mutable per-session track state (never shared across sessions)."""

    track_id: str
    slot: str | None = None
    status: IdentityState = "tentative"
    last_time: float | None = None
    last_hip_px: tuple[float, float] | None = None
    vel_px: tuple[float, float] = (0.0, 0.0)
    scale_history: list[float] = field(default_factory=list)
    gap_broken: bool = False
    gap_seconds: float | None = None
    reset_reason: str | None = None

    def predicted_hip(self, timestamp: float, max_gap_s: float) -> tuple[float, float] | None:
        if self.last_hip_px is None or self.last_time is None:
            return None
        dt = max(0.0, min(max_gap_s, timestamp - self.last_time))
        return (
            self.last_hip_px[0] + self.vel_px[0] * dt,
            self.last_hip_px[1] + self.vel_px[1] * dt,
        )

    def current_scale(self, default_px: float, window: int) -> float:
        if self.scale_history:
            return float(np.median(self.scale_history[-window:]))
        return default_px

    def update(self, timestamp: float, cand: TrackCandidate, cfg: TrackingConfig) -> None:
        if cand.hip_px is None:
            return
        if self.last_hip_px is not None and self.last_time is not None:
            dt = timestamp - self.last_time
            if 1e-4 < dt <= cfg.velocity_max_dt_s:
                vx = (cand.hip_px[0] - self.last_hip_px[0]) / dt
                vy = (cand.hip_px[1] - self.last_hip_px[1]) / dt
                a = cfg.velocity_ema_alpha
                self.vel_px = ((1.0 - a) * self.vel_px[0] + a * vx, (1.0 - a) * self.vel_px[1] + a * vy)
            else:
                self.vel_px = (0.0, 0.0)
        else:
            self.vel_px = (0.0, 0.0)
        self.last_hip_px = cand.hip_px
        self.last_time = timestamp
        if cand.torso_length_px is not None:
            self.scale_history.append(cand.torso_length_px)
            if len(self.scale_history) > cfg.scale_window:
                del self.scale_history[: -cfg.scale_window]
        self.gap_broken = False


def _assignment_cost(
    track: _TrackState,
    cand: TrackCandidate,
    timestamp: float,
    default_scale_px: float,
    cfg: TrackingConfig,
) -> float:
    pred = track.predicted_hip(timestamp, cfg.max_observation_gap_s)
    if pred is None or cand.hip_px is None:
        return math.inf
    scale = max(8.0, track.current_scale(default_scale_px, cfg.scale_window))
    dist_norm = math.hypot(cand.hip_px[0] - pred[0], cand.hip_px[1] - pred[1]) / scale
    size_pen = 0.0
    if cand.torso_length_px is not None and track.scale_history:
        size_pen = cfg.scale_weight * abs(cand.torso_length_px - scale) / scale
    return dist_norm + size_pen


def _match_anchor_to_candidate(
    anchor: TrackAnchor,
    candidates: Sequence[TrackCandidate],
    width: int,
    height: int,
) -> TrackCandidate | None:
    if not candidates:
        return None
    if anchor.pose_index is not None:
        for cand in candidates:
            if cand.detection_index == anchor.pose_index:
                return cand
    if anchor.hip_xy is not None:
        ax_px = float(anchor.hip_xy[0]) * max(1, width - 1)
        ay_px = -float(anchor.hip_xy[1]) * max(1, height - 1)
        valid = [c for c in candidates if c.hip_px is not None]
        if valid:
            return min(
                valid,
                key=lambda c: math.hypot(
                    c.hip_px[0] - ax_px,  # type: ignore[index]
                    c.hip_px[1] - ay_px,  # type: ignore[index]
                ),
            )
    return None


def _validate_anchors(anchors: Sequence[TrackAnchor]) -> list[TrackAnchor]:
    ordered = sorted(
        anchors,
        key=lambda a: (float(a.timestamp), a.frame_index if a.frame_index is not None else -1, a.slot),
    )
    by_slot_time: dict[tuple[str, int | None, float], TrackAnchor] = {}
    by_target_time: dict[tuple[int | None, float, int | None, tuple[float, float] | None], str] = {}
    for anc in ordered:
        if not isinstance(anc.slot, str) or not anc.slot.strip():
            raise ValueError("TrackAnchor.slot must be a non-empty string")
        key = (anc.slot, anc.frame_index, round(float(anc.timestamp), 6))
        if key in by_slot_time:
            prev = by_slot_time[key]
            same_pose = anc.pose_index == prev.pose_index
            same_hip = (
                anc.hip_xy is None
                and prev.hip_xy is None
                or (
                    anc.hip_xy is not None
                    and prev.hip_xy is not None
                    and math.hypot(anc.hip_xy[0] - prev.hip_xy[0], anc.hip_xy[1] - prev.hip_xy[1])
                    <= 1e-6
                )
            )
            if not (same_pose and same_hip):
                raise ValueError(
                    f"Contradictory anchors for slot {anc.slot!r} at t={anc.timestamp}"
                )
        by_slot_time[key] = anc

        if anc.pose_index is not None or anc.hip_xy is not None:
            norm_hip = (
                (round(anc.hip_xy[0], 6), round(anc.hip_xy[1], 6))
                if anc.hip_xy is not None
                else None
            )
            tkey = (anc.frame_index, round(float(anc.timestamp), 6), anc.pose_index, norm_hip)
            if tkey in by_target_time and by_target_time[tkey] != anc.slot:
                raise ValueError(
                    f"Contradictory anchors assign multiple slots to same target at t={anc.timestamp}"
                )
            by_target_time[tkey] = anc.slot
    return ordered


class SessionTracker:
    """Strictly session-scoped persistent 1-to-1 tracker for one analysis stream."""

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
        self._pending_anchors: list[TrackAnchor] = []
        self.add_anchors(anchors)

        self._next_track_seq = 1
        self._active_tracks: dict[str, _TrackState] = {}
        self._slot_to_track: dict[str, str] = {}
        hist_cap = self.config.max_history_frames
        self._terminated_ids: deque[str] = deque(maxlen=hist_cap)
        self._has_seen_any_track = False
        self._cut_blocked_slots: set[str] = set()
        self._prev_ts: float | None = None

        self._frames: deque[TrackedFrame] = deque(maxlen=hist_cap)
        self._diagnostics: deque[dict[str, Any]] = deque(maxlen=hist_cap)
        self._traces: deque[AssignmentTrace] = deque(maxlen=hist_cap)

    @staticmethod
    def validate_anchors(
        anchors: Iterable[TrackAnchor],
        *,
        max_history_frames: int | None = 4096,
    ) -> list[TrackAnchor]:
        """Validate anchor ordering, target consistency, and finite-history cap."""
        items = list(anchors)
        cap = max(64, max_history_frames) if max_history_frames is not None else None
        if cap is not None and len(items) > cap:
            raise ValueError(f"Pending anchors exceed configured cap ({cap})")
        return _validate_anchors(items)

    def add_anchors(self, anchors: Iterable[TrackAnchor]) -> None:
        """Append, validate, and cap pending manual anchors for upcoming frames."""
        incoming = list(anchors)
        if not incoming:
            return
        self._pending_anchors = self.validate_anchors(
            [*self._pending_anchors, *incoming],
            max_history_frames=self.config.max_history_frames,
        )

    @property
    def terminated_track_ids(self) -> tuple[str, ...]:
        """Track IDs retired within this session (never recycled)."""
        return tuple(self._terminated_ids)

    @property
    def diagnostics(self) -> tuple[dict[str, Any], ...]:
        """All diagnostic events accumulated in this session."""
        return tuple(self._diagnostics)

    @property
    def traces(self) -> tuple[AssignmentTrace, ...]:
        """All per-frame assignment audit traces accumulated in this session."""
        return tuple(self._traces)

    def _allocate_track_id(self) -> str:
        tid = f"t{self._next_track_seq:03d}"
        self._next_track_seq += 1
        return tid

    def _terminate_track(self, tid: str, reason: str) -> None:
        st = self._active_tracks.pop(tid, None)
        if st is None:
            return
        st.status = "terminated"
        st.reset_reason = reason
        if st.slot is not None and self._slot_to_track.get(st.slot) == tid:
            self._slot_to_track.pop(st.slot, None)
        self._terminated_ids.append(tid)

    def _terminate_all_active(self, reason: str) -> None:
        for tid in list(self._active_tracks):
            self._terminate_track(tid, reason)
        self._slot_to_track.clear()

    def _build_identity(
        self,
        *,
        status: IdentityState,
        method: str,
        occluded: bool,
        cand: TrackCandidate,
        innov: float | None,
        margin: float | None,
        gap_seconds: float | None,
        reset_reason: str | None,
    ) -> IdentityRecord:
        score = None if innov is None else round(1.0 / (1.0 + max(0.0, float(innov))), 6)
        has_observed_lm = any(
            lm.origin in ("detected", "crop_detected") for lm in cand.landmarks.values()
        )
        visually_verified = bool(
            status in ("confirmed", "reacquired")
            and not occluded
            and method in VISUAL_EVIDENCE_METHODS
            and cand.pose_origin in ("detected", "crop_detected")
            and has_observed_lm
            and score is not None
        )
        return IdentityRecord(
            status=status,
            track_namespace=self.session_id,
            association_score=score,
            association_margin=None if margin is None or not math.isfinite(margin) else float(margin),
            method=method,
            occluded=occluded,
            gap_seconds=gap_seconds,
            reset_reason=reset_reason,
            algorithm_version=self.config.algorithm_version,
            visually_verified=visually_verified,
        )

    def _create_track(
        self,
        t: float,
        cand: TrackCandidate,
        *,
        slot: str | None,
        status: IdentityState,
        reset_reason: str | None = None,
    ) -> _TrackState:
        tid = self._allocate_track_id()
        st = _TrackState(track_id=tid, slot=slot, status=status, reset_reason=reset_reason)
        st.update(t, cand, self.config)
        self._active_tracks[tid] = st
        if slot is not None:
            self._slot_to_track[slot] = tid
        self._has_seen_any_track = True
        return st

    def _make_obs(
        self,
        st: _TrackState,
        cand: TrackCandidate,
        *,
        method: str,
        innov: float | None,
        margin: float | None,
        gap_seconds: float | None,
    ) -> TrackedObservation:
        identity = self._build_identity(
            status=st.status,
            method=method,
            occluded=False,
            cand=cand,
            innov=innov,
            margin=margin,
            gap_seconds=gap_seconds,
            reset_reason=st.reset_reason,
        )
        return TrackedObservation(
            track_id=st.track_id,
            slot=st.slot,
            detection_index=cand.detection_index,
            detection_id=cand.detection_id,
            candidate=cand,
            identity=identity,
            innovation=innov,
            margin=margin,
        )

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
        """Process pre-extracted, deduplicated candidates for one video frame."""
        t = float(timestamp)
        cfg = self.config
        default_scale = max(20.0, 0.22 * max(1, height))
        frame_diags: list[dict[str, Any]] = []
        rejection_reasons: list[str] = []

        incoming_anchors = list(anchors)
        if incoming_anchors:
            self.validate_anchors(
                [*self._pending_anchors, *incoming_anchors],
                max_history_frames=cfg.max_history_frames,
            )
            all_frame_anchors: list[TrackAnchor] = [
                *self._pending_anchors,
                *_validate_anchors(incoming_anchors),
            ]
        else:
            all_frame_anchors = list(self._pending_anchors)

        # Resolve and validate explicit anchors before mutating any session timing, cut, or track state.
        matched_anchors: list[tuple[int, TrackAnchor, TrackCandidate]] = []
        claimed_by_det: dict[int, TrackAnchor] = {}
        claimed_by_slot: dict[str, int] = {}
        for idx_a, anc in enumerate(all_frame_anchors):
            matches_frame = (
                anc.frame_index == frame_index
                if anc.frame_index is not None
                else abs(anc.timestamp - t) <= 0.15
            )
            if not matches_frame:
                continue
            matched = _match_anchor_to_candidate(anc, candidates, width, height)
            if matched is None:
                continue
            prev_anc = claimed_by_det.get(matched.detection_index)
            if prev_anc is not None and prev_anc.slot != anc.slot:
                raise ValueError(
                    f"Contradictory anchors resolve slots {prev_anc.slot!r} and {anc.slot!r} "
                    f"to the same detection {matched.detection_index} at frame {frame_index}"
                )
            prev_det = claimed_by_slot.get(anc.slot)
            if prev_det is not None and prev_det != matched.detection_index:
                raise ValueError(
                    f"Contradictory anchors resolve slot {anc.slot!r} "
                    f"to multiple detections at frame {frame_index}"
                )
            claimed_by_det[matched.detection_index] = anc
            claimed_by_slot[anc.slot] = matched.detection_index
            matched_anchors.append((idx_a, anc, matched))

        was_ts_reset = self._prev_ts is not None and t <= self._prev_ts
        shot_cut = self._prev_ts is not None and (
            t <= self._prev_ts or (t - self._prev_ts) > cfg.shot_cut_max_frame_gap_s
        )
        long_gap = self._prev_ts is not None and (t - self._prev_ts) > cfg.max_observation_gap_s
        cut_reason = "frame_gap" if shot_cut else None
        self._prev_ts = t

        if shot_cut:
            frame_diags.append(
                {
                    "type": "shot_cut",
                    "timestamp": t,
                    "frame_index": frame_index,
                    "message": f"Shot or camera cut detected (gap/timestamp reset) at {t:.2f}s.",
                }
            )
        elif candidates and self._active_tracks:
            active_hips = [
                st for st in self._active_tracks.values() if st.last_hip_px is not None
            ]
            cand_hips = [c.hip_px for c in candidates if c.hip_px is not None]
            if active_hips and cand_hips:
                jumped = 0
                for st in active_hips:
                    assert st.last_hip_px is not None
                    sc = max(8.0, st.current_scale(default_scale, cfg.scale_window))
                    nearest = min(
                        math.hypot(ch[0] - st.last_hip_px[0], ch[1] - st.last_hip_px[1]) / sc
                        for ch in cand_hips
                    )
                    if nearest >= cfg.shot_cut_jump_torso_lengths:
                        jumped += 1
                if (jumped / len(active_hips)) >= cfg.shot_cut_jump_fraction:
                    shot_cut = True
                    cut_reason = "scene_jump"
                    frame_diags.append(
                        {
                            "type": "shot_cut",
                            "timestamp": t,
                            "frame_index": frame_index,
                            "message": f"Shot or camera cut detected at {t:.2f}s.",
                        }
                    )

        if shot_cut:
            self._terminate_all_active(cut_reason or "shot_cut")
            rejection_reasons.append("shot_cut_terminated_tracks")
            if self._has_seen_any_track and not cfg.allow_unanchored_post_cut_rebind:
                self._cut_blocked_slots.update({"A", "B"})

        # Decay stale tracks that were already unobserved across long intervals
        for st in self._active_tracks.values():
            if st.last_time is not None and (t - st.last_time) > cfg.max_observation_gap_s:
                st.gap_broken = True
                if (t - st.last_time) > max(0.60, 3.0 * cfg.max_observation_gap_s):
                    st.vel_px = (0.0, 0.0)

        anchored_by_slot: dict[str, TrackCandidate] = {}
        consumed_idx: set[int] = set()
        for idx_a, anc, matched in matched_anchors:
            consumed_idx.add(idx_a)
            if anc.slot not in anchored_by_slot:
                anchored_by_slot[anc.slot] = matched
        pending_count = len(self._pending_anchors)
        self._pending_anchors = [
            anc
            for idx_a, anc in enumerate(self._pending_anchors)
            if idx_a not in consumed_idx
            and not (anc.frame_index is not None and anc.frame_index < frame_index)
            and not (
                not was_ts_reset
                and anc.frame_index is None
                and anc.timestamp < t - 0.15
            )
        ]
        # Keep unconsumed ephemeral per-call anchors only while valid in future/tolerance window.
        for idx_off, anc in enumerate(all_frame_anchors[pending_count:], start=pending_count):
            if idx_off in consumed_idx:
                continue
            if anc.frame_index is not None and anc.frame_index <= frame_index:
                continue
            if not was_ts_reset and anc.frame_index is None and anc.timestamp < t - 0.15:
                continue
            self._pending_anchors.append(anc)

        used_indices: set[int] = set()
        tracks_out: list[TrackedObservation] = []
        assigned_tids: set[str] = set()
        candidate_costs: dict[str, dict[str, float]] = {}
        chosen_map: dict[str, str] = {}
        pair_margin: float | None = None
        identity_break = False

        # Apply explicit anchors first (binding or re-anchoring slots explicitly)
        for slot_name, anc_cand in anchored_by_slot.items():
            self._cut_blocked_slots.discard(slot_name)
            existing_tid = self._slot_to_track.get(slot_name)
            if existing_tid is not None and existing_tid in self._active_tracks:
                st = self._active_tracks[existing_tid]
                prev_t = st.last_time
                gap_s = max(0.0, t - prev_t) if prev_t is not None else None
                st.status = "reacquired" if st.status in ("occluded", "lost") else "confirmed"
                st.update(t, anc_cand, cfg)
            else:
                # Supersede matching tentative unanchored track so anchors never duplicate tracks.
                unanchored_cands = [
                    (
                        _assignment_cost(ust, anc_cand, t, default_scale, cfg),
                        ust.track_id,
                    )
                    for ust in self._active_tracks.values()
                    if ust.slot is None
                ]
                unanchored_cands.sort(key=lambda item: item[0])
                if unanchored_cands and unanchored_cands[0][0] <= cfg.max_innovation_torso_lengths * 2.0:
                    self._terminate_track(unanchored_cands[0][1], "manual_anchor_rebound")
                st = self._create_track(
                    t,
                    anc_cand,
                    slot=slot_name,
                    status="confirmed",
                    reset_reason="manual_anchor",
                )
                gap_s = None
            used_indices.add(anc_cand.detection_index)
            assigned_tids.add(st.track_id)
            chosen_map[st.track_id] = anc_cand.detection_id
            tracks_out.append(
                self._make_obs(
                    st,
                    anc_cand,
                    method="manual_anchor",
                    innov=0.0,
                    margin=1.0,
                    gap_seconds=gap_s,
                )
            )

        if anchored_by_slot:
            # Retire any remaining tentative unanchored tracks once blocked slots clear or cap reached.
            unanchored_ids = [tid for tid, st in self._active_tracks.items() if st.slot is None]
            if not self._cut_blocked_slots:
                for tid in unanchored_ids:
                    self._terminate_track(tid, "superseded_by_manual_anchor")
            elif len(self._active_tracks) > cfg.max_tracks:
                for tid in unanchored_ids:
                    if len(self._active_tracks) <= cfg.max_tracks:
                        break
                    self._terminate_track(tid, "superseded_by_manual_anchor")

        rem_cands = [c for c in candidates if c.detection_index not in used_indices]
        unmatched_active = [
            tid for tid in self._active_tracks if tid not in assigned_tids
        ]

        # Record costs for trace visibility
        for tid in unmatched_active:
            st = self._active_tracks[tid]
            candidate_costs[tid] = {
                c.detection_id: round(_assignment_cost(st, c, t, default_scale, cfg), 6)
                for c in rem_cands
            }

        # Standard gated 1-to-1 association across existing active tracks
        if len(unmatched_active) == 2 and len(rem_cands) >= 2:
            t0, t1 = unmatched_active[0], unmatched_active[1]
            st0, st1 = self._active_tracks[t0], self._active_tracks[t1]
            gate0 = cfg.max_innovation_torso_lengths * (1.6 if st0.gap_broken else 1.0)
            gate1 = cfg.max_innovation_torso_lengths * (1.6 if st1.gap_broken else 1.0)
            feasible: list[tuple[float, TrackCandidate, TrackCandidate, float, float]] = []
            all_pairs: list[tuple[float, TrackCandidate, TrackCandidate]] = []
            for ca in rem_cands:
                c0 = _assignment_cost(st0, ca, t, default_scale, cfg)
                for cb in rem_cands:
                    if cb.detection_index == ca.detection_index:
                        continue
                    c1 = _assignment_cost(st1, cb, t, default_scale, cfg)
                    if math.isfinite(c0) and math.isfinite(c1):
                        all_pairs.append((c0 + c1, ca, cb))
                    if c0 <= gate0 and c1 <= gate1:
                        feasible.append((c0 + c1, ca, cb, c0, c1))

            feasible.sort(key=lambda item: item[0])
            all_pairs.sort(key=lambda item: item[0])
            if feasible:
                best_total, best_a, best_b, cost_a, cost_b = feasible[0]
                alt_cost = math.inf
                for tot, pa, pb in all_pairs:
                    if pa.detection_index != best_a.detection_index or pb.detection_index != best_b.detection_index:
                        alt_cost = tot
                        break
                margin = alt_cost - best_total
                pair_margin = margin if math.isfinite(margin) else None
                if math.isfinite(margin) and margin < cfg.min_margin_torso_lengths:
                    identity_break = True
                    st0.status = "ambiguous"
                    st1.status = "ambiguous"
                    rejection_reasons.append("ambiguous_identity_margin")
                    frame_diags.append(
                        {
                            "type": "ambiguous_identity",
                            "timestamp": t,
                            "frame_index": frame_index,
                            "margin": float(margin),
                            "message": (
                                f"Identity crossing ambiguous at {t:.2f}s "
                                f"(margin {margin:.2f} < {cfg.min_margin_torso_lengths:.2f}); marked unknown."
                            ),
                        }
                    )
                else:
                    for st, chosen, innov in ((st0, best_a, cost_a), (st1, best_b, cost_b)):
                        prev_t = st.last_time
                        gap_s = max(0.0, t - prev_t) if prev_t is not None else None
                        was_missing = st.status in ("occluded", "lost", "ambiguous")
                        st.status = "reacquired" if was_missing else "confirmed"
                        st.gap_seconds = gap_s if was_missing else None
                        st.update(t, chosen, cfg)
                        used_indices.add(chosen.detection_index)
                        assigned_tids.add(st.track_id)
                        chosen_map[st.track_id] = chosen.detection_id
                        method_lbl = "motion_continuity" if st.slot is not None else "post_cut_unanchored"
                        tracks_out.append(
                            self._make_obs(
                                st,
                                chosen,
                                method=method_lbl,
                                innov=innov,
                                margin=pair_margin,
                                gap_seconds=st.gap_seconds,
                            )
                        )
            elif long_gap or shot_cut:
                identity_break = True
                rejection_reasons.append("no_feasible_pair_within_gate")
        elif rem_cands and unmatched_active:
            if len(unmatched_active) == 1:
                st = self._active_tracks[unmatched_active[0]]
                gate = cfg.max_innovation_torso_lengths * (1.6 if st.gap_broken else 1.0)
                scored = sorted(
                    ((_assignment_cost(st, c, t, default_scale, cfg), c) for c in rem_cands),
                    key=lambda item: item[0],
                )
                cost, chosen = scored[0]
                if cost <= gate:
                    prev_t = st.last_time
                    gap_s = max(0.0, t - prev_t) if prev_t is not None else None
                    was_missing = st.status in ("occluded", "lost", "ambiguous")
                    st.status = "reacquired" if was_missing else "confirmed"
                    st.gap_seconds = gap_s if was_missing else None
                    st.update(t, chosen, cfg)
                    used_indices.add(chosen.detection_index)
                    assigned_tids.add(st.track_id)
                    chosen_map[st.track_id] = chosen.detection_id
                    method_lbl = "motion_continuity" if st.slot is not None else "post_cut_unanchored"
                    tracks_out.append(
                        self._make_obs(
                            st,
                            chosen,
                            method=method_lbl,
                            innov=cost,
                            margin=None,
                            gap_seconds=st.gap_seconds,
                        )
                    )
                else:
                    rejection_reasons.append("single_track_gate_exceeded")
            elif len(unmatched_active) == 2 and len(rem_cands) == 1:
                st0, st1 = self._active_tracks[unmatched_active[0]], self._active_tracks[unmatched_active[1]]
                cand = rem_cands[0]
                c0 = _assignment_cost(st0, cand, t, default_scale, cfg)
                c1 = _assignment_cost(st1, cand, t, default_scale, cfg)
                diff = abs(c0 - c1)
                pair_margin = diff if math.isfinite(diff) else None
                if min(c0, c1) <= cfg.max_innovation_torso_lengths and diff >= cfg.min_margin_torso_lengths:
                    st, innov = (st0, c0) if c0 < c1 else (st1, c1)
                    prev_t = st.last_time
                    gap_s = max(0.0, t - prev_t) if prev_t is not None else None
                    was_missing = st.status in ("occluded", "lost", "ambiguous")
                    st.status = "reacquired" if was_missing else "confirmed"
                    st.gap_seconds = gap_s if was_missing else None
                    st.update(t, cand, cfg)
                    used_indices.add(cand.detection_index)
                    assigned_tids.add(st.track_id)
                    chosen_map[st.track_id] = cand.detection_id
                    method_lbl = "motion_continuity" if st.slot is not None else "post_cut_unanchored"
                    tracks_out.append(
                        self._make_obs(
                            st,
                            cand,
                            method=method_lbl,
                            innov=innov,
                            margin=diff,
                            gap_seconds=st.gap_seconds,
                        )
                    )
                else:
                    identity_break = True
                    st0.status = "ambiguous"
                    st1.status = "ambiguous"
                    rejection_reasons.append("single_candidate_ambiguous_between_tracks")

        # Update unobserved active tracks as occluded or lost
        for tid, st in self._active_tracks.items():
            if tid not in assigned_tids and st.status != "ambiguous":
                gap_s = max(0.0, t - st.last_time) if st.last_time is not None else 0.0
                st.gap_seconds = gap_s
                st.status = "occluded" if gap_s <= cfg.max_observation_gap_s else "lost"
                if st.status == "lost":
                    st.gap_broken = True

        # Initialize new tracks for unused candidates
        unused_cands = [c for c in candidates if c.detection_index not in used_indices]
        if unused_cands:
            ordered = sorted(
                unused_cands,
                key=lambda c: (c.hip_px[0] if c.hip_px is not None else c.bbox[0], c.detection_index),
            )
            if self._cut_blocked_slots:
                # Safe post-cut behavior: do not silently rebind A/B without explicit anchors.
                identity_break = True
                rejection_reasons.append("post_cut_unanchored_slots")
                while ordered and len(self._active_tracks) < cfg.max_tracks:
                    chosen = ordered.pop(0)
                    st = self._create_track(
                        t,
                        chosen,
                        slot=None,
                        status="tentative",
                        reset_reason=cut_reason or "post_cut",
                    )
                    used_indices.add(chosen.detection_index)
                    assigned_tids.add(st.track_id)
                    chosen_map[st.track_id] = chosen.detection_id
                    tracks_out.append(
                        self._make_obs(
                            st,
                            chosen,
                            method="post_cut_unanchored",
                            innov=None,
                            margin=None,
                            gap_seconds=None,
                        )
                    )
            else:
                if "A" not in self._slot_to_track and ordered:
                    chosen_a = ordered.pop(0)
                    st_a = self._create_track(t, chosen_a, slot="A", status="confirmed")
                    used_indices.add(chosen_a.detection_index)
                    assigned_tids.add(st_a.track_id)
                    chosen_map[st_a.track_id] = chosen_a.detection_id
                    tracks_out.append(
                        self._make_obs(
                            st_a,
                            chosen_a,
                            method="motion_continuity",
                            innov=0.0,
                            margin=None,
                            gap_seconds=None,
                        )
                    )
                if "B" not in self._slot_to_track and ordered and len(self._active_tracks) < cfg.max_tracks:
                    chosen_b = ordered.pop(0)
                    st_b = self._create_track(t, chosen_b, slot="B", status="confirmed")
                    used_indices.add(chosen_b.detection_index)
                    assigned_tids.add(st_b.track_id)
                    chosen_map[st_b.track_id] = chosen_b.detection_id
                    tracks_out.append(
                        self._make_obs(
                            st_b,
                            chosen_b,
                            method="motion_continuity",
                            innov=0.0,
                            margin=None,
                            gap_seconds=None,
                        )
                    )

        if self._cut_blocked_slots and (
            shot_cut or (tracks_out and any(tr.slot is None for tr in tracks_out))
        ):
            # Surface identity_break on unresolved cut frames (including empty frames)
            # and on subsequent unanchored observations until slots are re-anchored.
            identity_break = True

        remaining_unassigned = tuple(
            c for c in candidates if c.detection_index not in used_indices
        )
        trace = AssignmentTrace(
            frame_index=frame_index,
            timestamp=t,
            candidate_ids=tuple(c.detection_id for c in candidates),
            candidate_costs=candidate_costs,
            chosen_assignments=chosen_map,
            unassigned_detection_ids=tuple(c.detection_id for c in remaining_unassigned),
            margin=pair_margin,
            shot_cut=shot_cut,
            identity_break=identity_break,
            rejection_reasons=tuple(rejection_reasons),
        )
        frame = TrackedFrame(
            frame_index=frame_index,
            timestamp=t,
            width=width,
            height=height,
            tracks=tuple(tracks_out),
            unassigned_candidates=remaining_unassigned,
            slot_map=dict(self._slot_to_track),
            shot_cut=shot_cut,
            identity_break=identity_break,
            diagnostics=tuple(frame_diags),
            trace=trace,
        )
        self._frames.append(frame)
        self._diagnostics.extend(frame_diags)
        self._traces.append(trace)
        return frame

    def process_observation(
        self,
        frame_index: int,
        observation: FrameObservation,
        *,
        analysis_region: Mapping[str, float] | None = None,
        anchors: Iterable[TrackAnchor] = (),
    ) -> TrackedFrame:
        """Filter, deduplicate, and track poses from a ``FrameObservation``."""
        cands = filter_and_deduplicate_poses(
            observation,
            confidence=self.config.confidence,
            min_torso_fraction=self.config.min_torso_fraction,
            duplicate_max_distance_torso_lengths=self.config.duplicate_max_distance_torso_lengths,
            analysis_region=analysis_region,
        )
        return self.process_candidates(
            frame_index,
            observation.timestamp,
            observation.width,
            observation.height,
            cands,
            anchors=anchors,
        )

    def result(self) -> TrackingResult:
        """Return the immutable ``TrackingResult`` accumulated so far."""
        return TrackingResult(
            session_id=self.session_id,
            frames=tuple(self._frames),
            diagnostics=tuple(self._diagnostics),
            traces=tuple(self._traces),
            terminated_track_ids=tuple(self._terminated_ids),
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
    """Track persistent identities across an ordered sequence of frames."""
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

    active_at_end = set(tracker._active_tracks)
    terminated = tuple(tid for tid in seen_track_order if tid not in active_at_end)
    return TrackingResult(
        session_id=tracker.session_id,
        frames=tuple(frames_acc),
        diagnostics=tuple(diags_acc),
        traces=tuple(traces_acc),
        terminated_track_ids=terminated,
    )
