"""Pure Python/NumPy data contracts and pose candidate extraction for tracking."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from movement_core.contracts import (
    CoordinateSystem,
    FrameObservation,
    IdentityRecord,
    Landmark,
    ObservationEnvelope,
    ObservationSource,
    PersonObservation,
    PoseOrigin,
    infer_pose_origin,
    normalize_pose_origin,
    seconds_to_timestamp_ms,
    validate_observation_envelope,
)
from movement_core.quality import reliable

CORE_LANDMARKS: tuple[str, ...] = (
    "left_hip",
    "right_hip",
    "left_shoulder",
    "right_shoulder",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

_ORIGIN_PRIORITY: dict[str, int] = {
    "detected": 3,
    "crop_detected": 2,
    "propagated": 1,
    "display_interpolated": 0,
}


def canonical_xy(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    """Convert normalized image coordinates ``(x, y)`` to canonical ``(X right, Y up)`` px."""
    return (float(x) * max(1, width - 1), -float(y) * max(1, height - 1))


def _check_finite_nonneg(value: float, name: str, *, strictly_positive: bool = False) -> None:
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"TrackingConfig.{name} must be finite")
    if strictly_positive and float(value) <= 0.0:
        raise ValueError(f"TrackingConfig.{name} must be > 0")
    if float(value) < 0.0:
        raise ValueError(f"TrackingConfig.{name} must be >= 0")


@dataclass(frozen=True)
class TrackingConfig:
    """Explicit configuration for session-scoped 1-to-1 persistent identity tracking."""

    confidence: float = 0.5
    min_torso_fraction: float = 0.08
    duplicate_max_distance_torso_lengths: float = 0.18
    max_innovation_torso_lengths: float = 1.65
    min_margin_torso_lengths: float = 0.15
    max_observation_gap_s: float = 0.55
    velocity_ema_alpha: float = 0.5
    velocity_max_dt_s: float = 0.60
    scale_window: int = 15
    scale_weight: float = 0.35
    shot_cut_max_frame_gap_s: float = 1.50
    shot_cut_jump_torso_lengths: float = 1.50
    shot_cut_jump_fraction: float = 0.60
    max_tracks: int = 2
    max_history_frames: int | None = 4096
    algorithm_version: str = "mc_motion_v1"
    allow_unanchored_post_cut_rebind: bool = False

    def __post_init__(self) -> None:
        _check_finite_nonneg(self.confidence, "confidence")
        if self.confidence > 1.0:
            raise ValueError("TrackingConfig.confidence must be <= 1.0")
        _check_finite_nonneg(self.min_torso_fraction, "min_torso_fraction")
        _check_finite_nonneg(
            self.duplicate_max_distance_torso_lengths,
            "duplicate_max_distance_torso_lengths",
        )
        _check_finite_nonneg(
            self.max_innovation_torso_lengths,
            "max_innovation_torso_lengths",
            strictly_positive=True,
        )
        _check_finite_nonneg(self.min_margin_torso_lengths, "min_margin_torso_lengths")
        _check_finite_nonneg(self.max_observation_gap_s, "max_observation_gap_s")
        _check_finite_nonneg(self.velocity_ema_alpha, "velocity_ema_alpha")
        if self.velocity_ema_alpha > 1.0:
            raise ValueError("TrackingConfig.velocity_ema_alpha must be <= 1.0")
        _check_finite_nonneg(self.velocity_max_dt_s, "velocity_max_dt_s")
        if isinstance(self.scale_window, bool) or self.scale_window < 1:
            raise ValueError("TrackingConfig.scale_window must be >= 1")
        _check_finite_nonneg(self.scale_weight, "scale_weight")
        _check_finite_nonneg(
            self.shot_cut_max_frame_gap_s,
            "shot_cut_max_frame_gap_s",
            strictly_positive=True,
        )
        _check_finite_nonneg(
            self.shot_cut_jump_torso_lengths,
            "shot_cut_jump_torso_lengths",
            strictly_positive=True,
        )
        _check_finite_nonneg(
            self.shot_cut_jump_fraction,
            "shot_cut_jump_fraction",
            strictly_positive=True,
        )
        if self.shot_cut_jump_fraction > 1.0:
            raise ValueError("TrackingConfig.shot_cut_jump_fraction must be <= 1.0")
        if isinstance(self.max_tracks, bool) or self.max_tracks < 1:
            raise ValueError("TrackingConfig.max_tracks must be >= 1")
        if self.max_history_frames is not None and (
            isinstance(self.max_history_frames, bool)
            or not isinstance(self.max_history_frames, int)
            or self.max_history_frames < 0
        ):
            raise ValueError("TrackingConfig.max_history_frames must be a non-negative int or None")
        if not isinstance(self.algorithm_version, str) or not self.algorithm_version.strip():
            raise ValueError("TrackingConfig.algorithm_version must be a non-empty string")
        if not isinstance(self.allow_unanchored_post_cut_rebind, bool):
            raise TypeError("TrackingConfig.allow_unanchored_post_cut_rebind must be bool")


@dataclass(frozen=True)
class TrackCandidate:
    """Extracted anatomical features and provenance for a single pose detection."""

    detection_index: int
    detection_id: str
    landmarks: dict[str, Landmark]
    world_landmarks: dict[str, Landmark] | None
    hip_norm: tuple[float, float] | None
    hip_px: tuple[float, float] | None
    shoulder_px: tuple[float, float] | None
    torso_length_px: float | None
    hip_eligible: bool
    torso_eligible: bool
    head_eligible: bool
    bbox: tuple[float, float, float, float]
    confidence: float
    pose_origin: PoseOrigin = "detected"


@dataclass(frozen=True)
class TrackAnchor:
    """Host-supplied manual anchor binding a logical slot (e.g. ``'A'``/``'B'``)."""

    slot: str
    timestamp: float
    frame_index: int | None = None
    hip_xy: tuple[float, float] | None = None
    pose_index: int | None = None


@dataclass(frozen=True)
class AssignmentTrace:
    """Per-frame audit trace of candidate IDs, costs, margins, resets, and rejections."""

    frame_index: int
    timestamp: float
    candidate_ids: tuple[str, ...]
    candidate_costs: dict[str, dict[str, float]]
    chosen_assignments: dict[str, str]
    unassigned_detection_ids: tuple[str, ...]
    margin: float | None
    shot_cut: bool
    identity_break: bool
    rejection_reasons: tuple[str, ...]


@dataclass(frozen=True)
class TrackedObservation:
    """Single tracked person in a frame linking persistent ``track_id`` and ``slot``."""

    track_id: str
    slot: str | None
    detection_index: int
    detection_id: str
    candidate: TrackCandidate
    identity: IdentityRecord
    innovation: float | None = None
    margin: float | None = None


@dataclass(frozen=True)
class TrackedFrame:
    """Per-frame tracking output convertible to a Stage 2 ``ObservationEnvelope``."""

    frame_index: int
    timestamp: float
    width: int
    height: int
    tracks: tuple[TrackedObservation, ...]
    unassigned_candidates: tuple[TrackCandidate, ...] = ()
    slot_map: dict[str, str] = field(default_factory=dict)
    shot_cut: bool = False
    identity_break: bool = False
    diagnostics: tuple[dict[str, Any], ...] = ()
    trace: AssignmentTrace | None = None

    def to_observation_envelope(
        self,
        *,
        session_id: str,
        source: ObservationSource,
        coordinate_system: CoordinateSystem = "image_normalized",
        calibration_ref: str | None = None,
    ) -> ObservationEnvelope:
        """Convert this tracked frame into a strictly validated Stage 2 envelope."""
        persons = tuple(
            PersonObservation(
                landmarks=dict(tr.candidate.landmarks),
                track_id=tr.track_id,
                detection_id=tr.detection_id,
                identity=tr.identity,
                pose_origin=tr.candidate.pose_origin,
                world_landmarks=(
                    dict(tr.candidate.world_landmarks)
                    if tr.candidate.world_landmarks is not None
                    else None
                ),
            )
            for tr in self.tracks
        )
        unassigned = tuple(
            PersonObservation(
                landmarks=dict(uc.landmarks),
                track_id=None,
                detection_id=uc.detection_id,
                identity=IdentityRecord(
                    status="tentative",
                    track_namespace=session_id,
                    method="unmatched_detection",
                    visually_verified=False,
                ),
                pose_origin=uc.pose_origin,
                world_landmarks=(
                    dict(uc.world_landmarks) if uc.world_landmarks is not None else None
                ),
            )
            for uc in self.unassigned_candidates
        )
        metadata: dict[str, Any] = {
            "frame_index": self.frame_index,
            "shot_cut": self.shot_cut,
            "identity_break": self.identity_break,
            "slot_map": dict(self.slot_map),
        }
        return validate_observation_envelope(
            ObservationEnvelope(
                session_id=session_id,
                timestamp_ms=seconds_to_timestamp_ms(max(0.0, float(self.timestamp))),
                source=source,
                coordinate_system=coordinate_system,
                persons=persons,
                unassigned_detections=unassigned,
                calibration_ref=calibration_ref,
                metadata=metadata,
            )
        )


@dataclass(frozen=True)
class TrackingResult:
    """Complete timeline produced by ``SessionTracker`` / ``track_sequence``."""

    session_id: str
    frames: tuple[TrackedFrame, ...]
    diagnostics: tuple[dict[str, Any], ...]
    traces: tuple[AssignmentTrace, ...]
    terminated_track_ids: tuple[str, ...]


def _core_confidence(pose: Mapping[str, Landmark]) -> float:
    vis: list[float] = []
    for name in CORE_LANDMARKS:
        if name in pose:
            v = pose[name].visibility
            if v is not None and math.isfinite(v):
                vis.append(float(v))
    if not vis:
        for lm in pose.values():
            v = lm.visibility
            if v is not None and math.isfinite(v):
                vis.append(float(v))
    return float(sum(vis) / len(vis)) if vis else 0.0


def extract_pose_candidate(
    detection_index: int,
    landmarks: Mapping[str, Landmark],
    width: int,
    height: int,
    *,
    world_landmarks: Mapping[str, Landmark] | None = None,
    pose_origin: PoseOrigin | None = None,
    detection_id: str | None = None,
    confidence: float = 0.5,
    min_torso_fraction: float = 0.08,
) -> TrackCandidate:
    """Extract canonical pixel features and eligibility flags for one pose detection."""
    pose_dict = dict(landmarks)
    world_dict = dict(world_landmarks) if world_landmarks is not None else None
    resolved_origin = normalize_pose_origin(
        pose_origin if pose_origin is not None else infer_pose_origin(pose_dict)
    )
    conf = float(confidence)
    l_hip = pose_dict.get("left_hip")
    r_hip = pose_dict.get("right_hip")
    hips_ok = (
        reliable(l_hip, conf)
        and reliable(r_hip, conf)
        and l_hip is not None
        and r_hip is not None
    )
    hip_norm: tuple[float, float] | None = None
    hip_px: tuple[float, float] | None = None
    if hips_ok and l_hip is not None and r_hip is not None:
        hx_n = 0.5 * (l_hip.x + r_hip.x)
        hy_n = 0.5 * (l_hip.y + r_hip.y)
        hip_norm = (hx_n, hy_n)
        hip_px = canonical_xy(hx_n, hy_n, width, height)

    l_sh = pose_dict.get("left_shoulder")
    r_sh = pose_dict.get("right_shoulder")
    sh_ok = (
        reliable(l_sh, conf)
        and reliable(r_sh, conf)
        and l_sh is not None
        and r_sh is not None
    )
    shoulder_px: tuple[float, float] | None = None
    if sh_ok and l_sh is not None and r_sh is not None:
        sx_n = 0.5 * (l_sh.x + r_sh.x)
        sy_n = 0.5 * (l_sh.y + r_sh.y)
        shoulder_px = canonical_xy(sx_n, sy_n, width, height)

    torso_len_px: float | None = None
    min_torso_px = max(8.0, 0.5 * float(min_torso_fraction) * max(1, height))
    if hip_px is not None and shoulder_px is not None:
        torso_len_px = math.hypot(shoulder_px[0] - hip_px[0], shoulder_px[1] - hip_px[1])
        if not math.isfinite(torso_len_px) or torso_len_px < min_torso_px:
            torso_len_px = None

    torso_eligible = bool(hips_ok and sh_ok and torso_len_px is not None)
    nose = pose_dict.get("nose")
    l_ear = pose_dict.get("left_ear")
    r_ear = pose_dict.get("right_ear")
    head_eligible = bool(
        reliable(nose, conf) and (reliable(l_ear, conf) or reliable(r_ear, conf))
    )

    reliable_pts = [lm for lm in pose_dict.values() if reliable(lm, conf)]
    if reliable_pts:
        xs = [lm.x for lm in reliable_pts]
        ys = [lm.y for lm in reliable_pts]
        bbox = (min(xs), min(ys), max(xs), max(ys))
    elif hip_norm is not None:
        bbox = (hip_norm[0], hip_norm[1], hip_norm[0], hip_norm[1])
    else:
        bbox = (0.0, 0.0, 0.0, 0.0)

    det_id = detection_id or f"det-{detection_index}"
    return TrackCandidate(
        detection_index=detection_index,
        detection_id=det_id,
        landmarks=pose_dict,
        world_landmarks=world_dict,
        hip_norm=hip_norm,
        hip_px=hip_px,
        shoulder_px=shoulder_px,
        torso_length_px=torso_len_px,
        hip_eligible=hips_ok,
        torso_eligible=torso_eligible,
        head_eligible=head_eligible,
        bbox=bbox,
        confidence=_core_confidence(pose_dict),
        pose_origin=resolved_origin,
    )


def _point_in_region(pt: tuple[float, float], region: Mapping[str, float]) -> bool:
    return (
        float(region.get("x_min", 0.0)) <= pt[0] <= float(region.get("x_max", 1.0))
        and float(region.get("y_min", 0.0)) <= pt[1] <= float(region.get("y_max", 1.0))
    )


def are_near_duplicate_candidates(
    a: TrackCandidate,
    b: TrackCandidate,
    width: int,
    height: int,
    confidence: float,
    max_dist_tl: float = 0.18,
) -> bool:
    """Return ``True`` when two detections share nearly coincident joint coordinates."""
    dists: list[float] = []
    for name in CORE_LANDMARKS:
        la = a.landmarks.get(name)
        lb = b.landmarks.get(name)
        if (
            la is not None
            and lb is not None
            and reliable(la, confidence)
            and reliable(lb, confidence)
        ):
            ax, ay = canonical_xy(la.x, la.y, width, height)
            bx, by = canonical_xy(lb.x, lb.y, width, height)
            dists.append(math.hypot(ax - bx, ay - by))
    if len(dists) < 3:
        return False
    scale = a.torso_length_px or b.torso_length_px or max(20.0, 0.15 * max(1, height))
    median_dist = float(np.median(dists))
    return median_dist < float(max_dist_tl) * scale


def filter_and_deduplicate_candidates(
    candidates: Iterable[TrackCandidate],
    width: int,
    height: int,
    *,
    confidence: float = 0.5,
    duplicate_max_distance_torso_lengths: float = 0.18,
    analysis_region: Mapping[str, float] | None = None,
) -> list[TrackCandidate]:
    """Filter eligible candidates by analysis region and suppress near-duplicate detections."""
    eligible: list[TrackCandidate] = []
    for cand in candidates:
        if not cand.hip_eligible and not cand.torso_eligible:
            continue
        if analysis_region is not None:
            ref_pt = cand.hip_norm
            if ref_pt is None:
                ref_pt = (0.5 * (cand.bbox[0] + cand.bbox[2]), 0.5 * (cand.bbox[1] + cand.bbox[3]))
            if not _point_in_region(ref_pt, analysis_region):
                continue
        eligible.append(cand)

    if len(eligible) <= 1:
        return eligible

    kept: list[TrackCandidate] = []
    for cand in sorted(
        eligible,
        key=lambda c: (_ORIGIN_PRIORITY.get(c.pose_origin, 0), c.confidence),
        reverse=True,
    ):
        if any(
            are_near_duplicate_candidates(
                cand,
                prev,
                width,
                height,
                confidence,
                max_dist_tl=duplicate_max_distance_torso_lengths,
            )
            for prev in kept
        ):
            continue
        kept.append(cand)
    kept.sort(key=lambda c: c.detection_index)
    return kept


def filter_and_deduplicate_poses(
    obs: FrameObservation,
    *,
    confidence: float = 0.5,
    min_torso_fraction: float = 0.08,
    duplicate_max_distance_torso_lengths: float = 0.18,
    analysis_region: Mapping[str, float] | None = None,
) -> list[TrackCandidate]:
    """Extract, region-filter, and deduplicate candidates from a ``FrameObservation``."""
    raw = [
        extract_pose_candidate(
            idx,
            pose,
            obs.width,
            obs.height,
            world_landmarks=obs.world_poses[idx] if idx < len(obs.world_poses) else None,
            pose_origin=obs.pose_origin_at(idx),
            confidence=confidence,
            min_torso_fraction=min_torso_fraction,
        )
        for idx, pose in enumerate(obs.poses)
    ]
    return filter_and_deduplicate_candidates(
        raw,
        obs.width,
        obs.height,
        confidence=confidence,
        duplicate_max_distance_torso_lengths=duplicate_max_distance_torso_lengths,
        analysis_region=analysis_region,
    )
