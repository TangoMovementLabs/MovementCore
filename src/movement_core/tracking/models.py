"""Data contracts and pose candidate extraction routed to Rust ``movement_core._native``."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from movement_core._backend import load_native
from movement_core.contracts import (
    CoordinateSystem,
    FrameObservation,
    IdentityRecord,
    IdentityState,
    Landmark,
    ObservationEnvelope,
    ObservationSource,
    PersonObservation,
    PoseOrigin,
    normalize_pose_origin,
    seconds_to_timestamp_ms,
    validate_observation_envelope,
)

_NATIVE = load_native()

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


def canonical_xy(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    """Convert normalized image coordinates ``(x, y)`` to canonical ``(X right, Y up)`` px via Rust."""
    cx, cy = _NATIVE.canonical_xy_px(float(x), float(y), int(width), int(height))
    return (float(cx), float(cy))


def _dumps_tracking(obj: Any) -> str:
    return json.dumps(obj, allow_nan=False, separators=(",", ":"))


def _f64_to_wire(val: float) -> float | str:
    f = float(val)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Infinity" if f > 0 else "-Infinity"
    return f


def _opt_f64_to_wire(val: float | None) -> float | str | None:
    return None if val is None else _f64_to_wire(val)


def _landmark_to_raw(lm: Landmark) -> dict[str, Any]:
    return {
        "x": _f64_to_wire(lm.x),
        "y": _f64_to_wire(lm.y),
        "z": _opt_f64_to_wire(lm.z),
        "visibility": _opt_f64_to_wire(lm.visibility),
        "presence": _opt_f64_to_wire(lm.presence),
        "origin": normalize_pose_origin(lm.origin),
    }


def _landmark_from_raw(data: Mapping[str, Any]) -> Landmark:
    return Landmark(
        x=float(data["x"]),
        y=float(data["y"]),
        z=None if data.get("z") is None else float(data["z"]),
        visibility=None if data.get("visibility") is None else float(data["visibility"]),
        presence=None if data.get("presence") is None else float(data["presence"]),
        origin=cast(PoseOrigin, data["origin"]),
    )


def _landmark_map_to_raw(landmarks: Mapping[str, Landmark]) -> dict[str, Any]:
    return {str(k): _landmark_to_raw(v) for k, v in landmarks.items()}


def _landmark_map_from_raw(data: Mapping[str, Any]) -> dict[str, Landmark]:
    return {str(k): _landmark_from_raw(v) for k, v in data.items()}


def _frame_obs_to_raw(obs: FrameObservation) -> dict[str, Any]:
    return {
        "timestamp": float(obs.timestamp),
        "width": int(obs.width),
        "height": int(obs.height),
        "poses": [_landmark_map_to_raw(p) for p in obs.poses],
        "world_poses": [_landmark_map_to_raw(wp) for wp in obs.world_poses],
        "pose_origins": [normalize_pose_origin(o) for o in obs.pose_origins],
    }


def _analysis_region_to_json(region: Mapping[str, float] | None) -> str | None:
    if region is None:
        return None
    return _dumps_tracking(
        {
            "x_min": float(region.get("x_min", 0.0)),
            "x_max": float(region.get("x_max", 1.0)),
            "y_min": float(region.get("y_min", 0.0)),
            "y_max": float(region.get("y_max", 1.0)),
        }
    )


def _check_not_bool_num(value: Any, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"TrackingConfig.{name} must be finite")
    return float(value)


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
        if not isinstance(self.allow_unanchored_post_cut_rebind, bool):
            raise TypeError("TrackingConfig.allow_unanchored_post_cut_rebind must be bool")
        if isinstance(self.scale_window, bool) or not isinstance(self.scale_window, int) or self.scale_window < 1:
            raise ValueError("TrackingConfig.scale_window must be >= 1")
        if isinstance(self.max_tracks, bool) or not isinstance(self.max_tracks, int) or self.max_tracks < 1:
            raise ValueError("TrackingConfig.max_tracks must be >= 1")
        if self.max_history_frames is not None and (
            isinstance(self.max_history_frames, bool)
            or not isinstance(self.max_history_frames, int)
            or self.max_history_frames < 0
        ):
            raise ValueError("TrackingConfig.max_history_frames must be a non-negative int or None")
        if not isinstance(self.algorithm_version, str) or not self.algorithm_version.strip():
            raise ValueError("TrackingConfig.algorithm_version must be a non-empty string")
        _NATIVE.validate_tracking_config_json(_config_to_json(self))


_MAX_NATIVE_CAP = (1 << 63) - 1


def _clamp_optional_cap(value: int | None) -> int | None:
    if value is None:
        return None
    return min(value, _MAX_NATIVE_CAP)


def _config_to_json(cfg: TrackingConfig) -> str:
    return _dumps_tracking(
        {
            "confidence": _check_not_bool_num(cfg.confidence, "confidence"),
            "min_torso_fraction": _check_not_bool_num(cfg.min_torso_fraction, "min_torso_fraction"),
            "duplicate_max_distance_torso_lengths": _check_not_bool_num(
                cfg.duplicate_max_distance_torso_lengths,
                "duplicate_max_distance_torso_lengths",
            ),
            "max_innovation_torso_lengths": _check_not_bool_num(
                cfg.max_innovation_torso_lengths, "max_innovation_torso_lengths"
            ),
            "min_margin_torso_lengths": _check_not_bool_num(
                cfg.min_margin_torso_lengths, "min_margin_torso_lengths"
            ),
            "max_observation_gap_s": _check_not_bool_num(
                cfg.max_observation_gap_s, "max_observation_gap_s"
            ),
            "velocity_ema_alpha": _check_not_bool_num(cfg.velocity_ema_alpha, "velocity_ema_alpha"),
            "velocity_max_dt_s": _check_not_bool_num(cfg.velocity_max_dt_s, "velocity_max_dt_s"),
            "scale_window": int(cfg.scale_window),
            "scale_weight": _check_not_bool_num(cfg.scale_weight, "scale_weight"),
            "shot_cut_max_frame_gap_s": _check_not_bool_num(
                cfg.shot_cut_max_frame_gap_s, "shot_cut_max_frame_gap_s"
            ),
            "shot_cut_jump_torso_lengths": _check_not_bool_num(
                cfg.shot_cut_jump_torso_lengths, "shot_cut_jump_torso_lengths"
            ),
            "shot_cut_jump_fraction": _check_not_bool_num(
                cfg.shot_cut_jump_fraction, "shot_cut_jump_fraction"
            ),
            "max_tracks": int(cfg.max_tracks),
            "max_history_frames": _clamp_optional_cap(cfg.max_history_frames),
            "algorithm_version": cfg.algorithm_version,
            "allow_unanchored_post_cut_rebind": cfg.allow_unanchored_post_cut_rebind,
        }
    )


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


def _candidate_to_raw(cand: TrackCandidate) -> dict[str, Any]:
    return {
        "detection_index": int(cand.detection_index),
        "detection_id": str(cand.detection_id),
        "landmarks": _landmark_map_to_raw(cand.landmarks),
        "world_landmarks": (
            None
            if cand.world_landmarks is None
            else _landmark_map_to_raw(cand.world_landmarks)
        ),
        "hip_norm": None if cand.hip_norm is None else [float(cand.hip_norm[0]), float(cand.hip_norm[1])],
        "hip_px": None if cand.hip_px is None else [float(cand.hip_px[0]), float(cand.hip_px[1])],
        "shoulder_px": (
            None
            if cand.shoulder_px is None
            else [float(cand.shoulder_px[0]), float(cand.shoulder_px[1])]
        ),
        "torso_length_px": None if cand.torso_length_px is None else float(cand.torso_length_px),
        "hip_eligible": bool(cand.hip_eligible),
        "torso_eligible": bool(cand.torso_eligible),
        "head_eligible": bool(cand.head_eligible),
        "bbox": [float(cand.bbox[0]), float(cand.bbox[1]), float(cand.bbox[2]), float(cand.bbox[3])],
        "confidence": float(cand.confidence),
        "pose_origin": normalize_pose_origin(cand.pose_origin),
    }


def _candidate_from_raw(data: Mapping[str, Any]) -> TrackCandidate:
    hip_norm_raw = data.get("hip_norm")
    hip_px_raw = data.get("hip_px")
    sh_px_raw = data.get("shoulder_px")
    bbox_raw = data["bbox"]
    wl_raw = data.get("world_landmarks")
    return TrackCandidate(
        detection_index=int(data["detection_index"]),
        detection_id=str(data["detection_id"]),
        landmarks=_landmark_map_from_raw(data["landmarks"]),
        world_landmarks=None if wl_raw is None else _landmark_map_from_raw(wl_raw),
        hip_norm=(
            None if hip_norm_raw is None else (float(hip_norm_raw[0]), float(hip_norm_raw[1]))
        ),
        hip_px=None if hip_px_raw is None else (float(hip_px_raw[0]), float(hip_px_raw[1])),
        shoulder_px=None if sh_px_raw is None else (float(sh_px_raw[0]), float(sh_px_raw[1])),
        torso_length_px=(
            None if data.get("torso_length_px") is None else float(data["torso_length_px"])
        ),
        hip_eligible=bool(data["hip_eligible"]),
        torso_eligible=bool(data["torso_eligible"]),
        head_eligible=bool(data["head_eligible"]),
        bbox=(float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3])),
        confidence=float(data["confidence"]),
        pose_origin=cast(PoseOrigin, data["pose_origin"]),
    )


@dataclass(frozen=True)
class TrackAnchor:
    """Host-supplied manual anchor binding a logical slot (e.g. ``'A'``/``'B'``)."""

    slot: str
    timestamp: float
    frame_index: int | None = None
    hip_xy: tuple[float, float] | None = None
    pose_index: int | None = None


def _anchor_to_raw(anc: TrackAnchor) -> dict[str, Any]:
    if not isinstance(anc.slot, str) or not anc.slot.strip():
        raise ValueError("TrackAnchor.slot must be a non-empty string")
    return {
        "slot": anc.slot,
        "timestamp": float(anc.timestamp),
        "frame_index": None if anc.frame_index is None else int(anc.frame_index),
        "hip_xy": None if anc.hip_xy is None else [float(anc.hip_xy[0]), float(anc.hip_xy[1])],
        "pose_index": None if anc.pose_index is None else int(anc.pose_index),
    }


def _anchor_from_raw(data: Mapping[str, Any]) -> TrackAnchor:
    hip_raw = data.get("hip_xy")
    return TrackAnchor(
        slot=str(data["slot"]),
        timestamp=float(data["timestamp"]),
        frame_index=None if data.get("frame_index") is None else int(data["frame_index"]),
        hip_xy=None if hip_raw is None else (float(hip_raw[0]), float(hip_raw[1])),
        pose_index=None if data.get("pose_index") is None else int(data["pose_index"]),
    )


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


def _trace_from_raw(data: Mapping[str, Any]) -> AssignmentTrace:
    return AssignmentTrace(
        frame_index=int(data["frame_index"]),
        timestamp=float(data["timestamp"]),
        candidate_ids=tuple(str(x) for x in data["candidate_ids"]),
        candidate_costs={
            str(tid): {str(cid): float(cost) for cid, cost in costs.items()}
            for tid, costs in data["candidate_costs"].items()
        },
        chosen_assignments={str(k): str(v) for k, v in data["chosen_assignments"].items()},
        unassigned_detection_ids=tuple(str(x) for x in data["unassigned_detection_ids"]),
        margin=None if data.get("margin") is None else float(data["margin"]),
        shot_cut=bool(data["shot_cut"]),
        identity_break=bool(data["identity_break"]),
        rejection_reasons=tuple(str(r) for r in data["rejection_reasons"]),
    )


def _identity_from_raw(data: Mapping[str, Any]) -> IdentityRecord:
    return IdentityRecord(
        status=cast(IdentityState, data["status"]),
        track_namespace=data.get("track_namespace"),
        association_score=(
            None if data.get("association_score") is None else float(data["association_score"])
        ),
        association_margin=(
            None if data.get("association_margin") is None else float(data["association_margin"])
        ),
        method=str(data["method"]),
        occluded=bool(data["occluded"]),
        gap_seconds=None if data.get("gap_seconds") is None else float(data["gap_seconds"]),
        reset_reason=data.get("reset_reason"),
        algorithm_version=data.get("algorithm_version"),
        visually_verified=bool(data["visually_verified"]),
    )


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


def _tracked_obs_from_raw(data: Mapping[str, Any]) -> TrackedObservation:
    return TrackedObservation(
        track_id=str(data["track_id"]),
        slot=data.get("slot"),
        detection_index=int(data["detection_index"]),
        detection_id=str(data["detection_id"]),
        candidate=_candidate_from_raw(data["candidate"]),
        identity=_identity_from_raw(data["identity"]),
        innovation=None if data.get("innovation") is None else float(data["innovation"]),
        margin=None if data.get("margin") is None else float(data["margin"]),
    )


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


def _tracked_frame_from_raw(data: Mapping[str, Any]) -> TrackedFrame:
    trace_raw = data.get("trace")
    return TrackedFrame(
        frame_index=int(data["frame_index"]),
        timestamp=float(data["timestamp"]),
        width=int(data["width"]),
        height=int(data["height"]),
        tracks=tuple(_tracked_obs_from_raw(t) for t in data["tracks"]),
        unassigned_candidates=tuple(
            _candidate_from_raw(c) for c in data.get("unassigned_candidates", ())
        ),
        slot_map={str(k): str(v) for k, v in data.get("slot_map", {}).items()},
        shot_cut=bool(data.get("shot_cut", False)),
        identity_break=bool(data.get("identity_break", False)),
        diagnostics=tuple(dict(d) for d in data.get("diagnostics", ())),
        trace=None if trace_raw is None else _trace_from_raw(trace_raw),
    )


@dataclass(frozen=True)
class TrackingResult:
    """Complete timeline produced by ``SessionTracker`` / ``track_sequence``."""

    session_id: str
    frames: tuple[TrackedFrame, ...]
    diagnostics: tuple[dict[str, Any], ...]
    traces: tuple[AssignmentTrace, ...]
    terminated_track_ids: tuple[str, ...]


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
    """Extract canonical pixel features and eligibility flags for one pose detection via Rust."""
    raw = _NATIVE.extract_pose_candidate_json(
        int(detection_index),
        _dumps_tracking(_landmark_map_to_raw(landmarks)),
        int(width),
        int(height),
        None if world_landmarks is None else _dumps_tracking(_landmark_map_to_raw(world_landmarks)),
        pose_origin,
        detection_id,
        float(confidence),
        float(min_torso_fraction),
    )
    return _candidate_from_raw(json.loads(raw))


def are_near_duplicate_candidates(
    a: TrackCandidate,
    b: TrackCandidate,
    width: int,
    height: int,
    confidence: float,
    max_dist_tl: float = 0.18,
) -> bool:
    """Return ``True`` when two detections share nearly coincident joint coordinates via Rust."""
    return bool(
        _NATIVE.are_near_duplicate_candidates_json(
            _dumps_tracking(_candidate_to_raw(a)),
            _dumps_tracking(_candidate_to_raw(b)),
            int(width),
            int(height),
            float(confidence),
            float(max_dist_tl),
        )
    )


def filter_and_deduplicate_candidates(
    candidates: Iterable[TrackCandidate],
    width: int,
    height: int,
    *,
    confidence: float = 0.5,
    duplicate_max_distance_torso_lengths: float = 0.18,
    analysis_region: Mapping[str, float] | None = None,
) -> list[TrackCandidate]:
    """Filter eligible candidates by analysis region and suppress near-duplicates via Rust."""
    raw = _NATIVE.filter_and_deduplicate_candidates_json(
        _dumps_tracking([_candidate_to_raw(c) for c in candidates]),
        int(width),
        int(height),
        float(confidence),
        float(duplicate_max_distance_torso_lengths),
        _analysis_region_to_json(analysis_region),
    )
    return [_candidate_from_raw(item) for item in json.loads(raw)]


def filter_and_deduplicate_poses(
    obs: FrameObservation,
    *,
    confidence: float = 0.5,
    min_torso_fraction: float = 0.08,
    duplicate_max_distance_torso_lengths: float = 0.18,
    analysis_region: Mapping[str, float] | None = None,
) -> list[TrackCandidate]:
    """Extract, region-filter, and deduplicate candidates from a ``FrameObservation`` via Rust."""
    raw = _NATIVE.filter_and_deduplicate_poses_json(
        _dumps_tracking(_frame_obs_to_raw(obs)),
        float(confidence),
        float(min_torso_fraction),
        float(duplicate_max_distance_torso_lengths),
        _analysis_region_to_json(analysis_region),
    )
    return [_candidate_from_raw(item) for item in json.loads(raw)]
