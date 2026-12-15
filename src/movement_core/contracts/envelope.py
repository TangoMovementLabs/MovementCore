"""Versioned wire contracts, strict validation, and base-only landmark ingestion.

All wire validation, strict/lenient JSON parsing, timestamp conversion, and coordinate-space
conversion execute in Rust via ``movement_core._native`` (``MC-RUST-001`` Stage R2).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from movement_core._backend import load_native

from .identity import (
    ExternalTrackIdPolicy,
    IdentityRecord,
    IdentityState,
    ManualAnchor,
)
from .pose import (
    FrameObservation,
    Landmark,
    PoseOrigin,
    normalize_pose_origin,
)
from .profiles import (
    CoordinateSystem,
    ProviderCapabilities,
)

_NATIVE = load_native()

ENVELOPE_SCHEMA_VERSION: Literal["1.0"] = "1.0"
SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({ENVELOPE_SCHEMA_VERSION})


class ContractValidationError(ValueError):
    """Raised when an observation or sequence payload violates contract invariants."""


@dataclass(frozen=True)
class ObservationSource:
    """Producer and image-geometry metadata for a frame or sequence."""

    provider: str
    model_version: str
    landmark_schema: str
    width: int
    height: int
    model_hash: str | None = None
    orientation_degrees: int = 0
    mirrored: bool = False
    pixel_aspect_ratio: float = 1.0


@dataclass(frozen=True)
class PersonObservation:
    """Tracked or unassigned single-person landmark observation within a frame."""

    landmarks: dict[str, Landmark]
    track_id: str | None = None
    detection_id: str | None = None
    identity: IdentityRecord = field(default_factory=IdentityRecord)
    pose_origin: PoseOrigin = "detected"
    world_landmarks: dict[str, Landmark] | None = None


@dataclass(frozen=True)
class ObservationEnvelope:
    """Versioned, provider-independent frame observation wire envelope."""

    session_id: str
    timestamp_ms: int
    source: ObservationSource
    coordinate_system: CoordinateSystem = "image_normalized"
    persons: tuple[PersonObservation, ...] = ()
    unassigned_detections: tuple[PersonObservation, ...] = ()
    schema_version: str = ENVELOPE_SCHEMA_VERSION
    calibration_ref: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def timestamp_seconds(self) -> float:
        """Return ``timestamp_ms`` converted to seconds."""
        return timestamp_ms_to_seconds(self.timestamp_ms)


@dataclass(frozen=True)
class ObservationSequence:
    """Ordered sequence of portable frame envelopes with policy and manual anchors."""

    session_id: str
    source: ObservationSource
    observations: tuple[ObservationEnvelope, ...]
    schema_version: str = ENVELOPE_SCHEMA_VERSION
    tracking_policy: ExternalTrackIdPolicy = "validate_and_preserve"
    capabilities: ProviderCapabilities | None = None
    anchors: tuple[ManualAnchor, ...] = ()


def seconds_to_timestamp_ms(seconds: float) -> int:
    """Convert non-negative finite seconds into integer milliseconds via Rust."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ContractValidationError("timestamp_seconds must be a finite number")
    try:
        return int(_NATIVE.seconds_to_ms(float(seconds)))
    except (ValueError, OverflowError) as exc:
        raise ContractValidationError(str(exc)) from exc


def timestamp_ms_to_seconds(timestamp_ms: int) -> float:
    """Convert non-negative integer milliseconds into seconds via Rust."""
    if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int):
        raise ContractValidationError("timestamp_ms must be an integer")
    try:
        return float(_NATIVE.ms_to_seconds(timestamp_ms))
    except (ValueError, OverflowError) as exc:
        raise ContractValidationError(str(exc)) from exc


_MAX_JSON_BRIDGE_DEPTH = 64
_MAX_JSON_BRIDGE_NODES = 200_000


def _check_json_safe(
    value: Any,
    path: str,
    *,
    depth: int = 0,
    seen: set[int] | None = None,
    budget: list[int] | None = None,
) -> Any:
    """Verify Python-only types, nesting depth, cycles, and node budget before the JSON bridge."""
    counter = budget if budget is not None else [0]
    counter[0] += 1
    if counter[0] > _MAX_JSON_BRIDGE_NODES:
        raise ContractValidationError(
            f"{path} exceeds maximum JSON node budget ({_MAX_JSON_BRIDGE_NODES})"
        )
    if depth > _MAX_JSON_BRIDGE_DEPTH:
        raise ContractValidationError(
            f"{path} exceeds maximum nesting depth ({_MAX_JSON_BRIDGE_DEPTH})"
        )
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise ContractValidationError(f"{path} must not contain raw binary bytes")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractValidationError(f"{path} must not contain non-finite float")
        return value
    if isinstance(value, (list, tuple)):
        active = seen if seen is not None else set()
        obj_id = id(value)
        if obj_id in active:
            raise ContractValidationError(f"{path} contains a cyclic reference")
        active.add(obj_id)
        try:
            return [
                _check_json_safe(
                    item, f"{path}[{i}]", depth=depth + 1, seen=active, budget=counter
                )
                for i, item in enumerate(value)
            ]
        finally:
            active.discard(obj_id)
    if isinstance(value, Mapping):
        active = seen if seen is not None else set()
        obj_id = id(value)
        if obj_id in active:
            raise ContractValidationError(f"{path} contains a cyclic reference")
        active.add(obj_id)
        try:
            out: dict[str, Any] = {}
            for k, v in value.items():
                if not isinstance(k, str):
                    raise ContractValidationError(f"{path} keys must be strings")
                out[k] = _check_json_safe(
                    v, f"{path}.{k}", depth=depth + 1, seen=active, budget=counter
                )
            return out
        finally:
            active.discard(obj_id)
    raise ContractValidationError(f"{path} contains non-JSON value of type {type(value).__name__}")


def _dumps_checked(obj: Any, path: str) -> str:
    safe = _check_json_safe(obj, path)
    try:
        return json.dumps(safe, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ContractValidationError(f"Invalid {path} payload: {exc}") from exc


def _person_node_count(person: PersonObservation) -> int:
    world_count = (
        1 if person.world_landmarks is None else 1 + 7 * len(person.world_landmarks)
    )
    return 1 + 3 + 11 + (1 + 7 * len(person.landmarks)) + world_count


def _envelope_base_node_count(env: ObservationEnvelope) -> int:
    return (
        18
        + sum(_person_node_count(p) for p in env.persons)
        + sum(_person_node_count(d) for d in env.unassigned_detections)
    )


def _dumps_envelope_fast(env: ObservationEnvelope) -> str:
    """Serialize a typed ``ObservationEnvelope`` sharing the 200,000-node bridge budget."""
    raw = _envelope_to_raw(env)
    base_nodes = _envelope_base_node_count(env)
    if env.metadata:
        raw["metadata"] = _check_json_safe(
            env.metadata,
            "observation.metadata",
            depth=1,
            budget=[base_nodes],
        )
    elif base_nodes + 1 > _MAX_JSON_BRIDGE_NODES:
        raise ContractValidationError(
            f"observation exceeds maximum JSON node budget ({_MAX_JSON_BRIDGE_NODES})"
        )
    try:
        return json.dumps(raw, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ContractValidationError(f"Invalid observation payload: {exc}") from exc


def _landmark_to_raw(lm: Landmark, path: str) -> dict[str, Any]:
    if not isinstance(lm, Landmark):
        raise ContractValidationError(f"{path} must be a Landmark")
    return {
        "x": lm.x,
        "y": lm.y,
        "z": lm.z,
        "visibility": lm.visibility,
        "presence": lm.presence,
        "origin": lm.origin,
    }


def _landmark_map_to_raw(landmarks: Mapping[str, Landmark], path: str) -> dict[str, Any]:
    if not isinstance(landmarks, Mapping):
        raise ContractValidationError(f"{path} must be a mapping of landmark names to Landmark")
    out: dict[str, Any] = {}
    for k, v in landmarks.items():
        if not isinstance(k, str):
            raise ContractValidationError(f"{path} landmark name must be a non-empty string")
        out[k] = _landmark_to_raw(v, f"{path}.{k}")
    return out


def _source_to_raw(source: ObservationSource) -> dict[str, Any]:
    if not isinstance(source, ObservationSource):
        raise ContractValidationError("source must be an ObservationSource")
    return {
        "provider": source.provider,
        "model_version": source.model_version,
        "landmark_schema": source.landmark_schema,
        "width": source.width,
        "height": source.height,
        "model_hash": source.model_hash,
        "orientation_degrees": source.orientation_degrees,
        "mirrored": source.mirrored,
        "pixel_aspect_ratio": source.pixel_aspect_ratio,
    }


def _identity_to_raw(identity: IdentityRecord, path: str) -> dict[str, Any]:
    if not isinstance(identity, IdentityRecord):
        raise ContractValidationError(f"{path} must be an IdentityRecord")
    return {
        "status": identity.status,
        "track_namespace": identity.track_namespace,
        "association_score": identity.association_score,
        "association_margin": identity.association_margin,
        "method": identity.method,
        "occluded": identity.occluded,
        "gap_seconds": identity.gap_seconds,
        "reset_reason": identity.reset_reason,
        "algorithm_version": identity.algorithm_version,
        "visually_verified": identity.visually_verified,
    }


def _person_to_raw(person: PersonObservation, path: str) -> dict[str, Any]:
    if not isinstance(person, PersonObservation):
        raise ContractValidationError(f"{path} must be a PersonObservation")
    return {
        "track_id": person.track_id,
        "detection_id": person.detection_id,
        "identity": _identity_to_raw(person.identity, f"{path}.identity"),
        "pose_origin": person.pose_origin,
        "landmarks": _landmark_map_to_raw(person.landmarks, f"{path}.landmarks"),
        "world_landmarks": (
            None
            if person.world_landmarks is None
            else _landmark_map_to_raw(person.world_landmarks, f"{path}.world_landmarks")
        ),
    }


def _envelope_to_raw(env: ObservationEnvelope) -> dict[str, Any]:
    if not isinstance(env, ObservationEnvelope):
        raise ContractValidationError("Expected ObservationEnvelope instance")
    if not isinstance(env.metadata, Mapping):
        raise ContractValidationError("metadata must be a mapping")
    return {
        "schema_version": env.schema_version,
        "session_id": env.session_id,
        "timestamp_ms": env.timestamp_ms,
        "source": _source_to_raw(env.source),
        "coordinate_system": env.coordinate_system,
        "persons": [_person_to_raw(p, f"persons[{i}]") for i, p in enumerate(env.persons)],
        "unassigned_detections": [
            _person_to_raw(d, f"unassigned_detections[{i}]")
            for i, d in enumerate(env.unassigned_detections)
        ],
        "calibration_ref": env.calibration_ref,
        "metadata": dict(env.metadata),
    }


def _capabilities_to_raw(cap: ProviderCapabilities) -> dict[str, Any]:
    return {
        "provider": cap.provider,
        "model_version": cap.model_version,
        "landmark_schema": cap.landmark_schema,
        "supported_landmarks": list(cap.supported_landmarks),
        "coordinate_systems": list(cap.coordinate_systems),
        "supports_world_landmarks": cap.supports_world_landmarks,
        "supports_multi_person": cap.supports_multi_person,
    }


def _anchor_to_raw(anchor: ManualAnchor, idx: int) -> dict[str, Any]:
    if not isinstance(anchor, ManualAnchor):
        raise ContractValidationError(f"anchors[{idx}] must be a ManualAnchor")
    return {
        "timestamp_ms": anchor.timestamp_ms,
        "track_id": anchor.track_id,
        "label": anchor.label,
        "anchor_id": anchor.anchor_id,
        "source": anchor.source,
    }


def _sequence_to_raw(seq: ObservationSequence) -> dict[str, Any]:
    if not isinstance(seq, ObservationSequence):
        raise ContractValidationError("Expected ObservationSequence instance")
    if seq.capabilities is not None and not isinstance(seq.capabilities, ProviderCapabilities):
        raise ContractValidationError("capabilities must be ProviderCapabilities or None")
    return {
        "schema_version": seq.schema_version,
        "session_id": seq.session_id,
        "source": _source_to_raw(seq.source),
        "observations": [_envelope_to_raw(obs) for obs in seq.observations],
        "tracking_policy": seq.tracking_policy,
        "capabilities": (
            None if seq.capabilities is None else _capabilities_to_raw(seq.capabilities)
        ),
        "anchors": [_anchor_to_raw(a, i) for i, a in enumerate(seq.anchors)],
    }


def _landmark_from_validated(data: dict[str, Any]) -> Landmark:
    return Landmark(
        x=float(data["x"]),
        y=float(data["y"]),
        z=None if data.get("z") is None else float(data["z"]),
        visibility=None if data.get("visibility") is None else float(data["visibility"]),
        presence=None if data.get("presence") is None else float(data["presence"]),
        origin=cast(PoseOrigin, data["origin"]),
    )


def _source_from_validated(data: dict[str, Any]) -> ObservationSource:
    return ObservationSource(
        provider=str(data["provider"]),
        model_version=str(data["model_version"]),
        landmark_schema=str(data["landmark_schema"]),
        width=int(data["width"]),
        height=int(data["height"]),
        model_hash=data.get("model_hash"),
        orientation_degrees=int(data["orientation_degrees"]),
        mirrored=bool(data["mirrored"]),
        pixel_aspect_ratio=float(data["pixel_aspect_ratio"]),
    )


def _identity_from_validated(data: dict[str, Any]) -> IdentityRecord:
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


def _person_from_validated(data: dict[str, Any]) -> PersonObservation:
    world_raw = data.get("world_landmarks")
    return PersonObservation(
        landmarks={k: _landmark_from_validated(v) for k, v in data["landmarks"].items()},
        track_id=data.get("track_id"),
        detection_id=data.get("detection_id"),
        identity=_identity_from_validated(data["identity"]),
        pose_origin=cast(PoseOrigin, data["pose_origin"]),
        world_landmarks=(
            None
            if world_raw is None
            else {k: _landmark_from_validated(v) for k, v in world_raw.items()}
        ),
    )


def _envelope_from_validated(data: dict[str, Any]) -> ObservationEnvelope:
    return ObservationEnvelope(
        schema_version=str(data["schema_version"]),
        session_id=str(data["session_id"]),
        timestamp_ms=int(data["timestamp_ms"]),
        source=_source_from_validated(data["source"]),
        coordinate_system=cast(CoordinateSystem, data["coordinate_system"]),
        persons=tuple(_person_from_validated(p) for p in data["persons"]),
        unassigned_detections=tuple(
            _person_from_validated(d) for d in data["unassigned_detections"]
        ),
        calibration_ref=data.get("calibration_ref"),
        metadata=dict(data["metadata"]),
    )


def _sequence_from_validated(data: dict[str, Any]) -> ObservationSequence:
    cap_raw = data.get("capabilities")
    cap = (
        None
        if cap_raw is None
        else ProviderCapabilities(
            provider=str(cap_raw["provider"]),
            model_version=str(cap_raw["model_version"]),
            landmark_schema=str(cap_raw["landmark_schema"]),
            supported_landmarks=tuple(cap_raw["supported_landmarks"]),
            coordinate_systems=tuple(
                cast(CoordinateSystem, c) for c in cap_raw["coordinate_systems"]
            ),
            supports_world_landmarks=bool(cap_raw["supports_world_landmarks"]),
            supports_multi_person=bool(cap_raw["supports_multi_person"]),
        )
    )
    anchors = tuple(
        ManualAnchor(
            timestamp_ms=int(a["timestamp_ms"]),
            track_id=str(a["track_id"]),
            label=str(a["label"]),
            anchor_id=a.get("anchor_id"),
            source=str(a["source"]),
        )
        for a in data["anchors"]
    )
    return ObservationSequence(
        schema_version=str(data["schema_version"]),
        session_id=str(data["session_id"]),
        source=_source_from_validated(data["source"]),
        observations=tuple(_envelope_from_validated(obs) for obs in data["observations"]),
        tracking_policy=cast(ExternalTrackIdPolicy, data["tracking_policy"]),
        capabilities=cap,
        anchors=anchors,
    )


def _validate_envelope_json_native(raw_json: str, *, strict: bool) -> str:
    try:
        return str(_NATIVE.validate_observation_json(raw_json, strict))
    except ValueError as exc:
        raise ContractValidationError(str(exc)) from exc


def _validate_sequence_json_native(raw_json: str, *, strict: bool) -> str:
    try:
        return str(_NATIVE.validate_sequence_json(raw_json, strict))
    except ValueError as exc:
        raise ContractValidationError(str(exc)) from exc


def validate_observation_envelope(env: ObservationEnvelope) -> ObservationEnvelope:
    """Validate and return a normalized ``ObservationEnvelope`` via Rust."""
    raw_json = _dumps_envelope_fast(env)
    canonical = _validate_envelope_json_native(raw_json, strict=True)
    return _envelope_from_validated(json.loads(canonical))


def validate_observation_sequence(seq: ObservationSequence) -> ObservationSequence:
    """Validate and return a normalized ``ObservationSequence`` via Rust."""
    raw_json = _dumps_checked(_sequence_to_raw(seq), "sequence")
    canonical = _validate_sequence_json_native(raw_json, strict=True)
    return _sequence_from_validated(json.loads(canonical))


def observation_to_dict(env: ObservationEnvelope) -> dict[str, Any]:
    """Serialize a validated ``ObservationEnvelope`` to a JSON-compatible dictionary."""
    raw_json = _dumps_envelope_fast(env)
    canonical = _validate_envelope_json_native(raw_json, strict=True)
    return cast(dict[str, Any], json.loads(canonical))


def observation_from_dict(data: Mapping[str, Any], *, strict: bool = True) -> ObservationEnvelope:
    """Validate and deserialize a dictionary into an ``ObservationEnvelope`` via Rust."""
    if not isinstance(data, Mapping):
        raise ContractValidationError("observation must be an object/mapping")
    raw_json = _dumps_checked(data, "observation")
    canonical = _validate_envelope_json_native(raw_json, strict=strict)
    return _envelope_from_validated(json.loads(canonical))


def observation_to_json(env: ObservationEnvelope) -> str:
    """Serialize an ``ObservationEnvelope`` to strict finite JSON via Rust."""
    raw_json = _dumps_envelope_fast(env)
    return _validate_envelope_json_native(raw_json, strict=True)


def observation_from_json(payload: str, *, strict: bool = True) -> ObservationEnvelope:
    """Parse and validate an ``ObservationEnvelope`` JSON string via Rust."""
    if not isinstance(payload, str):
        raise ContractValidationError("JSON payload must be a string")
    canonical = _validate_envelope_json_native(payload, strict=strict)
    return _envelope_from_validated(json.loads(canonical))


def sequence_to_dict(seq: ObservationSequence) -> dict[str, Any]:
    """Serialize a validated ``ObservationSequence`` to a JSON-compatible dictionary."""
    raw_json = _dumps_checked(_sequence_to_raw(seq), "sequence")
    canonical = _validate_sequence_json_native(raw_json, strict=True)
    return cast(dict[str, Any], json.loads(canonical))


def sequence_from_dict(data: Mapping[str, Any], *, strict: bool = True) -> ObservationSequence:
    """Validate and deserialize a dictionary into an ``ObservationSequence`` via Rust."""
    if not isinstance(data, Mapping):
        raise ContractValidationError("sequence must be an object/mapping")
    raw_json = _dumps_checked(data, "sequence")
    canonical = _validate_sequence_json_native(raw_json, strict=strict)
    return _sequence_from_validated(json.loads(canonical))


def sequence_to_json(seq: ObservationSequence) -> str:
    """Serialize an ``ObservationSequence`` to strict finite JSON via Rust."""
    raw_json = _dumps_checked(_sequence_to_raw(seq), "sequence")
    return _validate_sequence_json_native(raw_json, strict=True)


def sequence_from_json(payload: str, *, strict: bool = True) -> ObservationSequence:
    """Parse and validate an ``ObservationSequence`` JSON string via Rust."""
    if not isinstance(payload, str):
        raise ContractValidationError("JSON payload must be a string")
    canonical = _validate_sequence_json_native(payload, strict=strict)
    return _sequence_from_validated(json.loads(canonical))


def _frame_to_raw(obs: FrameObservation) -> dict[str, Any]:
    return {
        "timestamp": obs.timestamp,
        "width": obs.width,
        "height": obs.height,
        "poses": [_landmark_map_to_raw(pose, f"poses[{i}]") for i, pose in enumerate(obs.poses)],
        "world_poses": [
            _landmark_map_to_raw(wp, f"world_poses[{i}]") if wp else {}
            for i, wp in enumerate(obs.world_poses)
        ],
        "pose_origins": [normalize_pose_origin(o) for o in obs.pose_origins],
    }


def frame_observation_to_envelope(
    obs: FrameObservation,
    *,
    session_id: str = "legacy",
    provider: str = "legacy",
    model_version: str = "unknown",
    landmark_schema: str = "compat_19",
    model_hash: str | None = None,
    coordinate_system: CoordinateSystem = "image_normalized",
    calibration_ref: str | None = None,
) -> ObservationEnvelope:
    """Adapt a legacy ``FrameObservation`` into a validated ``ObservationEnvelope`` via Rust."""
    if not isinstance(obs, FrameObservation):
        raise ContractValidationError("Expected FrameObservation instance")
    if isinstance(obs.timestamp, bool) or not isinstance(obs.timestamp, (int, float)):
        raise ContractValidationError("timestamp_seconds must be a finite number")
    if isinstance(obs.width, bool) or not isinstance(obs.width, int):
        raise ContractValidationError("source.width must be an integer")
    if isinstance(obs.height, bool) or not isinstance(obs.height, int):
        raise ContractValidationError("source.height must be an integer")
    raw_json = _dumps_checked(_frame_to_raw(obs), "frame_observation")
    try:
        canonical = str(
            _NATIVE.frame_json_to_envelope_json(
                raw_json,
                session_id,
                provider,
                model_version,
                landmark_schema,
                model_hash,
                coordinate_system,
                calibration_ref,
            )
        )
    except ValueError as exc:
        raise ContractValidationError(str(exc)) from exc
    return _envelope_from_validated(json.loads(canonical))


def envelope_to_frame_observation(env: ObservationEnvelope) -> FrameObservation:
    """Convert a validated image-space ``ObservationEnvelope`` into ``FrameObservation`` via Rust."""
    raw_json = _dumps_envelope_fast(env)
    try:
        frame_json = str(_NATIVE.envelope_json_to_frame_json(raw_json))
    except ValueError as exc:
        raise ContractValidationError(str(exc)) from exc
    data = json.loads(frame_json)
    return FrameObservation(
        timestamp=float(data["timestamp"]),
        width=int(data["width"]),
        height=int(data["height"]),
        poses=[
            {k: _landmark_from_validated(v) for k, v in pose.items()} for pose in data["poses"]
        ],
        world_poses=[
            {k: _landmark_from_validated(v) for k, v in wp.items()} for wp in data["world_poses"]
        ],
        pose_origins=[cast(PoseOrigin, o) for o in data["pose_origins"]],
    )


def ingest_observation(
    payload: ObservationEnvelope | FrameObservation | Mapping[str, Any] | str,
    *,
    session_id: str = "legacy",
    strict: bool = True,
) -> ObservationEnvelope:
    """Ingest and validate a portable observation or legacy frame with zero vision deps."""
    if isinstance(payload, ObservationEnvelope):
        return validate_observation_envelope(payload)
    if isinstance(payload, FrameObservation):
        return frame_observation_to_envelope(payload, session_id=session_id)
    if isinstance(payload, Mapping):
        return observation_from_dict(payload, strict=strict)
    if isinstance(payload, str):
        return observation_from_json(payload, strict=strict)
    raise ContractValidationError(
        f"Unsupported observation payload type: {type(payload).__name__}"
    )


def ingest_sequence(
    payload: (
        ObservationSequence
        | Sequence[ObservationEnvelope | FrameObservation | Mapping[str, Any]]
        | Mapping[str, Any]
        | str
    ),
    *,
    session_id: str = "legacy",
    source: ObservationSource | None = None,
    tracking_policy: ExternalTrackIdPolicy = "validate_and_preserve",
    strict: bool = True,
) -> ObservationSequence:
    """Ingest and validate an ordered observation sequence with zero vision deps."""
    if isinstance(payload, ObservationSequence):
        return validate_observation_sequence(payload)
    if isinstance(payload, Mapping):
        return sequence_from_dict(payload, strict=strict)
    if isinstance(payload, str):
        return sequence_from_json(payload, strict=strict)
    if isinstance(payload, Sequence):
        if not payload:
            if source is None:
                raise ContractValidationError(
                    "Empty observation sequence requires an explicit ObservationSource"
                )
            return validate_observation_sequence(
                ObservationSequence(
                    session_id=session_id,
                    source=source,
                    observations=(),
                    tracking_policy=tracking_policy,
                )
            )
        envelopes = tuple(
            ingest_observation(item, session_id=session_id, strict=strict) for item in payload
        )
        seq_source = source if source is not None else envelopes[0].source
        return validate_observation_sequence(
            ObservationSequence(
                session_id=envelopes[0].session_id,
                source=seq_source,
                observations=envelopes,
                tracking_policy=tracking_policy,
            )
        )
    raise ContractValidationError(f"Unsupported sequence payload type: {type(payload).__name__}")
