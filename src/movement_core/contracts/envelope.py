"""Versioned wire contracts, strict validation, and base-only landmark ingestion."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

from .identity import (
    VALID_EXTERNAL_TRACK_ID_POLICIES,
    VALID_IDENTITY_STATES,
    VISUAL_EVIDENCE_METHODS,
    ExternalTrackIdPolicy,
    IdentityRecord,
    IdentityState,
    ManualAnchor,
)
from .pose import (
    VALID_POSE_ORIGINS,
    FrameObservation,
    Landmark,
    PoseOrigin,
)
from .profiles import (
    VALID_COORDINATE_SYSTEMS,
    CoordinateSystem,
    ProviderCapabilities,
)

ENVELOPE_SCHEMA_VERSION: Literal["1.0"] = "1.0"
SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({ENVELOPE_SCHEMA_VERSION})
_VALID_ORIENTATIONS: frozenset[int] = frozenset({0, 90, 180, 270})

_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "session_id",
        "timestamp_ms",
        "source",
        "coordinate_system",
        "persons",
        "unassigned_detections",
        "calibration_ref",
        "metadata",
    }
)
_SOURCE_KEYS: frozenset[str] = frozenset(
    {
        "provider",
        "model_version",
        "landmark_schema",
        "width",
        "height",
        "model_hash",
        "orientation_degrees",
        "mirrored",
        "pixel_aspect_ratio",
    }
)
_PERSON_KEYS: frozenset[str] = frozenset(
    {
        "track_id",
        "detection_id",
        "identity",
        "pose_origin",
        "landmarks",
        "world_landmarks",
    }
)
_IDENTITY_KEYS: frozenset[str] = frozenset(
    {
        "status",
        "track_namespace",
        "association_score",
        "association_margin",
        "method",
        "occluded",
        "gap_seconds",
        "reset_reason",
        "algorithm_version",
        "visually_verified",
    }
)
_LANDMARK_KEYS: frozenset[str] = frozenset(
    {"x", "y", "z", "visibility", "presence", "origin"}
)
_SEQUENCE_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "session_id",
        "source",
        "observations",
        "tracking_policy",
        "capabilities",
        "anchors",
    }
)
_CAPABILITY_KEYS: frozenset[str] = frozenset(
    {
        "provider",
        "model_version",
        "landmark_schema",
        "supported_landmarks",
        "coordinate_systems",
        "supports_world_landmarks",
        "supports_multi_person",
    }
)
_ANCHOR_KEYS: frozenset[str] = frozenset(
    {"timestamp_ms", "track_id", "label", "anchor_id", "source"}
)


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
    """Convert non-negative finite seconds into integer milliseconds."""
    sec = _require_finite_float(seconds, "timestamp_seconds", minimum=0.0)
    return round(sec * 1000.0)


def timestamp_ms_to_seconds(timestamp_ms: int) -> float:
    """Convert non-negative integer milliseconds into seconds."""
    ms = _require_int(timestamp_ms, "timestamp_ms", minimum=0)
    return ms / 1000.0


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError(f"{field_name} must be a non-empty string")
    return value


def _require_optional_non_empty_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_non_empty_str(value, field_name)


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ContractValidationError(f"{field_name} must be a boolean")
    return value


def _require_int(value: Any, field_name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(f"{field_name} must be an integer")
    if minimum is not None and value < minimum:
        raise ContractValidationError(f"{field_name} must be >= {minimum}")
    return value


def _require_finite_float(
    value: Any,
    field_name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(f"{field_name} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise ContractValidationError(f"{field_name} must be finite (got {value!r})")
    if strictly_positive and num <= 0.0:
        raise ContractValidationError(f"{field_name} must be > 0")
    if minimum is not None and num < minimum:
        raise ContractValidationError(f"{field_name} must be >= {minimum}")
    if maximum is not None and num > maximum:
        raise ContractValidationError(f"{field_name} must be <= {maximum}")
    return num


def _require_optional_finite_float(
    value: Any,
    field_name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if value is None:
        return None
    return _require_finite_float(value, field_name, minimum=minimum, maximum=maximum)


def _validate_metadata_value(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise ContractValidationError(f"{path} must not contain raw binary bytes")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractValidationError(f"{path} must not contain non-finite float")
        return value
    if isinstance(value, (list, tuple)):
        return [_validate_metadata_value(item, f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ContractValidationError(f"{path} keys must be strings")
            out[k] = _validate_metadata_value(v, f"{path}.{k}")
        return out
    raise ContractValidationError(f"{path} contains non-JSON value of type {type(value).__name__}")


def _check_known_keys(
    mapping: Mapping[str, Any],
    allowed: frozenset[str],
    context: str,
    strict: bool,
) -> None:
    if not strict:
        return
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        raise ContractValidationError(f"Unknown field(s) in {context}: {', '.join(unknown)}")


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{context} must be an object/mapping")
    return value


def _validate_landmark(lm: Landmark, path: str) -> Landmark:
    if not isinstance(lm, Landmark):
        raise ContractValidationError(f"{path} must be a Landmark")
    x = _require_finite_float(lm.x, f"{path}.x")
    y = _require_finite_float(lm.y, f"{path}.y")
    z = _require_optional_finite_float(lm.z, f"{path}.z")
    vis = _require_optional_finite_float(
        lm.visibility, f"{path}.visibility", minimum=0.0, maximum=1.0
    )
    pres = _require_optional_finite_float(
        lm.presence, f"{path}.presence", minimum=0.0, maximum=1.0
    )
    if lm.origin not in VALID_POSE_ORIGINS:
        raise ContractValidationError(f"{path}.origin unsupported: {lm.origin!r}")
    return Landmark(x=x, y=y, visibility=vis, presence=pres, z=z, origin=lm.origin)


def _validate_landmark_map(
    landmarks: Mapping[str, Landmark],
    path: str,
) -> dict[str, Landmark]:
    if not isinstance(landmarks, Mapping):
        raise ContractValidationError(f"{path} must be a mapping of landmark names to Landmark")
    validated: dict[str, Landmark] = {}
    for name, lm in landmarks.items():
        key = _require_non_empty_str(name, f"{path} landmark name")
        validated[key] = _validate_landmark(lm, f"{path}.{key}")
    return validated


def _validate_source(source: ObservationSource) -> ObservationSource:
    if not isinstance(source, ObservationSource):
        raise ContractValidationError("source must be an ObservationSource")
    provider = _require_non_empty_str(source.provider, "source.provider")
    model_version = _require_non_empty_str(source.model_version, "source.model_version")
    landmark_schema = _require_non_empty_str(source.landmark_schema, "source.landmark_schema")
    width = _require_int(source.width, "source.width", minimum=1)
    height = _require_int(source.height, "source.height", minimum=1)
    model_hash = _require_optional_non_empty_str(source.model_hash, "source.model_hash")
    orientation = _require_int(source.orientation_degrees, "source.orientation_degrees")
    if orientation not in _VALID_ORIENTATIONS:
        raise ContractValidationError(
            "source.orientation_degrees must be one of 0, 90, 180, 270"
        )
    mirrored = _require_bool(source.mirrored, "source.mirrored")
    aspect = _require_finite_float(
        source.pixel_aspect_ratio,
        "source.pixel_aspect_ratio",
        strictly_positive=True,
    )
    return ObservationSource(
        provider=provider,
        model_version=model_version,
        landmark_schema=landmark_schema,
        width=width,
        height=height,
        model_hash=model_hash,
        orientation_degrees=orientation,
        mirrored=mirrored,
        pixel_aspect_ratio=aspect,
    )


def _validate_identity(identity: IdentityRecord, path: str) -> IdentityRecord:
    if not isinstance(identity, IdentityRecord):
        raise ContractValidationError(f"{path} must be an IdentityRecord")
    if identity.status not in VALID_IDENTITY_STATES:
        raise ContractValidationError(f"{path}.status unsupported: {identity.status!r}")
    track_ns = _require_optional_non_empty_str(identity.track_namespace, f"{path}.track_namespace")
    assoc_score = _require_optional_finite_float(
        identity.association_score, f"{path}.association_score"
    )
    assoc_margin = _require_optional_finite_float(
        identity.association_margin, f"{path}.association_margin"
    )
    method = _require_non_empty_str(identity.method, f"{path}.method")
    occluded = _require_bool(identity.occluded, f"{path}.occluded")
    gap_seconds = _require_optional_finite_float(
        identity.gap_seconds, f"{path}.gap_seconds", minimum=0.0
    )
    reset_reason = _require_optional_non_empty_str(identity.reset_reason, f"{path}.reset_reason")
    alg_version = _require_optional_non_empty_str(
        identity.algorithm_version, f"{path}.algorithm_version"
    )
    visually_verified = _require_bool(identity.visually_verified, f"{path}.visually_verified")
    if visually_verified:
        if identity.status not in {"confirmed", "reacquired"}:
            raise ContractValidationError(
                f"{path}.visually_verified requires status 'confirmed' or 'reacquired'"
            )
        if occluded:
            raise ContractValidationError(
                f"{path}.visually_verified cannot be True when occluded is True"
            )
        if method not in VISUAL_EVIDENCE_METHODS:
            raise ContractValidationError(
                f"{path}.visually_verified requires an approved visual method (got {method!r})"
            )
        if alg_version is None or assoc_score is None:
            raise ContractValidationError(
                f"{path}.visually_verified requires non-null algorithm_version and association_score"
            )
    return IdentityRecord(
        status=identity.status,
        track_namespace=track_ns,
        association_score=assoc_score,
        association_margin=assoc_margin,
        method=method,
        occluded=occluded,
        gap_seconds=gap_seconds,
        reset_reason=reset_reason,
        algorithm_version=alg_version,
        visually_verified=visually_verified,
    )


def _validate_person(
    person: PersonObservation,
    path: str,
    *,
    allow_track_id: bool,
) -> PersonObservation:
    if not isinstance(person, PersonObservation):
        raise ContractValidationError(f"{path} must be a PersonObservation")
    track_id = _require_optional_non_empty_str(person.track_id, f"{path}.track_id")
    if not allow_track_id and track_id is not None:
        raise ContractValidationError(f"{path}.track_id must be None for unassigned_detections")
    detection_id = _require_optional_non_empty_str(person.detection_id, f"{path}.detection_id")
    identity = _validate_identity(person.identity, f"{path}.identity")
    if track_id is not None and identity.track_namespace is None:
        raise ContractValidationError(
            f"{path}.identity.track_namespace is required when track_id is non-null"
        )
    if person.pose_origin not in VALID_POSE_ORIGINS:
        raise ContractValidationError(f"{path}.pose_origin unsupported: {person.pose_origin!r}")
    landmarks = _validate_landmark_map(person.landmarks, f"{path}.landmarks")
    if identity.visually_verified:
        if track_id is None:
            raise ContractValidationError(
                f"{path}.identity.visually_verified requires non-null track_id"
            )
        if person.pose_origin not in {"detected", "crop_detected"}:
            raise ContractValidationError(
                f"{path}.identity.visually_verified requires observed pose_origin "
                "('detected' or 'crop_detected')"
            )
        if not landmarks or not any(
            lm.origin in {"detected", "crop_detected"} for lm in landmarks.values()
        ):
            raise ContractValidationError(
                f"{path}.identity.visually_verified requires at least one observed landmark"
            )
    world_landmarks = (
        None
        if person.world_landmarks is None
        else _validate_landmark_map(person.world_landmarks, f"{path}.world_landmarks")
    )
    return PersonObservation(
        landmarks=landmarks,
        track_id=track_id,
        detection_id=detection_id,
        identity=identity,
        pose_origin=person.pose_origin,
        world_landmarks=world_landmarks,
    )


def validate_observation_envelope(env: ObservationEnvelope) -> ObservationEnvelope:
    """Validate and return a normalized ``ObservationEnvelope``."""
    if not isinstance(env, ObservationEnvelope):
        raise ContractValidationError("Expected ObservationEnvelope instance")
    if not isinstance(env.schema_version, str) or env.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ContractValidationError(f"Unsupported schema_version: {env.schema_version!r}")
    session_id = _require_non_empty_str(env.session_id, "session_id")
    timestamp_ms = _require_int(env.timestamp_ms, "timestamp_ms", minimum=0)
    source = _validate_source(env.source)
    if env.coordinate_system not in VALID_COORDINATE_SYSTEMS:
        raise ContractValidationError(f"Unsupported coordinate_system: {env.coordinate_system!r}")
    calibration_ref = _require_optional_non_empty_str(env.calibration_ref, "calibration_ref")
    if not isinstance(env.metadata, Mapping):
        raise ContractValidationError("metadata must be a mapping")
    metadata = _validate_metadata_value(env.metadata, "metadata")

    seen_track_ids: set[str] = set()
    persons: list[PersonObservation] = []
    for idx, person in enumerate(env.persons):
        vp = _validate_person(person, f"persons[{idx}]", allow_track_id=True)
        if vp.track_id is not None:
            if vp.track_id in seen_track_ids:
                raise ContractValidationError(f"Duplicate track_id in frame: {vp.track_id!r}")
            seen_track_ids.add(vp.track_id)
        persons.append(vp)

    unassigned: list[PersonObservation] = []
    for idx, det in enumerate(env.unassigned_detections):
        unassigned.append(
            _validate_person(det, f"unassigned_detections[{idx}]", allow_track_id=False)
        )

    return ObservationEnvelope(
        session_id=session_id,
        timestamp_ms=timestamp_ms,
        source=source,
        coordinate_system=env.coordinate_system,
        persons=tuple(persons),
        unassigned_detections=tuple(unassigned),
        schema_version=env.schema_version,
        calibration_ref=calibration_ref,
        metadata=metadata,
    )


def _validate_anchor(anchor: ManualAnchor, idx: int) -> ManualAnchor:
    if not isinstance(anchor, ManualAnchor):
        raise ContractValidationError(f"anchors[{idx}] must be a ManualAnchor")
    return ManualAnchor(
        timestamp_ms=_require_int(anchor.timestamp_ms, f"anchors[{idx}].timestamp_ms", minimum=0),
        track_id=_require_non_empty_str(anchor.track_id, f"anchors[{idx}].track_id"),
        label=_require_non_empty_str(anchor.label, f"anchors[{idx}].label"),
        anchor_id=_require_optional_non_empty_str(anchor.anchor_id, f"anchors[{idx}].anchor_id"),
        source=_require_non_empty_str(anchor.source, f"anchors[{idx}].source"),
    )


def validate_observation_sequence(seq: ObservationSequence) -> ObservationSequence:
    """Validate and return a normalized ``ObservationSequence``."""
    if not isinstance(seq, ObservationSequence):
        raise ContractValidationError("Expected ObservationSequence instance")
    if not isinstance(seq.schema_version, str) or seq.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ContractValidationError(f"Unsupported schema_version: {seq.schema_version!r}")
    session_id = _require_non_empty_str(seq.session_id, "session_id")
    source = _validate_source(seq.source)
    if seq.tracking_policy not in VALID_EXTERNAL_TRACK_ID_POLICIES:
        raise ContractValidationError(f"Unsupported tracking_policy: {seq.tracking_policy!r}")
    if seq.capabilities is not None and not isinstance(seq.capabilities, ProviderCapabilities):
        raise ContractValidationError("capabilities must be ProviderCapabilities or None")

    observations: list[ObservationEnvelope] = []
    prev_ts: int | None = None
    for idx, obs in enumerate(seq.observations):
        vobs = validate_observation_envelope(obs)
        if vobs.session_id != session_id:
            raise ContractValidationError(
                f"observations[{idx}].session_id ({vobs.session_id!r}) != {session_id!r}"
            )
        if prev_ts is not None and vobs.timestamp_ms < prev_ts:
            raise ContractValidationError(
                f"Non-monotonic timestamps in sequence at index {idx}: "
                f"{vobs.timestamp_ms} < {prev_ts}"
            )
        prev_ts = vobs.timestamp_ms
        observations.append(vobs)

    anchors: list[ManualAnchor] = []
    track_to_label: dict[tuple[int, str], str] = {}
    label_to_track: dict[tuple[int, str], str] = {}
    for idx, anchor in enumerate(seq.anchors):
        va = _validate_anchor(anchor, idx)
        tk_key = (va.timestamp_ms, va.track_id)
        lb_key = (va.timestamp_ms, va.label)
        if tk_key in track_to_label and track_to_label[tk_key] != va.label:
            raise ContractValidationError(
                f"Contradictory anchor for track_id={va.track_id!r} at {va.timestamp_ms}ms"
            )
        if lb_key in label_to_track and label_to_track[lb_key] != va.track_id:
            raise ContractValidationError(
                f"Contradictory anchor for label={va.label!r} at {va.timestamp_ms}ms"
            )
        track_to_label[tk_key] = va.label
        label_to_track[lb_key] = va.track_id
        anchors.append(va)

    return ObservationSequence(
        session_id=session_id,
        source=source,
        observations=tuple(observations),
        schema_version=seq.schema_version,
        tracking_policy=seq.tracking_policy,
        capabilities=seq.capabilities,
        anchors=tuple(anchors),
    )


def _landmark_to_dict(lm: Landmark) -> dict[str, Any]:
    return {
        "x": lm.x,
        "y": lm.y,
        "z": lm.z,
        "visibility": lm.visibility,
        "presence": lm.presence,
        "origin": lm.origin,
    }


def _landmark_from_dict(data: Any, path: str, *, strict: bool) -> Landmark:
    obj = _require_mapping(data, path)
    _check_known_keys(obj, _LANDMARK_KEYS, path, strict)
    if "x" not in obj or "y" not in obj:
        raise ContractValidationError(f"{path} must contain 'x' and 'y'")
    origin_raw = obj.get("origin", "detected")
    if not isinstance(origin_raw, str) or origin_raw not in VALID_POSE_ORIGINS:
        raise ContractValidationError(f"{path}.origin unsupported: {origin_raw!r}")
    return _validate_landmark(
        Landmark(
            x=obj["x"],
            y=obj["y"],
            z=obj.get("z"),
            visibility=obj.get("visibility"),
            presence=obj.get("presence"),
            origin=cast(PoseOrigin, origin_raw),
        ),
        path,
    )


def _source_to_dict(source: ObservationSource) -> dict[str, Any]:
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


def _source_from_dict(data: Any, *, strict: bool) -> ObservationSource:
    obj = _require_mapping(data, "source")
    _check_known_keys(obj, _SOURCE_KEYS, "source", strict)
    for req in ("provider", "model_version", "landmark_schema", "width", "height"):
        if req not in obj:
            raise ContractValidationError(f"source.{req} is required")
    return _validate_source(
        ObservationSource(
            provider=obj["provider"],
            model_version=obj["model_version"],
            landmark_schema=obj["landmark_schema"],
            width=obj["width"],
            height=obj["height"],
            model_hash=obj.get("model_hash"),
            orientation_degrees=obj.get("orientation_degrees", 0),
            mirrored=obj.get("mirrored", False),
            pixel_aspect_ratio=obj.get("pixel_aspect_ratio", 1.0),
        )
    )


def _identity_to_dict(identity: IdentityRecord) -> dict[str, Any]:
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


def _identity_from_dict(data: Any, path: str, *, strict: bool) -> IdentityRecord:
    if data is None:
        return IdentityRecord()
    obj = _require_mapping(data, path)
    _check_known_keys(obj, _IDENTITY_KEYS, path, strict)
    status_raw = obj.get("status", "legacy_unknown")
    if not isinstance(status_raw, str) or status_raw not in VALID_IDENTITY_STATES:
        raise ContractValidationError(f"{path}.status unsupported: {status_raw!r}")
    return _validate_identity(
        IdentityRecord(
            status=cast(IdentityState, status_raw),
            track_namespace=obj.get("track_namespace"),
            association_score=obj.get("association_score"),
            association_margin=obj.get("association_margin"),
            method=obj.get("method", "legacy_unverified"),
            occluded=obj.get("occluded", False),
            gap_seconds=obj.get("gap_seconds"),
            reset_reason=obj.get("reset_reason"),
            algorithm_version=obj.get("algorithm_version"),
            visually_verified=obj.get("visually_verified", False),
        ),
        path,
    )


def _person_to_dict(person: PersonObservation) -> dict[str, Any]:
    return {
        "track_id": person.track_id,
        "detection_id": person.detection_id,
        "identity": _identity_to_dict(person.identity),
        "pose_origin": person.pose_origin,
        "landmarks": {name: _landmark_to_dict(lm) for name, lm in person.landmarks.items()},
        "world_landmarks": (
            None
            if person.world_landmarks is None
            else {name: _landmark_to_dict(lm) for name, lm in person.world_landmarks.items()}
        ),
    }


def _person_from_dict(
    data: Any, path: str, *, strict: bool, allow_track_id: bool
) -> PersonObservation:
    obj = _require_mapping(data, path)
    _check_known_keys(obj, _PERSON_KEYS, path, strict)
    if "landmarks" not in obj:
        raise ContractValidationError(f"{path}.landmarks is required")
    lm_map_raw = _require_mapping(obj["landmarks"], f"{path}.landmarks")
    landmarks = {
        _require_non_empty_str(name, f"{path}.landmarks name"): _landmark_from_dict(
            lm_data, f"{path}.landmarks.{name}", strict=strict
        )
        for name, lm_data in lm_map_raw.items()
    }
    world_raw = obj.get("world_landmarks")
    world_landmarks: dict[str, Landmark] | None = None
    if world_raw is not None:
        w_map = _require_mapping(world_raw, f"{path}.world_landmarks")
        world_landmarks = {
            _require_non_empty_str(name, f"{path}.world_landmarks name"): _landmark_from_dict(
                lm_data, f"{path}.world_landmarks.{name}", strict=strict
            )
            for name, lm_data in w_map.items()
        }
    pose_origin_raw = obj.get("pose_origin", "detected")
    if not isinstance(pose_origin_raw, str) or pose_origin_raw not in VALID_POSE_ORIGINS:
        raise ContractValidationError(f"{path}.pose_origin unsupported: {pose_origin_raw!r}")
    return _validate_person(
        PersonObservation(
            landmarks=landmarks,
            track_id=obj.get("track_id"),
            detection_id=obj.get("detection_id"),
            identity=_identity_from_dict(obj.get("identity"), f"{path}.identity", strict=strict),
            pose_origin=cast(PoseOrigin, pose_origin_raw),
            world_landmarks=world_landmarks,
        ),
        path,
        allow_track_id=allow_track_id,
    )


def observation_to_dict(env: ObservationEnvelope) -> dict[str, Any]:
    """Serialize a validated ``ObservationEnvelope`` to a JSON-compatible dictionary."""
    valid = validate_observation_envelope(env)
    return {
        "schema_version": valid.schema_version,
        "session_id": valid.session_id,
        "timestamp_ms": valid.timestamp_ms,
        "source": _source_to_dict(valid.source),
        "coordinate_system": valid.coordinate_system,
        "persons": [_person_to_dict(p) for p in valid.persons],
        "unassigned_detections": [_person_to_dict(d) for d in valid.unassigned_detections],
        "calibration_ref": valid.calibration_ref,
        "metadata": _validate_metadata_value(valid.metadata, "metadata"),
    }


def _reject_json_constant(token: str) -> Any:
    raise ContractValidationError(f"Non-standard JSON numeric constant {token!r} is forbidden")


def observation_from_dict(data: Mapping[str, Any], *, strict: bool = True) -> ObservationEnvelope:
    """Validate and deserialize a dictionary into an ``ObservationEnvelope``."""
    obj = _require_mapping(data, "observation")
    _check_known_keys(obj, _ENVELOPE_KEYS, "observation", strict)
    for req in ("schema_version", "session_id", "timestamp_ms", "source"):
        if req not in obj:
            raise ContractValidationError(f"observation.{req} is required")
    schema_version = _require_non_empty_str(obj["schema_version"], "observation.schema_version")
    coord_raw = obj.get("coordinate_system", "image_normalized")
    if not isinstance(coord_raw, str) or coord_raw not in VALID_COORDINATE_SYSTEMS:
        raise ContractValidationError(f"Unsupported coordinate_system: {coord_raw!r}")
    persons_raw = obj.get("persons", [])
    if not isinstance(persons_raw, list):
        raise ContractValidationError("observation.persons must be a list")
    unassigned_raw = obj.get("unassigned_detections", [])
    if not isinstance(unassigned_raw, list):
        raise ContractValidationError("observation.unassigned_detections must be a list")
    metadata_raw = obj.get("metadata", {})
    if not isinstance(metadata_raw, Mapping):
        raise ContractValidationError("observation.metadata must be an object/mapping")

    return validate_observation_envelope(
        ObservationEnvelope(
            schema_version=schema_version,
            session_id=obj["session_id"],
            timestamp_ms=obj["timestamp_ms"],
            source=_source_from_dict(obj["source"], strict=strict),
            coordinate_system=cast(CoordinateSystem, coord_raw),
            persons=tuple(
                _person_from_dict(p, f"persons[{i}]", strict=strict, allow_track_id=True)
                for i, p in enumerate(persons_raw)
            ),
            unassigned_detections=tuple(
                _person_from_dict(
                    d, f"unassigned_detections[{i}]", strict=strict, allow_track_id=False
                )
                for i, d in enumerate(unassigned_raw)
            ),
            calibration_ref=obj.get("calibration_ref"),
            metadata=dict(metadata_raw),
        )
    )


def observation_to_json(env: ObservationEnvelope) -> str:
    """Serialize an ``ObservationEnvelope`` to strict finite JSON (NaN/Inf forbidden)."""
    return json.dumps(observation_to_dict(env), allow_nan=False, separators=(",", ":"))


def observation_from_json(payload: str, *, strict: bool = True) -> ObservationEnvelope:
    """Parse and validate an ``ObservationEnvelope`` JSON string."""
    if not isinstance(payload, str):
        raise ContractValidationError("JSON payload must be a string")
    try:
        parsed = json.loads(payload, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ContractValidationError(f"Invalid observation JSON: {exc}") from exc
    return observation_from_dict(parsed, strict=strict)


def _capabilities_to_dict(cap: ProviderCapabilities) -> dict[str, Any]:
    return {
        "provider": cap.provider,
        "model_version": cap.model_version,
        "landmark_schema": cap.landmark_schema,
        "supported_landmarks": list(cap.supported_landmarks),
        "coordinate_systems": list(cap.coordinate_systems),
        "supports_world_landmarks": cap.supports_world_landmarks,
        "supports_multi_person": cap.supports_multi_person,
    }


def _capabilities_from_dict(data: Any, *, strict: bool) -> ProviderCapabilities:
    obj = _require_mapping(data, "capabilities")
    _check_known_keys(obj, _CAPABILITY_KEYS, "capabilities", strict)
    for req in ("provider", "model_version", "landmark_schema", "supported_landmarks"):
        if req not in obj:
            raise ContractValidationError(f"capabilities.{req} is required")
    lm_list = obj["supported_landmarks"]
    if not isinstance(lm_list, list):
        raise ContractValidationError("capabilities.supported_landmarks must be a list")
    coords_raw = obj.get("coordinate_systems", ["image_normalized"])
    if not isinstance(coords_raw, list):
        raise ContractValidationError("capabilities.coordinate_systems must be a list")
    try:
        return ProviderCapabilities(
            provider=obj["provider"],
            model_version=obj["model_version"],
            landmark_schema=obj["landmark_schema"],
            supported_landmarks=tuple(lm_list),
            coordinate_systems=tuple(cast(CoordinateSystem, c) for c in coords_raw),
            supports_world_landmarks=obj.get("supports_world_landmarks", False),
            supports_multi_person=obj.get("supports_multi_person", True),
        )
    except ValueError as exc:
        raise ContractValidationError(str(exc)) from exc


def _anchor_to_dict(anchor: ManualAnchor) -> dict[str, Any]:
    return {
        "timestamp_ms": anchor.timestamp_ms,
        "track_id": anchor.track_id,
        "label": anchor.label,
        "anchor_id": anchor.anchor_id,
        "source": anchor.source,
    }


def _anchor_from_dict(data: Any, idx: int, *, strict: bool) -> ManualAnchor:
    path = f"anchors[{idx}]"
    obj = _require_mapping(data, path)
    _check_known_keys(obj, _ANCHOR_KEYS, path, strict)
    for req in ("timestamp_ms", "track_id", "label"):
        if req not in obj:
            raise ContractValidationError(f"{path}.{req} is required")
    return _validate_anchor(
        ManualAnchor(
            timestamp_ms=obj["timestamp_ms"],
            track_id=obj["track_id"],
            label=obj["label"],
            anchor_id=obj.get("anchor_id"),
            source=obj.get("source", "user"),
        ),
        idx,
    )


def sequence_to_dict(seq: ObservationSequence) -> dict[str, Any]:
    """Serialize a validated ``ObservationSequence`` to a JSON-compatible dictionary."""
    valid = validate_observation_sequence(seq)
    return {
        "schema_version": valid.schema_version,
        "session_id": valid.session_id,
        "source": _source_to_dict(valid.source),
        "observations": [observation_to_dict(obs) for obs in valid.observations],
        "tracking_policy": valid.tracking_policy,
        "capabilities": (
            None if valid.capabilities is None else _capabilities_to_dict(valid.capabilities)
        ),
        "anchors": [_anchor_to_dict(a) for a in valid.anchors],
    }


def sequence_from_dict(data: Mapping[str, Any], *, strict: bool = True) -> ObservationSequence:
    """Validate and deserialize a dictionary into an ``ObservationSequence``."""
    obj = _require_mapping(data, "sequence")
    _check_known_keys(obj, _SEQUENCE_KEYS, "sequence", strict)
    for req in ("schema_version", "session_id", "source", "observations"):
        if req not in obj:
            raise ContractValidationError(f"sequence.{req} is required")
    schema_version = _require_non_empty_str(obj["schema_version"], "sequence.schema_version")
    obs_raw = obj["observations"]
    if not isinstance(obs_raw, list):
        raise ContractValidationError("sequence.observations must be a list")
    policy_raw = obj.get("tracking_policy", "validate_and_preserve")
    if not isinstance(policy_raw, str) or policy_raw not in VALID_EXTERNAL_TRACK_ID_POLICIES:
        raise ContractValidationError(f"Unsupported tracking_policy: {policy_raw!r}")
    cap_raw = obj.get("capabilities")
    anchors_raw = obj.get("anchors", [])
    if not isinstance(anchors_raw, list):
        raise ContractValidationError("sequence.anchors must be a list")

    return validate_observation_sequence(
        ObservationSequence(
            schema_version=schema_version,
            session_id=obj["session_id"],
            source=_source_from_dict(obj["source"], strict=strict),
            observations=tuple(observation_from_dict(item, strict=strict) for item in obs_raw),
            tracking_policy=cast(ExternalTrackIdPolicy, policy_raw),
            capabilities=(
                None if cap_raw is None else _capabilities_from_dict(cap_raw, strict=strict)
            ),
            anchors=tuple(
                _anchor_from_dict(a, i, strict=strict) for i, a in enumerate(anchors_raw)
            ),
        )
    )


def sequence_to_json(seq: ObservationSequence) -> str:
    """Serialize an ``ObservationSequence`` to strict finite JSON (NaN/Inf forbidden)."""
    return json.dumps(sequence_to_dict(seq), allow_nan=False, separators=(",", ":"))


def sequence_from_json(payload: str, *, strict: bool = True) -> ObservationSequence:
    """Parse and validate an ``ObservationSequence`` JSON string."""
    if not isinstance(payload, str):
        raise ContractValidationError("JSON payload must be a string")
    try:
        parsed = json.loads(payload, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ContractValidationError(f"Invalid sequence JSON: {exc}") from exc
    return sequence_from_dict(parsed, strict=strict)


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
    """Adapt a legacy ``FrameObservation`` into a validated ``ObservationEnvelope``.

    Legacy inputs carry no persistent visual identity verification, so every person is
    emitted with ``track_id=None``, ``status="legacy_unknown"``, and
    ``visually_verified=False``.
    """
    if not isinstance(obs, FrameObservation):
        raise ContractValidationError("Expected FrameObservation instance")
    if coordinate_system != "image_normalized":
        raise ContractValidationError(
            "frame_observation_to_envelope only supports coordinate_system='image_normalized'"
        )
    persons: list[PersonObservation] = []
    inferred_indices: list[int] = []
    for idx, pose in enumerate(obs.poses):
        if idx >= len(obs.pose_origins):
            inferred_indices.append(idx)
        world = (
            dict(obs.world_poses[idx])
            if idx < len(obs.world_poses) and obs.world_poses[idx]
            else None
        )
        persons.append(
            PersonObservation(
                landmarks=dict(pose),
                track_id=None,
                detection_id=f"det-{idx}",
                identity=IdentityRecord(
                    status="legacy_unknown",
                    track_namespace=None,
                    method="legacy_unverified",
                    visually_verified=False,
                ),
                pose_origin=obs.pose_origin_at(idx),
                world_landmarks=world,
            )
        )
    metadata: dict[str, Any] = (
        {"inferred_pose_origin_indices": inferred_indices} if inferred_indices else {}
    )
    return validate_observation_envelope(
        ObservationEnvelope(
            schema_version=ENVELOPE_SCHEMA_VERSION,
            session_id=session_id,
            timestamp_ms=seconds_to_timestamp_ms(obs.timestamp),
            source=ObservationSource(
                provider=provider,
                model_version=model_version,
                landmark_schema=landmark_schema,
                width=obs.width,
                height=obs.height,
                model_hash=model_hash,
            ),
            coordinate_system=coordinate_system,
            persons=tuple(persons),
            calibration_ref=calibration_ref,
            metadata=metadata,
        )
    )


def envelope_to_frame_observation(env: ObservationEnvelope) -> FrameObservation:
    """Convert a validated image-space ``ObservationEnvelope`` into ``FrameObservation``.

    Legacy ``FrameObservation`` assumes upright (``orientation_degrees=0``),
    unmirrored (``mirrored=False``), normalized ``[0, 1]`` image coordinates:
    - ``image_normalized`` is passed through after verifying upright unmirrored orientation.
    - ``image_pixels`` (requiring square pixels ``pixel_aspect_ratio=1.0``) is normalized by
      dividing ``x`` by ``source.width`` and ``y`` by ``source.height``.
    - ``world_person_local`` and transformed image spaces are rejected explicitly.
    """
    valid = validate_observation_envelope(env)
    if valid.coordinate_system == "world_person_local":
        raise ContractValidationError(
            "coordinate_system 'world_person_local' cannot be converted to FrameObservation"
        )
    if valid.source.orientation_degrees != 0 or valid.source.mirrored:
        raise ContractValidationError(
            "Legacy FrameObservation requires orientation_degrees=0 and mirrored=False"
        )
    if not math.isclose(valid.source.pixel_aspect_ratio, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ContractValidationError(
            "Legacy FrameObservation conversion requires pixel_aspect_ratio == 1.0"
        )
    if valid.coordinate_system == "image_pixels":
        w = float(valid.source.width)
        h = float(valid.source.height)
        poses = [
            {name: replace(lm, x=lm.x / w, y=lm.y / h) for name, lm in p.landmarks.items()}
            for p in valid.persons
        ]
    else:
        poses = [dict(p.landmarks) for p in valid.persons]
    raw_inferred = valid.metadata.get("inferred_pose_origin_indices")
    inferred_indices = (
        [
            item
            for item in raw_inferred
            if isinstance(item, int) and not isinstance(item, bool) and 0 <= item < len(valid.persons)
        ]
        if isinstance(raw_inferred, Sequence) and not isinstance(raw_inferred, str | bytes)
        else []
    )
    if inferred_indices:
        inferred_set = set(inferred_indices)
        first_inferred = min(inferred_set)
        if inferred_set != set(range(first_inferred, len(valid.persons))):
            raise ContractValidationError(
                "Cannot convert sparse inferred_pose_origin_indices to FrameObservation "
                "without dropping authoritative pose_origin"
            )
        pose_origins: list[PoseOrigin] = [
            valid.persons[i].pose_origin for i in range(first_inferred)
        ]
    else:
        pose_origins = [p.pose_origin for p in valid.persons]
    has_world = any(p.world_landmarks is not None for p in valid.persons)
    world_poses = (
        [dict(p.world_landmarks) if p.world_landmarks is not None else {} for p in valid.persons]
        if has_world
        else []
    )
    return FrameObservation(
        timestamp=valid.timestamp_seconds,
        width=valid.source.width,
        height=valid.source.height,
        poses=poses,
        world_poses=world_poses,
        pose_origins=pose_origins,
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
