"""Unit & round-trip contract tests for Stage 2 wire schemas and ingestion."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from movement_core import (
    ENVELOPE_SCHEMA_VERSION,
    LANDMARK_PROFILE_COMPAT_19,
    LANDMARK_PROFILE_MEDIAPIPE_33,
    ContractValidationError,
    FrameObservation,
    IdentityRecord,
    Landmark,
    ManualAnchor,
    ObservationEnvelope,
    ObservationSequence,
    ObservationSource,
    PersonObservation,
    ProviderCapabilities,
    calculate,
    envelope_to_frame_observation,
    frame_observation_to_envelope,
    ingest_observation,
    ingest_sequence,
    observation_from_dict,
    observation_from_json,
    observation_to_dict,
    observation_to_json,
    pixel,
    reliable,
    seconds_to_timestamp_ms,
    sequence_from_dict,
    sequence_from_json,
    sequence_to_dict,
    sequence_to_json,
    timestamp_ms_to_seconds,
    torso_axis_alignment,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SCHEMAS_DIR = Path(__file__).resolve().parents[2] / "schemas"
GOLDEN: dict[str, Any] = json.loads((FIXTURES_DIR / "stage2_wire_golden.json").read_text("utf-8"))


def _resolve_schema_ref(
    ref: str,
    schemas_by_name: dict[str, dict[str, Any]],
    current_schema: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    file_part, _, pointer = ref.partition("#")
    target_root = schemas_by_name[file_part] if file_part else current_schema
    node: Any = target_root
    if pointer:
        for token in pointer.lstrip("/").split("/"):
            node = node[token]
    assert isinstance(node, dict)
    return node, target_root


def _matches_json_type(instance: Any, expected: str) -> bool:
    if expected == "null":
        return instance is None
    if expected == "boolean":
        return isinstance(instance, bool)
    if expected == "integer":
        return isinstance(instance, int) and not isinstance(instance, bool)
    if expected == "number":
        return isinstance(instance, (int, float)) and not isinstance(instance, bool)
    if expected == "string":
        return isinstance(instance, str)
    if expected == "array":
        return isinstance(instance, list)
    if expected == "object":
        return isinstance(instance, dict)
    raise AssertionError(f"Unsupported JSON type: {expected!r}")


def _validate_json_schema(
    instance: Any,
    schema: dict[str, Any],
    schemas_by_name: dict[str, dict[str, Any]],
    current_schema: dict[str, Any],
    path: str = "$",
) -> list[str]:
    errors: list[str] = []
    if "$ref" in schema:
        ref_node, ref_root = _resolve_schema_ref(schema["$ref"], schemas_by_name, current_schema)
        errors.extend(_validate_json_schema(instance, ref_node, schemas_by_name, ref_root, path))
    if "allOf" in schema:
        for sub in schema["allOf"]:
            errors.extend(_validate_json_schema(instance, sub, schemas_by_name, current_schema, path))
    if "oneOf" in schema:
        matches = sum(
            1
            for sub in schema["oneOf"]
            if not _validate_json_schema(instance, sub, schemas_by_name, current_schema, path)
        )
        if matches != 1:
            errors.append(f"{path}: expected exactly 1 oneOf match, got {matches}")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_matches_json_type(instance, t) for t in types):
            errors.append(f"{path}: type {type(instance).__name__} not in {types}")
            return errors
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: {instance!r} != const {schema['const']!r}")
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in enum {schema['enum']!r}")
    if isinstance(instance, str) and "minLength" in schema and len(instance) < schema["minLength"]:
        errors.append(f"{path}: string shorter than minLength")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {instance} <= exclusiveMinimum {schema['exclusiveMinimum']}")
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: fewer items than minItems")
        if "items" in schema:
            for i, item in enumerate(instance):
                errors.extend(
                    _validate_json_schema(
                        item, schema["items"], schemas_by_name, current_schema, f"{path}[{i}]"
                    )
                )
    if isinstance(instance, dict):
        for req in schema.get("required", ()):
            if req not in instance:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for key, val in instance.items():
            if key in props:
                errors.extend(
                    _validate_json_schema(
                        val, props[key], schemas_by_name, current_schema, f"{path}.{key}"
                    )
                )
            elif addl is False:
                errors.append(f"{path}: additional property {key!r} forbidden")
            elif isinstance(addl, dict):
                errors.extend(
                    _validate_json_schema(
                        val, addl, schemas_by_name, current_schema, f"{path}.{key}"
                    )
                )
    return errors


def test_schema_files_valid_json_and_draft_2020_12() -> None:
    env_schema = json.loads((SCHEMAS_DIR / "observation_envelope.v1.schema.json").read_text("utf-8"))
    seq_schema = json.loads((SCHEMAS_DIR / "observation_sequence.v1.schema.json").read_text("utf-8"))
    schemas_by_name = {
        "observation_envelope.v1.schema.json": env_schema,
        "observation_sequence.v1.schema.json": seq_schema,
    }
    assert env_schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert seq_schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert env_schema["properties"]["schema_version"]["const"] == ENVELOPE_SCHEMA_VERSION
    assert seq_schema["properties"]["schema_version"]["const"] == ENVELOPE_SCHEMA_VERSION
    assert env_schema["additionalProperties"] is False
    assert seq_schema["additionalProperties"] is False

    for key in ("compat19_missing_landmark", "mediapipe33_two_person"):
        errs = _validate_json_schema(GOLDEN[key], env_schema, schemas_by_name, env_schema)
        assert errs == []
        roundtrip_dict = observation_to_dict(observation_from_dict(GOLDEN[key]))
        assert _validate_json_schema(roundtrip_dict, env_schema, schemas_by_name, env_schema) == []

    seq_errs = _validate_json_schema(GOLDEN["ordered_sequence"], seq_schema, schemas_by_name, seq_schema)
    assert seq_errs == []
    seq_roundtrip = sequence_to_dict(sequence_from_dict(GOLDEN["ordered_sequence"]))
    assert _validate_json_schema(seq_roundtrip, seq_schema, schemas_by_name, seq_schema) == []

    bad_num_ver = copy.deepcopy(GOLDEN["compat19_missing_landmark"])
    bad_num_ver["schema_version"] = 1.0
    assert _validate_json_schema(bad_num_ver, env_schema, schemas_by_name, env_schema)

    bad_unknown = copy.deepcopy(GOLDEN["ordered_sequence"])
    bad_unknown["unexpected"] = 1
    assert _validate_json_schema(bad_unknown, seq_schema, schemas_by_name, seq_schema)


def test_profiles_and_provider_capabilities() -> None:
    assert len(LANDMARK_PROFILE_COMPAT_19) == 19
    assert len(LANDMARK_PROFILE_MEDIAPIPE_33) == 33
    assert frozenset(LANDMARK_PROFILE_COMPAT_19).issubset(LANDMARK_PROFILE_MEDIAPIPE_33)

    coco17 = ProviderCapabilities(
        provider="coco",
        model_version="movenet_17",
        landmark_schema="coco_17",
        supported_landmarks=("nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"),
    )
    assert coco17.supports_landmarks(("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
    assert not coco17.supports_landmarks(("left_heel", "right_heel"))

    with pytest.raises(ValueError, match="coordinate_systems"):
        ProviderCapabilities(
            provider="coco",
            model_version="v1",
            landmark_schema="coco_17",
            supported_landmarks=("nose",),
            coordinate_systems=("invalid_space",),  # type: ignore[arg-type]
        )


def test_golden_envelope_round_trip_and_offline_geometry_flow() -> None:
    raw_single = GOLDEN["compat19_missing_landmark"]
    env = observation_from_json(json.dumps(raw_single))
    assert env.schema_version == "1.0"
    assert env.timestamp_ms == 1530
    assert env.timestamp_seconds == pytest.approx(1.53)
    assert "right_ear" not in env.persons[0].landmarks
    assert observation_to_dict(env) == raw_single
    assert observation_from_json(observation_to_json(env)) == env

    # Base-only offline processing of ingested observation into Slide 1 geometry without vision deps
    frame = envelope_to_frame_observation(env)
    pose = frame.poses[0]
    assert reliable(pose["left_ear"], 0.5)
    calc = calculate(
        pixel(pose["left_ear"], frame.width, frame.height),
        pixel(pose["left_shoulder"], frame.width, frame.height),
        pixel(pose["left_hip"], frame.width, frame.height),
        "right",
    )
    assert math_isfinite_dict(calc)
    torso = torso_axis_alignment(pose, frame.width, frame.height, 0.5)
    assert torso is not None and torso[0] == pytest.approx(0.0)
    assert {"PySide6", "cv2", "mediapipe", "tango_posture", "pydantic"}.isdisjoint(sys.modules)


def math_isfinite_dict(values: dict[str, float]) -> bool:
    import math

    return all(math.isfinite(v) for v in values.values())


def test_golden_two_person_33pt_and_sequence_round_trip() -> None:
    two_person_raw = GOLDEN["mediapipe33_two_person"]
    env = observation_from_dict(two_person_raw)
    assert len(env.persons) == 2
    assert len(env.unassigned_detections) == 1
    assert env.persons[0].track_id == "p01"
    assert env.persons[0].world_landmarks is not None
    assert env.persons[1].identity.occluded is True
    assert env.persons[1].pose_origin == "propagated"
    assert observation_to_dict(env) == two_person_raw

    # FrameObservation conversion aligns world_poses indices when second person lacks world points
    frame = envelope_to_frame_observation(env)
    assert frame.pose_origins == ["crop_detected", "propagated"]
    assert len(frame.world_poses) == 2
    assert "left_hip" in frame.world_poses[0]
    assert frame.world_poses[1] == {}

    seq_raw = GOLDEN["ordered_sequence"]
    seq = ingest_sequence(json.dumps(seq_raw))
    assert seq.tracking_policy == "validate_and_preserve"
    assert seq.capabilities is not None
    assert seq.capabilities.supports_landmarks(("left_heel", "left_shoulder"))
    assert len(seq.observations) == 2
    assert len(seq.anchors) == 2
    assert sequence_to_dict(seq) == seq_raw
    assert sequence_from_json(sequence_to_json(seq)) == seq


def test_legacy_frame_observation_adapter_preserves_values_without_verifying_identity() -> None:
    pose0 = {
        "nose": Landmark(0.5, 0.2, 0.9, 0.9, z=-0.1, origin="crop_detected"),
        "left_shoulder": Landmark(0.45, 0.35, 0.95, 0.95, origin="crop_detected"),
        "right_shoulder": Landmark(0.55, 0.35, 0.95, 0.95, origin="crop_detected"),
        "left_hip": Landmark(0.46, 0.65, 0.95, 0.95, origin="crop_detected"),
        "right_hip": Landmark(0.54, 0.65, 0.95, 0.95, origin="crop_detected"),
    }
    world0 = {"left_hip": Landmark(-0.1, 0.0, 0.95, 0.95, z=0.02, origin="crop_detected")}
    obs = FrameObservation(
        timestamp=2.5,
        width=640,
        height=480,
        poses=[pose0],
        world_poses=[world0],
        pose_origins=["crop_detected"],
    )
    env_direct = frame_observation_to_envelope(
        obs,
        session_id="legacy-session",
        provider="mediapipe",
        landmark_schema="mediapipe_pose_33",
    )
    assert env_direct.source.provider == "mediapipe"
    assert env_direct.source.landmark_schema == "mediapipe_pose_33"

    env = ingest_observation(obs, session_id="legacy-session")
    assert env.session_id == "legacy-session"
    assert env.timestamp_ms == 2500
    assert env.persons[0].track_id is None
    assert env.persons[0].identity.status == "legacy_unknown"
    assert env.persons[0].identity.method == "legacy_unverified"
    assert env.persons[0].identity.visually_verified is False
    assert env.persons[0].pose_origin == "crop_detected"

    roundtrip = envelope_to_frame_observation(env)
    assert roundtrip == obs

    seq = ingest_sequence([obs], session_id="legacy-session")
    assert len(seq.observations) == 1
    assert seq.observations[0].session_id == "legacy-session"


def test_slightly_out_of_unit_box_finite_wire_landmarks_accepted() -> None:
    payload = copy.deepcopy(GOLDEN["compat19_missing_landmark"])
    payload["persons"][0]["landmarks"]["nose"]["x"] = 1.04
    env = observation_from_dict(payload)
    lm = env.persons[0].landmarks["nose"]
    assert lm.x == pytest.approx(1.04)
    assert reliable(lm, 0.5) is False


def test_unknown_fields_strict_vs_non_strict() -> None:
    payload = copy.deepcopy(GOLDEN["compat19_missing_landmark"])
    payload["future_top_level_hint"] = {"v": 1}
    payload["persons"][0]["future_person_tag"] = "extra"
    with pytest.raises(ContractValidationError, match="Unknown field"):
        observation_from_dict(payload, strict=True)

    lenient = observation_from_dict(payload, strict=False)
    assert lenient.session_id == "solo-practice-001"

    seq_payload = copy.deepcopy(GOLDEN["ordered_sequence"])
    seq_payload["future_seq_note"] = True
    with pytest.raises(ContractValidationError, match="Unknown field"):
        sequence_from_dict(seq_payload, strict=True)
    assert len(sequence_from_dict(seq_payload, strict=False).observations) == 2


@pytest.mark.parametrize(
    ("mutator", "err_match"),
    [
        (lambda p: p.__setitem__("schema_version", "2.0"), "schema_version"),
        (lambda p: p.__setitem__("timestamp_ms", -1), "timestamp_ms"),
        (lambda p: p.__setitem__("timestamp_ms", True), "timestamp_ms"),
        (lambda p: p["source"].__setitem__("width", 0), "width"),
        (lambda p: p["source"].__setitem__("pixel_aspect_ratio", 0.0), "pixel_aspect_ratio"),
        (lambda p: p["source"].__setitem__("orientation_degrees", 45), "orientation_degrees"),
        (lambda p: p["persons"][0]["landmarks"]["nose"].__setitem__("x", float("nan")), "finite"),
        (lambda p: p["persons"][0]["landmarks"]["nose"].__setitem__("y", float("inf")), "finite"),
        (lambda p: p["persons"][0]["landmarks"]["nose"].__setitem__("x", True), "finite"),
        (
            lambda p: p["persons"][0]["landmarks"]["nose"].__setitem__("visibility", 1.2),
            "visibility",
        ),
        (lambda p: p["persons"][0].__setitem__("track_id", "   "), "track_id"),
        (
            lambda p: p["persons"][0]["identity"].__setitem__("track_namespace", None),
            "track_namespace",
        ),
        (
            lambda p: p["persons"][0]["identity"].__setitem__("method", "external_unverified"),
            "visually_verified",
        ),
        (
            lambda p: p["persons"][0]["identity"].__setitem__("method", "manual_guess"),
            "visually_verified",
        ),
        (
            lambda p: p["persons"][0]["identity"].__setitem__("occluded", True),
            "visually_verified",
        ),
        (
            lambda p: p["persons"][0]["identity"].__setitem__("status", "tentative"),
            "visually_verified",
        ),
        (
            lambda p: p["persons"][0]["identity"].__setitem__("algorithm_version", None),
            "visually_verified",
        ),
        (
            lambda p: p["persons"][0].__setitem__("landmarks", {}),
            "visually_verified",
        ),
        (
            lambda p: p["persons"][0].__setitem__("track_id", None),
            "visually_verified",
        ),
        (
            lambda p: p["persons"][0].__setitem__("pose_origin", "propagated"),
            "visually_verified",
        ),
        (
            lambda p: [
                lm.__setitem__("origin", "propagated")
                for lm in p["persons"][0]["landmarks"].values()
            ],
            "visually_verified",
        ),
        (lambda p: p.__setitem__("schema_version", 1.0), "schema_version"),
        (
            lambda p: p.__setitem__("metadata", {"bad": b"raw-video-bytes"}),
            "raw binary bytes",
        ),
    ],
)
def test_malformed_observation_payloads_rejected(mutator: Any, err_match: str) -> None:
    payload = copy.deepcopy(GOLDEN["compat19_missing_landmark"])
    mutator(payload)
    with pytest.raises(ContractValidationError, match=err_match):
        observation_from_dict(payload)


def test_duplicate_track_id_unassigned_track_id_and_sequence_invariants() -> None:
    dup_payload = copy.deepcopy(GOLDEN["mediapipe33_two_person"])
    dup_payload["persons"][1]["track_id"] = "p01"
    with pytest.raises(ContractValidationError, match="Duplicate track_id"):
        observation_from_dict(dup_payload)

    unassigned_payload = copy.deepcopy(GOLDEN["mediapipe33_two_person"])
    unassigned_payload["unassigned_detections"][0]["track_id"] = "p03"
    with pytest.raises(ContractValidationError, match="unassigned_detections"):
        observation_from_dict(unassigned_payload)

    non_monotonic = copy.deepcopy(GOLDEN["ordered_sequence"])
    non_monotonic["observations"][1]["timestamp_ms"] = 1999
    with pytest.raises(ContractValidationError, match="Non-monotonic"):
        sequence_from_dict(non_monotonic)

    bad_anchor = copy.deepcopy(GOLDEN["ordered_sequence"])
    bad_anchor["anchors"].append(
        {"timestamp_ms": 2000, "track_id": "p01", "label": "B", "source": "user"}
    )
    with pytest.raises(ContractValidationError, match="Contradictory anchor"):
        sequence_from_dict(bad_anchor)


def test_timestamp_helpers_and_manual_model_constraints() -> None:
    assert seconds_to_timestamp_ms(1.53) == 1530
    assert timestamp_ms_to_seconds(1530) == pytest.approx(1.53)
    with pytest.raises(ContractValidationError):
        seconds_to_timestamp_ms(-0.1)
    with pytest.raises(ContractValidationError):
        seconds_to_timestamp_ms(float("nan"))
    with pytest.raises(ContractValidationError):
        seconds_to_timestamp_ms(True)  # type: ignore[arg-type]

    src = ObservationSource("mediapipe", "v1", "compat_19", 640, 480)
    obs = ObservationEnvelope(
        session_id="s1",
        timestamp_ms=100,
        source=src,
        persons=(
            PersonObservation(
                landmarks={"nose": Landmark(0.5, 0.2)},
                track_id="p01",
                identity=IdentityRecord(
                    status="legacy_unknown",
                    track_namespace="s1",
                    method="legacy_unverified",
                ),
            ),
        ),
    )
    seq = ObservationSequence(
        session_id="s1",
        source=src,
        observations=(obs,),
        anchors=(ManualAnchor(timestamp_ms=100, track_id="p01", label="A"),),
    )
    assert sequence_from_json(sequence_to_json(seq)) == seq


def test_numeric_schema_version_and_lenient_nonstandard_json_rejected() -> None:
    obs_num_ver = copy.deepcopy(GOLDEN["compat19_missing_landmark"])
    obs_num_ver["schema_version"] = 1.0
    with pytest.raises(ContractValidationError, match="schema_version"):
        observation_from_json(json.dumps(obs_num_ver))

    seq_num_ver = copy.deepcopy(GOLDEN["ordered_sequence"])
    seq_num_ver["schema_version"] = 1.0
    with pytest.raises(ContractValidationError, match="schema_version"):
        sequence_from_json(json.dumps(seq_num_ver))

    raw_obs = observation_to_json(observation_from_dict(GOLDEN["compat19_missing_landmark"]))
    bad_nan_obs = raw_obs[:-1] + ',"ignored_extra":NaN}'
    with pytest.raises(ContractValidationError, match="Non-standard JSON"):
        observation_from_json(bad_nan_obs, strict=False)

    raw_seq = sequence_to_json(sequence_from_dict(GOLDEN["ordered_sequence"]))
    bad_inf_seq = raw_seq[:-1] + ',"ignored_extra":Infinity}'
    with pytest.raises(ContractValidationError, match="Non-standard JSON"):
        sequence_from_json(bad_inf_seq, strict=False)


def test_legacy_adapter_coordinate_system_conversion_and_guards() -> None:
    px_payload = copy.deepcopy(GOLDEN["compat19_missing_landmark"])
    px_payload["coordinate_system"] = "image_pixels"
    w = float(px_payload["source"]["width"])
    h = float(px_payload["source"]["height"])
    for lm in px_payload["persons"][0]["landmarks"].values():
        lm["x"] = lm["x"] * w
        lm["y"] = lm["y"] * h
    px_env = observation_from_dict(px_payload)
    px_frame = envelope_to_frame_observation(px_env)
    assert px_frame.poses[0]["nose"].x == pytest.approx(0.52)
    assert px_frame.poses[0]["nose"].y == pytest.approx(0.22)
    assert reliable(px_frame.poses[0]["nose"], 0.5) is True

    world_payload = copy.deepcopy(GOLDEN["compat19_missing_landmark"])
    world_payload["coordinate_system"] = "world_person_local"
    with pytest.raises(ContractValidationError, match="world_person_local"):
        envelope_to_frame_observation(observation_from_dict(world_payload))

    rot_payload = copy.deepcopy(GOLDEN["compat19_missing_landmark"])
    rot_payload["source"]["orientation_degrees"] = 90
    with pytest.raises(ContractValidationError, match="orientation_degrees"):
        envelope_to_frame_observation(observation_from_dict(rot_payload))

    mir_payload = copy.deepcopy(GOLDEN["compat19_missing_landmark"])
    mir_payload["source"]["mirrored"] = True
    with pytest.raises(ContractValidationError, match="mirrored"):
        envelope_to_frame_observation(observation_from_dict(mir_payload))

    aspect_payload = copy.deepcopy(px_payload)
    aspect_payload["source"]["pixel_aspect_ratio"] = 1.25
    with pytest.raises(ContractValidationError, match="pixel_aspect_ratio"):
        envelope_to_frame_observation(observation_from_dict(aspect_payload))

    norm_aspect_payload = copy.deepcopy(GOLDEN["compat19_missing_landmark"])
    norm_aspect_payload["source"]["pixel_aspect_ratio"] = 1.25
    with pytest.raises(ContractValidationError, match="pixel_aspect_ratio"):
        envelope_to_frame_observation(observation_from_dict(norm_aspect_payload))
