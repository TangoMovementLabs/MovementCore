"""Stage R2 native Rust contracts, quality, and geometry parity and boundary tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from movement_core import (
    ContractValidationError,
    FrameObservation,
    Landmark,
    ObservationEnvelope,
    ObservationSource,
    PersonObservation,
    calculate,
    envelope_to_frame_observation,
    frame_observation_to_envelope,
    infer_pose_origin,
    normalize_pose_origin,
    observation_from_dict,
    observation_from_json,
    observation_to_json,
    reliable,
    seconds_to_timestamp_ms,
    sequence_from_json,
    tag_pose_origin,
    timestamp_ms_to_seconds,
    torso_axis_alignment,
)

GOLDEN_WIRE = Path(__file__).resolve().parent / "fixtures" / "stage2_wire_golden.json"


def test_stage_r2_rust_delegation_geometry_quality_and_origins() -> None:
    lm = Landmark(0.5, 0.5, visibility=0.8, presence=0.8, origin="crop_detected")
    assert reliable(lm, 0.5) is True
    assert reliable(Landmark(0.5, 0.5, visibility=None, presence=0.8), 0.5) is False
    assert reliable(None, 0.5) is False

    assert normalize_pose_origin("propagated") == "propagated"
    assert normalize_pose_origin("invalid", default="crop_detected") == "crop_detected"
    assert (
        infer_pose_origin(
            {
                "a": Landmark(0.1, 0.2, origin="detected"),
                "b": Landmark(0.2, 0.3, origin="propagated"),
            }
        )
        == "propagated"
    )

    angles = calculate(np.array([0.0, 60.0]), np.array([0.0, 0.0]), np.array([0.0, -200.0]), "right")
    assert angles["head_forward"] == pytest.approx(0.0, abs=1e-12)
    assert angles["head_inclination"] == pytest.approx(0.0, abs=1e-12)
    assert angles["trunk_inclination"] == pytest.approx(0.0, abs=1e-12)

    pose = {
        "left_shoulder": Landmark(0.45, 0.25, 0.9, 0.9),
        "right_shoulder": Landmark(0.55, 0.25, 0.9, 0.9),
        "left_hip": Landmark(0.45, 0.65, 0.9, 0.9),
        "right_hip": Landmark(0.55, 0.65, 0.9, 0.9),
    }
    aligned = torso_axis_alignment(pose, 640, 480, 0.5)
    assert aligned is not None
    assert aligned[0] == pytest.approx(0.0, abs=1e-12)


def test_stage_r2_timestamp_bankers_rounding_and_bounds() -> None:
    assert seconds_to_timestamp_ms(0.0005) == 0
    assert seconds_to_timestamp_ms(0.0015) == 2
    assert seconds_to_timestamp_ms(1.53) == 1530
    assert timestamp_ms_to_seconds(1530) == pytest.approx(1.53, abs=1e-12)
    with pytest.raises(ContractValidationError):
        seconds_to_timestamp_ms(-0.001)
    with pytest.raises(ContractValidationError):
        timestamp_ms_to_seconds(-1)
    # 64-bit integer boundary: 2^63 ms must raise ContractValidationError (no saturation/OverflowError).
    with pytest.raises(ContractValidationError):
        seconds_to_timestamp_ms((2**63) / 1000.0)
    with pytest.raises(ContractValidationError):
        seconds_to_timestamp_ms(10**400)
    with pytest.raises(ContractValidationError):
        timestamp_ms_to_seconds(2**63)


def test_stage_r2_calculate_rejects_3d_and_nonfinite_inputs() -> None:
    shoulder = np.array([0.0, 0.0])
    hip = np.array([0.0, -200.0])
    with pytest.raises(ValueError, match="Nonfinite or degenerate geometry"):
        calculate(np.array([0.0, 60.0, np.nan]), shoulder, hip, "right")
    with pytest.raises(ValueError, match="Nonfinite or degenerate geometry"):
        calculate(np.array([0.0, 60.0, 1.0]), shoulder, hip, "right")


def test_stage_r2_deep_and_cyclic_metadata_rejected_without_recursion_error() -> None:
    deep: dict[str, Any] = {"leaf": 1}
    for _ in range(1200):
        deep = {"nest": deep}
    with pytest.raises(ContractValidationError, match="nesting depth"):
        observation_from_dict(
            {
                "schema_version": "1.0",
                "session_id": "s-deep",
                "timestamp_ms": 0,
                "source": {
                    "provider": "mediapipe",
                    "model_version": "v1",
                    "landmark_schema": "compat_19",
                    "width": 640,
                    "height": 480,
                },
                "metadata": deep,
            }
        )

    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ContractValidationError, match="cyclic"):
        observation_from_dict(
            {
                "schema_version": "1.0",
                "session_id": "s-cycle",
                "timestamp_ms": 0,
                "source": {
                    "provider": "mediapipe",
                    "model_version": "v1",
                    "landmark_schema": "compat_19",
                    "width": 640,
                    "height": 480,
                },
                "metadata": cyclic,
            }
        )

    # Acyclic shared-reference DAG ("billion laughs") is stopped by cumulative node budget.
    dag: Any = [1, 2]
    for _ in range(25):
        dag = [dag, dag]
    with pytest.raises(ContractValidationError, match="node budget"):
        observation_from_dict(
            {
                "schema_version": "1.0",
                "session_id": "s-dag",
                "timestamp_ms": 0,
                "source": {
                    "provider": "mediapipe",
                    "model_version": "v1",
                    "landmark_schema": "compat_19",
                    "width": 640,
                    "height": 480,
                },
                "metadata": {"dag": dag},
            }
        )


def test_stage_r2_tag_pose_origin_and_frame_to_envelope_in_rust() -> None:
    pose = {"nose": Landmark(0.5, 0.4, 0.9, 0.9, origin="detected")}
    tagged = tag_pose_origin(pose, "propagated")
    assert tagged["nose"].origin == "propagated"
    assert pose["nose"].origin == "detected"

    frame = FrameObservation(timestamp=1.25, width=1280, height=720, poses=[tagged])
    env = frame_observation_to_envelope(frame, session_id="s-rust")
    assert env.timestamp_ms == 1250
    assert env.persons[0].pose_origin == "propagated"
    assert env.metadata == {"inferred_pose_origin_indices": [0]}
    roundtrip = envelope_to_frame_observation(env)
    assert roundtrip.pose_origins == []
    assert roundtrip.timestamp == pytest.approx(1.25, abs=1e-12)


def test_stage_r2_metadata_depth_limit_and_wire_roundtrip() -> None:
    golden: dict[str, Any] = json.loads(GOLDEN_WIRE.read_text(encoding="utf-8"))
    env = observation_from_dict(golden["compat19_missing_landmark"])
    re_parsed = observation_from_json(observation_to_json(env))
    assert re_parsed == env

    seq_raw = json.dumps(golden["ordered_sequence"])
    seq = sequence_from_json(seq_raw)
    assert len(seq.observations) == len(golden["ordered_sequence"]["observations"])

    # Deeply nested metadata (> 32 levels) is rejected cleanly by Rust bounds check.
    nested: dict[str, Any] = {"leaf": 1}
    for _ in range(36):
        nested = {"nest": nested}
    bad_env = ObservationEnvelope(
        session_id="s-depth",
        timestamp_ms=10,
        source=ObservationSource("mediapipe", "v1", "compat_19", 640, 480),
        persons=(PersonObservation(landmarks={"nose": Landmark(0.5, 0.5, 0.9, 0.9)}),),
        metadata=nested,
    )
    with pytest.raises(ContractValidationError, match="nesting depth"):
        observation_to_json(bad_env)

    # Pixel-space conversion in Rust divides by (width, height).
    px_env = ObservationEnvelope(
        session_id="s-px",
        timestamp_ms=100,
        source=ObservationSource("mediapipe", "v1", "compat_19", 640, 480),
        coordinate_system="image_pixels",
        persons=(PersonObservation(landmarks={"nose": Landmark(320.0, 240.0, 0.9, 0.9)}),),
    )
    frame = envelope_to_frame_observation(px_env)
    assert frame.poses[0]["nose"].x == pytest.approx(0.5, abs=1e-12)
    assert frame.poses[0]["nose"].y == pytest.approx(0.5, abs=1e-12)
