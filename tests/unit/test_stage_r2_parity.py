"""Stage R2 native Rust contracts, quality, and geometry parity and boundary tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from movement_core import (
    ContractValidationError,
    Landmark,
    ObservationEnvelope,
    ObservationSource,
    PersonObservation,
    calculate,
    envelope_to_frame_observation,
    infer_pose_origin,
    normalize_pose_origin,
    observation_from_dict,
    observation_from_json,
    observation_to_json,
    reliable,
    seconds_to_timestamp_ms,
    sequence_from_json,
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
