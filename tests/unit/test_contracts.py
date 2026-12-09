"""Contract and architectural boundary tests for MovementCore Slice 1."""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError

import pytest

import movement_core
from movement_core import (
    CONTRACT_VERSION,
    VALID_POSE_ORIGINS,
    FrameObservation,
    Landmark,
    PoseOrigin,
    QualityResult,
    infer_pose_origin,
    normalize_pose_origin,
    tag_pose_origin,
)


def test_public_exports_and_version() -> None:
    assert movement_core.__version__ == "0.2.0"
    assert CONTRACT_VERSION == "1.0"
    for symbol in movement_core.__all__:
        assert hasattr(movement_core, symbol)


def test_zero_ui_provider_or_consumer_imports() -> None:
    forbidden = {"PySide6", "cv2", "mediapipe", "tango_posture", "pydantic"}
    assert forbidden.isdisjoint(sys.modules.keys())


def test_pose_origin_constants_and_normalization() -> None:
    assert VALID_POSE_ORIGINS == frozenset(
        {"detected", "crop_detected", "propagated", "display_interpolated"}
    )
    for origin in ("detected", "crop_detected", "propagated", "display_interpolated"):
        assert normalize_pose_origin(origin) == origin
    assert normalize_pose_origin("unknown_origin") == "detected"
    assert normalize_pose_origin(None) == "detected"
    assert normalize_pose_origin(123) == "detected"
    assert normalize_pose_origin("invalid", default="propagated") == "propagated"


def test_landmark_frozen_defaults_and_tag_pose_origin() -> None:
    lm = Landmark(0.25, 0.75)
    assert lm.visibility is None
    assert lm.presence is None
    assert lm.z is None
    assert lm.origin == "detected"
    with pytest.raises(FrozenInstanceError):
        lm.x = 0.5  # type: ignore[misc]

    original = {
        "nose": Landmark(0.5, 0.2, visibility=0.95, presence=0.91, z=-0.12, origin="detected"),
        "left_hip": Landmark(0.45, 0.6, visibility=0.88, presence=0.84, z=0.05, origin="detected"),
    }
    tagged = tag_pose_origin(original, "propagated")
    assert tagged is not original
    assert original["nose"].origin == "detected"
    assert tagged["nose"].origin == "propagated"
    assert tagged["nose"].x == 0.5
    assert tagged["nose"].y == 0.2
    assert tagged["nose"].visibility == 0.95
    assert tagged["nose"].presence == 0.91
    assert tagged["nose"].z == -0.12
    assert tagged["left_hip"].origin == "propagated"


def test_infer_pose_origin_precedence_and_fallbacks() -> None:
    assert infer_pose_origin(None) == "detected"
    assert infer_pose_origin({}) == "detected"
    assert infer_pose_origin({}, default="crop_detected") == "crop_detected"

    pure_interp = {
        "nose": Landmark(0.5, 0.2, 0.9, 0.9, origin="display_interpolated"),
        "left_hip": Landmark(0.5, 0.6, 0.9, 0.9, origin="display_interpolated"),
    }
    assert infer_pose_origin(pure_interp) == "display_interpolated"

    mixed_det_interp = {
        "nose": Landmark(0.5, 0.2, 0.9, 0.9, origin="display_interpolated"),
        "left_hip": Landmark(0.5, 0.6, 0.9, 0.9, origin="detected"),
    }
    assert infer_pose_origin(mixed_det_interp) == "detected"

    mixed_crop_det = {
        "nose": Landmark(0.5, 0.2, 0.9, 0.9, origin="detected"),
        "left_hip": Landmark(0.5, 0.6, 0.9, 0.9, origin="crop_detected"),
    }
    assert infer_pose_origin(mixed_crop_det) == "crop_detected"

    mixed_all = {
        "nose": Landmark(0.5, 0.2, 0.9, 0.9, origin="display_interpolated"),
        "left_shoulder": Landmark(0.45, 0.35, 0.9, 0.9, origin="detected"),
        "right_shoulder": Landmark(0.55, 0.35, 0.9, 0.9, origin="crop_detected"),
        "left_hip": Landmark(0.45, 0.6, 0.9, 0.9, origin="propagated"),
    }
    assert infer_pose_origin(mixed_all) == "propagated"


def test_frame_observation_and_quality_result_contracts() -> None:
    pose_prop = {"nose": Landmark(0.5, 0.2, 0.9, 0.9, origin="propagated")}
    pose_det = {"nose": Landmark(0.6, 0.2, 0.9, 0.9, origin="detected")}
    obs_implicit = FrameObservation(1.25, 640, 480, [pose_prop, pose_det])
    assert obs_implicit.world_poses == []
    assert obs_implicit.pose_origins == []
    assert obs_implicit.pose_origin_at(0) == "propagated"
    assert obs_implicit.pose_origin_at(1) == "detected"
    assert obs_implicit.pose_origin_at(2) == "detected"
    assert obs_implicit.pose_origin_at(-1) == "detected"

    explicit_origins: list[PoseOrigin] = ["crop_detected"]
    obs_explicit = FrameObservation(
        1.5, 640, 480, [pose_prop, pose_det], pose_origins=explicit_origins
    )
    assert obs_explicit.pose_origin_at(0) == "crop_detected"
    assert obs_explicit.pose_origin_at(1) == "detected"

    qr = QualityResult(True)
    assert qr.valid is True
    assert qr.reason == ""
    assert qr.view_width is None
    with pytest.raises(FrozenInstanceError):
        qr.valid = False  # type: ignore[misc]
