"""Unit and golden-parity tests for MovementCore pure 2D geometry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from movement_core import Landmark, calculate, pixel, torso_axis_alignment, wrapped

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "slice1_golden.json"
GOLDEN: dict[str, Any] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

GEOM_ABS_TOL = float(GOLDEN["metadata"]["tolerances"]["calculate"]["abs"])
GEOM_REL_TOL = float(GOLDEN["metadata"]["tolerances"]["calculate"]["rel"])
WRAPPED_ABS_TOL = float(GOLDEN["metadata"]["tolerances"]["wrapped"]["abs"])


def _pose_from_dict(raw_pose: dict[str, dict[str, Any]]) -> dict[str, Landmark]:
    return {
        joint: Landmark(
            x=float(payload["x"]),
            y=float(payload["y"]),
            visibility=None if payload.get("visibility") is None else float(payload["visibility"]),
            presence=None if payload.get("presence") is None else float(payload["presence"]),
            z=None if payload.get("z") is None else float(payload["z"]),
            origin=payload.get("origin", "detected"),
        )
        for joint, payload in raw_pose.items()
    }


def _valid_torso_pose() -> dict[str, Landmark]:
    return {
        "left_shoulder": Landmark(0.45, 0.25, 0.9, 0.9),
        "right_shoulder": Landmark(0.65, 0.25, 0.9, 0.9),
        "left_hip": Landmark(0.35, 0.65, 0.9, 0.9),
        "right_hip": Landmark(0.55, 0.65, 0.9, 0.9),
    }


@pytest.mark.parametrize(
    "case",
    GOLDEN["pixel_cases"],
    ids=lambda c: f"{c['x']},{c['y']}@{c['width']}x{c['height']}",
)
def test_pixel_golden_cases(case: dict[str, Any]) -> None:
    out = pixel(
        Landmark(float(case["x"]), float(case["y"]), 0.99, 0.99),
        int(case["width"]),
        int(case["height"]),
    )
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float64
    assert out.shape == (2,)
    np.testing.assert_allclose(
        out,
        np.array(case["expected"], dtype=float),
        rtol=float(GOLDEN["metadata"]["tolerances"]["pixel"]["rel"]),
        atol=float(GOLDEN["metadata"]["tolerances"]["pixel"]["abs"]),
    )


@pytest.mark.parametrize("case", GOLDEN["wrapped_cases"], ids=lambda c: str(c["input"]))
def test_wrapped_golden_cases(case: dict[str, Any]) -> None:
    result = wrapped(float(case["input"]))
    assert -180.0 <= result < 180.0
    assert result == pytest.approx(float(case["expected"]), abs=WRAPPED_ABS_TOL)


@pytest.mark.parametrize("case", GOLDEN["calculate_cases"], ids=lambda c: c["name"])
def test_calculate_golden_cases_and_invariance(case: dict[str, Any]) -> None:
    ear = np.array(case["ear"], dtype=float)
    shoulder = np.array(case["shoulder"], dtype=float)
    hip = np.array(case["hip"], dtype=float)
    out = calculate(ear, shoulder, hip, case["facing"])
    assert set(out.keys()) == {"head_forward", "head_inclination", "trunk_inclination"}
    for key, expected_val in case["expected"].items():
        assert out[key] == pytest.approx(expected_val, abs=GEOM_ABS_TOL, rel=GEOM_REL_TOL)

    shifted_scaled = [pt * 2.5 + np.array([-120.0, 340.0]) for pt in (ear, shoulder, hip)]
    out_scaled = calculate(*shifted_scaled, case["facing"])
    for key, val in out.items():
        assert out_scaled[key] == pytest.approx(val, abs=GEOM_ABS_TOL, rel=GEOM_REL_TOL)

    angle = np.deg2rad(-20.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated = calculate(*(rotation @ pt for pt in (ear, shoulder, hip)), case["facing"])
    assert rotated["head_forward"] == pytest.approx(out["head_forward"], abs=GEOM_ABS_TOL)
    assert rotated["head_inclination"] == pytest.approx(out["head_inclination"], abs=GEOM_ABS_TOL)


@pytest.mark.parametrize(
    "ear,shoulder,hip,match",
    [
        ([0.0, 60.0], [0.0, 0.0], [0.0, 0.0], "Nonfinite or degenerate geometry"),
        ([0.0, 0.0], [0.0, 0.0], [0.0, -200.0], "Degenerate shoulder-to-ear segment"),
        ([float("nan"), 60.0], [0.0, 0.0], [0.0, -200.0], "Nonfinite or degenerate geometry"),
        ([0.0, 60.0], [float("inf"), 0.0], [0.0, -200.0], "Nonfinite or degenerate geometry"),
        ([0.0, 60.0], [0.0, 0.0], [0.0, float("-inf")], "Nonfinite or degenerate geometry"),
    ],
)
def test_calculate_degenerate_and_nonfinite_errors(
    ear: list[float], shoulder: list[float], hip: list[float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        calculate(
            np.array(ear, dtype=float),
            np.array(shoulder, dtype=float),
            np.array(hip, dtype=float),
            "right",
        )


@pytest.mark.parametrize("case", GOLDEN["torso_axis_cases"], ids=lambda c: c["name"])
def test_torso_axis_alignment_golden_cases(case: dict[str, Any]) -> None:
    pose = _pose_from_dict(case["pose"])
    result = torso_axis_alignment(
        pose, int(case["width"]), int(case["height"]), confidence=float(case["confidence"])
    )
    assert result is not None
    tilt, sh_mid, hip_mid = result
    exp = case["expected"]
    assert tilt == pytest.approx(float(exp["tilt_degrees"]), abs=GEOM_ABS_TOL, rel=GEOM_REL_TOL)
    assert sh_mid.x == pytest.approx(float(exp["shoulder_mid"][0]), abs=GEOM_ABS_TOL)
    assert sh_mid.y == pytest.approx(float(exp["shoulder_mid"][1]), abs=GEOM_ABS_TOL)
    assert hip_mid.x == pytest.approx(float(exp["hip_mid"][0]), abs=GEOM_ABS_TOL)
    assert hip_mid.y == pytest.approx(float(exp["hip_mid"][1]), abs=GEOM_ABS_TOL)
    assert sh_mid.visibility is None and sh_mid.presence is None and sh_mid.origin == "detected"
    assert hip_mid.visibility is None and hip_mid.presence is None and hip_mid.origin == "detected"


@pytest.mark.parametrize("width,height", [(0, 480), (1, 480), (640, 0), (640, 1), (-10, 480)])
def test_torso_axis_alignment_invalid_dimensions_return_none(width: int, height: int) -> None:
    assert torso_axis_alignment(_valid_torso_pose(), width, height) is None


@pytest.mark.parametrize(
    "missing_key",
    ["left_shoulder", "right_shoulder", "left_hip", "right_hip"],
)
def test_torso_axis_alignment_missing_landmark_returns_none(missing_key: str) -> None:
    pose = _valid_torso_pose()
    del pose[missing_key]
    assert torso_axis_alignment(pose, 640, 480) is None


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf"), -0.1, 1.1])
def test_torso_axis_alignment_nonfinite_or_oob_returns_none(bad_val: float) -> None:
    pose = _valid_torso_pose()
    pose["left_shoulder"] = Landmark(bad_val, 0.25, 0.9, 0.9)
    assert torso_axis_alignment(pose, 640, 480) is None


def test_torso_axis_alignment_confidence_and_degenerate_boundaries() -> None:
    pose = _valid_torso_pose()
    pose["left_shoulder"] = Landmark(0.45, 0.25, 0.5, 0.5)
    assert torso_axis_alignment(pose, 640, 480, confidence=0.5) is not None
    pose["left_shoulder"] = Landmark(0.45, 0.25, 0.5 - 1e-6, 0.5)
    assert torso_axis_alignment(pose, 640, 480, confidence=0.5) is None
    pose["left_shoulder"] = Landmark(0.45, 0.25, None, 0.9)
    assert torso_axis_alignment(pose, 640, 480, confidence=0.5) is None

    tiny_pose = {
        "left_shoulder": Landmark(0.5, 0.5, 0.9, 0.9),
        "right_shoulder": Landmark(0.5, 0.5, 0.9, 0.9),
        "left_hip": Landmark(0.5, 0.501, 0.9, 0.9),
        "right_hip": Landmark(0.5, 0.501, 0.9, 0.9),
    }
    assert torso_axis_alignment(tiny_pose, 640, 480) is None
