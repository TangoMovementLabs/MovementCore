"""Unit and golden-parity tests for MovementCore landmark quality gating."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from movement_core import Landmark, reliable

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "slice1_golden.json"
GOLDEN: dict[str, Any] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _landmark_from_dict(payload: dict[str, Any] | None) -> Landmark | None:
    if payload is None:
        return None
    return Landmark(
        x=float(payload["x"]),
        y=float(payload["y"]),
        visibility=None if payload.get("visibility") is None else float(payload["visibility"]),
        presence=None if payload.get("presence") is None else float(payload["presence"]),
        z=None if payload.get("z") is None else float(payload["z"]),
        origin=payload.get("origin", "detected"),
    )


@pytest.mark.parametrize("case", GOLDEN["reliable_cases"], ids=lambda c: c["name"])
def test_reliable_golden_cases(case: dict[str, Any]) -> None:
    lm = _landmark_from_dict(case["landmark"])
    assert reliable(lm, float(case["confidence"])) is case["expected"]


@pytest.mark.parametrize("field", ["x", "y", "visibility", "presence"])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_reliable_rejects_nonfinite_fields(field: str, bad_val: float) -> None:
    kwargs: dict[str, Any] = {"x": 0.5, "y": 0.5, "visibility": 0.9, "presence": 0.9}
    kwargs[field] = bad_val
    assert reliable(Landmark(**kwargs), 0.7) is False
