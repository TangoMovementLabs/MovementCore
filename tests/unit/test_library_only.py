"""Cross-stage mandatory library-only SDK & host-concurrency verification."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

from movement_core import (
    calculate,
    envelope_to_frame_observation,
    ingest_observation,
    pixel,
    torso_axis_alignment,
)

GOLDEN_PATH = Path(__file__).resolve().parent / "fixtures" / "stage2_wire_golden.json"
GOLDEN: dict[str, Any] = json.loads(GOLDEN_PATH.read_text("utf-8"))


def test_distribution_metadata_has_no_entry_points_or_vision_deps() -> None:
    dist = distribution("movement-core")
    assert list(dist.entry_points) == []

    requires = list(dist.requires or [])
    assert len(requires) == 1
    assert requires[0].lower().startswith("numpy")

    import movement_core

    pkg_dir = Path(movement_core.__file__).resolve().parent
    assert not (pkg_dir / "__main__.py").exists()

    forbidden = {"PySide6", "tkinter", "cv2", "mediapipe", "tango_posture", "torch", "pydantic"}
    assert forbidden.isdisjoint(sys.modules.keys())


def test_concurrent_host_threads_ingest_distinct_sessions_without_cross_talk() -> None:
    payload_a = json.dumps(GOLDEN["compat19_missing_landmark"])
    payload_b = json.dumps(GOLDEN["mediapipe33_two_person"])

    def run_host_job(raw_json: str) -> dict[str, Any]:
        env = ingest_observation(raw_json)
        frame = envelope_to_frame_observation(env)
        pose0 = frame.poses[0]
        torso = torso_axis_alignment(pose0, frame.width, frame.height, 0.5)
        calc = calculate(
            pixel(pose0["left_ear"], frame.width, frame.height),
            pixel(pose0["left_shoulder"], frame.width, frame.height),
            pixel(pose0["left_hip"], frame.width, frame.height),
            "right",
        )
        return {
            "session_id": env.session_id,
            "timestamp_ms": env.timestamp_ms,
            "origin0": frame.pose_origin_at(0),
            "tilt": None if torso is None else round(torso[0], 12),
            "head_forward": round(calc["head_forward"], 12),
        }

    seq_a = run_host_job(payload_a)
    seq_b = run_host_job(payload_b)
    assert seq_a["session_id"] != seq_b["session_id"]
    assert seq_a["origin0"] != seq_b["origin0"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_host_job, [payload_a, payload_b, payload_a, payload_b]))
    assert results == [seq_a, seq_b, seq_a, seq_b]
