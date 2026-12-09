"""Cross-stage mandatory library-only SDK & host-concurrency verification."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

from movement_core import (
    AnalysisSession,
    FrameObservation,
    Landmark,
    MetricExecutionConfig,
    PipelineConfig,
    SessionTracker,
    TemporalConfig,
    TemporalThreshold,
    TrackingConfig,
    calculate,
    create_default_registry,
    envelope_to_frame_observation,
    estimate_baseline,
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
    base_requires = [req for req in requires if "extra ==" not in req]
    extra_requires = [req for req in requires if "extra ==" in req]
    assert len(base_requires) == 1
    assert base_requires[0].lower().startswith("numpy")
    assert all("mediapipe" in req.lower() and "cv2" not in req.lower() for req in extra_requires)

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


def test_concurrent_session_trackers_remain_strictly_isolated() -> None:
    def _pose_at(cx: float) -> dict[str, Landmark]:
        return {
            "left_shoulder": Landmark(cx - 0.04, 0.35, 0.98, 0.98),
            "right_shoulder": Landmark(cx + 0.04, 0.35, 0.98, 0.98),
            "left_hip": Landmark(cx - 0.03, 0.62, 0.98, 0.98),
            "right_hip": Landmark(cx + 0.03, 0.62, 0.98, 0.98),
        }

    def run_session(sid: str, x0: float, step: float) -> tuple[str, list[tuple[str, float]]]:
        tracker = SessionTracker(sid)
        summary: list[tuple[str, float]] = []
        for idx in range(6):
            obs = FrameObservation(
                idx * 0.1, 640, 480, [_pose_at(x0 + idx * step), _pose_at(0.85 - idx * step)]
            )
            fr = tracker.process_observation(idx, obs)
            assert len(fr.tracks) == 2
            tr0 = fr.tracks[0]
            assert tr0.identity.track_namespace == sid
            assert tr0.candidate.hip_px is not None
            summary.append((tr0.track_id, round(tr0.candidate.hip_px[0], 6)))
        return sid, summary

    seq_a = run_session("sess-alpha", 0.20, 0.02)
    seq_b = run_session("sess-beta", 0.35, -0.01)
    assert seq_a[1] != seq_b[1]

    with ThreadPoolExecutor(max_workers=2) as pool:
        out = list(
            pool.map(
                lambda args: run_session(*args),
                [
                    ("sess-alpha", 0.20, 0.02),
                    ("sess-beta", 0.35, -0.01),
                    ("sess-alpha", 0.20, 0.02),
                    ("sess-beta", 0.35, -0.01),
                ],
            )
        )
    assert out == [seq_a, seq_b, seq_a, seq_b]


def test_concurrent_metric_registries_remain_isolated() -> None:
    def _pose_at(cx: float) -> dict[str, Landmark]:
        return {
            "left_ear": Landmark(cx - 0.01, 0.20, 0.98, 0.98),
            "left_shoulder": Landmark(cx - 0.04, 0.35, 0.98, 0.98),
            "right_shoulder": Landmark(cx + 0.04, 0.35, 0.98, 0.98),
            "left_hip": Landmark(cx - 0.03, 0.62, 0.98, 0.98),
            "right_hip": Landmark(cx + 0.03, 0.62, 0.98, 0.98),
        }

    def run_metrics(cx: float) -> tuple[float, float]:
        reg = create_default_registry()
        cfg = MetricExecutionConfig(
            requested_metrics=("head_forward", "trunk_inclination"), facing="right"
        )
        res = reg.execute(cfg, _pose_at(cx), 640, 480)
        assert res.execution_counts["sagittal_posture_bundle"] == 1
        return (
            round(float(res.results["head_forward"].value), 9),
            round(float(res.results["trunk_inclination"].value), 9),
        )

    seq1 = run_metrics(0.30)
    seq2 = run_metrics(0.70)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_metrics, [0.30, 0.70, 0.30, 0.70]))
    assert results == [seq1, seq2, seq1, seq2]


def test_concurrent_analysis_sessions_remain_isolated() -> None:
    def _pose_at(cx: float) -> dict[str, Landmark]:
        return {
            "left_ear": Landmark(cx + 0.05, 0.18, 0.98, 0.98),
            "left_shoulder": Landmark(cx - 0.04, 0.34, 0.98, 0.98),
            "right_shoulder": Landmark(cx + 0.04, 0.34, 0.98, 0.98),
            "left_hip": Landmark(cx - 0.03, 0.62, 0.98, 0.98),
            "right_hip": Landmark(cx + 0.03, 0.62, 0.98, 0.98),
        }

    def run_pipeline(sid: str, cx: float) -> tuple[str, list[str], float]:
        est = estimate_baseline(
            "head_forward", [(i * 0.25, 0.0) for i in range(13)], start_timestamp=0.0
        )
        cfg = PipelineConfig(
            session_id=sid,
            metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
            tracking_config=TrackingConfig(),
            temporal_configs={"head_forward": TemporalConfig(entry_duration_seconds=0.1)},
            temporal_thresholds={"head_forward": TemporalThreshold(entry=0.05, clear=0.02)},
            temporal_baselines={"head_forward": est.baseline},
        )
        with AnalysisSession(cfg) as sess:
            frames = [FrameObservation(i * 0.2, 640, 480, [_pose_at(cx)]) for i in range(4)]
            out = list(sess.process_sequence(frames))
            states = [fr.tracks[0].temporal["head_forward"].state for fr in out]
            val = float(out[-1].tracks[0].temporal["head_forward"].smoothed or 0.0)
            return sid, states, round(val, 9)

    s1 = run_pipeline("pipe-a", 0.30)
    s2 = run_pipeline("pipe-b", 0.70)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda args: run_pipeline(*args),
                [("pipe-a", 0.30), ("pipe-b", 0.70), ("pipe-a", 0.30), ("pipe-b", 0.70)],
            )
        )
    assert results == [s1, s2, s1, s2]
