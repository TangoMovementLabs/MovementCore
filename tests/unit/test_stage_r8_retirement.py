"""Stage R8 release verification, version consistency, and Python-engine retirement tests."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import movement_core
from movement_core import (
    CONTRACT_VERSION,
    AnalysisSession,
    CoordinateSystem,
    FrameObservation,
    Landmark,
    MetricExecutionConfig,
    ObservationEnvelope,
    ObservationSource,
    PersonObservation,
    PipelineConfig,
    TemporalConfig,
    TemporalThreshold,
    TrackingConfig,
    engine_backend,
    native_version,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_pose(cx: float, head_shift: float = 0.0) -> dict[str, Landmark]:
    return {
        "nose": Landmark(cx + head_shift, 0.16, 0.98, 0.98, origin="detected"),
        "left_ear": Landmark(cx - 0.015 + head_shift, 0.17, 0.97, 0.97, origin="detected"),
        "right_ear": Landmark(cx + 0.015 + head_shift, 0.17, 0.97, 0.97, origin="detected"),
        "left_shoulder": Landmark(cx - 0.04, 0.34, 0.98, 0.98, origin="detected"),
        "right_shoulder": Landmark(cx + 0.04, 0.34, 0.98, 0.98, origin="detected"),
        "left_hip": Landmark(cx - 0.03, 0.60, 0.98, 0.98, origin="detected"),
        "right_hip": Landmark(cx + 0.03, 0.60, 0.98, 0.98, origin="detected"),
        "left_knee": Landmark(cx - 0.03, 0.78, 0.97, 0.97, origin="detected"),
        "right_knee": Landmark(cx + 0.03, 0.78, 0.97, 0.97, origin="detected"),
        "left_ankle": Landmark(cx - 0.03, 0.93, 0.96, 0.96, origin="detected"),
        "right_ankle": Landmark(cx + 0.03, 0.93, 0.96, 0.96, origin="detected"),
    }


def test_stage_r8_version_and_backend_consistency() -> None:
    assert movement_core.__version__ == "0.3.0"
    assert native_version == "0.3.0"
    assert engine_backend == "rust"
    assert CONTRACT_VERSION == "1.0"
    assert movement_core._native.backend_info() == ("rust", "0.3.0", "1.0")

    cargo_path = REPO_ROOT / "Cargo.toml"
    pyproject_path = REPO_ROOT / "pyproject.toml"
    if cargo_path.is_file() and pyproject_path.is_file():
        cargo_toml = tomllib.loads(cargo_path.read_text(encoding="utf-8"))
        pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        assert cargo_toml["workspace"]["package"]["version"] == "0.3.0"
        assert pyproject["project"]["version"] == "0.3.0"


def test_all_computational_modules_bind_native_with_no_python_fallback() -> None:
    module_names = (
        "movement_core.contracts.envelope",
        "movement_core.quality.landmarks",
        "movement_core.geometry.planar",
        "movement_core.tracking.models",
        "movement_core.tracking.session",
        "movement_core.metrics.registry",
        "movement_core.temporal.filters",
        "movement_core.calibration.statistics",
        "movement_core.pipelines.session",
    )
    for mod_name in module_names:
        mod = importlib.import_module(mod_name)
        assert getattr(mod, "_NATIVE", None) is movement_core._native, (
            f"{mod_name} must bind _NATIVE directly to movement_core._native"
        )


def test_concurrent_sessions_1_2_4_match_serial_and_remain_bounded() -> None:
    def run_stream(stream_idx: int) -> tuple[list[tuple[int, int, float | None]], int, int]:
        sid = f"r8-stream-{stream_idx}"
        cfg = PipelineConfig(
            session_id=sid,
            metric_config=MetricExecutionConfig(
                requested_metrics=("head_forward", "trunk_inclination", "torso_axis_tilt"),
                confidence=0.5,
                facing="right",
            ),
            tracking_config=TrackingConfig(max_history_frames=16),
            temporal_configs={
                "head_forward": TemporalConfig(
                    smoothing_seconds=0.2,
                    max_gap_seconds=0.5,
                    entry_duration_seconds=0.05,
                    clear_duration_seconds=0.05,
                    max_events=4,
                )
            },
            temporal_thresholds={"head_forward": TemporalThreshold(entry=0.05, clear=0.02)},
            temporal_baselines={"head_forward": 0.0},
            max_history=12,
            max_track_evaluators=4,
        )
        session = AnalysisSession(config=cfg)
        trace: list[tuple[int, int, float | None]] = []
        try:
            source = ObservationSource("synthetic", "1.0", "compat_19", 640, 480)
            cs: CoordinateSystem = "image_normalized"
            for idx in range(40):
                shift = 0.04 if 5 <= idx <= 30 else 0.0
                env = ObservationEnvelope(
                    session_id=sid,
                    timestamp_ms=idx * 33,
                    source=source,
                    coordinate_system=cs,
                    persons=(
                        PersonObservation(landmarks=_make_pose(0.45 + 0.001 * stream_idx, shift)),
                    ),
                )
                res = session.process_observation(env)
                hf = res.tracks[0].metrics.results["head_forward"].value
                trace.append((res.frame_index, len(res.tracks), None if hf is None else round(hf, 9)))
            assert len(session.history) <= 12
            assert len(session.events()) <= 4
            return trace, len(session.history), len(session.events())
        finally:
            session.close()

    serial_expected = [run_stream(i) for i in range(4)]
    for workers in (1, 2, 4):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parallel_actual = list(pool.map(run_stream, range(4)))
        assert parallel_actual == serial_expected


def test_cooperative_cancellation_stops_sequence_at_frame_boundary() -> None:
    cfg = PipelineConfig(session_id="r8-cancel-seq")
    session = AnalysisSession(config=cfg)
    try:
        source = ObservationSource("synthetic", "1.0", "compat_19", 640, 480)
        envelopes = tuple(
            ObservationEnvelope(
                session_id="r8-cancel-seq",
                timestamp_ms=idx * 33,
                source=source,
                persons=(PersonObservation(landmarks=_make_pose(0.5)),),
            )
            for idx in range(25)
        )
        processed = []
        for idx, frame in enumerate(session.process_sequence(envelopes)):
            processed.append(frame)
            if idx == 4:
                session.cancel()
        assert len(processed) == 6
        assert processed[-1].cancelled is True
        assert session.cancelled is True

        # Reset clears cancellation cleanly.
        session.reset()
        assert session.cancelled is False
        res = session.process_observation(FrameObservation(0.0, 640, 480, [_make_pose(0.5)]))
        assert res.frame_index == 0
    finally:
        session.close()


def test_sbom_and_license_check_script(tmp_path: Path) -> None:
    script_path = REPO_ROOT / "scripts" / "generate_sbom.py"
    cargo_path = REPO_ROOT / "Cargo.toml"
    if not (script_path.is_file() and cargo_path.is_file()):
        return
    sbom_path = tmp_path / "sbom.cdx.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--repo-root",
            str(REPO_ROOT),
            "--check-licenses",
            "--sbom-out",
            str(sbom_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert "Verified permissive SPDX licenses" in proc.stdout
    sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
    assert sbom["bomFormat"] == "CycloneDX"
    assert sbom["specVersion"] == "1.5"
    assert sbom["metadata"]["component"]["version"] == "0.3.0"
    assert len(sbom["components"]) >= 10
