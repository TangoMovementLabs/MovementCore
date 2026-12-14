"""Stage R8 release verification, version consistency, and Python-engine retirement tests."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import movement_core
from movement_core import (
    CONTRACT_VERSION,
    AnalysisSession,
    ContractValidationError,
    CoordinateSystem,
    FrameObservation,
    Landmark,
    MetricDefinition,
    MetricEvaluationContext,
    MetricExecutionConfig,
    MetricValue,
    ObservationEnvelope,
    ObservationSource,
    PersonObservation,
    PipelineConfig,
    QualityResult,
    TemporalConfig,
    TemporalThreshold,
    TrackingConfig,
    create_default_registry,
    engine_backend,
    envelope_to_frame_observation,
    native_version,
    observation_to_dict,
    observation_to_json,
    validate_observation_envelope,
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
    notices_path = tmp_path / "THIRD_PARTY_LICENSES.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--repo-root",
            str(REPO_ROOT),
            "--check-licenses",
            "--sbom-out",
            str(sbom_path),
            "--notices-out",
            str(notices_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert "Verified permissive SPDX licenses" in proc.stdout
    sbom_bytes = sbom_path.read_bytes()
    notices_bytes = notices_path.read_bytes()
    assert b"\r\n" not in sbom_bytes
    assert b"\r\n" not in notices_bytes
    assert notices_bytes == (REPO_ROOT / "THIRD_PARTY_LICENSES.md").read_bytes()
    sbom = json.loads(sbom_bytes.decode("utf-8"))
    assert sbom["bomFormat"] == "CycloneDX"
    assert sbom["specVersion"] == "1.5"
    assert sbom["metadata"]["component"]["version"] == "0.3.0"
    assert len(sbom["components"]) >= 10


def test_invalid_source_dimensions_raise_contract_error_with_and_without_callbacks() -> None:
    def _dummy_host(ctx: MetricEvaluationContext, _deps: Any) -> MetricValue:
        return MetricValue(
            metric_id="dummy_host",
            version="1.0",
            unit="u",
            value=1.0,
            quality=QualityResult(True),
            landmark_set_used=None,
            pose_origin=ctx.pose_origin,
        )

    for register_host in (False, True):
        reg = create_default_registry()
        metrics: list[str] = ["head_forward"]
        if register_host:
            reg.register(
                MetricDefinition(metric_id="dummy_host", version="1.0", unit="u"),
                _dummy_host,
            )
            metrics.append("dummy_host")

        for coord in ("image_pixels", "image_normalized"):
            cs: CoordinateSystem = coord
            for bad_w, bad_h in ((0, 480), (-1, 480), (640, 0), (640, -4)):
                sess = AnalysisSession(
                    config=PipelineConfig(
                        session_id="bad-dim",
                        metric_config=MetricExecutionConfig(requested_metrics=tuple(metrics)),
                    ),
                    registry=reg,
                )
                try:
                    env = ObservationEnvelope(
                        session_id="bad-dim",
                        timestamp_ms=0,
                        source=ObservationSource("cam", "1.0", "compat_19", bad_w, bad_h),
                        coordinate_system=cs,
                        persons=(PersonObservation(landmarks=_make_pose(0.5)),),
                    )
                    with pytest.raises(ContractValidationError):
                        sess.process_observation(env)
                finally:
                    sess.close()


def test_shared_envelope_json_node_budget_boundary() -> None:
    from movement_core.contracts.envelope import _MAX_JSON_BRIDGE_NODES, _envelope_base_node_count

    person = PersonObservation(landmarks={"nose": Landmark(0.5, 0.2, 0.9, 0.9)})
    probe = ObservationEnvelope(
        session_id="budget-check",
        timestamp_ms=0,
        source=ObservationSource("cam", "1.0", "compat_19", 640, 480),
        persons=(person,),
    )
    base_nodes = _envelope_base_node_count(probe)
    # metadata adds root dict (1) + list value under key "x" (1) + N list items
    max_list_items = _MAX_JSON_BRIDGE_NODES - base_nodes - 2

    at_limit = ObservationEnvelope(
        session_id="budget-check",
        timestamp_ms=0,
        source=probe.source,
        persons=probe.persons,
        metadata={"x": [0] * max_list_items},
    )
    over_limit = ObservationEnvelope(
        session_id="budget-check",
        timestamp_ms=0,
        source=probe.source,
        persons=probe.persons,
        metadata={"x": [0] * (max_list_items + 1)},
    )

    assert validate_observation_envelope(at_limit).session_id == "budget-check"
    assert json.loads(observation_to_json(at_limit))["session_id"] == "budget-check"
    assert observation_to_dict(at_limit)["session_id"] == "budget-check"
    assert envelope_to_frame_observation(at_limit).width == 640

    at_dict = observation_to_dict(at_limit)
    at_json = observation_to_json(at_limit)
    over_dict = observation_to_dict(at_limit)
    over_dict["metadata"] = {"x": [0] * (max_list_items + 1)}
    over_json = json.dumps(over_dict, allow_nan=False, separators=(",", ":"))

    def _budget_host(ctx: MetricEvaluationContext, _deps: Any) -> MetricValue:
        return MetricValue(
            metric_id="budget_host",
            version="1.0",
            unit="u",
            value=1.0,
            quality=QualityResult(True),
            landmark_set_used=None,
            pose_origin=ctx.pose_origin,
        )

    for api_fn in (
        validate_observation_envelope,
        observation_to_json,
        observation_to_dict,
        envelope_to_frame_observation,
    ):
        with pytest.raises(ContractValidationError, match="maximum JSON node budget"):
            api_fn(over_limit)

    for register_host in (False, True):
        reg = create_default_registry()
        req = ["head_forward"]
        if register_host:
            reg.register(
                MetricDefinition(metric_id="budget_host", version="1.0", unit="u"),
                _budget_host,
            )
            req.append("budget_host")
        cfg = PipelineConfig(
            session_id="budget-check",
            metric_config=MetricExecutionConfig(requested_metrics=tuple(req)),
        )
        for ok_payload in (at_limit, at_dict, at_json):
            sess_ok = AnalysisSession(config=cfg, registry=reg)
            try:
                assert sess_ok.process_observation(ok_payload).frame_index == 0
            finally:
                sess_ok.close()

        for bad_payload in (over_limit, over_dict, over_json):
            sess_bad = AnalysisSession(config=cfg, registry=reg)
            try:
                with pytest.raises(ContractValidationError, match="maximum JSON node budget"):
                    sess_bad.process_observation(bad_payload)
            finally:
                sess_bad.close()
