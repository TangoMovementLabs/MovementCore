"""Stage R6 native Rust AnalysisSession, continuous-time, pause, rollback, and reentrancy tests."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Self, cast

import numpy as np
import pytest

from movement_core import (
    LANDMARK_PROFILE_COMPAT_19,
    AnalysisSession,
    ContractValidationError,
    FrameObservation,
    Landmark,
    MetricDefinition,
    MetricEvaluationContext,
    MetricExecutionConfig,
    MetricRegistry,
    MetricValue,
    ObservationEnvelope,
    ObservationSource,
    PersonObservation,
    PipelineConfig,
    PoseOrigin,
    ProviderCapabilities,
    QualityResult,
    SessionTracker,
    TemporalConfig,
    TemporalThreshold,
    TrackingConfig,
    create_default_registry,
    engine_backend,
    frame_observation_to_envelope,
    observation_to_dict,
    observation_to_json,
)
from movement_core._backend import load_native


def _pose(
    cx: float,
    *,
    head_offset: float = -0.02,
    origin: PoseOrigin = "detected",
) -> dict[str, Landmark]:
    return {
        "nose": Landmark(cx, 0.16, 0.98, 0.98, origin=origin),
        "left_ear": Landmark(cx + head_offset, 0.18, 0.98, 0.98, origin=origin),
        "right_ear": Landmark(cx + head_offset + 0.04, 0.18, 0.98, 0.98, origin=origin),
        "left_shoulder": Landmark(cx - 0.04, 0.34, 0.98, 0.98, origin=origin),
        "right_shoulder": Landmark(cx + 0.04, 0.34, 0.98, 0.98, origin=origin),
        "left_hip": Landmark(cx - 0.03, 0.62, 0.98, 0.98, origin=origin),
        "right_hip": Landmark(cx + 0.03, 0.62, 0.98, 0.98, origin=origin),
        "left_knee": Landmark(cx - 0.03, 0.80, 0.98, 0.98, origin=origin),
        "right_knee": Landmark(cx + 0.03, 0.80, 0.98, 0.98, origin=origin),
        "left_ankle": Landmark(cx - 0.03, 0.96, 0.98, 0.98, origin=origin),
        "right_ankle": Landmark(cx + 0.03, 0.96, 0.98, 0.98, origin=origin),
    }


@dataclass
class _MockProvider:
    envelopes_by_ts: Mapping[float, ObservationEnvelope]
    close_count: int = 0
    closed: bool = False
    _caps: ProviderCapabilities = field(
        default_factory=lambda: ProviderCapabilities(
            provider="mock",
            model_version="1.0",
            landmark_schema="compat_19",
            supported_landmarks=LANDMARK_PROFILE_COMPAT_19,
            coordinate_systems=("image_normalized",),
        )
    )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    @property
    def model_hash(self) -> str | None:
        return "0" * 64

    def estimate(self, image: Any, timestamp: float) -> FrameObservation:
        raise NotImplementedError

    def estimate_envelope(
        self,
        image: Any,
        timestamp: float,
        *,
        session_id: str,
        coordinate_system: str = "image_normalized",
    ) -> ObservationEnvelope:
        assert isinstance(image, np.ndarray)
        return self.envelopes_by_ts[round(timestamp, 6)]

    def close(self) -> None:
        self.closed = True
        self.close_count += 1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


def test_stage_r6_native_backing_raw_vs_landmark_and_provider_lifecycle() -> None:
    assert engine_backend == "rust"
    native = load_native()

    cfg_owned = PipelineConfig(
        session_id="r6-raw",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_config=TrackingConfig(),
        owns_provider=True,
    )
    cfg_lm = PipelineConfig(
        session_id="r6-raw",
        metric_config=cfg_owned.metric_config,
        tracking_config=TrackingConfig(),
        owns_provider=False,
    )

    f0 = FrameObservation(0.0, 640, 480, [_pose(0.30, head_offset=0.14)])
    f1 = FrameObservation(0.2, 640, 480, [_pose(0.31, head_offset=0.14)])
    e0 = frame_observation_to_envelope(f0, session_id="r6-raw")
    e1 = frame_observation_to_envelope(f1, session_id="r6-raw")
    provider_owned = _MockProvider({0.0: e0, 0.2: e1})
    provider_borrowed = _MockProvider({0.0: e0, 0.2: e1})
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)

    sess_owned = AnalysisSession(cfg_owned, provider=provider_owned)
    sess_lm = AnalysisSession(cfg_lm)
    assert isinstance(sess_owned._native, native.NativeAnalysisSession)

    r0_raw = sess_owned.process_frame(dummy, 0.0)
    r0_lm = sess_lm.process_observation(e0)
    assert r0_raw == r0_lm

    sess_owned.pause("paused")
    assert provider_owned.close_count == 0
    assert sess_owned.segment_index == 1
    assert sess_owned.frame_index == 0
    assert sess_owned.last_timestamp is None

    sess_owned.close()
    sess_owned.close()
    assert provider_owned.close_count == 1

    sess_borrowed = AnalysisSession(cfg_lm, provider=provider_borrowed)
    sess_borrowed.close()
    assert provider_borrowed.close_count == 0


def test_stage_r6_continuous_submillisecond_pause_retention_and_host_scalar() -> None:
    reg: MetricRegistry = create_default_registry()
    side_seen: list[Any] = []

    def _host_metric(
        ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]
    ) -> MetricValue:
        side_seen.append(ctx.params.get("side"))
        return MetricValue(
            metric_id="host_tilt",
            version="1.0",
            unit="deg",
            value=ctx.pose["nose"].x * 100.0,
            quality=QualityResult(True, ""),
            pose_origin=ctx.pose_origin,
        )

    reg.register(
        MetricDefinition(
            metric_id="host_tilt",
            version="1.0",
            unit="deg",
            required_landmark_sets=(("nose",),),
        ),
        _host_metric,
    )

    cfg = PipelineConfig(
        session_id="cont-pause",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward", "host_tilt")),
        tracking_config=None,
        temporal_configs={
            "head_forward": TemporalConfig(entry_duration_seconds=0.0, clear_duration_seconds=0.0),
            "host_tilt": TemporalConfig(
                entry_duration_seconds=0.0, clear_duration_seconds=0.0, max_events=1
            ),
        },
        temporal_thresholds={
            "head_forward": TemporalThreshold(entry=0.10, clear=0.05),
            "host_tilt": TemporalThreshold(entry=20.0, clear=10.0),
        },
        temporal_baselines={"head_forward": 0.0, "host_tilt": 0.0},
    )

    sess = AnalysisSession(cfg, registry=reg)
    r0 = sess.process_continuous_observation(
        1.0001, 640, 480, [_pose(0.40, head_offset=0.15)], params={"side": "left"}
    )
    r1 = sess.process_continuous_observation(
        1.0002,
        640,
        480,
        [_pose(0.40, head_offset=0.15), _pose(0.75, head_offset=0.0)],
        params={"side": "right"},
    )
    assert side_seen == ["left", "right", "right"]
    assert r0.timestamp == pytest.approx(1.0001, abs=1e-12)
    assert r1.timestamp == pytest.approx(1.0002, abs=1e-12)
    assert r0.tracks[0].temporal["host_tilt"].state == "DEVIATION"
    assert r0.tracks[0].temporal["host_tilt"].raw == pytest.approx(40.0, abs=1e-12)

    # Display-only pose feeds None to temporal evaluator and closes event as tracking_lost.
    r2 = sess.process_continuous_observation(
        1.0003,
        640,
        480,
        [_pose(0.40, head_offset=0.15, origin="display_interpolated")],
    )
    assert r2.tracks[0].display_only is True
    assert r2.tracks[0].temporal["host_tilt"].state == "UNKNOWN"
    slot0_evs = [
        ev for _, _, _, key, ev in sess.events_with_metadata() if key == 0 and ev.metric_id == "host_tilt"
    ]
    assert len(slot0_evs) == 1
    assert slot0_evs[0].end_reason == "tracking_lost"

    # Second deviation left open before pause -> pause sets "paused" without overwriting "tracking_lost".
    sess.process_continuous_observation(1.0004, 640, 480, [_pose(0.40, head_offset=0.15)])
    sess.pause("paused")
    assert sess.segment_index == 1
    assert len(sess.history) == 4
    with pytest.raises(ValueError, match="strictly increasing"):
        sess.process_continuous_observation(1.0004, 640, 480, [_pose(0.40)])

    # Non-tracker (slot) bucket enforces max_events=1 across pause segments.
    sess.process_continuous_observation(1.0007, 640, 480, [_pose(0.40, head_offset=0.15)])
    slot_host_evs = [
        ev for _, _, _, key, ev in sess.events_with_metadata() if key == 0 and ev.metric_id == "host_tilt"
    ]
    assert len(slot_host_evs) == 1
    assert slot_host_evs[0].end_reason is None

    # Tracker-bucketed tracks remain independent per pause segment even under max_events=1.
    tr_cfg = PipelineConfig(
        session_id="tr-seg",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_config=TrackingConfig(),
        temporal_configs={
            "head_forward": TemporalConfig(
                entry_duration_seconds=0.0, clear_duration_seconds=0.0, max_events=1
            )
        },
        temporal_thresholds={"head_forward": TemporalThreshold(entry=0.10, clear=0.05)},
        temporal_baselines={"head_forward": 0.0},
    )
    tr_sess = AnalysisSession(tr_cfg)
    tr_sess.process_observation(FrameObservation(0.0, 640, 480, [_pose(0.30, head_offset=0.15)]))
    tr_sess.pause("paused")
    tr_sess.process_observation(FrameObservation(1.0, 640, 480, [_pose(0.30, head_offset=0.15)]))
    t001_evs = tr_sess.events(track_id="t001", track_namespace="tr-seg")
    assert [(ev.start_timestamp, ev.end_reason) for ev in t001_evs] == [(0.0, "paused"), (1.0, None)]


def test_stage_r6_atomic_error_rollback_reentrancy_caps_and_threads() -> None:
    should_fail = False
    reentrant_session: AnalysisSession | None = None
    reentrant_blocked: list[str] = []

    reg: MetricRegistry = create_default_registry()

    def _host_cb(
        ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]
    ) -> MetricValue:
        if reentrant_session is not None:
            for label, fn in (
                ("process_observation", lambda: reentrant_session.process_observation(FrameObservation(0.4, 640, 480, []))),
                ("pause", lambda: reentrant_session.pause("paused")),
                ("reset", reentrant_session.reset),
                ("close", reentrant_session.close),
                ("events", reentrant_session.events),
                ("history", lambda: reentrant_session.history),
            ):
                try:
                    fn()
                except RuntimeError as exc:
                    if "Reentrant" in str(exc):
                        reentrant_blocked.append(label)
        if should_fail and ctx.pose["nose"].x > 0.5:
            raise RuntimeError("boom on second person")
        return MetricValue(
            metric_id="host_err",
            version="1.0",
            unit="u",
            value=ctx.pose["nose"].x,
            quality=QualityResult(True, ""),
            pose_origin=ctx.pose_origin,
        )

    reg.register(
        MetricDefinition(
            metric_id="host_err",
            version="1.0",
            unit="u",
            required_landmark_sets=(("nose",),),
        ),
        _host_cb,
    )

    cfg = PipelineConfig(
        session_id="atomic-reentrant",
        metric_config=MetricExecutionConfig(requested_metrics=("host_err",)),
        tracking_config=TrackingConfig(),
    )
    sess = AnalysisSession(cfg, registry=reg)
    reentrant_session = sess
    sess.process_observation(FrameObservation(0.0, 640, 480, [_pose(0.30)]))
    assert sorted(reentrant_blocked) == [
        "close",
        "events",
        "history",
        "pause",
        "process_observation",
        "reset",
    ]
    reentrant_session = None

    # Mid-frame failure on track 1 rolls back tracker & session state atomically.
    should_fail = True
    with pytest.raises(RuntimeError, match="boom on second person"):
        sess.process_observation(FrameObservation(0.2, 640, 480, [_pose(0.30), _pose(0.75)]))
    assert sess.frame_index == 1
    assert sess.last_timestamp == 0.0
    assert len(sess.history) == 1

    should_fail = False
    ok_res = sess.process_observation(FrameObservation(0.2, 640, 480, [_pose(0.31)]))
    assert ok_res.tracks[0].track_id == "t001"
    assert ok_res.frame_index == 1

    # Huge caps clamp cleanly without OverflowError or upfront allocation OOM.
    huge_cfg = PipelineConfig(
        session_id="huge-caps",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        max_history=10**30,
        max_track_evaluators=10**30,
        temporal_configs={"head_forward": TemporalConfig(max_events=10**30)},
    )
    huge_sess = AnalysisSession(huge_cfg)
    assert huge_sess.process_observation(FrameObservation(0.0, 640, 480, [_pose(0.30)])).frame_index == 0

    # Concurrent sessions execute independently across threads.
    def _run_stream(shift: float) -> list[float | None]:
        tcfg = PipelineConfig(
            session_id=f"thr-{shift}",
            metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
            tracking_config=TrackingConfig(),
        )
        tsess = AnalysisSession(tcfg)
        out: list[float | None] = []
        for step in range(5):
            r = tsess.process_observation(
                FrameObservation(step * 0.2, 640, 480, [_pose(0.30 + shift, head_offset=0.10)])
            )
            out.append(r.tracks[0].temporal["head_forward"].smoothed)
        return out

    serial = [_run_stream(0.05), _run_stream(0.15), _run_stream(0.25)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        parallel = list(pool.map(_run_stream, [0.05, 0.15, 0.25]))
    assert parallel == serial


def test_stage_r6_cross_session_envelope_rejected_atomically() -> None:
    reg = create_default_registry()
    callback_calls = 0

    def _host_count(
        ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]
    ) -> MetricValue:
        nonlocal callback_calls
        callback_calls += 1
        return MetricValue(
            metric_id="host_count",
            version="1.0",
            unit="u",
            value=ctx.pose["nose"].x,
            quality=QualityResult(True, ""),
            pose_origin=ctx.pose_origin,
        )

    reg.register(
        MetricDefinition(
            metric_id="host_count",
            version="1.0",
            unit="u",
            required_landmark_sets=(("nose",),),
        ),
        _host_count,
    )
    cfg = PipelineConfig(
        session_id="sess-A",
        metric_config=MetricExecutionConfig(requested_metrics=("host_count",)),
        tracking_config=TrackingConfig(),
        temporal_configs={"host_count": TemporalConfig(entry_duration_seconds=0.0)},
        temporal_thresholds={"host_count": TemporalThreshold(entry=0.1, clear=0.05)},
        temporal_baselines={"host_count": 0.0},
    )
    sess = AnalysisSession(cfg, registry=reg)

    wrong_env = frame_observation_to_envelope(
        FrameObservation(0.0, 640, 480, [_pose(0.35)]),
        session_id="sess-B",
    )
    wrong_json = observation_to_json(wrong_env)
    wrong_dict = observation_to_dict(wrong_env)

    for payload in (wrong_env, wrong_json, wrong_dict):
        with pytest.raises(ContractValidationError, match="session_id"):
            sess.process_observation(payload)
        assert callback_calls == 0
        assert sess.frame_index == 0
        assert sess.last_timestamp is None
        assert sess.history == ()
        assert sess.events() == ()

    right_env = frame_observation_to_envelope(
        FrameObservation(0.0, 640, 480, [_pose(0.35)]),
        session_id="sess-A",
    )
    ok = sess.process_observation(right_env)
    assert callback_calls == 1
    assert ok.session_id == "sess-A"
    assert ok.frame_index == 0
    assert ok.tracks[0].track_id == "t001"
    assert len(sess.history) == 1
    assert len(sess.events()) == 1


def test_stage_r6_huge_caps_including_tracking_and_zero_none_semantics() -> None:
    huge_tc = TrackingConfig(max_history_frames=10**30)
    assert huge_tc.max_history_frames == 10**30
    assert SessionTracker.validate_anchors([], max_history_frames=10**30) == []

    # Preserve None (unbounded) and 0 (retains zero frames) tracking semantics.
    tr_zero = SessionTracker("tr-zero", TrackingConfig(max_history_frames=0))
    tr_zero.process_observation(0, FrameObservation(0.0, 640, 480, [_pose(0.30)]))
    tr_zero.process_observation(1, FrameObservation(0.2, 640, 480, [_pose(0.31)]))
    assert len(tr_zero.result().frames) == 0

    tr_none = SessionTracker("tr-none", TrackingConfig(max_history_frames=None))
    tr_none.process_observation(0, FrameObservation(0.0, 640, 480, [_pose(0.30)]))
    tr_none.process_observation(1, FrameObservation(0.2, 640, 480, [_pose(0.31)]))
    assert len(tr_none.result().frames) == 2

    all_huge_cfg = PipelineConfig(
        session_id="all-huge",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_config=huge_tc,
        temporal_configs={"head_forward": TemporalConfig(max_events=10**30)},
        max_history=10**30,
        max_track_evaluators=10**30,
    )
    sess = AnalysisSession(all_huge_cfg)
    r0 = sess.process_observation(FrameObservation(0.0, 640, 480, [_pose(0.30)]))
    r1 = sess.process_observation(FrameObservation(0.2, 640, 480, [_pose(0.31)]))
    assert r0.tracks[0].track_id == "t001"
    assert r1.tracks[0].track_id == "t001"
    assert len(sess.history) == 2


def test_stage_r6_mixed_observation_paths_report_track_loss_immediately() -> None:
    cfg = PipelineConfig(
        session_id="mixed-loss",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_config=TrackingConfig(),
        temporal_configs={
            "head_forward": TemporalConfig(entry_duration_seconds=0.0, clear_duration_seconds=0.0)
        },
        temporal_thresholds={"head_forward": TemporalThreshold(entry=0.10, clear=0.05)},
        temporal_baselines={"head_forward": 0.0},
    )
    sess = AnalysisSession(cfg)

    r0 = sess.process_observation(FrameObservation(0.0, 640, 480, [_pose(0.30, head_offset=0.15)]))
    assert [tr.track_id for tr in r0.tracks] == ["t001"]
    assert r0.lost_track_ids == ()

    r1 = sess.process_continuous_observation(0.2, 640, 480, [])
    assert r1.lost_track_ids == ("t001",)
    assert sess.events("t001", track_namespace="mixed-loss")[-1].end_reason == "tracking_lost"

    r2 = sess.process_observation(FrameObservation(0.4, 640, 480, []))
    assert r2.lost_track_ids == ()

    # Also verify canonical -> continuous(with slot poses) -> empty canonical clears active tracker key on step 1.
    sess2 = AnalysisSession(cfg)
    s0 = sess2.process_observation(FrameObservation(0.0, 640, 480, [_pose(0.30, head_offset=0.15)]))
    assert [tr.track_id for tr in s0.tracks] == ["t001"]
    s1 = sess2.process_continuous_observation(0.2, 640, 480, [_pose(0.60, head_offset=0.0)])
    assert s1.lost_track_ids == ("t001",)
    assert [tr.track_id for tr in s1.tracks] == [None]
    s2 = sess2.process_observation(FrameObservation(0.4, 640, 480, []))
    assert s2.lost_track_ids == ()


def test_stage_r6_gil_released_during_rust_only_execution() -> None:
    cfg = PipelineConfig(
        session_id="gil-release",
        metric_config=MetricExecutionConfig(
            requested_metrics=("head_forward", "trunk_inclination")
        ),
        tracking_config=None,
    )
    sess = AnalysisSession(cfg)
    poses = [_pose(0.1 + 0.0005 * i, head_offset=0.08) for i in range(1500)]
    env_json = observation_to_json(
        frame_observation_to_envelope(FrameObservation(0.0, 640, 480, poses), session_id="gil-release")
    )
    poses_json = json.dumps(
        [
            {
                name: {
                    "x": lm.x,
                    "y": lm.y,
                    "visibility": lm.visibility,
                    "presence": lm.presence,
                    "z": lm.z,
                    "origin": lm.origin,
                }
                for name, lm in pose.items()
            }
            for pose in poses
        ]
    )

    ticks = 0
    started = threading.Event()
    stop = threading.Event()

    def _spinner() -> None:
        nonlocal ticks
        started.set()
        while not stop.is_set():
            ticks += 1

    thread = threading.Thread(target=_spinner, daemon=True)
    thread.start()
    assert started.wait(timeout=2.0)

    def _noop_dispatch(idx: int, mid: str, ctx_json: str, deps_json: str) -> str:
        raise AssertionError("builtin metrics should not invoke host callback")

    try:
        b_obs = ticks
        obs_out = json.loads(
            sess._native.process_observation_json(env_json, "[]", None, _noop_dispatch)
        )
        obs_ticks = ticks - b_obs

        b_cont = ticks
        cont_out = json.loads(
            sess._native.process_continuous_json(0.2, 640, 480, poses_json, None, _noop_dispatch)
        )
        cont_ticks = ticks - b_cont
    finally:
        stop.set()
        thread.join(timeout=2.0)

    assert len(obs_out["tracks"]) == 1500
    assert len(cont_out["tracks"]) == 1500
    assert obs_ticks > 100
    assert cont_ticks > 100


def test_stage_r6_immutable_callback_context_prevents_cross_person_contamination() -> None:
    reg = create_default_registry()
    opaque_token = object()
    observations_seen: list[tuple[str, float, Any, bool, bool]] = []

    def _host_dep(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        assert isinstance(ctx.pose, MappingProxyType)
        assert isinstance(ctx.params, MappingProxyType)
        assert isinstance(deps, MappingProxyType)
        if ctx.world_pose is not None:
            assert isinstance(ctx.world_pose, MappingProxyType)
            with pytest.raises(TypeError):
                cast(Any, ctx.world_pose)["nose"] = ctx.world_pose["left_hip"]
        assert ctx.params["opaque"] is opaque_token
        with pytest.raises(TypeError):
            cast(Any, ctx.params)["side"] = "right"
        with pytest.raises(TypeError):
            cast(Any, ctx.pose)["nose"] = ctx.pose["left_hip"]
        observations_seen.append(
            (
                "dep",
                ctx.pose["nose"].x,
                ctx.params["side"],
                ctx.params["opaque"] is opaque_token,
                ctx.world_pose is not None,
            )
        )
        return MetricValue(
            metric_id="host_dep",
            version="1.0",
            unit="u",
            value=ctx.pose["nose"].x,
            quality=QualityResult(True, ""),
            pose_origin=ctx.pose_origin,
        )

    def _host_consumer(
        ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]
    ) -> MetricValue:
        assert isinstance(ctx.pose, MappingProxyType)
        assert isinstance(ctx.params, MappingProxyType)
        assert isinstance(deps, MappingProxyType)
        if ctx.world_pose is not None:
            assert isinstance(ctx.world_pose, MappingProxyType)
        with pytest.raises(TypeError):
            cast(Any, ctx.params)["side"] = "right"
        with pytest.raises(TypeError):
            cast(Any, deps)["head_forward"] = deps["head_forward"]
        observations_seen.append(
            (
                "consumer",
                ctx.pose["nose"].x,
                ctx.params["side"],
                ctx.params["opaque"] is opaque_token,
                ctx.world_pose is not None,
            )
        )
        return MetricValue(
            metric_id="host_consumer",
            version="1.0",
            unit="u",
            value=float(deps["host_dep"].value or 0.0),
            quality=QualityResult(True, ""),
            pose_origin=ctx.pose_origin,
        )

    reg.register(
        MetricDefinition(
            metric_id="host_dep",
            version="1.0",
            unit="u",
            required_landmark_sets=(("nose", "left_hip"),),
        ),
        _host_dep,
    )
    reg.register(
        MetricDefinition(
            metric_id="host_consumer",
            version="1.0",
            unit="u",
            required_landmark_sets=(("nose", "left_hip"),),
            dependencies=("host_dep", "head_forward"),
        ),
        _host_consumer,
    )

    cfg = PipelineConfig(
        session_id="imm-ctx",
        metric_config=MetricExecutionConfig(requested_metrics=("host_consumer",)),
        tracking_config=TrackingConfig(),
    )
    sess = AnalysisSession(cfg, registry=reg)
    src = ObservationSource(
        provider="ext", model_version="1.0", landmark_schema="compat_19", width=640, height=480
    )
    env = ObservationEnvelope(
        session_id="imm-ctx",
        timestamp_ms=0,
        source=src,
        persons=(
            PersonObservation(landmarks=_pose(0.25), world_landmarks=_pose(0.25)),
            PersonObservation(landmarks=_pose(0.75), world_landmarks=_pose(0.75)),
        ),
    )
    caller_params = {"side": "left", "opaque": opaque_token}
    can_res = sess.process_observation(env, params=caller_params)
    assert [tr.metrics.results["host_consumer"].value for tr in can_res.tracks] == [
        pytest.approx(0.25),
        pytest.approx(0.75),
    ]
    assert observations_seen == [
        ("dep", pytest.approx(0.25), "left", True, True),
        ("consumer", pytest.approx(0.25), "left", True, True),
        ("dep", pytest.approx(0.75), "left", True, True),
        ("consumer", pytest.approx(0.75), "left", True, True),
    ]

    observations_seen.clear()
    cont_res = sess.process_continuous_observation(
        0.2, 640, 480, [_pose(0.25), _pose(0.75)], params=caller_params
    )
    assert [tr.metrics.results["host_consumer"].value for tr in cont_res.tracks] == [
        pytest.approx(0.25),
        pytest.approx(0.75),
    ]
    assert observations_seen == [
        ("dep", pytest.approx(0.25), "left", True, False),
        ("consumer", pytest.approx(0.25), "left", True, False),
        ("dep", pytest.approx(0.75), "left", True, False),
        ("consumer", pytest.approx(0.75), "left", True, False),
    ]

    observations_seen.clear()
    direct_res = reg.execute(
        MetricExecutionConfig(requested_metrics=("host_consumer",)),
        _pose(0.45),
        640,
        480,
        world_pose=_pose(0.45),
        params=caller_params,
    )
    assert direct_res.results["host_consumer"].value == pytest.approx(0.45)
    assert observations_seen == [
        ("dep", pytest.approx(0.45), "left", True, True),
        ("consumer", pytest.approx(0.45), "left", True, True),
    ]
