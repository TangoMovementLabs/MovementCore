"""Unit tests for Stage 9A AnalysisSession isolation, provenance, tracking loss, and parity."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Self

import numpy as np
import pytest

from movement_core import (
    LANDMARK_PROFILE_COMPAT_19,
    AnalysisSession,
    ContractValidationError,
    FrameObservation,
    Landmark,
    MetricExecutionConfig,
    ObservationEnvelope,
    ObservationSource,
    PipelineConfig,
    PoseOrigin,
    PoseProvider,
    ProviderCapabilities,
    TemporalConfig,
    TemporalThreshold,
    TrackAnchor,
    TrackingConfig,
    frame_observation_to_envelope,
)


def _pose(cx: float, *, head_offset: float = -0.02, origin: PoseOrigin = "detected") -> dict[str, Landmark]:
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
    closed: bool = False
    _caps: ProviderCapabilities = field(
        default_factory=lambda: ProviderCapabilities(
            provider="mock",
            model_version="1.0",
            landmark_schema="compat_19",
            supported_landmarks=LANDMARK_PROFILE_COMPAT_19,
            coordinate_systems=frozenset({"image_normalized"}),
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

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


def test_interleaved_sessions_match_isolated_and_reset_is_deterministic() -> None:
    cfg_a = PipelineConfig(
        session_id="sess-A",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_config=TrackingConfig(),
        temporal_configs={"head_forward": TemporalConfig(smoothing_seconds=0.05, entry_duration_seconds=0.2)},
        temporal_thresholds={"head_forward": TemporalThreshold(entry=0.20, clear=0.10)},
        temporal_baselines={"head_forward": 0.0},
    )
    cfg_b = PipelineConfig(
        session_id="sess-B",
        metric_config=MetricExecutionConfig(requested_metrics=("trunk_inclination",)),
        tracking_config=TrackingConfig(),
    )

    seq_a = [
        FrameObservation(i * 0.2, 640, 480, [_pose(0.30, head_offset=0.15 if i >= 2 else -0.01)])
        for i in range(6)
    ]
    seq_b = [FrameObservation(i * 0.2, 640, 480, [_pose(0.75)]) for i in range(6)]

    iso_a = AnalysisSession(cfg_a)
    iso_a_res = list(iso_a.process_sequence(seq_a))
    iso_b = AnalysisSession(cfg_b)
    iso_b_res = list(iso_b.process_sequence(seq_b))

    inter_a = AnalysisSession(cfg_a)
    inter_b = AnalysisSession(cfg_b)
    got_a = []
    got_b = []
    for fa, fb in zip(seq_a, seq_b, strict=True):
        got_a.append(inter_a.process_observation(fa))
        got_b.append(inter_b.process_observation(fb))

    assert got_a == iso_a_res
    assert got_b == iso_b_res
    assert inter_a.events() == iso_a.events()
    assert len(iso_a.events()) == 1

    # Deterministic reset reproduces the exact same sequence and events.
    inter_a.reset()
    assert inter_a.history == ()
    assert inter_a.events() == ()
    assert list(inter_a.process_sequence(seq_a)) == iso_a_res


def test_external_track_ids_tracking_loss_and_display_only_separation() -> None:
    cfg = PipelineConfig(
        session_id="ext",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_policy="validate_and_preserve",
        temporal_configs={"head_forward": TemporalConfig(entry_duration_seconds=0.0, clear_duration_seconds=0.0)},
        temporal_thresholds={"head_forward": TemporalThreshold(entry=0.10, clear=0.05)},
        temporal_baselines={"head_forward": 0.0},
        max_history=2,
        max_track_evaluators=2,
    )
    src = ObservationSource(
        provider="ext", model_version="1.0", landmark_schema="compat_19", width=640, height=480
    )

    with AnalysisSession(cfg) as session:
        # Frame 0: external track "dancer-alpha" enters deviation immediately
        from movement_core import IdentityRecord, ObservationEnvelope, PersonObservation

        ident = IdentityRecord(
            status="confirmed",
            track_namespace="ext-ns",
            association_score=0.95,
            method="motion_continuity",
            algorithm_version="1.0",
            visually_verified=True,
        )
        env0 = ObservationEnvelope(
            session_id="ext",
            timestamp_ms=0,
            source=src,
            persons=(PersonObservation(landmarks=_pose(0.4, head_offset=0.15), track_id="dancer-alpha", identity=ident, pose_origin="detected"),),
        )
        r0 = session.process_observation(env0)
        assert len(r0.tracks) == 1
        assert r0.tracks[0].track_id == "dancer-alpha"
        assert r0.tracks[0].temporal["head_forward"].state == "DEVIATION"

        # Frame 1: display_interpolated frame must NOT feed measured values
        ident_disp = IdentityRecord(
            status="tentative",
            track_namespace="ext-ns",
            method="display_interpolation",
            visually_verified=False,
        )
        env1 = ObservationEnvelope(
            session_id="ext",
            timestamp_ms=200,
            source=src,
            persons=(
                PersonObservation(
                    landmarks=_pose(0.4, head_offset=0.15),
                    track_id="dancer-alpha",
                    identity=ident_disp,
                    pose_origin="display_interpolated",
                ),
            ),
        )
        r1 = session.process_observation(env1)
        assert r1.tracks[0].display_only is True
        assert r1.tracks[0].metrics.results["head_forward"].quality.valid is False
        assert r1.tracks[0].temporal["head_forward"].state == "UNKNOWN"
        assert session.events("dancer-alpha")[-1].end_reason == "tracking_lost"

        # Frame 2: track disappears -> reported in lost_track_ids; bounded history retains last 2
        env2 = ObservationEnvelope(session_id="ext", timestamp_ms=400, source=src, persons=())
        r2 = session.process_observation(env2)
        assert r2.lost_track_ids == ("dancer-alpha",)
        assert [fr.frame_index for fr in session.history] == [1, 2]

    # Closed on exit
    assert session.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        session.process_observation(FrameObservation(0.6, 640, 480, []))


def test_raw_frame_and_landmark_parity_anchors_and_cancellation() -> None:
    cfg_raw = PipelineConfig(
        session_id="parity",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward", "trunk_inclination")),
        tracking_config=TrackingConfig(),
        owns_provider=True,
    )
    cfg_lm = PipelineConfig(
        session_id="parity",
        metric_config=cfg_raw.metric_config,
        tracking_config=TrackingConfig(),
        owns_provider=False,
    )

    f0 = FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)])
    f1 = FrameObservation(0.2, 640, 480, [_pose(0.32), _pose(0.68)])
    e0 = frame_observation_to_envelope(f0, session_id="parity")
    e1 = frame_observation_to_envelope(f1, session_id="parity")
    provider = _MockProvider({0.0: e0, 0.2: e1})
    assert isinstance(provider, PoseProvider)

    anchors = [TrackAnchor(slot="A", timestamp=0.0, pose_index=0), TrackAnchor(slot="B", timestamp=0.0, pose_index=1)]
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)

    with AnalysisSession(cfg_raw, provider=provider, anchors=anchors) as raw_sess, AnalysisSession(
        cfg_lm, anchors=anchors
    ) as lm_sess:
        raw_res = [raw_sess.process_frame(dummy_img, 0.0), raw_sess.process_frame(dummy_img, 0.2)]
        lm_res = [lm_sess.process_observation(e0), lm_sess.process_observation(e1)]
        assert raw_res == lm_res
    assert provider.closed is True

    # Cancellation halts sequence cleanly and rejects unsupported world coordinate system
    cancel_sess = AnalysisSession(cfg_lm)
    seen = []
    for idx, res in enumerate(
        cancel_sess.process_sequence([f0, f1], cancel_check=lambda: len(seen) >= 1)
    ):
        seen.append(res)
        if idx == 1:
            break
    assert [r.cancelled for r in seen] == [False, True]

    bad_env = frame_observation_to_envelope(f0, session_id="parity")
    bad_world = ObservationEnvelope(
        schema_version=bad_env.schema_version,
        session_id="parity",
        timestamp_ms=0,
        source=bad_env.source,
        coordinate_system="world_person_local",
        persons=bad_env.persons,
    )
    with pytest.raises(ContractValidationError, match="world_person_local"):
        AnalysisSession(cfg_lm).process_observation(bad_world)


def test_policy_routing_namespace_isolation_non_pulling_cancel_and_loss_lru() -> None:
    src = ObservationSource(
        provider="ext", model_version="1.0", landmark_schema="compat_19", width=640, height=480
    )
    ext_id = None
    from movement_core import IdentityRecord, ObservationEnvelope, PersonObservation

    ext_id = IdentityRecord(
        status="confirmed",
        track_namespace="external",
        association_score=0.95,
        method="motion_continuity",
        algorithm_version="1.0",
        visually_verified=True,
    )

    # F-01: Mixed frame under validate_and_preserve keeps "external" while tracking unlabelled.
    mixed_cfg = PipelineConfig(
        session_id="qa",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_config=TrackingConfig(),
        tracking_policy="validate_and_preserve",
    )
    mixed_env = ObservationEnvelope(
        session_id="qa",
        timestamp_ms=0,
        source=src,
        persons=(
            PersonObservation(landmarks=_pose(0.25), track_id="external", identity=ext_id),
            PersonObservation(landmarks=_pose(0.75), track_id=None),
        ),
    )
    mixed_res = AnalysisSession(mixed_cfg).process_observation(mixed_env)
    assert [tr.track_id for tr in mixed_res.tracks] == ["external", "t001"]
    assert mixed_res.tracks[0].identity == ext_id

    # Policy "reassociate" and "ignore" route through tracker when configured, and "ignore" strips
    # IDs even without a tracker.
    reassoc_env = ObservationEnvelope(
        session_id="qa",
        timestamp_ms=0,
        source=src,
        persons=(PersonObservation(landmarks=_pose(0.25), track_id="external", identity=ext_id),),
    )
    reassoc_res = AnalysisSession(
        PipelineConfig(
            session_id="qa",
            metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
            tracking_config=TrackingConfig(),
            tracking_policy="reassociate",
        )
    ).process_observation(reassoc_env)
    assert [tr.track_id for tr in reassoc_res.tracks] == ["t001"]

    ignored_no_tracker = AnalysisSession(
        PipelineConfig(
            session_id="qa",
            metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
            tracking_policy="ignore",
        )
    ).process_observation(reassoc_env)
    assert [tr.track_id for tr in ignored_no_tracker.tracks] == [None]

    # F-02: Namespace isolation prevents qa/t001 and external/t001 from sharing state or masking loss.
    ns_cfg = PipelineConfig(
        session_id="qa",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_config=TrackingConfig(),
        tracking_policy="validate_and_preserve",
        temporal_configs={"head_forward": TemporalConfig(entry_duration_seconds=0.0, clear_duration_seconds=0.0)},
        temporal_thresholds={"head_forward": TemporalThreshold(entry=0.10, clear=0.05)},
        temporal_baselines={"head_forward": 0.0},
    )
    ns_sess = AnalysisSession(ns_cfg)
    r_tracker = ns_sess.process_observation(FrameObservation(0.0, 640, 480, [_pose(0.30, head_offset=0.15)]))
    assert r_tracker.tracks[0].track_id == "t001"
    assert r_tracker.tracks[0].temporal["head_forward"].state == "DEVIATION"

    colliding_ext = ObservationEnvelope(
        session_id="qa",
        timestamp_ms=200,
        source=src,
        persons=(
            PersonObservation(
                landmarks=_pose(0.65, head_offset=-0.04),
                track_id="t001",
                identity=ext_id,
                pose_origin="detected",
            ),
        ),
    )
    r_ext = ns_sess.process_observation(colliding_ext)
    assert r_ext.lost_track_ids == ("t001",)
    fresh_sess = AnalysisSession(ns_cfg)
    fresh_ext = fresh_sess.process_observation(colliding_ext)
    assert r_ext.tracks[0].temporal["head_forward"].smoothed == pytest.approx(
        fresh_ext.tracks[0].temporal["head_forward"].smoothed or 0.0, abs=1e-12
    )
    assert ns_sess.events("t001", track_namespace="qa")[-1].end_reason == "tracking_lost"
    assert ns_sess.events("t001", track_namespace="external") == fresh_sess.events(
        "t001", track_namespace="external"
    )
    assert ns_sess.events("t001", track_namespace="external") == ()

    # F-03: Cooperative cancellation never pulls past the stopped frame.
    pulled: list[int] = []

    def _guarded_gen():  # type: ignore[no-untyped-def]
        pulled.append(0)
        yield FrameObservation(0.0, 640, 480, [_pose(0.30)])
        pulled.append(1)
        raise AssertionError("Iterator advanced past cancellation")

    c_sess = AnalysisSession(ns_cfg)
    seq_iter = c_sess.process_sequence(_guarded_gen())
    first = next(seq_iter)
    assert first.cancelled is False
    c_sess.cancel()
    sentinel = next(seq_iter)
    assert sentinel.cancelled is True
    assert pulled == [0]

    # F-06: Same-frame disappearance closes active event as "tracking_lost" even under LRU=1.
    lru_cfg = PipelineConfig(
        session_id="lru",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_policy="validate_and_preserve",
        temporal_configs={"head_forward": TemporalConfig(entry_duration_seconds=0.0, clear_duration_seconds=0.0)},
        temporal_thresholds={"head_forward": TemporalThreshold(entry=0.10, clear=0.05)},
        temporal_baselines={"head_forward": 0.0},
        max_track_evaluators=1,
    )
    lru_sess = AnalysisSession(lru_cfg)
    old_env = ObservationEnvelope(
        session_id="lru",
        timestamp_ms=0,
        source=src,
        persons=(PersonObservation(landmarks=_pose(0.4, head_offset=0.15), track_id="old", identity=ext_id),),
    )
    new_env = ObservationEnvelope(
        session_id="lru",
        timestamp_ms=200,
        source=src,
        persons=(PersonObservation(landmarks=_pose(0.4, head_offset=0.0), track_id="new", identity=ext_id),),
    )
    assert lru_sess.process_observation(old_env).tracks[0].temporal["head_forward"].state == "DEVIATION"
    second = lru_sess.process_observation(new_env)
    assert second.lost_track_ids == ("old",)
    assert lru_sess.events("old")[-1].end_reason == "tracking_lost"

    # F-09: Constructor, reset(), and per-call pose_index anchors bind identically on mixed frames.
    mixed_3_env = ObservationEnvelope(
        session_id="mix3",
        timestamp_ms=0,
        source=src,
        persons=(
            PersonObservation(landmarks=_pose(0.15), track_id="external-0", identity=ext_id),
            PersonObservation(landmarks=_pose(0.50), track_id=None),
            PersonObservation(landmarks=_pose(0.85), track_id=None),
        ),
    )
    mix3_cfg = PipelineConfig(
        session_id="mix3",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_config=TrackingConfig(),
        tracking_policy="validate_and_preserve",
    )
    anchor_p1 = TrackAnchor(slot="A", timestamp=0.0, frame_index=0, pose_index=1)
    ctor_sess = AnalysisSession(mix3_cfg, anchors=[anchor_p1])
    res_ctor = ctor_sess.process_observation(mixed_3_env)
    res_call = AnalysisSession(mix3_cfg).process_observation(mixed_3_env, anchors=[anchor_p1])
    ctor_sess.reset()
    res_reset = ctor_sess.process_observation(mixed_3_env)

    for res_check in (res_ctor, res_call, res_reset):
        assert [tr.track_id for tr in res_check.tracks] == ["external-0", "t001", "t002"]
        assert [tr.slot for tr in res_check.tracks] == [None, "A", "B"]
        assert res_check.tracks[1].identity.method == "manual_anchor"

    anchor_p2 = TrackAnchor(slot="A", timestamp=0.0, frame_index=0, pose_index=2)
    r_p2_ctor = AnalysisSession(mix3_cfg, anchors=[anchor_p2]).process_observation(mixed_3_env)
    r_p2_call = AnalysisSession(mix3_cfg).process_observation(mixed_3_env, anchors=[anchor_p2])
    assert r_p2_ctor == r_p2_call
    assert [tr.slot for tr in r_p2_ctor.tracks] == [None, "B", "A"]
    assert r_p2_ctor.tracks[2].identity.method == "manual_anchor"

    # F-10: Contradictory future anchor is rejected eagerly at submission and retry recovers cleanly.
    ctor_f1 = TrackAnchor(slot="A", timestamp=0.2, frame_index=1, pose_index=0)
    conflict_f1 = TrackAnchor(slot="A", timestamp=0.2, frame_index=1, pose_index=1)
    f10_sess = AnalysisSession(mix3_cfg, anchors=[ctor_f1])
    f10_frame0 = FrameObservation(0.0, 640, 480, [_pose(0.25), _pose(0.75)])
    f10_frame1 = FrameObservation(0.2, 640, 480, [_pose(0.26), _pose(0.74)])
    with pytest.raises(ValueError, match="Contradictory anchors"):
        f10_sess.process_observation(f10_frame0, anchors=[conflict_f1])
    assert f10_sess.history == ()

    f10_r0 = f10_sess.process_observation(f10_frame0)
    assert f10_r0.frame_index == 0
    f10_r1 = f10_sess.process_observation(f10_frame1)
    assert f10_r1.frame_index == 1
    assert f10_r1.tracks[0].slot == "A"
    assert f10_r1.tracks[0].identity.method == "manual_anchor"

    # Also reject conflicting future anchor on an external-only frame before mutating session state.
    ext_only_sess = AnalysisSession(mix3_cfg, anchors=[ctor_f1])
    ext_only_env = ObservationEnvelope(
        session_id="mix3",
        timestamp_ms=0,
        source=src,
        persons=reassoc_env.persons,
    )
    with pytest.raises(ValueError, match="Contradictory anchors"):
        ext_only_sess.process_observation(ext_only_env, anchors=[conflict_f1])
    assert ext_only_sess.history == ()
