"""Stage R3 native Rust tracking parity, isolation, and boundary tests."""

from __future__ import annotations

import pytest

from movement_core import (
    FrameObservation,
    Landmark,
    ObservationSource,
    PoseOrigin,
    SessionTracker,
    TrackAnchor,
    TrackingConfig,
    are_near_duplicate_candidates,
    canonical_xy,
    extract_pose_candidate,
    filter_and_deduplicate_candidates,
    filter_and_deduplicate_poses,
    track_sequence,
)
from movement_core._backend import load_native


def _pose(cx: float, cy: float = 0.50, origin: PoseOrigin = "detected") -> dict[str, Landmark]:
    sy = cy - 0.12
    hy = cy + 0.12
    return {
        "nose": Landmark(cx, sy - 0.08, 0.98, 0.98, origin=origin),
        "left_ear": Landmark(cx - 0.02, sy - 0.08, 0.96, 0.96, origin=origin),
        "right_ear": Landmark(cx + 0.02, sy - 0.08, 0.96, 0.96, origin=origin),
        "left_shoulder": Landmark(cx - 0.04, sy, 0.98, 0.98, origin=origin),
        "right_shoulder": Landmark(cx + 0.04, sy, 0.98, 0.98, origin=origin),
        "left_hip": Landmark(cx - 0.036, hy, 0.98, 0.98, origin=origin),
        "right_hip": Landmark(cx + 0.036, hy, 0.98, 0.98, origin=origin),
        "left_knee": Landmark(cx - 0.03, hy + 0.14, 0.95, 0.95, origin=origin),
        "right_knee": Landmark(cx + 0.03, hy + 0.14, 0.95, 0.95, origin=origin),
        "left_ankle": Landmark(cx - 0.03, hy + 0.28, 0.94, 0.94, origin=origin),
        "right_ankle": Landmark(cx + 0.03, hy + 0.28, 0.94, 0.94, origin=origin),
    }


def test_stage_r3_native_tracker_backing_and_candidate_helpers() -> None:
    native = load_native()
    tr = SessionTracker("r3-native-proof")
    assert isinstance(tr._native, native.NativeSessionTracker)

    assert canonical_xy(0.5, 0.25, 640, 480) == pytest.approx((319.5, -119.75), abs=1e-12)
    c0 = extract_pose_candidate(0, _pose(0.30), 640, 480)
    c1 = extract_pose_candidate(1, _pose(0.302), 640, 480)
    c2 = extract_pose_candidate(2, _pose(0.75), 640, 480)
    assert c0.hip_eligible and c0.torso_eligible and c0.head_eligible
    assert are_near_duplicate_candidates(c0, c1, 640, 480, 0.5) is True
    assert are_near_duplicate_candidates(c0, c2, 640, 480, 0.5) is False

    deduped = filter_and_deduplicate_candidates([c0, c1, c2], 640, 480)
    assert [c.detection_index for c in deduped] == [0, 2]

    # Region filtering excludes candidate at x=0.75.
    obs = FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.75)])
    in_left = filter_and_deduplicate_poses(obs, analysis_region={"x_min": 0.0, "x_max": 0.5})
    assert [c.detection_index for c in in_left] == [0]


def test_stage_r3_config_validation_and_zero_history_cap() -> None:
    with pytest.raises(TypeError, match="allow_unanchored_post_cut_rebind"):
        TrackingConfig(allow_unanchored_post_cut_rebind="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="confidence"):
        TrackingConfig(confidence=1.5)
    with pytest.raises(ValueError, match="scale_window"):
        TrackingConfig(scale_window=0)
    with pytest.raises(ValueError, match="max_history_frames"):
        TrackingConfig(max_history_frames=-1)

    tr = SessionTracker("zero-hist", config=TrackingConfig(max_history_frames=0))
    fr = tr.process_observation(0, FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)]))
    assert len(fr.tracks) == 2
    res = tr.result()
    assert res.frames == ()
    assert res.traces == ()
    assert res.diagnostics == ()


def test_stage_r3_independent_sessions_and_preextracted_candidates() -> None:
    frames = [
        (i, FrameObservation(i * 0.1, 640, 480, [_pose(0.25 + 0.01 * i), _pose(0.75 - 0.01 * i)]))
        for i in range(10)
    ]
    tr1 = SessionTracker("iso-1")
    tr2 = SessionTracker("iso-2")
    for idx, obs in frames:
        f1 = tr1.process_observation(idx, obs)
        f2 = tr2.process_observation(idx, obs)
        assert f1.slot_map == f2.slot_map
        assert [(t.track_id, t.slot) for t in f1.tracks] == [
            (t.track_id, t.slot) for t in f2.tracks
        ]

    # Pre-extracted candidates path matches observation path and exports valid envelopes.
    preextracted = [
        (
            idx,
            obs.timestamp,
            obs.width,
            obs.height,
            [extract_pose_candidate(pi, p, obs.width, obs.height) for pi, p in enumerate(obs.poses)],
        )
        for idx, obs in frames
    ]
    res_obs = track_sequence(frames, session_id="seq-match")
    res_pre = track_sequence([], session_id="seq-match", preextracted_candidates=preextracted)
    assert len(res_obs.frames) == len(res_pre.frames) == 10
    for f_obs, f_pre in zip(res_obs.frames, res_pre.frames, strict=True):
        assert f_obs.slot_map == f_pre.slot_map
        env = f_pre.to_observation_envelope(
            session_id="seq-match",
            source=ObservationSource("synthetic", "v1", "compat_19", 640, 480),
        )
        assert len(env.persons) == 2


def test_stage_r3_anchor_validation_and_size_bound() -> None:
    validated = SessionTracker.validate_anchors(
        [
            TrackAnchor(slot="B", timestamp=2.0, frame_index=20, pose_index=1),
            TrackAnchor(slot="A", timestamp=1.0, frame_index=10, pose_index=0),
        ]
    )
    assert [a.slot for a in validated] == ["A", "B"]

    native = load_native()
    oversized = " " * (16 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="exceeds maximum size"):
        native.validate_anchors_json(oversized)


def test_stage_r3_signed_zero_anchors_nonfinite_landmark_extreme_dims_and_neg_cap() -> None:
    # 1) Signed zero (-0.0 vs +0.0) contradictory anchors must be rejected immediately.
    with pytest.raises(ValueError, match="Contradictory anchors"):
        SessionTracker.validate_anchors(
            [
                TrackAnchor(slot="A", timestamp=0.0, frame_index=0, pose_index=0),
                TrackAnchor(slot="B", timestamp=-0.0, frame_index=0, pose_index=0),
            ]
        )
    with pytest.raises(ValueError, match="Contradictory anchors"):
        SessionTracker.validate_anchors(
            [
                TrackAnchor(slot="A", timestamp=1.0, frame_index=1, hip_xy=(0.0, 0.5)),
                TrackAnchor(slot="B", timestamp=1.0, frame_index=1, hip_xy=(-0.0, 0.5)),
            ]
        )

    # 2) Non-finite landmark (e.g. nose x=NaN) must not abort an otherwise trackable frame.
    pose_nan_nose = _pose(0.35)
    pose_nan_nose["nose"] = Landmark(float("nan"), 0.2, 0.9, 0.9)
    tr = SessionTracker("nan-nose")
    fr = tr.process_observation(0, FrameObservation(0.0, 640, 480, [pose_nan_nose]))
    assert len(fr.tracks) == 1
    assert fr.tracks[0].candidate.hip_eligible is True
    assert fr.tracks[0].candidate.head_eligible is False

    # 3) Missing geometry preserves +inf in AssignmentTrace.candidate_costs.
    c_no_hip = extract_pose_candidate(
        0,
        {"nose": Landmark(0.5, 0.2, 0.9, 0.9)},
        640,
        480,
    )
    fr_inf = tr.process_candidates(1, 0.1, 640, 480, [c_no_hip])
    assert fr_inf.trace is not None
    assert fr_inf.trace.candidate_costs["t001"]["det-0"] == float("inf")

    # 4) Extreme negative dimension -(2**63) clamps safely without overflow/panic.
    assert canonical_xy(0.5, 0.5, -(2**63), 480) == pytest.approx((0.5, -239.5), abs=1e-12)

    # 5) Standalone validate_anchors applies min cap 64 for negative and accepts 2**63+.
    assert SessionTracker.validate_anchors([], max_history_frames=-1) == []
    assert SessionTracker.validate_anchors([], max_history_frames=2**63) == []

    # 6) Omitted optional fields (e.g. world_landmarks) in TrackCandidate JSON default to None.
    native = load_native()
    cand_json_omitted = (
        '[{"detection_index":0,"detection_id":"det-0",'
        '"landmarks":{"left_hip":{"x":0.4,"y":0.6,"visibility":0.9,"presence":0.9},'
        '"right_hip":{"x":0.6,"y":0.6,"visibility":0.9,"presence":0.9}},'
        '"hip_norm":[0.5,0.6],"hip_px":[319.5,-287.4],"shoulder_px":null,'
        '"torso_length_px":null,"hip_eligible":true,"torso_eligible":false,'
        '"head_eligible":false,"bbox":[0.4,0.6,0.6,0.6],"confidence":0.9,"pose_origin":"detected"}]'
    )
    filtered_json = native.filter_and_deduplicate_candidates_json(cand_json_omitted, 640, 480)
    assert '"world_landmarks":null' in filtered_json
