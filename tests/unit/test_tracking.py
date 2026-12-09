"""Unit and boundary tests for Stage 3 session-scoped persistent identity tracking."""

from __future__ import annotations

import math

import pytest

from movement_core import (
    FrameObservation,
    Landmark,
    ObservationSource,
    PoseOrigin,
    SessionTracker,
    TrackAnchor,
    TrackingConfig,
    observation_from_json,
    observation_to_json,
    track_sequence,
    validate_observation_envelope,
)


def _pose(
    cx: float,
    cy: float = 0.50,
    *,
    shoulder_w: float = 0.08,
    torso_h: float = 0.24,
    origin: PoseOrigin = "detected",
) -> dict[str, Landmark]:
    sy = cy - torso_h * 0.5
    hy = cy + torso_h * 0.5
    return {
        "nose": Landmark(cx, sy - 0.08, visibility=0.98, presence=0.98, origin=origin),
        "left_ear": Landmark(cx - 0.02, sy - 0.08, visibility=0.96, presence=0.96, origin=origin),
        "right_ear": Landmark(cx + 0.02, sy - 0.08, visibility=0.96, presence=0.96, origin=origin),
        "left_shoulder": Landmark(
            cx - shoulder_w * 0.5, sy, visibility=0.98, presence=0.98, origin=origin
        ),
        "right_shoulder": Landmark(
            cx + shoulder_w * 0.5, sy, visibility=0.98, presence=0.98, origin=origin
        ),
        "left_hip": Landmark(
            cx - shoulder_w * 0.45, hy, visibility=0.98, presence=0.98, origin=origin
        ),
        "right_hip": Landmark(
            cx + shoulder_w * 0.45, hy, visibility=0.98, presence=0.98, origin=origin
        ),
        "left_knee": Landmark(cx - 0.03, hy + 0.14, visibility=0.95, presence=0.95, origin=origin),
        "right_knee": Landmark(cx + 0.03, hy + 0.14, visibility=0.95, presence=0.95, origin=origin),
        "left_ankle": Landmark(cx - 0.03, hy + 0.28, visibility=0.94, presence=0.94, origin=origin),
        "right_ankle": Landmark(cx + 0.03, hy + 0.28, visibility=0.94, presence=0.94, origin=origin),
    }


def _track_for_slot(frame_tracks: tuple[object, ...], slot: str) -> object | None:
    for tr in frame_tracks:
        if getattr(tr, "slot", None) == slot:
            return tr
    return None


def test_crossing_permuted_detector_order_and_duplicate_suppression() -> None:
    obs_list: list[tuple[int, FrameObservation]] = []
    for i in range(25):
        t = i * 0.1
        xa = 0.20 + 0.02 * i
        xb = 0.78 - 0.02 * i
        pa = _pose(xa, cy=0.47, torso_h=0.24)
        pb = _pose(xb, cy=0.53, torso_h=0.20)
        poses = [pb, pa] if i % 2 == 1 else [pa, pb]
        if i == 5:
            poses.append(_pose(xa + 0.004, cy=0.474, torso_h=0.24))
        obs_list.append((i, FrameObservation(t, 640, 480, poses)))

    res = track_sequence(obs_list, session_id="cross-001")
    assert len(res.frames) == 25
    assert res.terminated_track_ids == ()
    for i, fr in enumerate(res.frames):
        expected_xa = (0.20 + 0.02 * i) * 639.0
        expected_xb = (0.78 - 0.02 * i) * 639.0
        tr_a = _track_for_slot(fr.tracks, "A")
        tr_b = _track_for_slot(fr.tracks, "B")
        assert tr_a is not None and tr_b is not None
        assert tr_a.candidate.hip_px is not None  # type: ignore[attr-defined]
        assert tr_b.candidate.hip_px is not None  # type: ignore[attr-defined]
        assert abs(tr_a.candidate.hip_px[0] - expected_xa) < 1e-6  # type: ignore[attr-defined]
        assert abs(tr_b.candidate.hip_px[0] - expected_xb) < 1e-6  # type: ignore[attr-defined]


def test_shot_cut_prevents_silent_swap_and_retires_old_track_ids() -> None:
    obs_list: list[tuple[int, FrameObservation]] = []
    for i in range(11):
        frac = i / 10.0
        ax = 0.30 + 0.40 * frac
        bx = 0.70 - 0.40 * frac
        obs_list.append((i, FrameObservation(i * 0.1, 640, 480, [_pose(ax), _pose(bx)])))
    # >1.50s gap triggers shot_cut; phys_A stays at x=0.72, phys_B at x=0.28.
    for j in range(5):
        obs_list.append((11 + j, FrameObservation(2.7 + j * 0.1, 640, 480, [_pose(0.72), _pose(0.28)])))

    res = track_sequence(obs_list, session_id="cut-safe-001")
    assert res.terminated_track_ids == ("t001", "t002")
    post_cut = res.frames[11]
    assert post_cut.shot_cut is True
    assert post_cut.identity_break is True
    assert post_cut.slot_map == {}
    assert all(tr.slot is None for tr in post_cut.tracks)
    assert all(tr.identity.status == "tentative" for tr in post_cut.tracks)
    assert all(tr.identity.visually_verified is False for tr in post_cut.tracks)
    # Terminated track IDs are never recycled within the session.
    assert {tr.track_id for tr in post_cut.tracks}.isdisjoint(set(res.terminated_track_ids))


def test_post_cut_single_dancer_b_does_not_rebind_to_a() -> None:
    obs_list = [
        (0, FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)])),
        (1, FrameObservation(0.1, 640, 480, [_pose(0.31), _pose(0.69)])),
        # Gap > 1.50s shot cut, then only phys_B appears at x=0.70.
        (2, FrameObservation(2.5, 640, 480, [_pose(0.70)])),
    ]
    res = track_sequence(obs_list, session_id="single-reentry-001")
    f2 = res.frames[2]
    assert f2.shot_cut is True
    assert f2.identity_break is True
    assert f2.slot_map == {}
    assert len(f2.tracks) == 1
    assert f2.tracks[0].slot is None
    assert f2.tracks[0].track_id == "t003"


def test_explicit_anchors_reestablish_slots_after_cut_and_reject_contradictions() -> None:
    obs_list = [
        (0, FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)])),
        (1, FrameObservation(2.5, 640, 480, [_pose(0.72), _pose(0.28)])),
    ]
    anchors = [
        TrackAnchor(slot="A", timestamp=2.5, frame_index=1, hip_xy=(0.72, 0.62)),
        TrackAnchor(slot="B", timestamp=2.5, frame_index=1, hip_xy=(0.28, 0.62)),
    ]
    res = track_sequence(obs_list, session_id="anchor-cut-001", anchors=anchors)
    assert res.terminated_track_ids == ("t001", "t002")
    f1 = res.frames[1]
    assert f1.shot_cut is True
    assert f1.identity_break is False
    assert f1.slot_map == {"A": "t003", "B": "t004"}
    assert f1.tracks[0].identity.method == "manual_anchor"
    assert f1.tracks[0].identity.visually_verified is False

    with pytest.raises(ValueError, match="Contradictory anchors"):
        SessionTracker(
            "bad-anchor-001",
            anchors=[
                TrackAnchor(slot="A", timestamp=1.0, frame_index=10, pose_index=0),
                TrackAnchor(slot="A", timestamp=1.0, frame_index=10, pose_index=1),
            ],
        )


def test_single_feasible_pair_still_checks_swapped_margin_against_ambiguity() -> None:
    # Construct two distinct detections where (A->0, B->1) is within the 1.65 gate while
    # (A->1, B->0) puts A->1 at ~1.670 (> 1.65 gate!), leaving len(feasible)==1 while raw sum margin ~0.122 < 0.15.
    cfg = TrackingConfig(
        max_innovation_torso_lengths=1.65,
        min_margin_torso_lengths=0.15,
        shot_cut_jump_torso_lengths=5.0,
        duplicate_max_distance_torso_lengths=0.05,
    )
    obs_list = [
        (0, FrameObservation(0.0, 640, 480, [_pose(0.205), _pose(0.785)])),
        (1, FrameObservation(0.1, 640, 480, [_pose(0.4945), _pose(0.5055)])),
    ]
    res = track_sequence(obs_list, session_id="single-feasible-ambig", config=cfg)
    f1 = res.frames[1]
    assert f1.identity_break is True
    assert f1.tracks == ()
    assert len(f1.unassigned_candidates) == 2
    assert any(d.get("type") == "ambiguous_identity" for d in f1.diagnostics)


def test_elliptical_360_giro_with_four_frame_gap_preserves_and_exports_valid_envelopes() -> None:
    obs_list: list[tuple[int, FrameObservation]] = []
    expected_xy: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
    for i in range(25):
        t = i * 0.08
        theta = math.pi - i * (math.pi / 12.0)
        ax, ay = 0.50 + 0.16 * math.cos(theta), 0.50 + 0.08 * math.sin(theta)
        bx, by = 0.50 - 0.16 * math.cos(theta), 0.50 - 0.08 * math.sin(theta)
        expected_xy[i] = ((ax, ay), (bx, by))
        if 7 <= i <= 10:
            obs_list.append((i, FrameObservation(t, 640, 480, [])))
        else:
            origin: PoseOrigin = "propagated" if i == 20 else "detected"
            obs_list.append(
                (i, FrameObservation(t, 640, 480, [_pose(ax, ay, origin=origin), _pose(bx, by, origin=origin)]))
            )

    res = track_sequence(obs_list, session_id="giro-360")
    source = ObservationSource("synthetic", "v1", "compat_19", 640, 480)
    for i, fr in enumerate(res.frames):
        env = fr.to_observation_envelope(session_id="giro-360", source=source)
        validate_observation_envelope(env)
        assert observation_from_json(observation_to_json(env)) == env
        if 7 <= i <= 10:
            assert fr.tracks == ()
            continue
        assert len(fr.tracks) == 2
        if i == 11:
            assert all(tr.identity.status == "reacquired" for tr in fr.tracks)
            assert all(tr.identity.gap_seconds == pytest.approx(0.40) for tr in fr.tracks)
            assert all(tr.identity.visually_verified is True for tr in fr.tracks)
        if i == 20:
            assert all(tr.identity.visually_verified is False for tr in fr.tracks)


def test_frame_indexed_and_delayed_anchors_and_conflicting_resolved_targets() -> None:
    # 1) Exact frame_index anchor does not fire prematurely on adjacent timestamps.
    tr = SessionTracker(
        "anchor-scope",
        anchors=[
            TrackAnchor(slot="A", timestamp=1.8, frame_index=2, pose_index=1),
            TrackAnchor(slot="B", timestamp=1.8, frame_index=2, pose_index=0),
        ],
    )
    f0 = tr.process_observation(0, FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)]))
    assert f0.slot_map == {"A": "t001", "B": "t002"}
    cut = tr.process_observation(1, FrameObservation(1.7, 640, 480, [_pose(0.30), _pose(0.70)]))
    assert cut.shot_cut is True
    assert cut.identity_break is True
    assert cut.slot_map == {}

    # 2) Delayed post-cut anchors supersede tentative unanchored tracks cleanly for subsequent frames.
    anchored = tr.process_observation(2, FrameObservation(1.8, 640, 480, [_pose(0.30), _pose(0.70)]))
    assert anchored.identity_break is False
    assert anchored.slot_map == {"A": "t005", "B": "t006"}
    follow = tr.process_observation(3, FrameObservation(1.9, 640, 480, [_pose(0.30), _pose(0.70)]))
    assert follow.identity_break is False
    assert {obs.slot for obs in follow.tracks} == {"A", "B"}
    assert set(tr.terminated_track_ids) == {"t001", "t002", "t003", "t004"}

    # 3) Empty cut frame flags both shot_cut=True and identity_break=True.
    empty_tr = SessionTracker("empty-cut")
    empty_tr.process_observation(0, FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)]))
    cut_empty = empty_tr.process_observation(1, FrameObservation(1.7, 640, 480, []))
    assert cut_empty.shot_cut is True
    assert cut_empty.identity_break is True
    assert empty_tr.terminated_track_ids == ("t001", "t002")

    # 4) Different anchor modes resolving to the same detection fail atomically (safe retry).
    conflict_tr = SessionTracker(
        "conflict-target",
        anchors=[
            TrackAnchor(slot="A", timestamp=0.1, frame_index=1, pose_index=0),
            TrackAnchor(slot="B", timestamp=0.1, frame_index=1, hip_xy=(0.70, 0.62)),
        ],
    )
    f0_ok = conflict_tr.process_observation(
        0, FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)])
    )
    assert f0_ok.slot_map == {"A": "t001", "B": "t002"}
    with pytest.raises(ValueError, match="Contradictory anchors"):
        # Permuted order puts 0.70 at det-0 so both anchors resolve to det-0.
        conflict_tr.process_observation(
            1, FrameObservation(0.1, 640, 480, [_pose(0.70), _pose(0.30)])
        )
    # Retry at exact same timestamp succeeds with zero false shot_cut or terminated tracks.
    retry_ok = conflict_tr.process_observation(
        1, FrameObservation(0.1, 640, 480, [_pose(0.30), _pose(0.70)])
    )
    assert retry_ok.shot_cut is False
    assert retry_ok.slot_map == {"A": "t001", "B": "t002"}
    assert conflict_tr.terminated_track_ids == ()

    # 5) Failed anchor conflict on a would-be cut frame leaves pre-cut state untouched until retry.
    cut_retry_tr = SessionTracker(
        "conflict-cut-target",
        anchors=[
            TrackAnchor(slot="A", timestamp=2.5, frame_index=1, pose_index=0),
            TrackAnchor(slot="B", timestamp=2.5, frame_index=1, hip_xy=(0.70, 0.62)),
        ],
    )
    cut_retry_tr.process_observation(
        0, FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)])
    )
    with pytest.raises(ValueError, match="Contradictory anchors"):
        cut_retry_tr.process_observation(
            1, FrameObservation(2.5, 640, 480, [_pose(0.70), _pose(0.30)])
        )
    assert cut_retry_tr.terminated_track_ids == ()
    cut_ok = cut_retry_tr.process_observation(
        1, FrameObservation(2.5, 640, 480, [_pose(0.30), _pose(0.70)])
    )
    assert cut_ok.shot_cut is True
    assert cut_ok.identity_break is False
    assert cut_ok.slot_map == {"A": "t003", "B": "t004"}
    assert cut_retry_tr.terminated_track_ids == ("t001", "t002")


def test_live_session_history_and_scale_window_are_bounded() -> None:
    cfg = TrackingConfig(scale_window=4, max_history_frames=6)
    tr = SessionTracker("bounded-live", config=cfg)
    for i in range(25):
        fr = tr.process_observation(
            i, FrameObservation(i * 0.1, 640, 480, [_pose(0.25 + 0.005 * i), _pose(0.75 - 0.005 * i)])
        )
        assert len(fr.tracks) == 2
    res = tr.result()
    assert len(res.frames) == 6
    assert len(res.traces) == 6
    for st in tr._active_tracks.values():
        assert len(st.scale_history) <= 4

    # F-08: Consumed and obsolete runtime anchors are pruned rather than retained indefinitely,
    # and constructor + add_anchors() enforce identical pending-anchor caps.
    pruned_tr = SessionTracker("pruned-anchors")
    for idx in range(15):
        pruned_tr.add_anchors([TrackAnchor(slot="A", timestamp=idx * 0.1, frame_index=idx, pose_index=0)])
        pruned_tr.process_observation(
            idx, FrameObservation(idx * 0.1, 640, 480, [_pose(0.25), _pose(0.75)])
        )
    assert pruned_tr._pending_anchors == []

    future_65 = [
        TrackAnchor(slot="A", timestamp=(idx + 1) * 0.1, frame_index=idx + 1, pose_index=0)
        for idx in range(65)
    ]
    with pytest.raises(ValueError, match="exceed configured cap"):
        SessionTracker("cap-ctor", config=TrackingConfig(max_history_frames=6), anchors=future_65)
    assert len(
        SessionTracker("ok-64", config=TrackingConfig(max_history_frames=6), anchors=future_65[:64])._pending_anchors
    ) == 64
    assert len(
        SessionTracker("batch-unlimited", config=TrackingConfig(max_history_frames=None), anchors=future_65)._pending_anchors
    ) == 65
