"""Unit tests for Stage 8 configurable metric registry, DAG planner, builtins, and plugins."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import movement_core
from movement_core import (
    BUILTIN_METRIC_IDS,
    FrameObservation,
    Landmark,
    MetricDefinition,
    MetricDependencyCycleError,
    MetricEvaluationContext,
    MetricExecutionConfig,
    MetricExecutionPlan,
    MetricPlugin,
    MetricRegistry,
    MetricRegistryError,
    MetricValidityPolicy,
    MetricValue,
    QualityResult,
    UnknownMetricError,
    apply_metric_plugins,
    calculate,
    create_default_registry,
    ingest_observation,
    pixel,
    torso_axis_alignment,
)

GOLDEN_PATH = Path(__file__).resolve().parent / "fixtures" / "stage2_wire_golden.json"
GOLDEN: dict[str, Any] = json.loads(GOLDEN_PATH.read_text("utf-8"))


def _sample_pose(
    *,
    left_vis: float = 0.98,
    right_vis: float = 0.98,
    origin: Any = "detected",
) -> dict[str, Landmark]:
    return {
        "nose": Landmark(0.50, 0.16, left_vis, left_vis, origin=origin),
        "left_ear": Landmark(0.48, 0.18, left_vis, left_vis, origin=origin),
        "right_ear": Landmark(0.54, 0.18, right_vis, right_vis, origin=origin),
        "left_shoulder": Landmark(0.45, 0.34, left_vis, left_vis, origin=origin),
        "right_shoulder": Landmark(0.55, 0.34, right_vis, right_vis, origin=origin),
        "left_hip": Landmark(0.46, 0.60, left_vis, left_vis, origin=origin),
        "right_hip": Landmark(0.54, 0.60, right_vis, right_vis, origin=origin),
        "left_knee": Landmark(0.46, 0.78, left_vis, left_vis, origin=origin),
        "right_knee": Landmark(0.54, 0.78, right_vis, right_vis, origin=origin),
        "left_ankle": Landmark(0.46, 0.96, left_vis, left_vis, origin=origin),
        "right_ankle": Landmark(0.54, 0.96, right_vis, right_vis, origin=origin),
    }


def test_registry_errors_cycles_and_selective_planning() -> None:
    reg = create_default_registry()
    assert reg.list_metrics() == BUILTIN_METRIC_IDS
    assert "sagittal_posture_bundle" in reg.list_metrics(include_intermediates=True)

    with pytest.raises(MetricRegistryError, match="non-empty"):
        reg.resolve_plan([])
    with pytest.raises(UnknownMetricError, match="no_such_metric"):
        reg.resolve_plan(["no_such_metric"])

    with pytest.raises(MetricDependencyCycleError, match="self_loop -> self_loop"):
        MetricDefinition(metric_id="self_loop", version="1.0", unit="deg", dependencies=("self_loop",))

    cycle_reg = MetricRegistry()
    d_a = MetricDefinition(metric_id="a", version="1.0", unit="u", dependencies=("b",))
    d_b = MetricDefinition(metric_id="b", version="1.0", unit="u", dependencies=("c",))
    d_c = MetricDefinition(metric_id="c", version="1.0", unit="u", dependencies=("a",))

    def _noop(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        return MetricValue("x", "1.0", "u", 1.0, QualityResult(True), pose_origin=ctx.pose_origin)

    cycle_reg.register(d_a, _noop)
    cycle_reg.register(d_b, _noop)
    cycle_reg.register(d_c, _noop)
    with pytest.raises(MetricDependencyCycleError, match="a -> b -> c -> a"):
        cycle_reg.resolve_plan(["a"])

    with pytest.raises(MetricRegistryError, match="already registered"):
        cycle_reg.register(d_a, _noop)
    cycle_reg.register(d_a, _noop, overwrite=True)


def test_shared_intermediate_reused_once_and_unrequested_skipped() -> None:
    reg = MetricRegistry()
    calls = {"inter": 0, "m1": 0, "m2": 0, "unused": 0}
    inter_def = MetricDefinition(
        metric_id="shared_vec", version="1.0", unit="vec", intermediate=True
    )
    m1_def = MetricDefinition(metric_id="m1", version="1.0", unit="deg", dependencies=("shared_vec",))
    m2_def = MetricDefinition(metric_id="m2", version="1.0", unit="deg", dependencies=("shared_vec",))
    unused_def = MetricDefinition(metric_id="unused_metric", version="1.0", unit="deg")

    reg.register(
        inter_def,
        lambda ctx, deps: (
            calls.__setitem__("inter", calls["inter"] + 1)
            or MetricValue("shared_vec", "1.0", "vec", 10.0, QualityResult(True))
        ),
    )
    reg.register(
        m1_def,
        lambda ctx, deps: (
            calls.__setitem__("m1", calls["m1"] + 1)
            or MetricValue("m1", "1.0", "deg", float(deps["shared_vec"].value) + 1.0, QualityResult(True))
        ),
    )
    reg.register(
        m2_def,
        lambda ctx, deps: (
            calls.__setitem__("m2", calls["m2"] + 1)
            or MetricValue("m2", "1.0", "deg", float(deps["shared_vec"].value) * 2.0, QualityResult(True))
        ),
    )
    reg.register(
        unused_def,
        lambda ctx, deps: (
            calls.__setitem__("unused", calls["unused"] + 1)
            or MetricValue("unused_metric", "1.0", "deg", 99.0, QualityResult(True))
        ),
    )

    cfg = MetricExecutionConfig(requested_metrics=("m1", "m2"))
    res = reg.execute(cfg, _sample_pose(), 640, 480)
    assert calls == {"inter": 1, "m1": 1, "m2": 1, "unused": 0}
    assert res.execution_counts == {"shared_vec": 1, "m1": 1, "m2": 1}
    assert list(res.results) == ["m1", "m2"]
    assert res.results["m1"].value == 11.0
    assert res.results["m2"].value == 20.0


def test_builtin_metrics_match_geometry_primitives_and_handle_knee_flexion() -> None:
    reg = create_default_registry()
    pose = _sample_pose()
    cfg = MetricExecutionConfig(
        requested_metrics=("head_forward", "head_inclination", "trunk_inclination", "torso_axis_tilt"),
        facing="right",
    )
    res = reg.execute(cfg, pose, 641, 481, params={"side": "left"})
    assert res.execution_counts == {
        "sagittal_posture_bundle": 1,
        "head_forward": 1,
        "head_inclination": 1,
        "trunk_inclination": 1,
        "torso_axis_tilt": 1,
    }
    expected_calc = calculate(
        pixel(pose["left_ear"], 641, 481),
        pixel(pose["left_shoulder"], 641, 481),
        pixel(pose["left_hip"], 641, 481),
        "right",
    )
    expected_tilt = torso_axis_alignment(pose, 641, 481, 0.5)
    assert expected_tilt is not None
    assert res.results["head_forward"].value == expected_calc["head_forward"]
    assert res.results["head_inclination"].value == expected_calc["head_inclination"]
    assert res.results["trunk_inclination"].value == expected_calc["trunk_inclination"]
    assert res.results["torso_axis_tilt"].value == expected_tilt[0]

    # Knee flexion: straight (0 deg) vs 90 deg flexed
    knee_cfg = MetricExecutionConfig(requested_metrics=("knee_flexion",))
    straight = reg.execute(knee_cfg, pose, 500, 500)
    assert straight.results["knee_flexion"].quality.valid is True
    assert straight.results["knee_flexion"].value == pytest.approx(0.0, abs=1e-9)

    flex_pose = dict(pose)
    flex_pose["left_hip"] = Landmark(0.5, 0.4, 0.98, 0.98)
    flex_pose["left_knee"] = Landmark(0.5, 0.6, 0.98, 0.98)
    flex_pose["left_ankle"] = Landmark(0.7, 0.6, 0.98, 0.98)
    flexed = reg.execute(knee_cfg, flex_pose, 500, 500, params={"side": "left"})
    assert flexed.results["knee_flexion"].value == pytest.approx(90.0, abs=1e-9)


def test_alternatives_unavailability_reasons_and_envelope_evaluation() -> None:
    reg = create_default_registry()
    cfg = MetricExecutionConfig(requested_metrics=("head_forward", "torso_axis_tilt"))

    # Fallback from unreliable left side to reliable right side
    right_only_pose = _sample_pose(left_vis=0.10, right_vis=0.95)
    right_only_pose["left_shoulder"] = Landmark(0.45, 0.34, 0.10, 0.10)
    res_alt = reg.execute(cfg, right_only_pose, 640, 480)
    assert res_alt.results["head_forward"].quality.valid is True
    assert res_alt.results["head_forward"].landmark_set_used == (
        "right_ear",
        "right_shoulder",
        "right_hip",
    )
    assert res_alt.results["torso_axis_tilt"].quality.valid is False
    assert res_alt.results["torso_axis_tilt"].quality.reason == "missing_or_unreliable_landmarks"

    # Display-only pose rejected across all metrics
    res_disp = reg.execute(cfg, _sample_pose(origin="display_interpolated"), 640, 480)
    assert all(not v.quality.valid for v in res_disp.results.values())
    assert res_disp.results["head_forward"].quality.reason == "display_only_pose_not_measurable"
    assert res_disp.results["torso_axis_tilt"].quality.reason == "display_only_pose_not_measurable"

    # Propagated pose rejected unless allow_propagated=True
    prop_pose = _sample_pose(origin="propagated")
    res_prop_deny = reg.execute(cfg, prop_pose, 640, 480)
    assert (
        res_prop_deny.results["torso_axis_tilt"].quality.reason
        == "propagated_pose_excluded_by_policy"
    )
    res_prop_allow = reg.execute(cfg, prop_pose, 640, 480, allow_propagated=True)
    assert res_prop_allow.results["torso_axis_tilt"].quality.valid is True

    # Degenerate zero-length shoulder-to-hip segment captured explicitly
    degen_pose = _sample_pose()
    degen_pose["left_ear"] = Landmark(0.46, 0.60, 0.98, 0.98)
    degen_pose["left_shoulder"] = Landmark(0.46, 0.60, 0.98, 0.98)
    degen_res = reg.execute(
        MetricExecutionConfig(requested_metrics=("head_forward",)),
        degen_pose,
        640,
        480,
        params={"side": "left"},
    )
    assert degen_res.results["head_forward"].quality.valid is False
    assert "dependency_unavailable" in degen_res.results["head_forward"].quality.reason

    # Envelope evaluation works cleanly offline
    env = ingest_observation(json.dumps(GOLDEN["mediapipe33_two_person"]))
    env_res = reg.evaluate_envelope(cfg, env, person_index=0)
    assert set(env_res.results) == {"head_forward", "torso_axis_tilt"}


def test_plugin_interface_works_without_core_importing_consumers() -> None:
    class _DomainBalancePlugin:
        plugin_id = "test_domain_plugin"
        version = "0.2.0"

        def register_metrics(self, registry: MetricRegistry) -> None:
            defn = MetricDefinition(
                metric_id="upright_margin",
                version="1.0",
                unit="degrees",
                dependencies=("torso_axis_tilt",),
                validity_policy=MetricValidityPolicy(confidence=0.5),
            )
            registry.register(
                defn,
                lambda ctx, deps: MetricValue(
                    "upright_margin",
                    "1.0",
                    "degrees",
                    15.0 - abs(float(deps["torso_axis_tilt"].value)),
                    QualityResult(True),
                    pose_origin=ctx.pose_origin,
                ),
            )

    plugin = _DomainBalancePlugin()
    assert isinstance(plugin, MetricPlugin)

    reg = create_default_registry()
    applied = apply_metric_plugins(reg, [plugin])
    assert applied == ("test_domain_plugin",)
    res = reg.execute(
        MetricExecutionConfig(requested_metrics=("upright_margin",)),
        _sample_pose(),
        640,
        480,
    )
    assert res.results["upright_margin"].quality.valid is True
    assert res.results["upright_margin"].value == pytest.approx(15.0)

    with pytest.raises(MetricRegistryError, match="Duplicate plugin_id"):
        apply_metric_plugins(create_default_registry(), [plugin, plugin])
    assert "tango_posture" not in movement_core.__dict__

    # Verify unused frame contract sanity
    obs = FrameObservation(0.0, 640, 480, [_sample_pose()])
    assert len(obs.poses) == 1


def test_mixed_landmark_origins_supplied_plan_validation_min_torso_and_callback_counts() -> None:
    reg = create_default_registry()

    # 1) Mixed per-landmark origins: display_interpolated left_ear must not be measured;
    #    sagittal fallback selects clean detected right_* landmarks; torso_axis_tilt also safe.
    mixed_pose = _sample_pose()
    mixed_pose["left_ear"] = Landmark(0.48, 0.18, 0.98, 0.98, origin="display_interpolated")
    res_mixed = reg.execute(
        MetricExecutionConfig(requested_metrics=("head_forward",)),
        mixed_pose,
        640,
        480,
        params={"side": "left"},
    )
    assert res_mixed.results["head_forward"].quality.valid is True
    assert res_mixed.results["head_forward"].landmark_set_used == (
        "right_ear",
        "right_shoulder",
        "right_hip",
    )

    # If both ears are display_interpolated, head_forward fails explicitly without callback invocation.
    both_disp = dict(mixed_pose)
    both_disp["right_ear"] = Landmark(0.54, 0.18, 0.98, 0.98, origin="display_interpolated")
    res_disp_mixed = reg.execute(
        MetricExecutionConfig(requested_metrics=("head_forward",)),
        both_disp,
        640,
        480,
    )
    assert res_disp_mixed.results["head_forward"].quality.valid is False
    assert (
        res_disp_mixed.results["head_forward"].quality.reason
        == "dependency_unavailable:sagittal_posture_bundle:display_only_pose_not_measurable"
    )
    assert res_disp_mixed.execution_counts == {"sagittal_posture_bundle": 0, "head_forward": 0}

    # 2) Forged MetricExecutionPlan with unrequested node must fail before any callback runs.
    forged = MetricExecutionPlan(
        requested_metrics=("head_forward",),
        execution_order=("sagittal_posture_bundle", "head_forward", "knee_flexion"),
        required_intermediates=("sagittal_posture_bundle",),
    )
    with pytest.raises(MetricRegistryError, match="dependency closure"):
        reg.execute(forged, _sample_pose(), 640, 480)

    # 3) Stale cached plan after overwrite introduces new dependency or cycle must raise typed error.
    mreg = MetricRegistry()
    mreg.register(
        MetricDefinition("a", "1.0", "u"),
        lambda ctx, deps: MetricValue("a", "1.0", "u", 1.0, QualityResult(True)),
    )
    mreg.register(
        MetricDefinition("b", "1.0", "u"),
        lambda ctx, deps: MetricValue("b", "1.0", "u", 2.0, QualityResult(True)),
    )
    stale_plan = mreg.resolve_plan(["a"])
    mreg.register(
        MetricDefinition("a", "1.0", "u", dependencies=("b",)),
        lambda ctx, deps: MetricValue("a", "1.0", "u", 3.0, QualityResult(True)),
        overwrite=True,
    )
    with pytest.raises(MetricRegistryError, match="dependency closure"):
        mreg.execute(stale_plan, {}, 640, 480)
    mreg.register(
        MetricDefinition("b", "1.0", "u", dependencies=("a",)),
        lambda ctx, deps: MetricValue("b", "1.0", "u", 4.0, QualityResult(True)),
        overwrite=True,
    )
    with pytest.raises(MetricDependencyCycleError, match="a -> b -> a"):
        mreg.execute(stale_plan, {}, 640, 480)

    # 4) min_torso_pixels rejects empty or undersized torsos before invoking callback.
    floor_calls = 0

    def _floor_fn(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        nonlocal floor_calls
        floor_calls += 1
        return MetricValue("torso_gated", "1.0", "u", 1.0, QualityResult(True))

    mreg.register(
        MetricDefinition(
            "torso_gated",
            "1.0",
            "u",
            validity_policy=MetricValidityPolicy(min_torso_pixels=10_000.0),
        ),
        _floor_fn,
    )
    floor_res = mreg.execute(MetricExecutionConfig(requested_metrics=("torso_gated",)), {}, 640, 480)
    assert floor_calls == 0
    assert floor_res.execution_counts == {"torso_gated": 0}
    assert floor_res.results["torso_gated"].quality.valid is False
    assert floor_res.results["torso_gated"].quality.reason == "torso_below_min_pixels"


def test_inferred_mixed_origin_fallback_plan_intermediates_and_torso_pixel_scale() -> None:
    reg = create_default_registry()

    # 1) MC8-RR-01: Inferred mixed provenance (left_ear propagated, right_* detected) falls back
    #    to detected right side instead of blocking pose-wide, while explicit pose_origin="propagated"
    #    still enforces the authoritative pose-level gate across both execute() and evaluate_envelope().
    mixed_prop = _sample_pose()
    mixed_prop["left_ear"] = Landmark(0.48, 0.18, 0.98, 0.98, origin="propagated")
    cfg = MetricExecutionConfig(requested_metrics=("head_forward",))

    inferred_res = reg.execute(cfg, mixed_prop, 640, 480, params={"side": "left"})
    assert inferred_res.results["head_forward"].quality.valid is True
    assert inferred_res.results["head_forward"].landmark_set_used == (
        "right_ear",
        "right_shoulder",
        "right_hip",
    )
    assert inferred_res.results["head_forward"].pose_origin == "detected"

    explicit_res = reg.execute(
        cfg, mixed_prop, 640, 480, pose_origin="propagated", params={"side": "left"}
    )
    assert explicit_res.results["head_forward"].quality.valid is False
    assert explicit_res.results["head_forward"].quality.reason == "propagated_pose_excluded_by_policy"
    assert explicit_res.execution_counts == {"sagittal_posture_bundle": 0, "head_forward": 0}

    # Verify evaluate_envelope path: authoritative propagated pose vs detected mixed-origin pose.
    env_prop = movement_core.frame_observation_to_envelope(
        FrameObservation(0.0, 640, 480, [mixed_prop], pose_origins=["propagated"])
    )
    env_prop_res = reg.evaluate_envelope(cfg, env_prop, person_index=0, params={"side": "left"})
    assert env_prop_res.results["head_forward"].quality.valid is False
    assert (
        env_prop_res.results["head_forward"].quality.reason
        == "propagated_pose_excluded_by_policy"
    )

    env_det = movement_core.frame_observation_to_envelope(
        FrameObservation(0.0, 640, 480, [mixed_prop], pose_origins=["detected"])
    )
    env_det_res = reg.evaluate_envelope(cfg, env_det, person_index=0, params={"side": "left"})
    assert env_det_res.results["head_forward"].quality.valid is True
    assert env_det_res.results["head_forward"].landmark_set_used == (
        "right_ear",
        "right_shoulder",
        "right_hip",
    )

    # Omitted pose_origins in FrameObservation preserves inferred provenance across envelope
    # conversion, JSON round-trip, reverse adapter, and evaluate_envelope().
    env_omitted = movement_core.frame_observation_to_envelope(
        FrameObservation(0.0, 640, 480, [mixed_prop])
    )
    assert movement_core.envelope_to_frame_observation(env_omitted).pose_origins == []
    for env_candidate in (
        env_omitted,
        ingest_observation(movement_core.observation_to_json(env_omitted)),
    ):
        omitted_res = reg.evaluate_envelope(
            cfg, env_candidate, person_index=0, params={"side": "left"}
        )
        assert omitted_res == inferred_res
        assert omitted_res.results["head_forward"].quality.valid is True
        assert omitted_res.results["head_forward"].landmark_set_used == (
            "right_ear",
            "right_shoulder",
            "right_hip",
        )
        assert omitted_res.results["head_forward"].pose_origin == "detected"
        assert omitted_res.execution_counts == {"sagittal_posture_bundle": 1, "head_forward": 1}

    # Explicit-first partial prefix (["propagated"] on 2 persons) restores ["propagated"].
    env_partial = movement_core.frame_observation_to_envelope(
        FrameObservation(0.0, 640, 480, [_sample_pose(), mixed_prop], pose_origins=["propagated"])
    )
    assert env_partial.metadata == {"inferred_pose_origin_indices": [1]}
    assert movement_core.envelope_to_frame_observation(env_partial).pose_origins == ["propagated"]
    assert (
        reg.evaluate_envelope(cfg, env_partial, person_index=0).results["head_forward"].quality.reason
        == "propagated_pose_excluded_by_policy"
    )
    p1_res = reg.evaluate_envelope(cfg, env_partial, person_index=1, params={"side": "left"})
    assert p1_res.results["head_forward"].quality.valid is True
    assert p1_res.results["head_forward"].landmark_set_used == (
        "right_ear",
        "right_shoulder",
        "right_hip",
    )

    # Inferred-first sparse envelope (person 0 inferred, person 1 authoritative "propagated"):
    # evaluate_envelope preserves both policies, while envelope_to_frame_observation rejects
    # lossy sparse conversion explicitly instead of silently dropping person 1's pose_origin.
    env_sparse = movement_core.ObservationEnvelope(
        schema_version=env_partial.schema_version,
        session_id=env_partial.session_id,
        timestamp_ms=env_partial.timestamp_ms,
        source=env_partial.source,
        coordinate_system=env_partial.coordinate_system,
        persons=(
            movement_core.PersonObservation(
                landmarks=mixed_prop,
                detection_id="det-0",
                identity=env_partial.persons[0].identity,
                pose_origin="propagated",
            ),
            movement_core.PersonObservation(
                landmarks=_sample_pose(),
                detection_id="det-1",
                identity=env_partial.persons[1].identity,
                pose_origin="propagated",
            ),
        ),
        metadata={"inferred_pose_origin_indices": [0]},
    )
    for sparse_candidate in (
        env_sparse,
        ingest_observation(movement_core.observation_to_json(env_sparse)),
    ):
        sparse_p0 = reg.evaluate_envelope(
            cfg, sparse_candidate, person_index=0, params={"side": "left"}
        )
        assert sparse_p0.results["head_forward"].quality.valid is True
        assert sparse_p0.results["head_forward"].landmark_set_used == (
            "right_ear",
            "right_shoulder",
            "right_hip",
        )
        assert sparse_p0.execution_counts == {"sagittal_posture_bundle": 1, "head_forward": 1}

        sparse_p1 = reg.evaluate_envelope(
            cfg, sparse_candidate, person_index=1, params={"side": "left"}
        )
        assert sparse_p1.results["head_forward"].quality.valid is False
        assert (
            sparse_p1.results["head_forward"].quality.reason
            == "propagated_pose_excluded_by_policy"
        )
        assert sparse_p1.execution_counts == {"sagittal_posture_bundle": 0, "head_forward": 0}
        with pytest.raises(movement_core.ContractValidationError, match="sparse"):
            movement_core.envelope_to_frame_observation(sparse_candidate)

    # Empty or None world_landmarks in ObservationEnvelope normalize to world_pose=None.
    world_reg = MetricRegistry()
    world_reg.register(
        MetricDefinition("has_world_pose", "1.0", "flag"),
        lambda ctx, _deps: MetricValue(
            "has_world_pose",
            "1.0",
            "flag",
            float(ctx.world_pose is not None),
            QualityResult(True),
            pose_origin=ctx.pose_origin,
        ),
    )
    world_cfg = MetricExecutionConfig(requested_metrics=("has_world_pose",))
    for wl in (None, {}):
        env_no_world = movement_core.ObservationEnvelope(
            schema_version=env_partial.schema_version,
            session_id=env_partial.session_id,
            timestamp_ms=env_partial.timestamp_ms,
            source=env_partial.source,
            coordinate_system=env_partial.coordinate_system,
            persons=(
                movement_core.PersonObservation(
                    landmarks=_sample_pose(),
                    detection_id="det-0",
                    identity=env_partial.persons[0].identity,
                    pose_origin="detected",
                    world_landmarks=wl,
                ),
            ),
        )
        for candidate in (
            env_no_world,
            ingest_observation(movement_core.observation_to_json(env_no_world)),
        ):
            assert world_reg.evaluate_envelope(world_cfg, candidate).results["has_world_pose"].value == 0.0

    env_with_world = movement_core.ObservationEnvelope(
        schema_version=env_partial.schema_version,
        session_id=env_partial.session_id,
        timestamp_ms=env_partial.timestamp_ms,
        source=env_partial.source,
        coordinate_system=env_partial.coordinate_system,
        persons=(
            movement_core.PersonObservation(
                landmarks=_sample_pose(),
                detection_id="det-0",
                identity=env_partial.persons[0].identity,
                pose_origin="detected",
                world_landmarks={"left_hip": Landmark(-0.1, 0.0, 0.95, 0.95, z=0.02)},
            ),
        ),
    )
    for candidate in (
        env_with_world,
        ingest_observation(movement_core.observation_to_json(env_with_world)),
    ):
        assert world_reg.evaluate_envelope(world_cfg, candidate).results["has_world_pose"].value == 1.0

    # 2) MC8-RR-02: Supplied plan with forged required_intermediates is rejected before callbacks run.
    resolved = reg.resolve_plan(["head_forward"])
    forged_meta = MetricExecutionPlan(
        requested_metrics=resolved.requested_metrics,
        execution_order=resolved.execution_order,
        required_intermediates=("extra",),
    )
    with pytest.raises(MetricRegistryError, match="required_intermediates"):
        reg.execute(forged_meta, _sample_pose(), 640, 480)

    # 3) MC8-RR-03: min_torso_pixels uses Stage 1 pixel() scaling (width/height, not height - 1).
    scale_pose = {
        "left_shoulder": Landmark(0.5, 0.25, 0.98, 0.98),
        "left_hip": Landmark(0.5, 0.75, 0.98, 0.98),
    }
    scale_reg = MetricRegistry()
    scale_calls = 0

    def _scale_fn(ctx: MetricEvaluationContext, _deps: Mapping[str, MetricValue]) -> MetricValue:
        nonlocal scale_calls
        scale_calls += 1
        return MetricValue(
            "scale_pass", "1.0", "px", 50.5, QualityResult(True), pose_origin=ctx.pose_origin
        )

    scale_reg.register(
        MetricDefinition(
            "scale_pass",
            "1.0",
            "px",
            validity_policy=MetricValidityPolicy(min_torso_pixels=50.25),
        ),
        _scale_fn,
    )
    scale_reg.register(
        MetricDefinition(
            "scale_fail",
            "1.0",
            "px",
            validity_policy=MetricValidityPolicy(min_torso_pixels=50.75),
        ),
        lambda ctx, deps: MetricValue(
            "scale_fail", "1.0", "px", 50.5, QualityResult(True), pose_origin=ctx.pose_origin
        ),
    )
    pass_res = scale_reg.execute(
        MetricExecutionConfig(requested_metrics=("scale_pass",)), scale_pose, 101, 101
    )
    assert pass_res.results["scale_pass"].quality.valid is True
    assert scale_calls == 1
    assert pass_res.execution_counts == {"scale_pass": 1}

    fail_res = scale_reg.execute(
        MetricExecutionConfig(requested_metrics=("scale_fail",)), scale_pose, 101, 101
    )
    assert fail_res.results["scale_fail"].quality.valid is False
    assert fail_res.results["scale_fail"].quality.reason == "torso_below_min_pixels"
    assert fail_res.execution_counts == {"scale_fail": 0}
