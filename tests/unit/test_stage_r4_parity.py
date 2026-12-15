"""Stage R4 native Rust metric registry, DAG executor, and trusted-callback tests."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pytest

from movement_core import (
    BUILTIN_METRIC_IDS,
    Landmark,
    MetricDefinition,
    MetricEvaluationContext,
    MetricExecutionConfig,
    MetricRegistry,
    MetricRegistryError,
    MetricValue,
    QualityResult,
    UnknownMetricError,
    calculate,
    create_default_registry,
    pixel,
    torso_axis_alignment,
)
from movement_core._backend import load_native


def _pose() -> dict[str, Landmark]:
    pts = {
        "left_ear": (0.48, 0.18),
        "right_ear": (0.54, 0.18),
        "left_shoulder": (0.45, 0.34),
        "right_shoulder": (0.55, 0.34),
        "left_hip": (0.46, 0.60),
        "right_hip": (0.54, 0.60),
        "left_knee": (0.46, 0.78),
        "right_knee": (0.54, 0.78),
        "left_ankle": (0.46, 0.96),
        "right_ankle": (0.54, 0.96),
    }
    return {n: Landmark(x, y, 0.98, 0.98) for n, (x, y) in pts.items()}


def test_stage_r4_registry_is_native_and_builtins_execute_in_rust() -> None:
    native = load_native()
    reg = create_default_registry()
    assert isinstance(reg._native, native.NativeMetricRegistry)
    assert reg.list_metrics() == BUILTIN_METRIC_IDS
    res = reg.execute(MetricExecutionConfig(requested_metrics=BUILTIN_METRIC_IDS), _pose(), 640, 480)
    assert all(v.quality.valid for v in res.results.values())
    assert res.execution_counts["sagittal_posture_bundle"] == 1
    assert list(res.results) == [
        m for m in res.plan.execution_order if m in BUILTIN_METRIC_IDS
    ]


def test_stage_r4_host_callback_exceptions_values_and_reentrancy() -> None:
    reg = MetricRegistry()
    seen: dict[str, object] = {}

    def _boom(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        raise KeyError("trusted callback failure")

    def _degenerate(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        raise ValueError("bad geometry")

    def _reenter(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        # Callbacks may mutate the registry while it is executing (snapshot semantics).
        reg.register(MetricDefinition("late", "1.0", "u"), _boom)
        seen["params"] = dict(ctx.params)
        return MetricValue("reenter", "1.0", "u", 7, QualityResult(True), pose_origin=ctx.pose_origin)

    reg.register(MetricDefinition("boom", "1.0", "u"), _boom)
    reg.register(MetricDefinition("degen", "1.0", "u"), _degenerate)
    reg.register(MetricDefinition("reenter", "1.0", "u"), _reenter)

    with pytest.raises(KeyError, match="trusted callback failure"):
        reg.execute(MetricExecutionConfig(requested_metrics=("boom",)), _pose(), 640, 480)

    res = reg.execute(MetricExecutionConfig(requested_metrics=("degen",)), _pose(), 640, 480)
    assert res.results["degen"].quality.reason == "degenerate_geometry:bad geometry"

    res = reg.execute(
        MetricExecutionConfig(requested_metrics=("reenter",)), _pose(), 640, 480, params={"k": 1}
    )
    assert res.results["reenter"].value == 7
    assert seen["params"] == {"k": 1}
    assert "late" in reg.list_metrics()


def test_stage_r4_errors_and_non_finite_pose_are_unavailable_not_fatal() -> None:
    reg = create_default_registry()
    with pytest.raises(UnknownMetricError, match="'nope'"):
        reg.resolve_plan(["nope"])
    with pytest.raises(MetricRegistryError, match="already registered"):
        reg.register(reg.get_definition("head_forward"), lambda c, d: None)  # type: ignore[arg-type,return-value]
    with pytest.raises(ValueError, match="facing"):
        reg.execute(MetricExecutionConfig(requested_metrics=("head_forward",)), _pose(), 640, 480, facing="up")  # type: ignore[arg-type]

    pose = _pose()
    pose["left_ear"] = Landmark(float("nan"), 0.18, 0.98, 0.98)
    pose["right_ear"] = Landmark(float("inf"), 0.18, 0.98, 0.98)
    res = reg.execute(MetricExecutionConfig(requested_metrics=("head_forward",)), pose, 640, 480)
    assert res.results["head_forward"].quality.valid is False


def test_stage_r4_builtin_numerics_match_public_geometry_primitives() -> None:
    pose = _pose()
    reg = create_default_registry()
    res = reg.execute(MetricExecutionConfig(requested_metrics=BUILTIN_METRIC_IDS), pose, 640, 480)
    vals = {k: v.value for k, v in res.results.items()}
    exp = calculate(
        pixel(pose["left_ear"], 640, 480),
        pixel(pose["left_shoulder"], 640, 480),
        pixel(pose["left_hip"], 640, 480),
        "right",
    )
    for key in ("head_forward", "head_inclination", "trunk_inclination"):
        assert vals[key] == pytest.approx(exp[key], abs=1e-12, rel=1e-12)
    aligned = torso_axis_alignment(pose, 640, 480, 0.5)
    assert aligned is not None
    assert vals["torso_axis_tilt"] == pytest.approx(aligned[0], abs=1e-12, rel=1e-12)
    u = pixel(pose["left_hip"], 640, 480) - pixel(pose["left_knee"], 640, 480)
    v = pixel(pose["left_ankle"], 640, 480) - pixel(pose["left_knee"], 640, 480)
    cos = float(np.clip(float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))
    knee = max(0.0, min(180.0, 180.0 - math.degrees(math.acos(cos))))
    assert vals["knee_flexion"] == pytest.approx(knee, abs=1e-12, rel=1e-12)

    # Nearly collinear knee pose (offset by 1e-5) maintains cross-CPU parity without NaN.
    # Near acos(-0.999999989), a 1-ULP OpenBLAS/AVX vs IEEE sqrt rounding delta amplifies by ~4e5 into ~8.6e-11 deg.
    near_collinear = dict(pose)
    near_collinear["left_knee"] = Landmark(0.46 + 1e-5, 0.78, 0.98, 0.98)
    near_res = reg.execute(
        MetricExecutionConfig(requested_metrics=("knee_flexion",)), near_collinear, 640, 480
    )
    u_nc = pixel(near_collinear["left_hip"], 640, 480) - pixel(
        near_collinear["left_knee"], 640, 480
    )
    v_nc = pixel(near_collinear["left_ankle"], 640, 480) - pixel(
        near_collinear["left_knee"], 640, 480
    )
    cos_nc = float(
        np.clip(float(u_nc @ v_nc) / (np.linalg.norm(u_nc) * np.linalg.norm(v_nc)), -1.0, 1.0)
    )
    knee_nc = max(0.0, min(180.0, 180.0 - math.degrees(math.acos(cos_nc))))
    assert near_res.results["knee_flexion"].quality.valid is True
    assert near_res.results["knee_flexion"].value == pytest.approx(
        knee_nc, abs=1e-9, rel=1e-9
    )


def test_stage_r4_overwrite_during_execution_uses_consistent_snapshot() -> None:
    reg = MetricRegistry()
    seen: dict[str, list[str]] = {}

    def _a(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        reg.register(MetricDefinition("b", "2.0", "u"), _new_b, overwrite=True)
        return MetricValue("a", "1.0", "u", 1.0, QualityResult(True), pose_origin=ctx.pose_origin)

    def _old_b(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        seen["deps"] = list(deps)
        return MetricValue("b", "1.0", "u", 2.0, QualityResult(True), pose_origin=ctx.pose_origin)

    def _new_b(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        raise AssertionError("replacement must not run in the in-flight execution")

    reg.register(MetricDefinition("a", "1.0", "u"), _a)
    reg.register(MetricDefinition("b", "1.0", "u", dependencies=("a",)), _old_b)
    res = reg.execute(MetricExecutionConfig(requested_metrics=("b",)), _pose(), 640, 480)
    assert seen["deps"] == ["a"]
    assert res.results["b"].value == 2.0
    assert reg.get_definition("b").version == "2.0"

    # Equal-length replacement dependency ID during execution must still key by snapshot dep_id ("a").
    reg_eq = MetricRegistry()
    seen_eq: dict[str, list[str]] = {}

    def _a_eq(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        reg_eq.register(
            MetricDefinition("b", "2.0", "u", dependencies=("other",)),
            _new_b,
            overwrite=True,
        )
        return MetricValue("a", "1.0", "u", 3.0, QualityResult(True), pose_origin=ctx.pose_origin)

    def _old_b_eq(ctx: MetricEvaluationContext, deps: Mapping[str, MetricValue]) -> MetricValue:
        seen_eq["deps"] = list(deps)
        return MetricValue("b", "1.0", "u", 4.0, QualityResult(True), pose_origin=ctx.pose_origin)

    reg_eq.register(MetricDefinition("other", "1.0", "u"), _a_eq)
    reg_eq.register(MetricDefinition("a", "1.0", "u"), _a_eq)
    reg_eq.register(MetricDefinition("b", "1.0", "u", dependencies=("a",)), _old_b_eq)
    res_eq = reg_eq.execute(MetricExecutionConfig(requested_metrics=("b",)), _pose(), 640, 480)
    assert seen_eq["deps"] == ["a"]
    assert res_eq.results["b"].value == 4.0


def test_stage_r4_host_sagittal_override_feeds_native_scalars() -> None:
    reg = create_default_registry()
    bundle = {"head_forward": 0.25, "head_inclination": 12.5, "trunk_inclination": -3.5}
    reg.register(
        MetricDefinition("sagittal_posture_bundle", "9.0", "bundle", intermediate=True),
        lambda ctx, deps: MetricValue(
            "sagittal_posture_bundle", "9.0", "bundle", dict(bundle), QualityResult(True),
            pose_origin=ctx.pose_origin,
        ),
        overwrite=True,
    )
    ids = ("head_forward", "head_inclination", "trunk_inclination")
    res = reg.execute(MetricExecutionConfig(requested_metrics=ids), _pose(), 640, 480)
    assert [res.results[i].value for i in ids] == [0.25, 12.5, -3.5]


def test_stage_r4_oversized_callback_payload_and_deep_chain_and_exact_messages() -> None:
    reg = MetricRegistry()
    reg.register(
        MetricDefinition("huge", "1.0", "u"),
        lambda ctx, deps: MetricValue(
            "huge", "1.0", "u", 1.0, QualityResult(False, "x" * (16 * 1024 * 1024 + 1))
        ),
    )
    with pytest.raises(RuntimeError, match="exceeds maximum size"):
        reg.execute(MetricExecutionConfig(requested_metrics=("huge",)), _pose(), 640, 480)

    chain = MetricRegistry()
    n = 20000
    for i in range(n):
        deps = (f"m{i - 1}",) if i else ()
        chain.register(
            MetricDefinition(f"m{i}", "1.0", "u", dependencies=deps),
            lambda ctx, d: MetricValue("x", "1.0", "u", 0.0, QualityResult(True)),
        )
    plan = chain.resolve_plan([f"m{n - 1}"])
    assert len(plan.execution_order) == n and plan.execution_order[0] == "m0"

    reg2 = create_default_registry()
    for bad in ("bad", ""):
        with pytest.raises(ValueError) as bad_cs:
            reg2.execute(
                MetricExecutionConfig(requested_metrics=("head_forward",)),
                _pose(),
                640,
                480,
                coordinate_system=bad,  # type: ignore[arg-type]
            )
        assert str(bad_cs.value) == (
            "coordinate_system must be one of "
            "['image_normalized', 'image_pixels', 'world_person_local']"
        )
    ok_conf = reg2.execute(
        MetricExecutionConfig(requested_metrics=("head_forward",)),
        _pose(),
        640,
        480,
        confidence="0.5",  # type: ignore[arg-type]
    )
    assert ok_conf.results["head_forward"].quality.valid is True
    with pytest.raises(ValueError, match="confidence must be finite"):
        reg2.execute(
            MetricExecutionConfig(requested_metrics=("head_forward",)),
            _pose(),
            640,
            480,
            confidence=float("nan"),
        )
    with pytest.raises(MetricRegistryError) as empty_id:
        reg2.resolve_plan(["", 1])  # type: ignore[list-item]
    assert str(empty_id.value) == "Metric IDs must be non-empty strings"
    with pytest.raises(UnknownMetricError) as quoted:
        reg2.resolve_plan(["a'b"])
    assert str(quoted.value) == 'Unknown metric or dependency: "a\'b"'
    with pytest.raises(UnknownMetricError) as ctrl:
        reg2.resolve_plan(["\x01"])
    assert str(ctrl.value) == "Unknown metric or dependency: '\\x01'"
