"""Stage R4 native Rust metric registry, DAG executor, and trusted-callback tests."""

from __future__ import annotations

from collections.abc import Mapping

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
    create_default_registry,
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
