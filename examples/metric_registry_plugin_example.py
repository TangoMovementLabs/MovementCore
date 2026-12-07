"""Example: config-driven selective metric execution and external domain plugin registration."""

from __future__ import annotations

from collections.abc import Mapping

from movement_core import (
    LANDMARK_PROFILE_COMPAT_19,
    FrameObservation,
    Landmark,
    MetricDefinition,
    MetricEvaluationContext,
    MetricExecutionConfig,
    MetricRegistry,
    MetricValue,
    QualityResult,
    apply_metric_plugins,
    frame_observation_to_envelope,
)
from movement_core.metrics import create_default_registry


class ExampleUprightReservePlugin:
    """Example external plugin deriving uprightness reserve from Core's torso_axis_tilt."""

    plugin_id = "example_upright_reserve"
    version = "1.0"

    def register_metrics(self, registry: MetricRegistry) -> None:
        defn = MetricDefinition(
            metric_id="upright_reserve_deg",
            version="1.0",
            unit="degrees",
            dependencies=("torso_axis_tilt",),
            description="Margin below a 15 deg reference lean threshold.",
        )

        def _compute(
            ctx: MetricEvaluationContext,
            deps: Mapping[str, MetricValue],
        ) -> MetricValue:
            tilt = abs(float(deps["torso_axis_tilt"].value))
            return MetricValue(
                metric_id=defn.metric_id,
                version=defn.version,
                unit=defn.unit,
                value=round(15.0 - tilt, 6),
                quality=QualityResult(True),
                pose_origin=ctx.pose_origin,
            )

        registry.register(defn, _compute)


def main() -> None:
    registry = create_default_registry()
    applied = apply_metric_plugins(registry, [ExampleUprightReservePlugin()])
    assert applied == ("example_upright_reserve",)

    pose = {
        name: Landmark(0.5, 0.2 + 0.03 * idx, visibility=0.98, presence=0.98)
        for idx, name in enumerate(LANDMARK_PROFILE_COMPAT_19)
    }
    pose["left_ear"] = Landmark(0.46, 0.20, visibility=0.98, presence=0.98)
    pose["left_shoulder"] = Landmark(0.45, 0.35, visibility=0.98, presence=0.98)
    pose["right_shoulder"] = Landmark(0.55, 0.35, visibility=0.98, presence=0.98)
    pose["left_hip"] = Landmark(0.46, 0.60, visibility=0.98, presence=0.98)
    pose["right_hip"] = Landmark(0.54, 0.60, visibility=0.98, presence=0.98)
    pose["left_knee"] = Landmark(0.47, 0.78, visibility=0.98, presence=0.98)
    pose["left_ankle"] = Landmark(0.47, 0.94, visibility=0.98, presence=0.98)

    env = frame_observation_to_envelope(
        FrameObservation(0.0, 640, 480, [pose]),
        session_id="example-stage8",
    )
    cfg = MetricExecutionConfig(
        requested_metrics=("head_forward", "trunk_inclination", "upright_reserve_deg"),
        facing="right",
    )
    res = registry.evaluate_envelope(cfg, env)
    assert res.execution_counts["sagittal_posture_bundle"] == 1
    assert "knee_flexion" not in res.execution_counts
    for mid, val in res.results.items():
        print(f"{mid}={val.value:.6f} {val.unit} (valid={val.quality.valid})")


if __name__ == "__main__":
    main()
