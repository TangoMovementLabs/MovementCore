"""Instance-scoped metric registry, topological dependency planner, and executor."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

from movement_core.contracts import (
    VALID_COORDINATE_SYSTEMS,
    ContractValidationError,
    CoordinateSystem,
    Landmark,
    ObservationEnvelope,
    PoseOrigin,
    QualityResult,
    infer_pose_origin,
    normalize_pose_origin,
    validate_observation_envelope,
)
from movement_core.geometry import pixel
from movement_core.quality import reliable

from .models import (
    MetricDefinition,
    MetricDependencyCycleError,
    MetricEvaluationContext,
    MetricExecutionConfig,
    MetricExecutionPlan,
    MetricExecutionResult,
    MetricRegistryError,
    MetricValue,
    UnknownMetricError,
)

MetricComputeFn = Callable[[MetricEvaluationContext, Mapping[str, MetricValue]], MetricValue]


def _order_landmark_alternatives(
    alternatives: tuple[tuple[str, ...], ...],
    preferred_side: object,
) -> tuple[tuple[str, ...], ...]:
    if preferred_side not in ("left", "right") or len(alternatives) <= 1:
        return alternatives
    prefix = f"{preferred_side}_"
    matching = [alt for alt in alternatives if any(name.startswith(prefix) for name in alt)]
    others = [alt for alt in alternatives if alt not in matching]
    return (*matching, *others)


def _select_reliable_landmark_set(
    pose: Mapping[str, Landmark],
    alternatives: tuple[tuple[str, ...], ...],
    confidence: float,
    preferred_side: object,
    *,
    pose_origin: PoseOrigin,
    allow_propagated: bool,
) -> tuple[tuple[str, ...] | None, str]:
    ordered = _order_landmark_alternatives(alternatives, preferred_side)
    saw_display = False
    saw_propagated = False
    for lset in ordered:
        lms = [pose.get(name) for name in lset]
        if not all(reliable(lm, confidence) for lm in lms):
            continue
        origins = [
            normalize_pose_origin(getattr(lm, "origin", pose_origin), pose_origin)
            for lm in lms
            if lm is not None
        ]
        if any(orig == "display_interpolated" for orig in origins):
            saw_display = True
            continue
        if any(orig == "propagated" for orig in origins) and not allow_propagated:
            saw_propagated = True
            continue
        return lset, ""
    if saw_display:
        return None, "display_only_pose_not_measurable"
    if saw_propagated:
        return None, "propagated_pose_excluded_by_policy"
    return None, "missing_or_unreliable_landmarks"


def _measure_torso_pixels(
    pose: Mapping[str, Landmark],
    width: int,
    height: int,
    confidence: float,
    *,
    pose_origin: PoseOrigin,
    allow_propagated: bool,
) -> float | None:
    def _usable(name: str) -> Landmark | None:
        lm = pose.get(name)
        if not reliable(lm, confidence) or lm is None:
            return None
        orig = normalize_pose_origin(getattr(lm, "origin", pose_origin), pose_origin)
        if orig == "display_interpolated" or (orig == "propagated" and not allow_propagated):
            return None
        return lm

    ls, rs = _usable("left_shoulder"), _usable("right_shoulder")
    lh, rh = _usable("left_hip"), _usable("right_hip")
    if ls is not None and rs is not None and lh is not None and rh is not None:
        s_mid = 0.5 * (pixel(ls, width, height) + pixel(rs, width, height))
        h_mid = 0.5 * (pixel(lh, width, height) + pixel(rh, width, height))
        delta = s_mid - h_mid
        dist = math.hypot(float(delta[0]), float(delta[1]))
        return dist if math.isfinite(dist) else None
    for s_lm, h_lm in ((ls, lh), (rs, rh)):
        if s_lm is not None and h_lm is not None:
            delta = pixel(s_lm, width, height) - pixel(h_lm, width, height)
            dist = math.hypot(float(delta[0]), float(delta[1]))
            return dist if math.isfinite(dist) else None
    return None


class MetricRegistry:
    """Instance-scoped registry and deterministic DAG executor for metrics."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[MetricDefinition, MetricComputeFn]] = {}

    def register(
        self,
        definition: MetricDefinition,
        compute: MetricComputeFn,
        *,
        overwrite: bool = False,
    ) -> None:
        """Register a metric definition and its compute callable on this registry instance."""
        if not isinstance(definition, MetricDefinition):
            raise TypeError("definition must be a MetricDefinition instance")
        if not callable(compute):
            raise TypeError("compute must be callable")
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be bool")
        if not overwrite and definition.metric_id in self._entries:
            raise MetricRegistryError(
                f"Metric {definition.metric_id!r} is already registered"
            )
        self._entries[definition.metric_id] = (definition, compute)

    def get_definition(self, metric_id: str) -> MetricDefinition:
        """Return registered metadata for ``metric_id`` or raise ``UnknownMetricError``."""
        entry = self._entries.get(metric_id)
        if entry is None:
            raise UnknownMetricError(f"Unknown metric: {metric_id!r}")
        return entry[0]

    def list_metrics(self, *, include_intermediates: bool = False) -> tuple[str, ...]:
        """List registered metric IDs in sorted order."""
        return tuple(
            sorted(
                mid
                for mid, (defn, _) in self._entries.items()
                if include_intermediates or not defn.intermediate
            )
        )

    def resolve_plan(self, requested_metrics: Sequence[str]) -> MetricExecutionPlan:
        """Resolve a deterministic dependency-first execution plan for ``requested_metrics``."""
        if not requested_metrics or isinstance(requested_metrics, str | bytes):
            raise MetricRegistryError("requested_metrics must be a non-empty sequence of IDs")
        dedup_requested: list[str] = []
        seen_req: set[str] = set()
        for raw_id in requested_metrics:
            if not isinstance(raw_id, str):
                raise TypeError("Every requested metric ID must be a string")
            if not raw_id.strip():
                raise MetricRegistryError("Metric IDs must be non-empty strings")
            if raw_id not in seen_req:
                seen_req.add(raw_id)
                dedup_requested.append(raw_id)

        visiting: list[str] = []
        visited: set[str] = set()
        order: list[str] = []

        def _visit(mid: str) -> None:
            if mid in visited:
                return
            if mid in visiting:
                idx = visiting.index(mid)
                cycle = " -> ".join([*visiting[idx:], mid])
                raise MetricDependencyCycleError(f"Metric dependency cycle detected: {cycle}")
            entry = self._entries.get(mid)
            if entry is None:
                raise UnknownMetricError(f"Unknown metric or dependency: {mid!r}")
            defn, _ = entry
            visiting.append(mid)
            for dep in defn.dependencies:
                _visit(dep)
            visiting.pop()
            visited.add(mid)
            order.append(mid)

        for req_id in dedup_requested:
            _visit(req_id)

        intermediates = tuple(
            mid
            for mid in order
            if self._entries[mid][0].intermediate and mid not in seen_req
        )
        return MetricExecutionPlan(
            requested_metrics=tuple(dedup_requested),
            execution_order=tuple(order),
            required_intermediates=intermediates,
        )

    def execute(
        self,
        plan_or_config: MetricExecutionPlan | MetricExecutionConfig,
        pose: Mapping[str, Landmark],
        width: int,
        height: int,
        *,
        facing: Literal["right", "left"] | None = None,
        confidence: float | None = None,
        pose_origin: PoseOrigin | None = None,
        world_pose: Mapping[str, Landmark] | None = None,
        coordinate_system: CoordinateSystem = "image_normalized",
        params: Mapping[str, Any] | None = None,
        include_intermediates: bool | None = None,
        allow_propagated: bool | None = None,
    ) -> MetricExecutionResult:
        """Execute ``plan_or_config`` deterministically with shared intermediate reuse."""
        if isinstance(plan_or_config, MetricExecutionConfig):
            plan = self.resolve_plan(plan_or_config.requested_metrics)
            eff_facing: Literal["right", "left"] = (
                facing if facing is not None else plan_or_config.facing
            )
            eff_conf = (
                confidence if confidence is not None else plan_or_config.confidence
            )
            eff_allow_prop = (
                allow_propagated
                if allow_propagated is not None
                else plan_or_config.allow_propagated
            )
            eff_include_inter = (
                include_intermediates
                if include_intermediates is not None
                else plan_or_config.include_intermediates
            )
        elif isinstance(plan_or_config, MetricExecutionPlan):
            plan = plan_or_config
            eff_facing = facing if facing is not None else "right"
            eff_conf = confidence if confidence is not None else 0.5
            eff_allow_prop = bool(allow_propagated) if allow_propagated is not None else False
            eff_include_inter = (
                bool(include_intermediates) if include_intermediates is not None else False
            )
        else:
            raise TypeError("plan_or_config must be MetricExecutionPlan or MetricExecutionConfig")

        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError("width must be an int >= 1")
        if isinstance(height, bool) or not isinstance(height, int) or height < 1:
            raise ValueError("height must be an int >= 1")
        if eff_facing not in ("right", "left"):
            raise ValueError("facing must be 'right' or 'left'")
        if coordinate_system not in VALID_COORDINATE_SYSTEMS:
            raise ValueError(
                f"coordinate_system must be one of {sorted(VALID_COORDINATE_SYSTEMS)}"
            )

        explicit_pose_origin = pose_origin is not None
        eff_origin: PoseOrigin = normalize_pose_origin(
            pose_origin if pose_origin is not None else infer_pose_origin(pose)
        )
        lm_default_origin: PoseOrigin = eff_origin if explicit_pose_origin else "detected"
        has_observed_origin = any(
            normalize_pose_origin(getattr(lm, "origin", lm_default_origin), lm_default_origin)
            in ("detected", "crop_detected")
            for lm in pose.values()
        )
        eff_params = dict(params) if params is not None else {}
        preferred_side = eff_params.get("side")

        # Validate supplied plans against current registry DAG before running any callback.
        expected_plan = self.resolve_plan(plan.requested_metrics)
        if tuple(plan.requested_metrics) != expected_plan.requested_metrics:
            raise MetricRegistryError(
                "Supplied MetricExecutionPlan contains duplicate requested_metrics"
            )
        if len(plan.execution_order) != len(set(plan.execution_order)):
            raise MetricRegistryError("Supplied MetricExecutionPlan contains duplicate nodes")
        if set(plan.execution_order) != set(expected_plan.execution_order):
            raise MetricRegistryError(
                "Supplied MetricExecutionPlan does not match requested dependency closure"
            )
        req_set = set(expected_plan.requested_metrics)
        expected_intermediates = tuple(
            mid
            for mid in plan.execution_order
            if self._entries[mid][0].intermediate and mid not in req_set
        )
        if tuple(plan.required_intermediates) != expected_intermediates:
            raise MetricRegistryError(
                "Supplied MetricExecutionPlan has mismatched required_intermediates"
            )
        order_pos = {mid: pos for pos, mid in enumerate(plan.execution_order)}
        for mid in plan.execution_order:
            defn, _ = self._entries[mid]
            for dep in defn.dependencies:
                if order_pos[dep] >= order_pos[mid]:
                    raise MetricRegistryError(
                        f"Supplied MetricExecutionPlan violates dependency order: "
                        f"{dep!r} before {mid!r}"
                    )

        computed: dict[str, MetricValue] = {}
        exec_counts: dict[str, int] = {mid: 0 for mid in plan.execution_order}

        for mid in plan.execution_order:
            if mid in computed:
                continue
            defn, fn = self._entries[mid]
            metric_conf = max(float(eff_conf), defn.validity_policy.confidence)
            metric_allow_prop = eff_allow_prop or defn.validity_policy.allow_propagated

            if defn.coordinate_system != coordinate_system:
                computed[mid] = MetricValue(
                    metric_id=defn.metric_id,
                    version=defn.version,
                    unit=defn.unit,
                    value=None,
                    quality=QualityResult(
                        False,
                        f"coordinate_system_mismatch:expected_{defn.coordinate_system}",
                    ),
                    pose_origin=eff_origin,
                )
                continue

            if eff_origin == "display_interpolated":
                computed[mid] = MetricValue(
                    metric_id=defn.metric_id,
                    version=defn.version,
                    unit=defn.unit,
                    value=None,
                    quality=QualityResult(False, "display_only_pose_not_measurable"),
                    pose_origin=eff_origin,
                )
                continue

            can_filter_mixed_inferred = (
                not explicit_pose_origin
                and has_observed_origin
                and bool(defn.required_landmark_sets or defn.dependencies)
            )
            if (
                eff_origin == "propagated"
                and not metric_allow_prop
                and not can_filter_mixed_inferred
            ):
                computed[mid] = MetricValue(
                    metric_id=defn.metric_id,
                    version=defn.version,
                    unit=defn.unit,
                    value=None,
                    quality=QualityResult(False, "propagated_pose_excluded_by_policy"),
                    pose_origin=eff_origin,
                )
                continue

            failed_dep: MetricValue | None = None
            dep_map: dict[str, MetricValue] = {}
            for dep_id in defn.dependencies:
                dep_val = computed[dep_id]
                dep_map[dep_id] = dep_val
                if not dep_val.quality.valid and failed_dep is None:
                    failed_dep = dep_val
            if failed_dep is not None:
                computed[mid] = MetricValue(
                    metric_id=defn.metric_id,
                    version=defn.version,
                    unit=defn.unit,
                    value=None,
                    quality=QualityResult(
                        False,
                        f"dependency_unavailable:{failed_dep.metric_id}:{failed_dep.quality.reason}",
                    ),
                    pose_origin=eff_origin,
                )
                continue

            selected_set: tuple[str, ...] | None = None
            node_origin: PoseOrigin = eff_origin
            if defn.required_landmark_sets:
                selected_set, lm_reason = _select_reliable_landmark_set(
                    pose,
                    defn.required_landmark_sets,
                    metric_conf,
                    preferred_side,
                    pose_origin=lm_default_origin,
                    allow_propagated=metric_allow_prop,
                )
                if selected_set is None:
                    computed[mid] = MetricValue(
                        metric_id=defn.metric_id,
                        version=defn.version,
                        unit=defn.unit,
                        value=None,
                        quality=QualityResult(False, lm_reason),
                        pose_origin=eff_origin,
                    )
                    continue
                if not explicit_pose_origin:
                    node_origin = infer_pose_origin(
                        {name: pose[name] for name in selected_set if name in pose},
                        lm_default_origin,
                    )
            elif not explicit_pose_origin and dep_map:
                dep_origins = [d.pose_origin for d in dep_map.values()]
                if all(orig in ("detected", "crop_detected") for orig in dep_origins):
                    node_origin = (
                        "crop_detected" if "crop_detected" in dep_origins else "detected"
                    )

            if defn.validity_policy.min_torso_pixels > 0.0:
                torso_px = _measure_torso_pixels(
                    pose,
                    width,
                    height,
                    metric_conf,
                    pose_origin=lm_default_origin,
                    allow_propagated=metric_allow_prop,
                )
                if torso_px is None or torso_px < defn.validity_policy.min_torso_pixels:
                    computed[mid] = MetricValue(
                        metric_id=defn.metric_id,
                        version=defn.version,
                        unit=defn.unit,
                        value=None,
                        quality=QualityResult(False, "torso_below_min_pixels"),
                        pose_origin=node_origin,
                    )
                    continue

            ctx = MetricEvaluationContext(
                pose=pose,
                width=width,
                height=height,
                facing=eff_facing,
                confidence=metric_conf,
                pose_origin=node_origin,
                world_pose=world_pose,
                coordinate_system=coordinate_system,
                params=eff_params,
                selected_landmark_set=selected_set,
            )
            exec_counts[mid] = 1
            try:
                val = fn(ctx, dep_map)
            except ValueError as exc:
                val = MetricValue(
                    metric_id=defn.metric_id,
                    version=defn.version,
                    unit=defn.unit,
                    value=None,
                    quality=QualityResult(False, f"degenerate_geometry:{exc}"),
                    landmark_set_used=selected_set,
                    pose_origin=node_origin,
                )
            computed[mid] = val

        out_results = {
            mid: computed[mid]
            for mid in plan.execution_order
            if mid in req_set or eff_include_inter
        }
        return MetricExecutionResult(
            plan=plan,
            results=out_results,
            execution_counts=exec_counts,
        )

    def evaluate_envelope(
        self,
        plan_or_config: MetricExecutionPlan | MetricExecutionConfig,
        envelope: ObservationEnvelope,
        *,
        person_index: int = 0,
        facing: Literal["right", "left"] | None = None,
        confidence: float | None = None,
        params: Mapping[str, Any] | None = None,
        include_intermediates: bool | None = None,
        allow_propagated: bool | None = None,
    ) -> MetricExecutionResult:
        """Evaluate metrics on one person from a validated Stage 2 ``ObservationEnvelope``."""
        valid = validate_observation_envelope(envelope)
        if valid.coordinate_system == "world_person_local":
            raise ContractValidationError(
                "coordinate_system 'world_person_local' cannot be evaluated as image_normalized"
            )
        if valid.source.orientation_degrees != 0 or valid.source.mirrored:
            raise ContractValidationError(
                "evaluate_envelope requires orientation_degrees=0 and mirrored=False"
            )
        if not math.isclose(valid.source.pixel_aspect_ratio, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ContractValidationError("evaluate_envelope requires pixel_aspect_ratio == 1.0")
        if (
            isinstance(person_index, bool)
            or not isinstance(person_index, int)
            or person_index < 0
            or person_index >= len(valid.persons)
        ):
            raise IndexError(
                f"person_index {person_index} out of range for {len(valid.persons)} persons"
            )
        person = valid.persons[person_index]
        if valid.coordinate_system == "image_pixels":
            w = float(valid.source.width)
            h = float(valid.source.height)
            pose_map = {
                name: replace(lm, x=lm.x / w, y=lm.y / h)
                for name, lm in person.landmarks.items()
            }
        else:
            pose_map = dict(person.landmarks)
        world = dict(person.world_landmarks) if person.world_landmarks is not None else None
        raw_inferred = valid.metadata.get("inferred_pose_origin_indices")
        inferred_indices = (
            {
                item
                for item in raw_inferred
                if isinstance(item, int) and not isinstance(item, bool)
            }
            if isinstance(raw_inferred, Sequence) and not isinstance(raw_inferred, str | bytes)
            else set()
        )
        explicit_origin: PoseOrigin | None = (
            None if person_index in inferred_indices else normalize_pose_origin(person.pose_origin)
        )
        return self.execute(
            plan_or_config,
            pose_map,
            valid.source.width,
            valid.source.height,
            facing=facing,
            confidence=confidence,
            pose_origin=explicit_origin,
            world_pose=world,
            coordinate_system="image_normalized",
            params=params,
            include_intermediates=include_intermediates,
            allow_propagated=allow_propagated,
        )
