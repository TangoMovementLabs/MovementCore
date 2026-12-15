"""Instance-scoped metric registry facade routed to Rust ``movement_core._native``.

Registration metadata, dependency planning, gating, deterministic DAG execution, and all built-in
generic metrics execute in Rust. Domain/plugin compute callables remain trusted host callbacks
invoked synchronously from the Rust executor.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Literal, NoReturn, cast

from movement_core._backend import load_native
from movement_core.contracts import (
    VALID_COORDINATE_SYSTEMS,
    ContractValidationError,
    CoordinateSystem,
    Landmark,
    ObservationEnvelope,
    PoseOrigin,
    QualityResult,
    normalize_pose_origin,
    validate_observation_envelope,
)

from .models import (
    MetricDefinition,
    MetricDependencyCycleError,
    MetricEvaluationContext,
    MetricExecutionConfig,
    MetricExecutionPlan,
    MetricExecutionResult,
    MetricRegistryError,
    MetricValidityPolicy,
    MetricValue,
    UnknownMetricError,
)

_NATIVE = load_native()

MetricComputeFn = Callable[[MetricEvaluationContext, Mapping[str, MetricValue]], MetricValue]

_ERR_PREFIX = "MCERR|"
_BUNDLE_KEYS = ("head_forward", "head_inclination", "trunk_inclination")


def _f64_wire(value: float) -> float | str:
    f = float(value)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Infinity" if f > 0 else "-Infinity"
    return f


def _opt_f64_wire(value: float | None) -> float | str | None:
    return None if value is None else _f64_wire(value)


def _raise_mapped(exc: ValueError) -> NoReturn:
    text = str(exc)
    if not text.startswith(_ERR_PREFIX):
        raise exc
    _, kind, message = text.split("|", 2)
    if kind == "registry":
        raise MetricRegistryError(message) from exc
    if kind == "unknown":
        raise UnknownMetricError(message) from exc
    if kind == "cycle":
        raise MetricDependencyCycleError(message) from exc
    if kind == "value":
        raise ValueError(message) from exc
    raise RuntimeError(message) from exc


def _definition_to_json(defn: MetricDefinition) -> str:
    pol = defn.validity_policy
    return json.dumps(
        {
            "metric_id": defn.metric_id,
            "version": defn.version,
            "unit": defn.unit,
            "coordinate_system": defn.coordinate_system,
            "required_landmark_sets": [list(s) for s in defn.required_landmark_sets],
            "dependencies": list(defn.dependencies),
            "intermediate": defn.intermediate,
            "description": defn.description,
            "validity_policy": {
                "confidence": pol.confidence,
                "allow_propagated": pol.allow_propagated,
                "min_torso_pixels": pol.min_torso_pixels,
            },
        },
        allow_nan=False,
    )


def _definition_from_json(payload: str) -> MetricDefinition:
    data = json.loads(payload)
    pol = data["validity_policy"]
    return MetricDefinition(
        metric_id=data["metric_id"],
        version=data["version"],
        unit=data["unit"],
        coordinate_system=data["coordinate_system"],
        required_landmark_sets=tuple(tuple(s) for s in data["required_landmark_sets"]),
        dependencies=tuple(data["dependencies"]),
        intermediate=data["intermediate"],
        description=data["description"],
        validity_policy=MetricValidityPolicy(
            confidence=pol["confidence"],
            allow_propagated=pol["allow_propagated"],
            min_torso_pixels=pol["min_torso_pixels"],
        ),
    )


def _pose_to_json(pose: Mapping[str, Landmark]) -> str:
    out: dict[str, Any] = {}
    for name, lm in pose.items():
        origin = getattr(lm, "origin", None)
        out[str(name)] = {
            "x": _f64_wire(lm.x),
            "y": _f64_wire(lm.y),
            "z": _opt_f64_wire(getattr(lm, "z", None)),
            "visibility": _opt_f64_wire(getattr(lm, "visibility", None)),
            "presence": _opt_f64_wire(getattr(lm, "presence", None)),
            "origin": origin if isinstance(origin, str) else None,
        }
    return json.dumps(out, allow_nan=False)


def _value_from_wire(wire: Mapping[str, Any]) -> MetricValue:
    raw = wire["value"]
    value: Any
    if raw is None:
        value = None
    elif "float" in raw:
        value = float(raw["float"])
    else:
        value = dict(raw["bundle"])
    q = wire["quality"]
    lsu = wire["landmark_set_used"]
    return MetricValue(
        metric_id=wire["metric_id"],
        version=wire["version"],
        unit=wire["unit"],
        value=value,
        quality=QualityResult(q["valid"], q["reason"], q["view_width"]),
        landmark_set_used=None if lsu is None else tuple(lsu),
        pose_origin=wire["pose_origin"],
    )


def _encode_host_metric_value(val: MetricValue, handle: int) -> str:
    bundle: dict[str, float] | None = None
    scalar_float: float | None = None
    raw_val = val.value
    if (
        isinstance(raw_val, int | float)
        and not isinstance(raw_val, bool)
        and math.isfinite(float(raw_val))
    ):
        scalar_float = float(raw_val)
    elif isinstance(raw_val, dict) and all(
        isinstance(raw_val.get(k), int | float)
        and not isinstance(raw_val.get(k), bool)
        and math.isfinite(float(raw_val[k]))
        for k in _BUNDLE_KEYS
    ):
        bundle = {k: float(raw_val[k]) for k in _BUNDLE_KEYS}
    return json.dumps(
        {
            "bundle": bundle,
            "float": scalar_float,
            "metric_id": val.metric_id,
            "version": val.version,
            "unit": val.unit,
            "quality": {
                "valid": val.quality.valid,
                "reason": val.quality.reason,
                "view_width": (
                    _opt_f64_wire(val.quality.view_width)
                    if val.quality.view_width is None or math.isfinite(val.quality.view_width)
                    else None
                ),
            },
            "landmark_set_used": (
                None if val.landmark_set_used is None else list(val.landmark_set_used)
            ),
            "pose_origin": val.pose_origin,
            "handle": handle,
        }
    )


def _invoke_host_metric(
    callbacks: Mapping[str, MetricComputeFn],
    pose: Mapping[str, Landmark],
    world_pose: Mapping[str, Landmark] | None,
    params: Mapping[str, Any],
    store: list[MetricValue],
    metric_id: str,
    ctx_json: str,
    deps_json: str,
) -> str:
    fn = callbacks[metric_id]
    ctx_data = json.loads(ctx_json)
    sel = ctx_data["selected_landmark_set"]
    ctx = MetricEvaluationContext(
        pose=pose,
        width=ctx_data["width"],
        height=ctx_data["height"],
        facing=ctx_data["facing"],
        confidence=ctx_data["confidence"],
        pose_origin=ctx_data["pose_origin"],
        world_pose=world_pose,
        coordinate_system=ctx_data["coordinate_system"],
        params=params,
        selected_landmark_set=None if sel is None else tuple(sel),
    )
    dep_map: dict[str, MetricValue] = {}
    for wire in json.loads(deps_json):
        handle = wire["host_handle"]
        dep_map[wire["dep_id"]] = store[handle] if handle is not None else _value_from_wire(wire)
    val = fn(ctx, MappingProxyType(dep_map))
    if not isinstance(val, MetricValue):
        raise TypeError(f"Metric {metric_id!r} compute callable must return a MetricValue")
    store.append(val)
    return _encode_host_metric_value(val, len(store) - 1)


def _value_from_tuple(
    raw: tuple[
        str,
        str,
        str,
        float | None,
        tuple[float, float, float] | None,
        bool,
        str,
        float | None,
        list[str] | None,
        str,
        int | None,
    ],
) -> MetricValue:
    opt_float = raw[3]
    opt_bundle = raw[4]
    value: Any
    if opt_bundle is not None:
        value = {
            "head_forward": float(opt_bundle[0]),
            "head_inclination": float(opt_bundle[1]),
            "trunk_inclination": float(opt_bundle[2]),
        }
    elif opt_float is not None:
        value = float(opt_float)
    else:
        value = None
    lsu = raw[8]
    return MetricValue(
        metric_id=raw[0],
        version=raw[1],
        unit=raw[2],
        value=value,
        quality=QualityResult(bool(raw[5]), raw[6], raw[7]),
        landmark_set_used=None if lsu is None else tuple(lsu),
        pose_origin=cast(PoseOrigin, raw[9]),
    )


def _invoke_host_metric_typed(
    callbacks: Mapping[str, MetricComputeFn],
    pose: Mapping[str, Landmark],
    world_pose: Mapping[str, Landmark] | None,
    params: Mapping[str, Any],
    store: list[MetricValue],
    metric_id: str,
    ctx_tuple: tuple[int, int, str, float, str, str, list[str] | None],
    deps_list: list[
        tuple[
            str,
            str,
            str,
            str,
            float | None,
            tuple[float, float, float] | None,
            bool,
            str,
            float | None,
            list[str] | None,
            str,
            int | None,
        ]
    ],
) -> tuple[
    tuple[float, float, float] | None,
    float | None,
    str,
    str,
    str,
    bool,
    str,
    float | None,
    list[str] | None,
    str,
    int,
]:
    fn = callbacks[metric_id]
    sel = ctx_tuple[6]
    ctx = MetricEvaluationContext(
        pose=pose,
        width=ctx_tuple[0],
        height=ctx_tuple[1],
        facing=cast(Literal["left", "right"], ctx_tuple[2]),
        confidence=ctx_tuple[3],
        pose_origin=cast(PoseOrigin, ctx_tuple[4]),
        world_pose=world_pose,
        coordinate_system=cast(CoordinateSystem, ctx_tuple[5]),
        params=params,
        selected_landmark_set=None if sel is None else tuple(sel),
    )
    dep_map: dict[str, MetricValue] = {}
    for dep_entry in deps_list:
        handle = dep_entry[11]
        dep_map[dep_entry[0]] = store[handle] if handle is not None else _value_from_tuple(dep_entry[1:])
    val = fn(ctx, MappingProxyType(dep_map))
    if not isinstance(val, MetricValue):
        raise TypeError(f"Metric {metric_id!r} compute callable must return a MetricValue")
    store.append(val)
    bundle: tuple[float, float, float] | None = None
    scalar_float: float | None = None
    raw_val = val.value
    if (
        isinstance(raw_val, int | float)
        and not isinstance(raw_val, bool)
        and math.isfinite(float(raw_val))
    ):
        scalar_float = float(raw_val)
    elif isinstance(raw_val, dict) and all(
        isinstance(raw_val.get(k), int | float)
        and not isinstance(raw_val.get(k), bool)
        and math.isfinite(float(raw_val[k]))
        for k in _BUNDLE_KEYS
    ):
        bundle = (
            float(raw_val["head_forward"]),
            float(raw_val["head_inclination"]),
            float(raw_val["trunk_inclination"]),
        )
    view_width = (
        None
        if val.quality.view_width is None or not math.isfinite(val.quality.view_width)
        else float(val.quality.view_width)
    )
    return (
        bundle,
        scalar_float,
        val.metric_id,
        val.version,
        val.unit,
        bool(val.quality.valid),
        val.quality.reason,
        view_width,
        None if val.landmark_set_used is None else list(val.landmark_set_used),
        val.pose_origin,
        len(store) - 1,
    )


def _decode_execution_payload(
    plan: MetricExecutionPlan,
    data: Mapping[str, Any],
    store: Sequence[MetricValue],
) -> MetricExecutionResult:
    results: dict[str, MetricValue] = {}
    for mid, wire in zip(data["result_ids"], data["results"], strict=True):
        handle = wire["host_handle"]
        results[mid] = store[handle] if handle is not None else _value_from_wire(wire)
    counts = {mid: int(data["execution_counts"][mid]) for mid in plan.execution_order}
    return MetricExecutionResult(plan=plan, results=results, execution_counts=counts)


class MetricRegistry:
    """Instance-scoped registry and deterministic DAG executor for metrics."""

    def __init__(self) -> None:
        self._native = _NATIVE.NativeMetricRegistry()
        self._callbacks: dict[str, MetricComputeFn] = {}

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
        try:
            self._native.register_host_json(_definition_to_json(definition), overwrite)
        except ValueError as exc:
            _raise_mapped(exc)
        self._callbacks[definition.metric_id] = compute

    def get_definition(self, metric_id: str) -> MetricDefinition:
        """Return registered metadata for ``metric_id`` or raise ``UnknownMetricError``."""
        try:
            return _definition_from_json(self._native.get_definition_json(metric_id))
        except ValueError as exc:
            _raise_mapped(exc)

    def list_metrics(self, *, include_intermediates: bool = False) -> tuple[str, ...]:
        """List registered metric IDs in sorted order."""
        return tuple(self._native.list_metrics(include_intermediates))

    def resolve_plan(self, requested_metrics: Sequence[str]) -> MetricExecutionPlan:
        """Resolve a deterministic dependency-first execution plan for ``requested_metrics``."""
        if not requested_metrics or isinstance(requested_metrics, str | bytes):
            raise MetricRegistryError("requested_metrics must be a non-empty sequence of IDs")
        ids = list(requested_metrics)
        for raw_id in ids:
            if not isinstance(raw_id, str):
                raise TypeError("Every requested metric ID must be a string")
            if not raw_id.strip():
                raise MetricRegistryError("Metric IDs must be non-empty strings")
        try:
            data = json.loads(self._native.resolve_plan_json(ids))
        except ValueError as exc:
            _raise_mapped(exc)
        return MetricExecutionPlan(
            requested_metrics=tuple(data["requested_metrics"]),
            execution_order=tuple(data["execution_order"]),
            required_intermediates=tuple(data["required_intermediates"]),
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
            eff_facing: Any = facing if facing is not None else plan_or_config.facing
            eff_conf = confidence if confidence is not None else plan_or_config.confidence
            eff_allow_prop = (
                allow_propagated if allow_propagated is not None else plan_or_config.allow_propagated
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
        if not isinstance(coordinate_system, str) or coordinate_system not in VALID_COORDINATE_SYSTEMS:
            raise ValueError(
                f"coordinate_system must be one of {sorted(VALID_COORDINATE_SYSTEMS)}"
            )

        conf_value = float(eff_conf)
        if not math.isfinite(conf_value):
            raise ValueError("confidence must be finite")
        eff_params = MappingProxyType(dict(params) if params is not None else {})
        pose_ro = MappingProxyType(dict(pose))
        world_pose_ro = None if world_pose is None else MappingProxyType(dict(world_pose))
        side = eff_params.get("side")
        preferred_side = side if isinstance(side, str) and side in ("left", "right") else None
        explicit_origin: str | None = None
        if pose_origin is not None:
            explicit_origin = pose_origin if isinstance(pose_origin, str) else "detected"

        options_json = json.dumps(
            {
                "facing": eff_facing,
                "confidence": conf_value,
                "pose_origin": explicit_origin,
                "coordinate_system": coordinate_system,
                "allow_propagated": bool(eff_allow_prop),
                "include_intermediates": bool(eff_include_inter),
                "preferred_side": preferred_side,
            },
            allow_nan=False,
        )
        plan_json = json.dumps(
            {
                "requested_metrics": list(plan.requested_metrics),
                "execution_order": list(plan.execution_order),
                "required_intermediates": list(plan.required_intermediates),
            }
        )

        store: list[MetricValue] = []
        callbacks = dict(self._callbacks)  # snapshot consistent with the native registry clone

        def _dispatch(metric_id: str, ctx_json: str, deps_json: str) -> str:
            return _invoke_host_metric(
                callbacks,
                pose_ro,
                world_pose_ro,
                eff_params,
                store,
                metric_id,
                ctx_json,
                deps_json,
            )

        try:
            raw = self._native.execute_json(
                plan_json,
                _pose_to_json(pose),
                width,
                height,
                options_json,
                _dispatch,
            )
        except ValueError as exc:
            _raise_mapped(exc)
        return _decode_execution_payload(plan, json.loads(raw), store)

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
                name: replace(lm, x=lm.x / w, y=lm.y / h) for name, lm in person.landmarks.items()
            }
        else:
            pose_map = dict(person.landmarks)
        world = dict(person.world_landmarks) if person.world_landmarks else None
        raw_inferred = valid.metadata.get("inferred_pose_origin_indices")
        inferred_indices = (
            {item for item in raw_inferred if isinstance(item, int) and not isinstance(item, bool)}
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
