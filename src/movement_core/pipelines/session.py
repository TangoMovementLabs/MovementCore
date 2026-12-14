"""Session-scoped unified analysis orchestrator routed to Rust ``movement_core._native``."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, replace
from types import MappingProxyType
from typing import Any, NoReturn, Self, cast

from movement_core._backend import load_native
from movement_core.contracts import (
    ContractValidationError,
    FrameObservation,
    IdentityRecord,
    Landmark,
    ObservationEnvelope,
    PoseOrigin,
    ingest_observation,
)
from movement_core.contracts.envelope import _dumps_envelope_fast
from movement_core.metrics import (
    MetricExecutionPlan,
    MetricExecutionResult,
    MetricRegistry,
    MetricValue,
    create_default_registry,
)
from movement_core.metrics.registry import (
    _invoke_host_metric_typed,
    _pose_to_json,
    _raise_mapped,
    _value_from_tuple,
)
from movement_core.pose.protocols import PoseProvider
from movement_core.temporal import (
    TemporalEvent,
    TemporalSample,
    TemporalSemantics,
    TemporalState,
)
from movement_core.tracking import TrackAnchor

from .models import FrameAnalysisResult, PipelineConfig, TrackAnalysisResult

_NATIVE = load_native()
_I64_MAX = (1 << 63) - 1
_CONTRACT_PREFIX = "MCCONTRACT|"


def _clamp_cap(value: int) -> int:
    return min(value, _I64_MAX)


def _translate_native_value_error(exc: ValueError) -> NoReturn:
    text = str(exc)
    if text.startswith(_CONTRACT_PREFIX):
        raise ContractValidationError(text[len(_CONTRACT_PREFIX) :]) from None
    _raise_mapped(exc)


def _serialize_pipeline_config(config: PipelineConfig) -> str:
    tc_wire: dict[str, Any] | None = None
    if config.tracking_config is not None:
        tc_wire = asdict(config.tracking_config)
        if tc_wire["max_history_frames"] is not None:
            tc_wire["max_history_frames"] = _clamp_cap(int(tc_wire["max_history_frames"]))

    mc = config.metric_config
    payload = {
        "session_id": config.session_id,
        "metric_config": {
            "requested_metrics": list(mc.requested_metrics),
            "confidence": float(mc.confidence),
            "facing": mc.facing,
            "allow_propagated": bool(mc.allow_propagated),
            "include_intermediates": bool(mc.include_intermediates),
        },
        "tracking_config": tc_wire,
        "tracking_policy": config.tracking_policy,
        "temporal_configs": {
            mid: {
                "smoothing_seconds": float(cfg.smoothing_seconds),
                "max_gap_seconds": float(cfg.max_gap_seconds),
                "entry_duration_seconds": float(cfg.entry_duration_seconds),
                "clear_duration_seconds": float(cfg.clear_duration_seconds),
                "max_events": _clamp_cap(cfg.max_events),
            }
            for mid, cfg in config.temporal_configs.items()
        },
        "temporal_thresholds": {
            mid: {"entry": float(th.entry), "clear": float(th.clear)}
            for mid, th in config.temporal_thresholds.items()
        },
        "temporal_bounds": {
            mid: [float(lim[0]), float(lim[1])] for mid, lim in config.temporal_bounds.items()
        },
        "temporal_baselines": {mid: float(v) for mid, v in config.temporal_baselines.items()},
        "angular_metrics": sorted(config.angular_metrics),
        "signed_positive_metrics": sorted(config.signed_positive_metrics),
        "max_history": _clamp_cap(config.max_history),
        "max_track_evaluators": _clamp_cap(config.max_track_evaluators),
        "owns_provider": bool(config.owns_provider),
    }
    return json.dumps(payload, allow_nan=False)


def _serialize_anchors(anchors: Iterable[TrackAnchor]) -> str:
    items: list[dict[str, Any]] = []
    for anc in anchors:
        if not isinstance(anc, TrackAnchor):
            raise TypeError("anchors entries must be TrackAnchor instances")
        items.append(
            {
                "slot": anc.slot,
                "timestamp": float(anc.timestamp),
                "frame_index": anc.frame_index,
                "hip_xy": (
                    None if anc.hip_xy is None else [float(anc.hip_xy[0]), float(anc.hip_xy[1])]
                ),
                "pose_index": anc.pose_index,
            }
        )
    return json.dumps(items, allow_nan=False)


def _normalize_landmarks(
    landmarks: Mapping[str, Landmark],
    envelope: ObservationEnvelope,
) -> dict[str, Landmark]:
    if envelope.coordinate_system == "image_pixels":
        w = float(envelope.source.width)
        h = float(envelope.source.height)
        return {name: replace(lm, x=lm.x / w, y=lm.y / h) for name, lm in landmarks.items()}
    return dict(landmarks)


def _hydrate_frame_result_tuple(
    data: tuple[
        str,
        int,
        float,
        int,
        int,
        list[
            tuple[
                int | None,
                str | None,
                str | None,
                tuple[
                    str,
                    str | None,
                    float | None,
                    float | None,
                    str,
                    bool,
                    float | None,
                    str | None,
                    str | None,
                    bool,
                ],
                str,
                list[str],
                list[
                    tuple[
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
                list[tuple[str, int]],
                list[
                    tuple[
                        str,
                        float,
                        str,
                        float | None,
                        float | None,
                        float | None,
                        str,
                        str,
                        bool,
                    ]
                ],
                bool,
            ]
        ],
        list[str],
        bool,
        str | None,
    ],
    plan: MetricExecutionPlan,
    store: Sequence[MetricValue],
) -> FrameAnalysisResult:
    tracks: list[TrackAnalysisResult] = []
    for tr in data[5]:
        ident = tr[3]
        identity = IdentityRecord(
            status=cast(Any, ident[0]),
            track_namespace=ident[1],
            association_score=ident[2],
            association_margin=ident[3],
            method=ident[4],
            occluded=bool(ident[5]),
            gap_seconds=ident[6],
            reset_reason=ident[7],
            algorithm_version=ident[8],
            visually_verified=bool(ident[9]),
        )
        results: dict[str, MetricValue] = {}
        for mid, mv in zip(tr[5], tr[6], strict=True):
            handle = mv[10]
            results[mid] = store[handle] if handle is not None else _value_from_tuple(mv)
        counts = dict(tr[7])
        metrics_res = MetricExecutionResult(plan=plan, results=results, execution_counts=counts)
        temporal = {
            s[0]: TemporalSample(
                timestamp=float(s[1]),
                metric_id=s[2],
                raw=None if s[3] is None else float(s[3]),
                smoothed=None if s[4] is None else float(s[4]),
                delta=None if s[5] is None else float(s[5]),
                state=cast(TemporalState, s[6]),
                semantics=cast(TemporalSemantics, s[7]),
                gap_reset=bool(s[8]),
            )
            for s in tr[8]
        }
        tracks.append(
            TrackAnalysisResult(
                track_id=tr[1],
                slot=tr[2],
                identity=identity,
                pose_origin=cast(PoseOrigin, tr[4]),
                metrics=metrics_res,
                temporal=MappingProxyType(temporal),
                display_only=bool(tr[9]),
            )
        )
    return FrameAnalysisResult(
        session_id=data[0],
        frame_index=int(data[1]),
        timestamp=float(data[2]),
        width=int(data[3]),
        height=int(data[4]),
        tracks=tuple(tracks),
        lost_track_ids=tuple(data[6]),
        cancelled=bool(data[7]),
        error=data[8],
    )


class AnalysisSession:
    """Session-scoped pipeline orchestrating tracking, metric DAGs, and temporal evaluators in Rust."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        registry: MetricRegistry | None = None,
        provider: PoseProvider | None = None,
        anchors: Iterable[TrackAnchor] = (),
    ) -> None:
        self._config = config if config is not None else PipelineConfig()
        if not isinstance(self._config, PipelineConfig):
            raise TypeError("config must be a PipelineConfig or None")
        if registry is not None and not isinstance(registry, MetricRegistry):
            raise TypeError("registry must be a MetricRegistry or None")
        if provider is not None and not isinstance(provider, PoseProvider):
            raise TypeError("provider must be a PoseProvider or None")
        self._registry = registry if registry is not None else create_default_registry()
        self._plan: MetricExecutionPlan = self._registry.resolve_plan(
            self._config.metric_config.requested_metrics
        )
        self._provider = provider
        self._provider_closed = False

        config_json = _serialize_pipeline_config(self._config)
        anchors_json = _serialize_anchors(anchors)
        try:
            self._native = _NATIVE.NativeAnalysisSession(
                config_json,
                self._registry._native,
                anchors_json,
            )
        except ValueError as exc:
            _translate_native_value_error(exc)
        self._history_cache: deque[FrameAnalysisResult] = deque(
            maxlen=_clamp_cap(self._config.max_history)
        )

    @property
    def config(self) -> PipelineConfig:
        return self._config

    @property
    def registry(self) -> MetricRegistry:
        return self._registry

    @property
    def plan(self) -> MetricExecutionPlan:
        return self._plan

    @property
    def closed(self) -> bool:
        return bool(self._native.closed)

    @property
    def cancelled(self) -> bool:
        return bool(self._native.cancelled)

    @property
    def frame_index(self) -> int:
        return int(self._native.frame_index)

    @property
    def segment_index(self) -> int:
        return int(self._native.segment_index)

    @property
    def last_timestamp(self) -> float | None:
        val = self._native.last_timestamp
        return None if val is None else float(val)

    @property
    def history(self) -> tuple[FrameAnalysisResult, ...]:
        """Bounded recent frame results recorded in this session."""
        self._native.check_not_busy()
        return tuple(self._history_cache)

    def events(
        self,
        track_id: str | None = None,
        *,
        track_namespace: str | None = None,
    ) -> tuple[TemporalEvent, ...]:
        """Return recorded temporal events optionally filtered by ``track_id`` and namespace."""
        return tuple(
            TemporalEvent(
                metric_id=ev[0],
                start_timestamp=float(ev[1]),
                confirmed_timestamp=float(ev[2]),
                peak_deviation=float(ev[3]),
                end_timestamp=None if ev[4] is None else float(ev[4]),
                end_reason=ev[5],
            )
            for ev in self._native.events_list(track_id, track_namespace)
        )

    def events_with_metadata(
        self,
        track_id: str | None = None,
        *,
        track_namespace: str | None = None,
    ) -> tuple[tuple[int, str, str, str | int | None, TemporalEvent], ...]:
        """Return bounded keyed temporal events ``(segment_index, kind, namespace, key, event)``."""
        raw = json.loads(self._native.events_with_metadata_json(track_id, track_namespace))
        out: list[tuple[int, str, str, str | int | None, TemporalEvent]] = []
        for entry in raw:
            key = entry["key"]
            ev = entry["event"]
            ident_val: str | int | None = (
                key["index"] if key["kind"] == "slot" else key["track_id"]
            )
            out.append(
                (
                    int(entry["segment_index"]),
                    str(key["kind"]),
                    str(key["namespace"]),
                    ident_val,
                    TemporalEvent(
                        metric_id=ev["metric_id"],
                        start_timestamp=float(ev["start_timestamp"]),
                        confirmed_timestamp=float(ev["confirmed_timestamp"]),
                        peak_deviation=float(ev["peak_deviation"]),
                        end_timestamp=None
                        if ev["end_timestamp"] is None
                        else float(ev["end_timestamp"]),
                        end_reason=ev["end_reason"],
                    ),
                )
            )
        return tuple(out)

    def cancel(self) -> None:
        """Mark the session cancelled so subsequent checkpoints stop before pulling more inputs."""
        self._native.cancel()

    def pause(self, reason: str = "paused") -> None:
        """Close active temporal events cleanly, archive bounded state, and start a new segment."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("pause reason must be a non-empty string")
        try:
            self._native.pause(reason)
        except ValueError as exc:
            _translate_native_value_error(exc)

    def reset(self) -> None:
        """Deterministically clear session tracking, history, events, and temporal filter state."""
        self._native.reset()
        self._history_cache.clear()

    def close(self) -> None:
        """Idempotently terminate open temporal events and close owned provider."""
        self._native.close()
        if (
            self._provider is not None
            and self._config.owns_provider
            and not self._provider_closed
        ):
            self._provider_closed = True
            self._provider.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _run_native_step(
        self,
        pose_supplier: Callable[
            [],
            tuple[Sequence[Mapping[str, Landmark]], Sequence[Mapping[str, Landmark] | None]],
        ],
        params: Mapping[str, Any] | None,
        invoke: Callable[[Callable[..., Any]], Any],
    ) -> FrameAnalysisResult:
        callbacks = self._registry._callbacks
        if not callbacks:

            def _no_host_callback(*_args: Any) -> Any:
                raise RuntimeError(
                    "Unexpected host callback invocation without registered Python callbacks"
                )

            dispatch_fn: Callable[..., Any] = _no_host_callback
        else:
            eff_params = MappingProxyType(dict(params) if params is not None else {})
            cached_ro: (
                tuple[tuple[Mapping[str, Landmark], ...], tuple[Mapping[str, Landmark] | None, ...]]
                | None
            ) = None
            store: list[MetricValue] = []
            callbacks_copy = dict(callbacks)

            def _dispatch(
                orig_idx: int,
                metric_id: str,
                ctx_tuple: tuple[int, int, str, float, str, str, list[str] | None],
                deps_list: list[Any],
            ) -> Any:
                nonlocal cached_ro
                if cached_ro is None:
                    poses, world_poses = pose_supplier()
                    cached_ro = (
                        tuple(MappingProxyType(dict(p)) for p in poses),
                        tuple(
                            None if wp is None else MappingProxyType(dict(wp))
                            for wp in world_poses
                        ),
                    )
                ro_poses, ro_world_poses = cached_ro
                return _invoke_host_metric_typed(
                    callbacks_copy,
                    ro_poses[orig_idx],
                    ro_world_poses[orig_idx],
                    eff_params,
                    store,
                    metric_id,
                    ctx_tuple,
                    deps_list,
                )

            dispatch_fn = _dispatch

        try:
            raw = invoke(dispatch_fn)
        except ValueError as exc:
            _translate_native_value_error(exc)

        result = _hydrate_frame_result_tuple(raw, self._plan, store if callbacks else [])
        if not result.cancelled:
            self._history_cache.append(result)
        return result

    def process_observation(
        self,
        observation: ObservationEnvelope | FrameObservation | Mapping[str, Any] | str,
        *,
        anchors: Iterable[TrackAnchor] = (),
        params: Mapping[str, Any] | None = None,
    ) -> FrameAnalysisResult:
        """Process one canonical or legacy frame through Rust tracking, metrics, and temporal state."""
        if self._native.closed:
            raise RuntimeError("AnalysisSession is closed")
        has_callbacks = bool(self._registry._callbacks)
        source_env: ObservationEnvelope | None = None
        if isinstance(observation, ObservationEnvelope):
            env_json = _dumps_envelope_fast(observation)
            if has_callbacks:
                source_env = observation
        elif isinstance(observation, str) and not has_callbacks:
            env_json = observation
        else:
            valid = ingest_observation(observation, session_id=self._config.session_id)
            env_json = _dumps_envelope_fast(valid)
            if has_callbacks:
                source_env = valid

        def _build_observation_poses() -> tuple[
            Sequence[Mapping[str, Landmark]], Sequence[Mapping[str, Landmark] | None]
        ]:
            assert source_env is not None
            if source_env.coordinate_system == "image_normalized":
                norm_poses: Sequence[Mapping[str, Landmark]] = [
                    person.landmarks for person in source_env.persons
                ]
            else:
                norm_poses = [
                    _normalize_landmarks(person.landmarks, source_env)
                    for person in source_env.persons
                ]
            world_poses = [
                person.world_landmarks if person.world_landmarks else None
                for person in source_env.persons
            ]
            return norm_poses, world_poses

        anchors_json = _serialize_anchors(anchors)
        side = params.get("side") if params is not None else None
        preferred_side = side if isinstance(side, str) and side in ("left", "right") else None
        return self._run_native_step(
            _build_observation_poses,
            params,
            lambda dispatch: self._native.process_observation_json(
                env_json,
                anchors_json,
                preferred_side,
                dispatch,
            ),
        )

    def process_continuous_observation(
        self,
        timestamp: float,
        width: int,
        height: int,
        poses: Sequence[Mapping[str, Landmark]],
        *,
        params: Mapping[str, Any] | None = None,
    ) -> FrameAnalysisResult:
        """Process one continuous-float timestamped observation in Rust without ms quantization."""
        if self._native.closed:
            raise RuntimeError("AnalysisSession is closed")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int | float):
            raise TypeError("timestamp must be a finite float")
        ts = float(timestamp)
        if not math.isfinite(ts):
            raise ValueError("Observation timestamps must be finite and strictly increasing")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError("width must be an int >= 1")
        if isinstance(height, bool) or not isinstance(height, int) or height < 1:
            raise ValueError("height must be an int >= 1")

        pose_dicts = [dict(pose) for pose in poses]
        poses_json = "[" + ",".join(_pose_to_json(pose) for pose in pose_dicts) + "]"
        world_poses: list[Mapping[str, Landmark] | None] = [None] * len(pose_dicts)
        side = params.get("side") if params is not None else None
        preferred_side = side if isinstance(side, str) and side in ("left", "right") else None
        return self._run_native_step(
            lambda: (pose_dicts, world_poses),
            params,
            lambda dispatch: self._native.process_continuous_json(
                ts,
                width,
                height,
                poses_json,
                preferred_side,
                dispatch,
            ),
        )

    def process_frame(
        self,
        image: Any,
        timestamp: float,
        *,
        anchors: Iterable[TrackAnchor] = (),
        params: Mapping[str, Any] | None = None,
    ) -> FrameAnalysisResult:
        """Run optional ``PoseProvider`` inference on a raw image and execute the pipeline."""
        if self._native.closed:
            raise RuntimeError("AnalysisSession is closed")
        if self._provider is None:
            raise RuntimeError("AnalysisSession requires a PoseProvider for process_frame()")
        if self._native.cancelled:
            h, w = (
                (int(image.shape[0]), int(image.shape[1])) if hasattr(image, "shape") else (1, 1)
            )
            return FrameAnalysisResult(
                session_id=self._config.session_id,
                frame_index=self._native.frame_index,
                timestamp=float(timestamp),
                width=max(1, w),
                height=max(1, h),
                tracks=(),
                lost_track_ids=(),
                cancelled=True,
                error="cancelled",
            )
        envelope = self._provider.estimate_envelope(
            image, timestamp, session_id=self._config.session_id
        )
        return self.process_observation(envelope, anchors=anchors, params=params)

    def process_sequence(
        self,
        observations: Iterable[ObservationEnvelope | FrameObservation | Mapping[str, Any] | str],
        *,
        anchors_by_frame: Mapping[int, Iterable[TrackAnchor]] | None = None,
        params: Mapping[str, Any] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Iterator[FrameAnalysisResult]:
        """Yield frame analysis results lazily without advancing upstream past cancellation."""
        if self._native.closed:
            raise RuntimeError("AnalysisSession is closed")
        iterator = iter(observations)
        while True:
            if self._native.cancelled or (cancel_check is not None and cancel_check()):
                self._native.cancel()
                lt = self._native.last_timestamp
                yield FrameAnalysisResult(
                    session_id=self._config.session_id,
                    frame_index=self._native.frame_index,
                    timestamp=lt if lt is not None else 0.0,
                    width=1,
                    height=1,
                    tracks=(),
                    lost_track_ids=(),
                    cancelled=True,
                    error="cancelled",
                )
                return
            try:
                obs = next(iterator)
            except StopIteration:
                return
            frame_anchors = (
                anchors_by_frame.get(self._native.frame_index, ())
                if anchors_by_frame is not None
                else ()
            )
            yield self.process_observation(obs, anchors=frame_anchors, params=params)


__all__ = ["AnalysisSession"]
