"""Session-scoped unified analysis orchestrator for raw frames and landmark streams."""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Self

from movement_core.contracts import (
    ContractValidationError,
    FrameObservation,
    Landmark,
    ObservationEnvelope,
    PoseOrigin,
    ingest_observation,
    normalize_pose_origin,
)
from movement_core.metrics import MetricExecutionPlan, MetricRegistry, create_default_registry
from movement_core.pose.protocols import PoseProvider
from movement_core.temporal import TemporalConfig, TemporalEvaluator, TemporalEvent, TemporalSample
from movement_core.tracking import SessionTracker, TrackAnchor

from .models import FrameAnalysisResult, PipelineConfig, TrackAnalysisResult

_EvalKey = tuple[str, str | int]


def _normalize_landmarks(
    landmarks: Mapping[str, Landmark],
    envelope: ObservationEnvelope,
) -> dict[str, Landmark]:
    if envelope.coordinate_system == "image_pixels":
        w = float(envelope.source.width)
        h = float(envelope.source.height)
        return {
            name: replace(lm, x=lm.x / w, y=lm.y / h) for name, lm in landmarks.items()
        }
    return dict(landmarks)


def _extract_inferred_indices(envelope: ObservationEnvelope) -> set[int]:
    raw = envelope.metadata.get("inferred_pose_origin_indices")
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes):
        return {item for item in raw if isinstance(item, int) and not isinstance(item, bool)}
    return set()


class AnalysisSession:
    """Session-scoped pipeline orchestrating tracking, metric DAGs, and temporal evaluators."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        registry: MetricRegistry | None = None,
        provider: PoseProvider | None = None,
        anchors: Iterable[TrackAnchor] = (),
    ) -> None:
        self._config = config if config is not None else PipelineConfig()
        if registry is not None and not isinstance(registry, MetricRegistry):
            raise TypeError("registry must be a MetricRegistry or None")
        if provider is not None and not isinstance(provider, PoseProvider):
            raise TypeError("provider must be a PoseProvider or None")
        self._registry = registry if registry is not None else create_default_registry()
        self._plan: MetricExecutionPlan = self._registry.resolve_plan(
            self._config.metric_config.requested_metrics
        )
        self._provider = provider
        self._initial_anchors = tuple(anchors)
        self._tracker: SessionTracker | None = (
            SessionTracker(
                self._config.session_id,
                self._config.tracking_config,
                anchors=self._initial_anchors,
            )
            if self._config.tracking_config is not None
            else None
        )

        self._history: deque[FrameAnalysisResult] = deque(maxlen=self._config.max_history)
        self._evaluators: OrderedDict[_EvalKey, dict[str, TemporalEvaluator]] = OrderedDict()
        self._active_real_track_ids: set[str] = set()
        self._frame_index = 0
        self._last_timestamp: float | None = None
        self._cancelled = False
        self._closed = False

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
        return self._closed

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def history(self) -> tuple[FrameAnalysisResult, ...]:
        """Bounded recent frame results recorded in this session."""
        return tuple(self._history)

    def events(self, track_id: str | None = None) -> tuple[TemporalEvent, ...]:
        """Return recorded temporal events for one track or across all tracks in session."""
        out: list[TemporalEvent] = []
        for (kind, key), eval_map in self._evaluators.items():
            if track_id is not None and (kind != "track" or key != track_id):
                continue
            for evaluator in eval_map.values():
                out.extend(evaluator.events)
        return tuple(out)

    def cancel(self) -> None:
        """Mark the session cancelled so queued or subsequent calls stop early."""
        self._cancelled = True

    def reset(self) -> None:
        """Deterministically clear session tracking, history, and temporal filter state."""
        if self._closed:
            raise RuntimeError("Cannot reset a closed AnalysisSession")
        self._history.clear()
        self._evaluators.clear()
        self._active_real_track_ids.clear()
        self._frame_index = 0
        self._last_timestamp = None
        self._cancelled = False
        if self._config.tracking_config is not None:
            self._tracker = SessionTracker(
                self._config.session_id,
                self._config.tracking_config,
                anchors=self._initial_anchors,
            )

    def close(self) -> None:
        """Idempotently terminate open temporal events and close owned provider."""
        if self._closed:
            return
        for eval_map in self._evaluators.values():
            for evaluator in eval_map.values():
                evaluator.close("session_ended")
        self._closed = True
        if self._provider is not None and self._config.owns_provider:
            self._provider.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _ensure_evaluators(self, key: _EvalKey) -> dict[str, TemporalEvaluator]:
        existing = self._evaluators.get(key)
        if existing is not None:
            self._evaluators.move_to_end(key)
            return existing

        eval_map: dict[str, TemporalEvaluator] = {}
        for mid in self._config.metric_config.requested_metrics:
            t_cfg = self._config.temporal_configs.get(mid, TemporalConfig())
            eval_map[mid] = TemporalEvaluator(
                mid,
                baseline=self._config.temporal_baselines.get(mid, 0.0),
                config=t_cfg,
                threshold=self._config.temporal_thresholds.get(mid),
                bounds=self._config.temporal_bounds.get(mid),
                angular=mid in self._config.angular_metrics,
                signed_positive_only=mid in self._config.signed_positive_metrics,
            )
        self._evaluators[key] = eval_map
        while len(self._evaluators) > self._config.max_track_evaluators:
            _, evicted = self._evaluators.popitem(last=False)
            for ev in evicted.values():
                ev.close("evicted", reset_filter=True)
        return eval_map

    def process_observation(
        self,
        observation: ObservationEnvelope | FrameObservation | Mapping[str, Any] | str,
        *,
        anchors: Iterable[TrackAnchor] = (),
        params: Mapping[str, Any] | None = None,
    ) -> FrameAnalysisResult:
        """Process one canonical or legacy frame observation through tracking, metrics, and temporal state."""
        if self._closed:
            raise RuntimeError("AnalysisSession is closed")
        valid = ingest_observation(observation, session_id=self._config.session_id)
        if valid.coordinate_system == "world_person_local":
            raise ContractValidationError(
                "coordinate_system 'world_person_local' is unsupported in AnalysisSession"
            )
        if valid.source.orientation_degrees != 0 or valid.source.mirrored:
            raise ContractValidationError(
                "AnalysisSession requires orientation_degrees=0 and mirrored=False"
            )
        if not math.isclose(valid.source.pixel_aspect_ratio, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ContractValidationError("AnalysisSession requires pixel_aspect_ratio == 1.0")

        timestamp = valid.timestamp_seconds
        if self._cancelled:
            return FrameAnalysisResult(
                session_id=self._config.session_id,
                frame_index=self._frame_index,
                timestamp=timestamp,
                width=valid.source.width,
                height=valid.source.height,
                tracks=(),
                lost_track_ids=(),
                cancelled=True,
                error="cancelled",
            )
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            raise ValueError("Observation timestamps must be finite and strictly increasing")

        inferred_indices = _extract_inferred_indices(valid)
        norm_poses = [_normalize_landmarks(person.landmarks, valid) for person in valid.persons]
        merged_params = dict(params) if params is not None else {}

        use_tracker = self._tracker is not None and (
            self._config.tracking_policy == "ignore_and_retrack"
            or any(person.track_id is None for person in valid.persons)
        )

        # Build aligned items: (eval_key, track_id, slot, identity, pose, world, origin, explicit_origin)
        items: list[
            tuple[
                _EvalKey,
                str | None,
                str | None,
                Any,
                Mapping[str, Landmark],
                Mapping[str, Landmark] | None,
                PoseOrigin,
                PoseOrigin | None,
            ]
        ] = []

        if use_tracker:
            assert self._tracker is not None
            self._tracker.add_anchors(anchors)
            world_poses = [
                dict(person.world_landmarks) if person.world_landmarks else {}
                for person in valid.persons
            ]
            tracker_frame = FrameObservation(
                timestamp=timestamp,
                width=valid.source.width,
                height=valid.source.height,
                poses=norm_poses,
                world_poses=world_poses if any(world_poses) else [],
                pose_origins=[person.pose_origin for person in valid.persons],
            )
            tracked = self._tracker.process_observation(self._frame_index, tracker_frame)
            for t_obs in tracked.tracks:
                explicit_orig: PoseOrigin | None = (
                    None
                    if t_obs.detection_index in inferred_indices
                    else t_obs.candidate.pose_origin
                )
                items.append(
                    (
                        ("track", t_obs.track_id),
                        t_obs.track_id,
                        t_obs.slot,
                        t_obs.identity,
                        t_obs.candidate.landmarks,
                        t_obs.candidate.world_landmarks or None,
                        t_obs.candidate.pose_origin,
                        explicit_orig,
                    )
                )
        else:
            for idx, person in enumerate(valid.persons):
                orig = normalize_pose_origin(person.pose_origin)
                explicit_orig = None if idx in inferred_indices else orig
                eval_key: _EvalKey = (
                    ("track", person.track_id)
                    if person.track_id is not None
                    else ("slot", idx)
                )
                items.append(
                    (
                        eval_key,
                        person.track_id,
                        None,
                        person.identity,
                        norm_poses[idx],
                        dict(person.world_landmarks) if person.world_landmarks else None,
                        orig,
                        explicit_orig,
                    )
                )

        mcfg = self._config.metric_config
        track_results: list[TrackAnalysisResult] = []
        observed_keys: set[_EvalKey] = set()
        observed_real_ids: set[str] = set()

        for (
            eval_key,
            track_id,
            slot,
            identity,
            landmarks,
            world_landmarks,
            pose_origin,
            explicit_orig,
        ) in items:
            observed_keys.add(eval_key)
            if track_id is not None:
                observed_real_ids.add(track_id)
            display_only = pose_origin == "display_interpolated"

            metric_res = self._registry.execute(
                self._plan,
                landmarks,
                valid.source.width,
                valid.source.height,
                facing=mcfg.facing,
                confidence=mcfg.confidence,
                pose_origin=explicit_orig,
                world_pose=world_landmarks,
                coordinate_system="image_normalized",
                params=merged_params,
                include_intermediates=mcfg.include_intermediates,
                allow_propagated=mcfg.allow_propagated,
            )

            eval_map = self._ensure_evaluators(eval_key)
            temporal_out: dict[str, TemporalSample] = {}
            for mid, evaluator in eval_map.items():
                metric_val = metric_res.results.get(mid)
                val = metric_val.value if metric_val is not None else None
                raw_val: float | None = (
                    float(val)
                    if (
                        not display_only
                        and metric_val is not None
                        and metric_val.quality.valid
                        and isinstance(val, int | float)
                        and not isinstance(val, bool)
                    )
                    else None
                )
                temporal_out[mid] = evaluator.update(timestamp, raw_val)

            track_results.append(
                TrackAnalysisResult(
                    track_id=track_id,
                    slot=slot,
                    identity=identity,
                    pose_origin=pose_origin,
                    metrics=metric_res,
                    temporal=MappingProxyType(temporal_out),
                    display_only=display_only,
                )
            )

        lost_real_ids = tuple(sorted(self._active_real_track_ids - observed_real_ids))
        for eval_key, eval_map in list(self._evaluators.items()):
            if eval_key not in observed_keys:
                for evaluator in eval_map.values():
                    evaluator.update(timestamp, None)

        self._active_real_track_ids = observed_real_ids
        self._last_timestamp = timestamp
        frame_result = FrameAnalysisResult(
            session_id=self._config.session_id,
            frame_index=self._frame_index,
            timestamp=timestamp,
            width=valid.source.width,
            height=valid.source.height,
            tracks=tuple(track_results),
            lost_track_ids=lost_real_ids,
            cancelled=False,
            error=None,
        )
        self._frame_index += 1
        self._history.append(frame_result)
        return frame_result

    def process_frame(
        self,
        image: Any,
        timestamp: float,
        *,
        anchors: Iterable[TrackAnchor] = (),
        params: Mapping[str, Any] | None = None,
    ) -> FrameAnalysisResult:
        """Run optional ``PoseProvider`` inference on a raw image and execute the pipeline."""
        if self._closed:
            raise RuntimeError("AnalysisSession is closed")
        if self._provider is None:
            raise RuntimeError("AnalysisSession requires a PoseProvider for process_frame()")
        if self._cancelled:
            h, w = (int(image.shape[0]), int(image.shape[1])) if hasattr(image, "shape") else (1, 1)
            return FrameAnalysisResult(
                session_id=self._config.session_id,
                frame_index=self._frame_index,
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
        """Yield frame analysis results lazily with bounded memory and cooperative cancellation."""
        if self._closed:
            raise RuntimeError("AnalysisSession is closed")
        for obs in observations:
            if self._cancelled or (cancel_check is not None and cancel_check()):
                self._cancelled = True
                yield FrameAnalysisResult(
                    session_id=self._config.session_id,
                    frame_index=self._frame_index,
                    timestamp=self._last_timestamp if self._last_timestamp is not None else 0.0,
                    width=1,
                    height=1,
                    tracks=(),
                    lost_track_ids=(),
                    cancelled=True,
                    error="cancelled",
                )
                return
            frame_anchors = (
                anchors_by_frame.get(self._frame_index, ())
                if anchors_by_frame is not None
                else ()
            )
            yield self.process_observation(obs, anchors=frame_anchors, params=params)
