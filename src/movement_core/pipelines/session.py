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
    IdentityRecord,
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

# Namespace-isolated evaluator key: (source_kind, track_namespace, track_id_or_slot_idx)
_EvalKey = tuple[str, str, str | int]
_TrackKey = tuple[str, str, str]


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
        if self._config.tracking_config is not None:
            SessionTracker.validate_anchors(
                self._initial_anchors,
                max_history_frames=self._config.tracking_config.max_history_frames,
            )
            self._tracker: SessionTracker | None = SessionTracker(
                self._config.session_id,
                self._config.tracking_config,
            )
        else:
            self._tracker = None
        self._pending_session_anchors: list[TrackAnchor] = list(self._initial_anchors)

        self._history: deque[FrameAnalysisResult] = deque(maxlen=self._config.max_history)
        archive_cap = max(self._config.max_history * 4, 1000)
        self._archived_events: deque[tuple[_EvalKey, TemporalEvent]] = deque(maxlen=archive_cap)
        self._evaluators: OrderedDict[_EvalKey, dict[str, TemporalEvaluator]] = OrderedDict()
        self._active_track_keys: set[_TrackKey] = set()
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

    def events(
        self,
        track_id: str | None = None,
        *,
        track_namespace: str | None = None,
    ) -> tuple[TemporalEvent, ...]:
        """Return recorded temporal events optionally filtered by ``track_id`` and namespace."""
        out: list[TemporalEvent] = []
        for (kind, ns, key_val), ev in self._archived_events:
            if track_id is not None and (kind not in ("ext", "tracker") or key_val != track_id):
                continue
            if track_namespace is not None and ns != track_namespace:
                continue
            out.append(ev)
        for (kind, ns, key_val), eval_map in self._evaluators.items():
            if track_id is not None and (kind not in ("ext", "tracker") or key_val != track_id):
                continue
            if track_namespace is not None and ns != track_namespace:
                continue
            for evaluator in eval_map.values():
                out.extend(evaluator.events)
        return tuple(out)

    def cancel(self) -> None:
        """Mark the session cancelled so subsequent checkpoints stop before pulling more inputs."""
        self._cancelled = True

    def reset(self) -> None:
        """Deterministically clear session tracking, history, and temporal filter state."""
        if self._closed:
            raise RuntimeError("Cannot reset a closed AnalysisSession")
        self._history.clear()
        self._archived_events.clear()
        self._evaluators.clear()
        self._active_track_keys.clear()
        self._frame_index = 0
        self._last_timestamp = None
        self._cancelled = False
        self._pending_session_anchors = list(self._initial_anchors)
        if self._config.tracking_config is not None:
            self._tracker = SessionTracker(
                self._config.session_id,
                self._config.tracking_config,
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
            ev_key, evicted = self._evaluators.popitem(last=False)
            for ev in evicted.values():
                ev.close("evicted", reset_filter=True)
                for recorded in ev.events:
                    self._archived_events.append((ev_key, recorded))
        return eval_map

    def process_observation(
        self,
        observation: ObservationEnvelope | FrameObservation | Mapping[str, Any] | str,
        *,
        anchors: Iterable[TrackAnchor] = (),
        params: Mapping[str, Any] | None = None,
    ) -> FrameAnalysisResult:
        """Process one canonical or legacy frame through tracking, metrics, and temporal state."""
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
        policy = self._config.tracking_policy

        # Aligned items: (orig_idx, eval_key, track_id, slot, identity, pose, world, orig, exp)
        items: list[
            tuple[
                int,
                _EvalKey,
                str | None,
                str | None,
                IdentityRecord,
                Mapping[str, Landmark],
                Mapping[str, Landmark] | None,
                PoseOrigin,
                PoseOrigin | None,
            ]
        ] = []

        unlabelled_indices: list[int] = []
        pending_after_frame: list[TrackAnchor] | None = None
        if self._tracker is not None:
            t_cfg = self._config.tracking_config
            assert t_cfg is not None
            validated_anchors = SessionTracker.validate_anchors(
                [*self._pending_session_anchors, *list(anchors)],
                max_history_frames=t_cfg.max_history_frames,
            )
            if policy in ("ignore", "reassociate"):
                unlabelled_indices = list(range(len(valid.persons)))
            else:
                for idx, person in enumerate(valid.persons):
                    if person.track_id is not None:
                        orig = normalize_pose_origin(person.pose_origin)
                        explicit_orig = None if idx in inferred_indices else orig
                        ns = person.identity.track_namespace or ""
                        items.append(
                            (
                                idx,
                                ("ext", ns, person.track_id),
                                person.track_id,
                                None,
                                person.identity,
                                norm_poses[idx],
                                dict(person.world_landmarks) if person.world_landmarks else None,
                                orig,
                                explicit_orig,
                            )
                        )
                    else:
                        unlabelled_indices.append(idx)

            due_anchors: list[TrackAnchor] = []
            future_anchors: list[TrackAnchor] = []
            was_ts_reset = (
                self._last_timestamp is not None and timestamp <= self._last_timestamp
            )
            for anc in validated_anchors:
                if anc.frame_index is not None:
                    if anc.frame_index == self._frame_index:
                        due_anchors.append(anc)
                    elif anc.frame_index > self._frame_index:
                        future_anchors.append(anc)
                else:
                    if abs(anc.timestamp - timestamp) <= 0.15:
                        due_anchors.append(anc)
                    elif was_ts_reset or anc.timestamp >= timestamp - 0.15:
                        future_anchors.append(anc)

            has_tracker_tracks = any(k[0] == "tracker" for k in self._active_track_keys)
            if unlabelled_indices or has_tracker_tracks or not items:
                # Remap all due pose_index anchors (both constructor and per-call) identically.
                if len(unlabelled_indices) != len(valid.persons):
                    idx_map = {orig_i: sub_i for sub_i, orig_i in enumerate(unlabelled_indices)}
                    mapped_due = [
                        replace(anc, pose_index=idx_map[anc.pose_index])
                        if anc.pose_index is not None and anc.pose_index in idx_map
                        else anc
                        for anc in due_anchors
                        if anc.pose_index is None or anc.pose_index in idx_map
                    ]
                else:
                    mapped_due = due_anchors

                sub_poses = [norm_poses[i] for i in unlabelled_indices]
                sub_world = [
                    dict(valid.persons[i].world_landmarks or {})
                    for i in unlabelled_indices
                ]
                sub_origins = [valid.persons[i].pose_origin for i in unlabelled_indices]
                tracker_frame = FrameObservation(
                    timestamp=timestamp,
                    width=valid.source.width,
                    height=valid.source.height,
                    poses=sub_poses,
                    world_poses=sub_world if any(sub_world) else [],
                    pose_origins=sub_origins,
                )
                tracked = self._tracker.process_observation(
                    self._frame_index, tracker_frame, anchors=mapped_due
                )
                manual_slots = {
                    t_obs.slot
                    for t_obs in tracked.tracks
                    if t_obs.slot is not None and t_obs.identity.method == "manual_anchor"
                }
                # Retain unconsumed timestamp-tolerance due anchors until their window expires.
                for anc in due_anchors:
                    if (
                        anc.frame_index is None
                        and anc.slot not in manual_slots
                        and (was_ts_reset or anc.timestamp >= timestamp - 0.15)
                    ):
                        future_anchors.append(anc)
                for t_obs in tracked.tracks:
                    orig_idx = unlabelled_indices[t_obs.detection_index]
                    explicit_orig = (
                        None if orig_idx in inferred_indices else t_obs.candidate.pose_origin
                    )
                    items.append(
                        (
                            orig_idx,
                            ("tracker", self._config.session_id, t_obs.track_id),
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
                # No unlabelled poses to bind on this external frame; keep window-valid due anchors.
                for anc in due_anchors:
                    if anc.frame_index is None and (
                        was_ts_reset or anc.timestamp >= timestamp - 0.15
                    ):
                        future_anchors.append(anc)
            pending_after_frame = future_anchors
        else:
            for idx, person in enumerate(valid.persons):
                orig = normalize_pose_origin(person.pose_origin)
                explicit_orig = None if idx in inferred_indices else orig
                world = dict(person.world_landmarks) if person.world_landmarks else None
                if policy != "ignore" and person.track_id is not None:
                    ns = person.identity.track_namespace or ""
                    items.append(
                        (
                            idx,
                            ("ext", ns, person.track_id),
                            person.track_id,
                            None,
                            person.identity,
                            norm_poses[idx],
                            world,
                            orig,
                            explicit_orig,
                        )
                    )
                else:
                    stripped_id = (
                        IdentityRecord(status="legacy_unknown", method="legacy_unverified")
                        if policy == "ignore" and person.track_id is not None
                        else person.identity
                    )
                    items.append(
                        (
                            idx,
                            ("slot", "", idx),
                            None,
                            None,
                            stripped_id,
                            norm_poses[idx],
                            world,
                            orig,
                            explicit_orig,
                        )
                    )

        items.sort(key=lambda item: item[0])

        observed_keys: set[_EvalKey] = {item[1] for item in items}
        observed_track_keys: set[_TrackKey] = {
            (item[1][0], item[1][1], str(item[1][2])) for item in items if item[2] is not None
        }
        lost_real_ids = tuple(
            sorted(tid for (_kind, _ns, tid) in (self._active_track_keys - observed_track_keys))
        )

        # Process loss BEFORE calling _ensure_evaluators so active events close as "tracking_lost"
        # prior to any capacity-triggered LRU eviction on newly arriving tracks.
        for eval_key, eval_map in list(self._evaluators.items()):
            if eval_key not in observed_keys:
                for evaluator in eval_map.values():
                    evaluator.update(timestamp, None)

        mcfg = self._config.metric_config
        track_results: list[TrackAnalysisResult] = []
        for (
            _orig_idx,
            eval_key,
            track_id,
            slot,
            identity,
            landmarks,
            world_landmarks,
            pose_origin,
            explicit_orig,
        ) in items:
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

        if pending_after_frame is not None:
            self._pending_session_anchors = pending_after_frame
        self._active_track_keys = observed_track_keys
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
            h, w = (
                (int(image.shape[0]), int(image.shape[1])) if hasattr(image, "shape") else (1, 1)
            )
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
        """Yield frame analysis results lazily without advancing upstream past cancellation.

        Cooperative cancellation checks ``self.cancelled`` and ``cancel_check()`` before
        calling ``next(iterator)`` on ``observations``; it cannot preempt a blocking upstream call.
        """
        if self._closed:
            raise RuntimeError("AnalysisSession is closed")
        iterator = iter(observations)
        while True:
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
            try:
                obs = next(iterator)
            except StopIteration:
                return
            frame_anchors = (
                anchors_by_frame.get(self._frame_index, ())
                if anchors_by_frame is not None
                else ()
            )
            yield self.process_observation(obs, anchors=frame_anchors, params=params)
