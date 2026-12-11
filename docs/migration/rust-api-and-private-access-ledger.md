# MovementCore Public API & TangoPosture Private-Access Ledger (`MC-RUST-001` Stage R0)

> **Status:** Frozen Stage R0 Audit (11 December 2026)
>
> **MovementCore audited commits:** `6574351cf0ec3141033661a9eed0b278aa8aad83` (`main`, identical tree to `ed8e5d7dc645994e027c53ffe6838c24d21d8cac`) and `8156b5669209222f706082f20a58c544d4742414` (`develop`, `0.2.0` metadata bump)
>
> **TangoPosture audited commits:** `70006468634051c094df9854d061aaede9e29a30` (`main`, `v0.6.0`) / `93e1223ec4ea657c15b5d90e004ac655a0cef12b` (`develop`, identical tree)
>
> **Scope:** Complete inventory of `movement_core` exports (`128` top-level symbols in `__all__` across `11` active subpackages + `3` deferred scaffold packages) and every `TangoPostureOpenCommunity` consumer import, callback hook, private-state access, and test-coupling point.

---

## 1. MovementCore Public API Inventory

All `128` symbols listed below are re-exported at top-level `movement_core` (`__all__` count = `128`, `CONTRACT_VERSION = "1.0"`, `ENVELOPE_SCHEMA_VERSION = "1.0"`; `1` top-level metadata export + `127` subpackage exports across `11` active subpackages).

### 1.0 Top-Level Package Metadata (`1` export, target stages `R1` / `R8`)

| Symbol | Value / Type | Contract & Release Consistency | Target Stage | Fixture Coverage |
|---|---|---|---|---|
| `__version__` | `str = "0.2.0"` (`src/movement_core/__init__.py:138`, `__all__:227`) | Must match `pyproject.toml` `[project].version`, Cargo workspace version, `importlib.metadata.version("movement-core")`, and `.github/workflows/release.yml` git tag `v<version>` | `R1` / `R8` | `test_contracts.py:25`, `test_movement_core_integration.py:33, 55-56` |

### 1.1 `movement_core.contracts` (`44` exports, target stage `R2`)

| Symbol | Kind / Signature Summary | Error / Validation Contract | Ownership & Status | Fixture Coverage |
|---|---|---|---|---|
| `CONTRACT_VERSION` | `str = "1.0"` | Exact string constant | Core immutable | `test_contracts.py` |
| `ENVELOPE_SCHEMA_VERSION` | `str = "1.0"` | Exact string constant | Core immutable | `test_wire_contracts.py` |
| `SUPPORTED_SCHEMA_VERSIONS` | `frozenset[str]` | Allowed wire schema strings (`{"1.0"}`) | Core immutable | `test_wire_contracts.py` |
| `VALID_POSE_ORIGINS` | `frozenset[str]` (`{"detected", "crop_detected", "propagated", "display_interpolated"}`) | Exact identity / membership | Core immutable | `test_contracts.py` |
| `VALID_COORDINATE_SYSTEMS` | `frozenset[str]` (`{"image_normalized", "image_pixels", "world_person_local"}`) | Allowed coordinate systems | Core immutable | `test_wire_contracts.py` |
| `VALID_IDENTITY_STATES` | `frozenset[str]` | 8 states (`legacy_unknown`, `tentative`, `confirmed`, `occluded`, `ambiguous`, `lost`, `reacquired`, `terminated`) | Core immutable | `test_wire_contracts.py` |
| `VALID_EXTERNAL_TRACK_ID_POLICIES` | `frozenset[str]` | Allowed external tracking policies | Core immutable | `test_wire_contracts.py` |
| `VISUAL_EVIDENCE_METHODS` | `frozenset[str]` | Allowed methods for `visually_verified=True` | Core immutable | `test_wire_contracts.py` |
| `LANDMARK_PROFILE_COMPAT_19` | `tuple[str, ...]` | 19-point legacy schema profile | Core immutable | `test_wire_contracts.py` |
| `LANDMARK_PROFILE_MEDIAPIPE_33` | `tuple[str, ...]` | 33-point BlazePose superset profile | Core immutable | `test_wire_contracts.py` |
| `PoseOrigin` | `Literal[...]` type alias | Static typing + runtime `VALID_POSE_ORIGINS` | Core typing | `test_contracts.py` |
| `CoordinateSystem` | `Literal[...]` type alias | Static typing | Core typing | `test_wire_contracts.py` |
| `IdentityState` | `Literal[...]` type alias | Static typing | Core typing | `test_wire_contracts.py` |
| `ExternalTrackIdPolicy` | `Literal[...]` type alias | Static typing | Core typing | `test_wire_contracts.py` |
| `ContractValidationError` | Exception subclass (`ValueError`) | Raised on malformed/nonfinite/strict-mode DTO failures | Core exception | `test_wire_contracts.py` |
| `Landmark` | Frozen dataclass `(x, y, visibility=None, presence=None, z=None, origin="detected")` | Preserves fields/defaults/equality/replace | Owned value DTO | `test_contracts.py` |
| `FrameObservation` | Dataclass `(timestamp, width, height, poses, world_poses=[], pose_origins=[])` + `pose_origin_at(idx)` | Legacy continuous-seconds container | Owned value DTO | `test_contracts.py` |
| `QualityResult` | Frozen dataclass `(valid, reason="", view_width=None)` | Validity & reason metadata | Owned value DTO | `test_contracts.py` |
| `IdentityRecord` | Frozen dataclass (`status="legacy_unknown"`, `track_namespace=None`, `association_score=None`, `association_margin=None`, `method="legacy_unverified"`, `occluded=False`, `gap_seconds=None`, `reset_reason=None`, `algorithm_version=None`, `visually_verified=False`) | Identity verification invariants | Owned value DTO | `test_wire_contracts.py` |
| `ManualAnchor` | Frozen dataclass `(timestamp_ms, track_id, label, anchor_id=None, source="user")` | Rejects negative `timestamp_ms`, empty fields, contradictions | Owned value DTO | `test_wire_contracts.py` |
| `ObservationSource` | Frozen dataclass `(provider, model_version, landmark_schema, width, height, model_hash=None, orientation_degrees=0, mirrored=False, pixel_aspect_ratio=1.0)` | Rejects non-positive dims/aspect ratio or invalid orientation | Owned value DTO | `test_wire_contracts.py` |
| `ProviderCapabilities` | Frozen dataclass `(provider, model_version, landmark_schema, supported_landmarks, coordinate_systems=("image_normalized",), supports_world_landmarks=False, supports_multi_person=True)` + `supports_landmarks(...)` | Schema capability declarations | Owned value DTO | `test_wire_contracts.py` |
| `PersonObservation` | Frozen dataclass `(landmarks, track_id=None, detection_id=None, identity=..., pose_origin="detected", world_landmarks=None)` | Requires valid landmarks and `visually_verified` rules | Owned value DTO | `test_wire_contracts.py` |
| `ObservationEnvelope` | Frozen dataclass `(session_id, timestamp_ms, source, coordinate_system="image_normalized", persons=(), unassigned_detections=(), schema_version="1.0", calibration_ref=None, metadata={})` | Unique non-null `track_id`, namespace required, finite JSON metadata | Owned value DTO | `test_wire_contracts.py`, `stage2_wire_golden.json` |
| `ObservationSequence` | Frozen dataclass `(session_id, source, observations, schema_version="1.0", tracking_policy="validate_and_preserve", capabilities=None, anchors=())` | Monotonic non-decreasing `timestamp_ms`, session match, anchor checks | Owned value DTO | `test_wire_contracts.py`, `stage2_wire_golden.json` |
| `normalize_pose_origin` | `(value, default="detected") -> PoseOrigin` | Pure normalizer | Stateless helper | `test_contracts.py` |
| `infer_pose_origin` | `(pose, default="detected") -> PoseOrigin` | Priority `propagated > crop_detected > detected > display_interpolated` | Stateless helper | `test_contracts.py` |
| `tag_pose_origin` | `(pose, origin) -> dict[str, Landmark]` | Returns new dict with updated `origin` | Stateless helper | `test_contracts.py` |
| `seconds_to_timestamp_ms` | `(seconds: float) -> int` | Finite `>= 0` validation (`ContractValidationError` on invalid) | Stateless helper | `test_wire_contracts.py` |
| `timestamp_ms_to_seconds` | `(timestamp_ms: int) -> float` | Int `>= 0` validation | Stateless helper | `test_wire_contracts.py` |
| `validate_observation_envelope` | `(env) -> ObservationEnvelope` | `ContractValidationError` | Validator | `test_wire_contracts.py` |
| `validate_observation_sequence` | `(seq) -> ObservationSequence` | `ContractValidationError` | Validator | `test_wire_contracts.py` |
| `observation_from_dict` / `observation_from_json` | `(data/payload, *, strict=True) -> ObservationEnvelope` | Rejects `NaN`/`Inf`, raw `bytes`, numeric `schema_version`, unknown keys when `strict=True` | Deserializer | `test_wire_contracts.py` |
| `observation_to_dict` / `observation_to_json` | `(env) -> dict / str` | Finite JSON output (`allow_nan=False`) | Serializer | `test_wire_contracts.py` |
| `sequence_from_dict` / `sequence_from_json` | `(data/payload, *, strict=True) -> ObservationSequence` | Strict/lenient validation + finite JSON | Deserializer | `test_wire_contracts.py` |
| `sequence_to_dict` / `sequence_to_json` | `(seq) -> dict / str` | Finite JSON output | Serializer | `test_wire_contracts.py` |
| `frame_observation_to_envelope` | `(obs, *, session_id="legacy", ...) -> ObservationEnvelope` | Preserves poses, marks `legacy_unknown` / `visually_verified=False` | Adapter | `test_wire_contracts.py` |
| `envelope_to_frame_observation` | `(env) -> FrameObservation` | Rejects `world_person_local`, non-zero orientation, mirrored, non-1.0 aspect | Adapter | `test_wire_contracts.py` |
| `ingest_observation` | `(payload, *, session_id="legacy", strict=True) -> ObservationEnvelope` | Accepts envelope, `FrameObservation`, `Mapping`, JSON `str` | Ingestion entrypoint | `test_wire_contracts.py` |
| `ingest_sequence` | `(payload, *, session_id="legacy", source=None, tracking_policy="validate_and_preserve", strict=True) -> ObservationSequence` | Accepts sequence, list, `Mapping`, JSON `str` | Ingestion entrypoint | `test_wire_contracts.py` |

### 1.2 `movement_core.quality` (`1` export, target stage `R2`)

| Symbol | Signature | Error / Boundary Contract | Target Stage | Fixture Coverage |
|---|---|---|---|---|
| `reliable` | `(p: Landmark \| None, confidence: float) -> bool` | Rejects `None`, nonfinite `x`/`y`/`visibility`/`presence`, out-of-range `[0, 1]`, or `< confidence`; missing visibility/presence is `False` (never `0.0`) | `R2` | `test_quality.py`, `slice1_golden.json` |

### 1.3 `movement_core.geometry` (`4` exports, target stage `R2`)

| Symbol | Signature | Error / Boundary Contract | Target Stage | Fixture Coverage |
|---|---|---|---|---|
| `pixel` | `(p: Landmark, width: int, height: int) -> np.ndarray` | `[x * width, -y * height]` (`float64` y-up) | `R2` | `test_geometry.py`, `slice1_golden.json` |
| `wrapped` | `(angle: float) -> float` | Wraps degrees into `[-180.0, 180.0)` | `R2` | `test_geometry.py`, `slice1_golden.json` |
| `calculate` | `(ear, shoulder, hip, facing: str) -> dict[str, float]` | Keys `head_forward`, `head_inclination`, `trunk_inclination`; `ValueError` on nonfinite or degenerate segments (`<= 0`) | `R2` | `test_geometry.py`, `slice1_golden.json` |
| `torso_axis_alignment` | `(pose, width, height, confidence=0.5) -> tuple[float, Landmark, Landmark] \| None` | Uses `(width - 1, height - 1)`; returns `None` if dims `<= 1`, unreliable landmarks, or torso `< 1.0` px | `R2` | `test_geometry.py`, `slice1_golden.json` |

### 1.4 `movement_core.tracking` (`15` exports, target stage `R3`)

| Symbol | Kind / Signature Summary | Contract & Bounds | Target Stage | Fixture Coverage |
|---|---|---|---|---|
| `CORE_LANDMARKS` | `tuple[str, ...]` | Landmark list used in candidate extraction | `R3` | `test_tracking.py` |
| `TrackingConfig` | Frozen dataclass (`17` fields including `max_tracks=2`, `max_history_frames=4096`, `allow_unanchored_post_cut_rebind=False`) | Configuration & history bounds | `R3` | `test_tracking.py` |
| `TrackAnchor` | Frozen dataclass `(slot, timestamp, frame_index=None, hip_xy=None, pose_index=None)` | Explicit cut/reacquisition anchor | `R3` | `test_tracking.py` |
| `TrackCandidate` | Frozen dataclass (`detection_index`, `detection_id`, `landmarks`, `world_landmarks`, `hip_norm`, `hip_px`, `shoulder_px`, `torso_length_px`, `hip_eligible`, `torso_eligible`, `head_eligible`, `bbox`, `confidence`, `pose_origin="detected"`) | Pre-association candidate record | `R3` | `test_tracking.py` |
| `TrackedObservation` | Frozen dataclass (`track_id`, `slot`, `detection_index`, `detection_id`, `candidate`, `identity`, `innovation=None`, `margin=None`) | Assigned track record | `R3` | `test_tracking.py` |
| `AssignmentTrace` | Frozen dataclass (`frame_index`, `timestamp`, `candidate_ids`, `candidate_costs`, `chosen_assignments`, `unassigned_detection_ids`, `margin`, `shot_cut`, `identity_break`, `rejection_reasons`) | Per-frame decision trace | `R3` | `test_tracking.py` |
| `TrackedFrame` | Frozen dataclass + `to_observation_envelope(...)` | Frame output with Stage 2 envelope serializer | `R3` | `test_tracking.py` |
| `TrackingResult` | Frozen dataclass (`session_id`, `frames`, `diagnostics`, `traces`, `terminated_track_ids`) | Bounded/sequence result | `R3` | `test_tracking.py` |
| `SessionTracker` | Class `(session_id, config=None, *, anchors=())`; methods `process_frame`, `update`, `add_anchors`, `reset`, `result` | Session-isolated IDs (`t001`, ...), no ID recycling, ambiguous margin check, shot-cut resets, `ValueError` on conflicting anchors | `R3` | `test_tracking.py` |
| `canonical_xy` | `(x, y, width, height) -> tuple[float, float]` | Aspect-preserving canonical coords | `R3` | `test_tracking.py` |
| `extract_pose_candidate` | `(detection_index, landmarks, width, height, *, ...)` | Single candidate feature extraction | `R3` | `test_tracking.py` |
| `are_near_duplicate_candidates` | `(a, b, width, height, confidence, max_dist_tl=0.18) -> bool` | Duplicate suppression geometry check | `R3` | `test_tracking.py` |
| `filter_and_deduplicate_candidates` | `(candidates, width, height, *, ...) -> list[TrackCandidate]` | Region filtering + duplicate suppression | `R3` | `test_tracking.py` |
| `filter_and_deduplicate_poses` | `(obs, *, ...) -> list[TrackCandidate]` | Convenience wrapper on `FrameObservation` | `R3` | `test_tracking.py` |
| `track_sequence` | `(observations, *, session_id="tracking-session", config=None, anchors=(), analysis_region=None, preextracted_candidates=None) -> TrackingResult` | Batch deterministic tracking | `R3` | `test_tracking.py` |

### 1.5 `movement_core.pose` (`18` exports, stays Python optional adapter; Rust boundary in `R6`)

- **Constants:** `COMPAT_19_SKELETON_CONNECTIONS`, `MEDIAPIPE_COMPAT_19_INDICES`, `MEDIAPIPE_FULL_33_INDICES`, `MEDIAPIPE_MODEL_MANIFEST`, `SUPPORTED_POSE_PROVIDERS`, `VALID_MODEL_VARIANTS`
- **Typing aliases:** `ColorFormat`, `Delegate`, `LandmarkProfileName`, `ModelVariant`, `RunningMode`
- **Classes & Errors:** `MissingOptionalDependencyError` (`ImportError` subclass), `PoseProvider` (`Protocol`), `PoseProviderConfig` (dataclass), `MediaPipePoseProvider` (lazy MediaPipe Tasks runner; exposes `.mp` and `.detector`)
- **Functions:** `create_pose_provider`, `list_pose_providers`, `verify_model_file`
- **Test coverage:** `test_pose_provider.py` (`7` tests), `test_library_only.py` (`5` tests)

### 1.6 `movement_core.vision` (`7` exports, protocol/value types in `R6` / deferred models)

- **Protocols:** `PersonDetector`, `PersonSegmenter`, `AppearanceExtractor`
- **DTOs:** `BoundingBox`, `PersonDetection`, `PersonMask`, `AppearanceDescriptor` (`np.ndarray` buffers)

### 1.7 `movement_core.metrics` (`14` exports) and `movement_core.plugins` (`2` exports, target stage `R4`)

| Symbol | Kind / Signature Summary | Error / Execution Contract | Target Stage | Fixture Coverage |
|---|---|---|---|---|
| `BUILTIN_METRIC_IDS` | `tuple[str, ...]` | `("head_forward", "head_inclination", "trunk_inclination", "torso_axis_tilt", "knee_flexion")` + shared `"sagittal_posture_bundle"` intermediate | `R4` | `test_metric_registry.py` |
| `MetricValidityPolicy` | Frozen dataclass `(confidence=0.5, allow_propagated=False, min_torso_pixels=0.0)` | Pre-execution validity gates | `R4` | `test_metric_registry.py` |
| `MetricDefinition` | Frozen dataclass (`metric_id`, `version`, `unit`, `coordinate_system`, `required_landmark_sets`, `dependencies`, `intermediate`, `description`, `validity_policy`) | Immutable metric node metadata | `R4` | `test_metric_registry.py` |
| `MetricEvaluationContext` | Frozen dataclass (`pose`, `width`, `height`, `facing`, `confidence`, `pose_origin`, `world_pose`, `coordinate_system`, `params`, `selected_landmark_set`) | Immutable execution input; `params` may hold opaque host Python objects | `R4` | `test_metric_registry.py` |
| `MetricValue` | Frozen dataclass (`metric_id`, `version`, `unit`, `value`, `quality`, `landmark_set_used`, `pose_origin`) | `value=None` on invalid `QualityResult` | `R4` | `test_metric_registry.py` |
| `MetricExecutionConfig` | Frozen dataclass (`requested_metrics`, `confidence=0.5`, `facing="right"`, `allow_propagated=False`, `include_intermediates=False`) | Execution request config | `R4` | `test_metric_registry.py` |
| `MetricExecutionPlan` | Frozen dataclass (`requested_metrics`, `execution_order`, `required_intermediates`) | Pre-resolved DAG plan | `R4` | `test_metric_registry.py` |
| `MetricExecutionResult` | Frozen dataclass (`plan`, `results`, `execution_counts`) | Exact callback invocation counters (`0` when gated before execution) | `R4` | `test_metric_registry.py` |
| `MetricRegistryError` / `UnknownMetricError` / `MetricDependencyCycleError` | Typed error hierarchy | Raised on missing metric IDs, dependency cycles, or duplicate registrations | `R4` | `test_metric_registry.py` |
| `MetricComputeFn` / `MetricRegistry` / `create_default_registry` | Callable protocol, DAG scheduler (`register`, `resolve_plan`, `execute`, `evaluate_envelope`), built-in factory | Topological order, requested-only execution, shared intermediate single run | `R4` | `test_metric_registry.py` |
| `MetricPlugin` / `apply_metric_plugins` | Protocol `(plugin_id, version, register_metrics)` + helper returning registered IDs | Trusted local registration into session-owned `MetricRegistry` | `R4` | `test_metric_registry.py` |

### 1.8 `movement_core.calibration` (`8` exports, target stage `R5`)

| Symbol | Kind / Signature Summary | Error / Boundary Contract | Target Stage | Fixture Coverage |
|---|---|---|---|---|
| `TimeInterval` | Frozen dataclass `(start: float, end: float)` | Finite ordered `[start, end]` (`ValueError`) | `R5` | `test_calibration.py` |
| `BaselineConfig` | Frozen dataclass (`window_duration_seconds=3.0`, `min_valid_duration_seconds=2.0`, `min_samples=10`, `max_gap_seconds=0.5`, `max_mad=None`, `angular=False`) | Coverage & stability thresholds | `R5` | `test_calibration.py` |
| `BaselineEstimate` | Frozen dataclass `(metric_id, baseline, mad, valid_duration, valid_coverage, sample_count, angular)` | Circular anchor-unwrapped median & MAD when `angular=True` | `R5` | `test_calibration.py` |
| `IntervalSummary` | Frozen dataclass (`median`, `lower_quantile`, `upper_quantile`, `lower`, `upper`, `valid_duration`, `selected_duration`, `sample_count`, `inside_fraction`, `minimum_time`, `maximum_time`) | Linear quantile interpolation & bounds inside fraction | `R5` | `test_calibration.py` |
| `RepeatabilityResult` | Frozen dataclass (`passed`, `reason`, `medians=()`, `noise=None`) | 4-hold repeatability check | `R5` | `test_calibration.py` |
| `estimate_baseline` / `summarize_intervals` / `check_repeatability` | Functions accepting `Sequence[tuple[float, float \| None]]` | Strict timestamp monotonicity; `ValueError` on rejections | `R5` | `test_calibration.py` |

### 1.9 `movement_core.temporal` (`10` exports, target stage `R5`)

| Symbol | Kind / Signature Summary | Contract & Bounds | Target Stage | Fixture Coverage |
|---|---|---|---|---|
| `TemporalState` / `TemporalSemantics` | `Literal["WITHIN_REFERENCE", "PENDING", "DEVIATION", "UNKNOWN"]` / `Literal["causal", "batch_bidirectional"]` | Explicit causal vs offline batch semantics | `R5` | `test_temporal.py` |
| `TemporalConfig` | Frozen dataclass (`smoothing_seconds=0.25`, `max_gap_seconds=0.5`, `entry_duration_seconds=0.7`, `clear_duration_seconds=0.5`, `max_events=1000`) | Mandatory bounded `max_events >= 1` | `R5` | `test_temporal.py` |
| `TemporalThreshold` / `TemporalEvent` / `TemporalSample` | Frozen dataclasses | Exact onset/confirm/peak/end hysteresis & signed zero/negative deltas | `R5` | `test_temporal.py` |
| `exponential_smooth_step` | `(prev, raw, dt, smoothing_seconds, *, angular=False) -> float` | Exact alpha & `wrapped()` angular diff | `R5` | `test_temporal.py` |
| `smooth_series_causal` / `smooth_series_batch` | `(samples, *, smoothing_seconds=0.25, max_gap_seconds=0.5, angular=False) -> list[float \| None]` | Contiguous gap segmentation; batch bidirectional forward-then-backward | `R5` | `test_temporal.py` |
| `TemporalEvaluator` | Stateful class (`metric_id`, `baseline`, `config`, `threshold`, `bounds`, `angular`, `signed_positive_only`); methods `update`, `close`, `reset`; properties `events`, `active_event`, `smoothed`, `last_timestamp` | Bounded event deque, gap reset (`tracking_lost`), close reason (`session_ended`/`paused`/custom) | `R5` | `test_temporal.py` |

### 1.10 `movement_core.pipelines` (`4` exports, target stage `R6`)

| Symbol | Kind / Signature Summary | Contract & Bounds | Target Stage | Fixture Coverage |
|---|---|---|---|---|
| `PipelineConfig` | Frozen dataclass (`session_id`, `metric_config`, `tracking_config`, `tracking_policy`, `temporal_configs`, `temporal_thresholds`, `temporal_bounds`, `temporal_baselines`, `angular_metrics`, `signed_positive_metrics`, `max_history=256`, `max_track_evaluators=32`, `owns_provider=False`) | Session bounds & execution configuration | `R6` | `test_pipelines.py` |
| `TrackAnalysisResult` / `FrameAnalysisResult` | Frozen dataclasses | Typed per-frame & per-track analysis snapshot | `R6` | `test_pipelines.py` |
| `AnalysisSession` | Stateful session (`config`, `registry`, `provider`, `anchors`); methods `process_frame`, `process_observation`, `process_sequence`, `add_anchors`, `events`, `cancel`, `reset`, `close`, `__enter__`/`__exit__`; properties `config`, `registry`, `history`, `active_tracks`, `closed`, `cancelled` | Convergence of raw-frame and external-observation paths; LRU evaluator cap; bounded history; cancellation; idempotent close | `R6` | `test_pipelines.py`, `examples/session_pipeline_example.py` |

---

## 2. TangoPosture Consumer Import & Call-Graph Ledger

Every production and test reference to `movement_core` or `movement-core` inside `TangoPostureOpenCommunity` (`ed8e5d7dc645994e027c53ffe6838c24d21d8cac` pin in `pyproject.toml:12`):

| Community File | Lines | Imported / Used `movement_core` Symbols | Call Flow & Consumers | Coupling Class | Required Native / Cutover Action (`R4`–`R7`) |
|---|---|---|---|---|---|
| `pyproject.toml` | `12` | `movement-core[mediapipe] @ git+...ed8e5d7` | Direct Git dependency | Packaging | Pin immutable release wheel candidate + digest (`R7`) |
| `scripts/TangoPosture.spec` | `12` | `copy_metadata("movement-core")` + notices collection | PyInstaller spec for Windows/macOS/Linux bundles | Packaging | Verify PyInstaller hooks/binaries collect `movement_core._native` `.pyd`/`.so` (`R1`/`R7`) |
| `src/tango_posture/app.py` | `87` | `importlib.metadata.version("movement-core")` | `runtime_versions()` stored in session/archive metadata | Metadata | Preserve `movement-core` distribution metadata version (`0.2.0` -> `0.x`) |
| `src/tango_posture/domain.py` | `7–17` | `CONTRACT_VERSION`, `VALID_POSE_ORIGINS`, `FrameObservation`, `Landmark`, `PoseOrigin`, `QualityResult`, `infer_pose_origin`, `normalize_pose_origin`, `tag_pose_origin` | Core DTOs re-exported to UI, storage, engines, references | Public Facade | Keep identical dataclass constructors/attributes & re-exports (`R2`/`R7`) |
| `src/tango_posture/quality.py` | `3` | `reliable` | Re-exported for `geometry.py`, `metrics.py`, `couple/tracking.py` | Public Facade | Preserve exact `reliable` semantics (`R2`) |
| `src/tango_posture/geometry.py` | `5–10` | `calculate`, `pixel`, `torso_axis_alignment`, `wrapped` | Re-exported alongside Tango geometry (`head_horizontal_alignment`, `shoulder_tension_alignment`, `axis_curve_alignment`, `knee_bend_alignment`) | Public Facade | Route generic functions to Rust while retaining `np.ndarray` return shapes for Community `metrics.py`/`overlay.py` (`R2`) |
| `src/tango_posture/pose/constants.py` | `5–8` | `COMPAT_19_SKELETON_CONNECTIONS`, `MEDIAPIPE_COMPAT_19_INDICES` | Populates `NAMES` and `CONNECTIONS` for overlays and landmark lookup | Public Constant | Preserve exact constant values in Python facade (`R2`/`R6`) |
| `src/tango_posture/pose/mediapipe_backend.py` | `8, 18–47` | `MediaPipePoseProvider`, `PoseProviderConfig` | Wraps `MediaPipeEstimator` (`desktop.py`, `movement.py`, `pose/recovery.py`, `references/pipeline.py`); exposes `self.mp` and `self.detector` from `self._provider` | Optional Provider + Raw Attr Exposure | Keep `MediaPipePoseProvider` in Python adapter; **audit finding:** only `pose/mediapipe_backend.py:32-33` and `test_stage4_provider_integration.py:114` read `.mp`/`.detector` (`R6`) |
| `src/tango_posture/calibration/baseline.py` | `8, 84–96` | `BaselineConfig`, `estimate_baseline` | Called by `calibrate()` during user calibration and reference range checks | Public Function | Route `estimate_baseline` to Rust (`R5`) |
| `src/tango_posture/calibration/statistics.py` | `9, 44–54, 79` | `TimeInterval`, `check_repeatability`, `summarize_intervals` | Called by `summarize_examples()` and `repeat_check()` for approved-range wizard | Public Function | Route `summarize_intervals` and `check_repeatability` to Rust (`R5`) |
| `src/tango_posture/temporal.py` | `7, 38–159` | `TemporalConfig`, `TemporalEvaluator`, `TemporalThreshold` | `Evaluator` wraps `_core = TemporalEvaluator(...)`, mirrors `.smoothed`, `.event`, `.events`, `.pending`, `.clearing`, `.pending_peak`, `.last_valid` for `app.py`, `calibration/couple.py`, `desktop_qt/analytics/data.py`, `references/coach.py` | Public Stateful Wrapper | Delegate `TemporalEvaluator` cleanly to Rust without duplicating temporal math in Python (`R5`/`R7`) |
| `src/tango_posture/couple/tracking.py` | `10–23, 113–141, 160+` | `CORE_LANDMARKS`, `TrackAnchor`, `TrackCandidate`, `TrackingConfig`, `canonical_xy`, `track_sequence`, `extract_pose_candidate`, `filter_and_deduplicate_poses` | Used by `couple/classification.py`, `couple/measurements.py`, `engines/couple.py` (`_pose_torso_mid_norm`, `_translate_pose`), `engines/solo.py`, `references/pipeline.py` | Public Function + Stateful Tracker | Route candidate extraction, dedup, and `track_sequence` to Rust (`R3`) |
| `src/tango_posture/session.py` | `9–10, 16–20, 82–90, 120–125, 181–200, 254, 276` | `FrameAnalysisResult`, `Landmark`, via `TangoAnalysisSession` & `create_tango_analysis_session` | Used by `app.py` and `engines/solo.py`; injects opaque Python objects `params={"community_observation": ..., "community_quality": ..., "side": ...}` on every frame; calls `process_continuous_observation`, `pause("paused")`, `close()`, `events()` | Consumer Orchestrator + Callback Params | Preserve exact `Session` / `_UnifiedEvaluatorMirror` / SQLite / export behaviour across `R6`–`R7` |
| `src/tango_posture/core_plugin.py` | `12–38, 130–707` | `24` top-level exports (`BUILTIN_METRIC_IDS`, `AnalysisSession`, `FrameAnalysisResult`, `IdentityRecord`, `MetricDefinition`, `MetricEvaluationContext`, `MetricExecutionConfig`, `MetricPlugin`, `MetricRegistry`, `MetricValidityPolicy`, `MetricValue`, `PipelineConfig`, `QualityResult`, `TemporalConfig`, `TemporalEvent`, `TemporalSample`, `TemporalThreshold`, `TrackAnalysisResult`, `TrackAnchor`, `TrackingConfig`, `apply_metric_plugins`, `create_default_registry`, `infer_pose_origin`, `ingest_observation`) + `PoseProvider` (`movement_core.pose.protocols`) + **subclassing `AnalysisSession`** | Defines `TangoPostureMetricPlugin` (`5` domain metrics), `_register_community_observation_fallbacks`, `TangoAnalysisSession`, `create_tango_registry`, `create_tango_analysis_session` | **Plugin Callback + Private-State Subclass** | **CRITICAL:** Replace `TangoAnalysisSession(AnalysisSession)` subclass & private-field access with composition over public Rust lifecycle APIs (`R4`, `R6`, `R7`) |

### 2.1 Private-State Coupling Inventory (`TangoAnalysisSession` in `TangoPosture:src/tango_posture/core_plugin.py`)

`TangoAnalysisSession` currently subclasses Python `AnalysisSession` and directly reads/writes **12 private internals**:

| Line(s) | Private Symbol Accessed | Purpose in `TangoAnalysisSession` | Required Public Native API in Rust `AnalysisSession` (`R6`) |
|---|---|---|---|
| `339` | `self._archived_events` | Collect archived keyed events for current segment | Public `events_with_metadata()` or built-in segment-aware `pause()` + `events(track_id=..., track_namespace=...)` |
| `341, 395, 489` | `self._evaluators` | Iterate evaluator maps to inspect `active_event`s and feed `None` to unobserved keys | Built-in `pause(reason)` closes open events with `reason` natively inside Rust |
| `512` | `self._ensure_evaluators(eval_key)` | Lazily instantiate per-key `TemporalEvaluator` map inside continuous-time loop | Native `process_continuous_observation(...)` implemented in Rust |
| `400, 479, 543` | `self._last_timestamp` | Monotonic check before/across pause and continuous-float updates | Public read property `last_timestamp` + native monotonicity across `pause()` / `process_continuous_observation()` |
| `406–407` | `self._provider = None` (save/restore) | Prevent `super().close()` from closing borrowed/owned `PoseProvider` during `pause()` | Native `pause(reason)` preserves provider without tearing down and reinstantiating `AnalysisSession` |
| `430` | `self._initial_anchors` | Re-pass anchors when reconstructuring `super().__init__()` in `pause()` | Native `pause(reason)` resets filter/tracker transient state while keeping initial anchors & config intact |
| `456` | `self._closed` | Reject calls after `close()` (public `self.closed` already exists) | Use public `.closed` (`AnalysisSession.closed`) |
| `467` | `self._cancelled` | Early return cancelled `FrameAnalysisResult` (public `self.cancelled` exists) | Use public `.cancelled` (`AnalysisSession.cancelled`) |
| `470, 546, 555` | `self._frame_index` | Populate and increment `frame_index` in `process_continuous_observation()` | Native `process_continuous_observation()` owns `frame_index` |
| `499–500` | `self._registry`, `self._plan` | Execute metric DAG directly in `process_continuous_observation()` | Native `process_continuous_observation()` uses Rust session's `registry` and precomputed `plan` |
| `556` | `self._history.append(frame_result)` | Push continuous-time `FrameAnalysisResult` into bounded deque | Native `process_continuous_observation()` appends directly to bounded Rust `history` |
| `409, 426–431` | Re-invoking `super().close()` + `super().__init__()` in `pause()` | Workaround to reset temporal evaluators cleanly while keeping `_prior_history`/`_prior_events`/`_segment_index` | First-class native `AnalysisSession.pause(reason="paused")` + `events()` segment & cap handling in `R6` |

### 2.2 Plugin Callback & Opaque-Params Contract (`TangoPostureMetricPlugin` + `_register_community_observation_fallbacks`)

- **Registered custom metric IDs (`TANGO_PLUGIN_METRICS`):** `tango_head_pitch`, `tango_shoulder_clearance`, `tango_hip_offset`, `tango_knee_flexion`, `tango_torso_axis_tilt` (all `allow_propagated=False`, `confidence=cfg.confidence`).
- **Pre-qualified override hook:** Both `TangoPostureMetricPlugin` metrics (`core_plugin.py:211-267`) and `_register_community_observation_fallbacks` (`core_plugin.py:275-310`, overwriting `head_forward`, `head_inclination`, `trunk_inclination` when `allow_community_observation=True`) inspect:
  - `ctx.params.get("community_observation")` (`MetricObservation` instance — Python-only domain object)
  - `ctx.params.get("community_quality")` (per-metric `dict[str, QualityResult]` from `Session._effective_qualities`)
  - `ctx.params.get("side", default_side)`
- **R4/R6 Rust Bridge Constraints:**
  1. `ctx.params` crossing `AnalysisSession.process_observation(..., params=...)` / `process_continuous_observation(..., params=...)` MUST support opaque Python mapping values scoped strictly to the active call (never serialized to portable wire JSON or stored beyond the frame call).
  2. When Rust invokes a Python metric callback, **zero Rust locks may be held** while holding the GIL, **reentrant calls on the same `AnalysisSession` / `MetricRegistry` MUST raise an explicit error** (busy guard), and `MetricRegistry.execute` MUST validate the returned `MetricValue` strictly before recording it in `MetricExecutionResult`.
  3. Built-in `head_forward`, `head_inclination`, `trunk_inclination` in `TangoPosture` when `allow_community_observation=False` must execute in **Rust natively** with zero Python plugin overhead unless overwritten by an explicit plugin.

### 2.3 Consumer Test-Coupling Points in `TangoPostureOpenCommunity`

| File & Line(s) | Coupling Found | Impact on Rust Migration |
|---|---|---|
| `tests/integration/test_movement_core_integration.py:33, 56` | Hardcodes `assert movement_core.__version__ == "0.1.0"` and `assert versions["movement-core"] == "0.1.0"` | Already out-of-date relative to `MovementCore` `0.2.0`; `R7` must update to match pinned native version or check dynamic metadata/contract |
| `tests/integration/test_movement_core_integration.py:36–50` | Asserts Python object identity (`is`): e.g., `assert domain.Landmark is movement_core.Landmark`, `assert geometry.calculate is movement_core.calculate`, `assert quality.reliable is movement_core.reliable` | Compatible if `tango_posture.{domain,quality,geometry}` re-export the exact PyO3 / Python facade objects from `movement_core` |
| `tests/integration/test_movement_core_integration.py:60–73, 129–135` | Asserts `movement-core` metadata has zero `entry_points`, sole base requirement starting with `numpy`, no `__main__.py`, and no `mediapipe`/`cv2`/`pyside6`/`pydantic`/`torch` | Must be respected by `maturin` wheel metadata (`pyproject.toml` in `R1`–`R8`) |
| `tests/integration/test_stage3_tracking_integration.py:7, 44–66` | Imports `movement_core.tracking as mc_tracking`; asserts `CORE_LANDMARKS is mc_tracking.CORE_LANDMARKS`, `canonical_xy is mc_tracking.canonical_xy`, and spies on `tango_posture.couple.tracking.track_sequence` | Requires `movement_core.tracking` facade re-exports to match `is` identity cleanly (`R3`/`R7`) |
| `tests/integration/test_stage4_provider_integration.py:10, 84–87, 99–114` | Imports `movement_core.pose as mc_pose`; checks `MEDIAPIPE_COMPAT_19_INDICES` / `COMPAT_19_SKELETON_CONNECTIONS` parity, monkeypatches `MediaPipePoseProvider`, and asserts `est.detector is fake_mp._detector_instance` | Must preserve `.mp` and `.detector` pass-through attributes and Python provider construction on `MediaPipePoseProvider` and `MediaPipeEstimator` (`R6`) |
| `tests/integration/test_stage9b_community_cutover.py:300–303` | Scans `Path(inspect.getfile(movement_core)).parent` `.py` files asserting `"tango_posture" not in text` | Compatible with `python/movement_core/` facade layout; verify `inspect.getfile(movement_core)` resolves to installed wheel `site-packages/movement_core/__init__.py` |
