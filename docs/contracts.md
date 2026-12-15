# MovementCore Data Contracts & Semantics (`0.3.0`)

`CONTRACT_VERSION = "1.0"` | `engine_backend = "rust"`

## 1. Versioning & Compatibility Policy

- Package version follows Semantic Versioning (`0.3.0` across `Cargo.toml`, `pyproject.toml`, and `movement_core.__version__` / `native_version`).
- `CONTRACT_VERSION` identifies the structural contract revision (`"1.0"`). Additive optional fields preserve minor compatibility; breaking field or coordinate-semantic changes require a major contract bump.

## 2. Coordinate Systems & Units

`MovementCore` Slice 1 preserves two explicit pixel-space conventions matching downstream consumers:

1. **Normalized image coordinates (`Landmark.x`, `Landmark.y`):**
   - Image-space normalized coordinates in `[0.0, 1.0]` with top-left origin (`+x` camera-right, `+y` camera-down).
   - Values outside `[0.0, 1.0]` or non-finite values fail `reliable()`.
   - `Landmark.z` is optional depth (`float | None = None`), preserved as `None` when absent.
2. **`pixel(p, width, height)`:**
   - Maps normalized `(p.x, p.y)` into y-up pixel coordinates `np.array([p.x * width, -p.y * height], dtype=float)` (`+x` right, `+y` up).
3. **`calculate(ear, shoulder, hip, facing)`:**
   - Operates on 2D vectors `(x, y)` in y-up pixel space.
   - `facing` must be `"right"` (`+1` along `+x`) or any other value treated as `"left"` (`-1`, preserving exact legacy semantics; callers should pass `"left"` or `"right"`).
   - Returns:
     - `head_forward`: dimensionless ratio (`torso_lengths`), projection of `(ear - shoulder)` onto the facing normal divided by torso length `||shoulder - hip||`.
     - `head_inclination`: `degrees`, `atan2(h · n, h · t)` where `t` is the unit hip-to-shoulder vector and `n` is the facing normal.
     - `trunk_inclination`: `degrees`, `atan2(f * t[0], t[1])`.
   - Raises `ValueError("Nonfinite or degenerate geometry")` if inputs are non-finite or `||shoulder - hip|| <= 0`, and `ValueError("Degenerate shoulder-to-ear segment")` if `||ear - shoulder|| <= 0`.
4. **`torso_axis_alignment(pose, width, height, confidence=0.5)`:**
   - Scales normalized midpoints of `(left_shoulder, right_shoulder)` and `(left_hip, right_hip)` by `(width - 1, height - 1)` to match screen-space overlay rendering.
   - Returns `(tilt_degrees, shoulder_midpoint, hip_midpoint)` where `tilt_degrees` is measured from image-up, positive toward camera-right, or `None` if `width <= 1`, `height <= 1`, any of the four torso landmarks fails `reliable(lm, confidence)`, or projected torso length `< 1.0` pixel.
5. **`wrapped(angle)`:**
   - Normalizes `angle` (degrees) via `(angle + 180) % 360 - 180` into `[-180.0, 180.0)` mathematically (exact integer modulo for `int` inputs; for floats immediately below `-180.0` such as `math.nextafter(-180.0, -math.inf)`, IEEE-754 modulo rounding yields `180.0`).

## 3. Timebase, Multi-Person & Provenance

- **Timebase:** `FrameObservation.timestamp` is a caller-supplied monotonic timestamp in seconds (`float`), alongside integer frame `width` and `height`.
- **Multi-person frames:** `FrameObservation.poses` is a `list[dict[str, Landmark]]` ordered per frame; `world_poses` and `pose_origins` are parallel optional lists defaulting to empty.
- **Landmark IDs:** Named landmark strings in pose mappings (e.g., `"nose"`, `"left_shoulder"`, `"right_shoulder"`, `"left_hip"`, `"right_hip"`).
- **Confidence & visibility:** `reliable(p, confidence)` requires `p is not None`, finite `x, y, visibility, presence`, `0 <= x <= 1`, `0 <= y <= 1`, `confidence <= visibility <= 1`, and `confidence <= presence <= 1`.
- **Epistemic provenance (`PoseOrigin`):**
  - Observed: `"detected"`, `"crop_detected"`
  - Estimated: `"propagated"`, `"display_interpolated"`
  - `infer_pose_origin()` resolves pose-level provenance with priority `propagated > crop_detected > detected > display_interpolated` (falling back to `"detected"` when empty/absent).

## 4. Stage 2 Portable Observation Wire Contracts & Ingestion

Stage 2 introduces language-neutral JSON Schemas ([`schemas/README.md`](../schemas/README.md)) and base-only Python ingestion adapters in `movement_core.contracts`:

- **Schemas:** [`observation_envelope.v1.schema.json`](../schemas/observation_envelope.v1.schema.json) and [`observation_sequence.v1.schema.json`](../schemas/observation_sequence.v1.schema.json) (`ENVELOPE_SCHEMA_VERSION = "1.0"`).
- **Timestamps:** `ObservationEnvelope.timestamp_ms` uses non-negative integer milliseconds (`seconds_to_timestamp_ms()`, `timestamp_ms_to_seconds()`), and `ObservationSequence` requires monotonically non-decreasing `timestamp_ms` and matching `session_id` across frames.
- **Coordinate Systems (`CoordinateSystem`):**
  - `"image_normalized"`: normalized image coordinates with top-left origin (`+x` right, `+y` down); coordinates slightly outside `[0.0, 1.0]` are accepted on wire if finite and gated later by `reliable()`. `envelope_to_frame_observation()` passes through upright (`orientation_degrees=0`), unmirrored (`mirrored=False`), square-pixel (`pixel_aspect_ratio=1.0`) `"image_normalized"` poses directly.
  - `"image_pixels"`: unnormalized pixel coordinates scoped to `source.width` x `source.height` and `pixel_aspect_ratio`. `envelope_to_frame_observation()` converts upright (`orientation_degrees=0`), unmirrored (`mirrored=False`), square-pixel (`pixel_aspect_ratio=1.0`) `"image_pixels"` poses into normalized `[0, 1]` coordinates by dividing by `(width, height)`.
  - `"world_person_local"`: person-relative metric coordinates; **each person has a separate local origin — never subtract coordinates from different persons' `world_landmarks` to compute inter-person distance.** `envelope_to_frame_observation()` explicitly rejects `"world_person_local"`, non-zero `orientation_degrees`, `mirrored=True`, and non-unit `pixel_aspect_ratio` on all image conversions.
- **Profiles & Capabilities (`ProviderCapabilities`):**
  - `LANDMARK_PROFILE_COMPAT_19` (19-point legacy profile) and `LANDMARK_PROFILE_MEDIAPIPE_33` (33-point BlazePose superset).
  - Callers check `capabilities.supports_landmarks(required)` before requesting metrics needing omitted keypoints (e.g. heel metrics on a COCO-17 producer).
- **Persistent Identity & Anchors (`IdentityRecord`, `ManualAnchor`):**
  - `IdentityState`: `"legacy_unknown"`, `"tentative"`, `"confirmed"`, `"occluded"`, `"ambiguous"`, `"lost"`, `"reacquired"`, `"terminated"`.
  - `association_score` is a heuristic matching score unless calibrated, never a calibrated probability.
  - Per-frame non-null `track_id` values must be unique across `persons` and require a non-empty `identity.track_namespace`; `unassigned_detections` must carry `track_id=None`.
  - `visually_verified=True` requires non-null `track_id`, `status in {"confirmed", "reacquired"}`, `occluded=False`, `pose_origin in {"detected", "crop_detected"}`, at least one landmark with `origin in {"detected", "crop_detected"}`, `method in VISUAL_EVIDENCE_METHODS`, and non-null `algorithm_version` and `association_score`; unverified, unassigned, or wholly propagated/interpolated poses must set `visually_verified=False`. `frame_observation_to_envelope()` marks legacy frames `status="legacy_unknown"` and `visually_verified=False`.
  - Contradictory `ManualAnchor` entries at the same `timestamp_ms` are rejected.
- **Unknown-Field Policy & Offline Base Ingestion:**
  - `observation_from_dict/json(..., strict=True)` and `sequence_from_dict/json(..., strict=True)` require string `"schema_version"` (rejecting numeric `1.0` or non-string values) and reject unknown keys; `strict=False` ignores unknown additive fields under `schema_version = "1.0"`, while JSON parsing always rejects non-standard `NaN`/`Infinity` tokens everywhere.
  - `ingest_observation()` and `ingest_sequence()` accept `ObservationEnvelope`/`ObservationSequence`, legacy `FrameObservation`, Python `Mapping`, or strict finite JSON strings with zero vision dependencies.

## 5. Stage 3 Session-Scoped Persistent Identity Tracking (`movement_core.tracking`)

Stage 3 adds `SessionTracker` and `track_sequence` under `movement_core.tracking`:

- **Session isolation & IDs:** Track IDs (`t001`, `t002`, ...) are allocated per `SessionTracker` instance with zero shared global state and monotonic allocation (never recycled). Terminated IDs, traces, diagnostics, and frame history retained by live `SessionTracker` instances are bounded by `TrackingConfig.max_history_frames` (default `4096`; `None` for unbounded batch retention).
- **Safe shot-cut & single-dancer resets:** On frame-gap (including empty cut frames), timestamp reset, or scene-jump cuts, active tracks terminate immediately with `shot_cut=True` and `identity_break=True` unless explicit anchors re-establish all slots on the cut frame. Unanchored post-cut candidates receive `slot=None` (`status="tentative"`, `method="post_cut_unanchored"`, `visually_verified=False`) rather than silently rebinding logical slots `"A"`/`"B"`. Explicit `TrackAnchor` assignments match exact `frame_index` when provided (falling back to timestamp tolerance only when `frame_index is None`), supersede tentative post-cut tracks cleanly, and raise `ValueError` on contradictory resolved targets.
- **Ambiguity & gap checks:** Dual-track 1-to-1 matching checks the margin against the best alternative raw pair cost even when only one feasible pair clears `max_innovation_torso_lengths`, flagging `identity_break=True` (`status="ambiguous"`) and suppressing low-margin matches. Single-candidate assignments between two active tracks likewise require `diff >= min_margin_torso_lengths`. Unobserved tracks transition through `"occluded"` (`<= max_observation_gap_s`) and `"lost"` (`> max_observation_gap_s`), then `"reacquired"` on recovery.
- **Stage 2 envelope compatibility:** `TrackedFrame.to_observation_envelope()` validates against Stage 2 `ObservationEnvelope`, marking `visually_verified=True` only when observed landmarks (`detected` / `crop_detected`) support a `confirmed` / `reacquired` motion track.

## 6. Stage 4 Optional Pose Provider & Vision Contracts

Stage 4 adds optional raw-frame inference and vision extension interfaces without adding any runtime dependency beyond `numpy`:

- **Base-only boundary:** Importing `movement_core` or any submodule keeps `mediapipe`, `cv2`, `torch`, `pydantic`, and `PySide6` out of `sys.modules`. Constructing `MediaPipePoseProvider` without the `mediapipe` extra raises `MissingOptionalDependencyError` (`ImportError` subclass) with explicit installation guidance.
- **Model verification:** `verify_model_file()` verifies local model files offline against `MEDIAPIPE_MODEL_MANIFEST` (pinned Apache-2.0 digests for `lite`, `full`, `heavy`) or explicit `expected_sha256` without performing network downloads.
- **Provider lifecycle & parity:** `MediaPipePoseProvider` defaults to `delegate="CPU"`, `running_mode="VIDEO"`, `num_poses=2`, `variant="lite"`, `landmark_profile="compat_19"`, and `color_format="bgr"` (NumPy channel reversal without `cv2`). It enforces uint8 HxWx3 images, finite non-negative timestamps, monotonic millisecond scheduling in `VIDEO` mode, and `close()` idempotency (`RuntimeError` on use after close).
- **Vision interfaces (`movement_core.vision`):** `BoundingBox`, `PersonDetection`, `PersonMask`, `AppearanceDescriptor`, `PersonDetector`, `PersonSegmenter`, and `AppearanceExtractor` provide typed contracts for optional downstream adapters.

## 7. Stage 8 Configurable Metric Registry & Plugins

Stage 8 adds `movement_core.metrics` and `movement_core.plugins` for declarative, dependency-aware metric execution without global mutable state:

- **Registry & DAG planning (`MetricRegistry`):** Unknown metric IDs or transitive dependencies raise `UnknownMetricError`; cycles raise `MetricDependencyCycleError`. `resolve_plan()` produces a topological order containing strictly the requested metrics and their required transitive dependencies.
- **Single-pass intermediate reuse:** Shared intermediate definitions (such as built-in `"sagittal_posture_bundle"`) execute at most once per `execute()` or `evaluate_envelope()` call; unrequested metrics do not execute, and `execution_counts` records actual compute callback invocations (`0` when gated before execution). Supplied `MetricExecutionPlan` objects are validated against the current registry dependency graph prior to any callback invocation.
- **Policy & quality guarantees:** `display_interpolated` poses and individual `display_interpolated` landmarks in mixed-origin poses are excluded from measurement (`"display_only_pose_not_measurable"`), `propagated` poses/landmarks require explicit `allow_propagated=True`, optional `MetricValidityPolicy.min_torso_pixels` floors are enforced before compute invocation (`"torso_below_min_pixels"`), and missing/unreliable alternative landmark sets or degenerate geometry emit explicit `QualityResult(False, reason=...)` values.
- **Domain plugins (`MetricPlugin`):** External plugins register custom domain metrics onto session-owned `MetricRegistry` instances via `apply_metric_plugins()`, preserving the strict boundary that `MovementCore` never imports downstream applications.

## 8. Stage 9A Temporal, Calibration & Session Pipelines

Stage 9A adds `movement_core.temporal`, `movement_core.calibration`, and `movement_core.pipelines`:

- **Causal vs batch semantics (`movement_core.temporal`):** `TemporalEvaluator` and `smooth_series_causal()` strictly consume only current and past samples with finite strictly increasing timestamps, gap resets beyond `max_gap_seconds`, angle wrapping via `wrapped()`, and mandatory bounded `TemporalEvent` storage (`max_events >= 1`). `smooth_series_batch()` applies bidirectional (forward-then-backward) exponential smoothing per contiguous valid segment (acausal within segments, subject to finite-segment endpoint and irregular-timestamp asymmetry rather than exact time-reversible zero-phase).
- **Generic calibration & repeatability (`movement_core.calibration`):** `estimate_baseline()`, `summarize_intervals()`, and `check_repeatability()` compute distribution quantiles, continuous coverage, circular anchor-unwrapped angular medians/MAD, and four-hold repeatability checks while keeping domain profiles and persistence outside Core.
- **Session isolation & parity (`AnalysisSession`):** Each session owns independent Rust-backed history (`max_history`), LRU-bounded per-track evaluators (`max_track_evaluators`), `MetricRegistry`, pre-resolved `MetricExecutionPlan`, and optional `SessionTracker` with atomic frame rollback on error. Strict `envelope.session_id == session.config.session_id` isolation is enforced before tracking or host callbacks. Raw-frame (`process_frame`), continuous-`f64` (`process_continuous_observation`), and external landmark (`process_observation`) entry points share the identical execution core, separate `display_interpolated` poses from measured temporal state (`"UNKNOWN"`), support segment-aware `pause(reason)`, surface explicit `lost_track_ids`, and guarantee deterministic `reset()`, cooperative boundary `cancel()`, and idempotent `close()`.

## 9. Non-Claims

Outputs from `MovementCore` are experimental/informational geometric signals only and do not constitute clinical, medical, diagnostic, or artistic quality claims.
