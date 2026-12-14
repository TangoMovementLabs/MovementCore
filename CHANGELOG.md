# Changelog

All notable changes to this repository will be documented in this file.

The format is based on Keep a Changelog.

## [Unreleased]

## [0.3.0] - Pending Founder Release Approval

### Changed (`MC-RUST-001` Stages R1–R8)

- **Native Rust Core & Python Numerical Engine Retirement (`crates/movement-core`, `crates/movement-core-python`):**
  - Migrated `contracts`, `quality`, `geometry`, `tracking`, `metrics`, `temporal`, `calibration`, and `pipelines` (`AnalysisSession`) into pure `#![forbid(unsafe_code)]` Rust (`movement-core`) exposed in-process via PyO3 + `maturin` (`movement_core._native`, `engine_backend = "rust"`, `native_version = "0.3.0"`).
  - Retired all production Python numerical implementations and forbade silent Python fallback (`movement_core._backend.load_native()` raises `ImportError` if `_native` is missing).
  - Exposed continuous-`f64` `process_continuous_observation()`, segment-aware `pause(reason)` archival, strict `session_id` isolation (`MCCONTRACT|`), O(per-frame) tracker rollback on frame errors, GIL release during pure Rust compute, lock-free `MappingProxyType` host plugin callbacks, and reentrancy guards.
- **Version Strategy (`v0.2.0` -> `0.3.0`), Security & Supply Chain:**
  - Advanced from burned tag `v0.2.0` (`6574351`, `0.1.0`) to `0.3.0` without rewriting git history.
  - Added CycloneDX `1.5` SBOM + permissive SPDX allowlist tooling (`scripts/generate_sbom.py`), `THIRD_PARTY_LICENSES.md` bundled inside wheels/sdists, `cargo audit` CI gates, and multi-platform release automation (`.github/workflows/release.yml` for Linux `manylinux`, Windows `x86_64`, macOS `arm64`, sdist, `sbom.cdx.json`, `SHA256SUMS.txt`, and PyPI OIDC Trusted Publishing).
  - **Rollback note:** Rollback restores the prior frozen pure-Python `MovementCore` pin (`ed8e5d7`) and `TangoPosture v0.6.0` installer cleanly; `schemas/observation_*.v1.schema.json` and downstream `.tp`/`.tpc`/SQLite archives remain unchanged.

## [0.2.0] - 2026-12-09

### Added

- **Stage 9A Session Isolation, Calibration, Temporal Processing & Unified Pipelines (`movement_core.temporal`, `movement_core.calibration`, `movement_core.pipelines`):**
  - Added causal and offline bidirectional (forward-then-backward) exponential smoothing (`exponential_smooth_step`, `smooth_series_causal`, `smooth_series_batch`) with irregular-timestamp checks, gap resets, and angular wrapping via `wrapped()` (noting that bidirectional batch smoothing is acausal within segments and subject to finite-segment endpoint and irregular-sampling asymmetry, not exact time-reversible zero-phase), plus instance-scoped `TemporalEvaluator` (`TemporalConfig`, `TemporalThreshold`, `TemporalEvent`, `TemporalSample`).
  - Added generic robust baseline & passage statistics (`TimeInterval`, `BaselineConfig`, `BaselineEstimate`, `IntervalSummary`, `RepeatabilityResult`, `estimate_baseline`, `summarize_intervals`, `check_repeatability`) with circular anchor unwrapping.
  - Added `AnalysisSession` (`PipelineConfig`, `TrackAnalysisResult`, `FrameAnalysisResult`) uniting `PoseProvider` raw-frame inference (`process_frame`), external landmark observations (`process_observation`), streaming iteration (`process_sequence`), `SessionTracker`, `MetricRegistry`, and bounded per-track temporal evaluators with explicit tracking loss (`lost_track_ids`), `display_interpolated` separation, cancellation, and deterministic `reset()` / `close()`.
  - Added `SessionTracker.add_anchors()` for runtime manual anchor insertion without disturbing consumed anchor indices.
  - Added runnable example (`examples/session_pipeline_example.py`), unit & concurrent isolation tests (`tests/unit/test_temporal.py`, `tests/unit/test_calibration.py`, `tests/unit/test_pipelines.py`, `tests/unit/test_library_only.py`), and migration notes ([docs/migration-stage9a.md](docs/migration-stage9a.md)).
  - **Rollback note:** Stage 9A additions live in additive modules `movement_core.temporal`, `movement_core.calibration`, and `movement_core.pipelines` plus `SessionTracker.add_anchors()`; prior Stage 1–4 and Stage 8 callers remain unaffected.

- **Stage 8 Configurable Metric Registry & Deterministic Execution (`movement_core.metrics`, `movement_core.plugins`):**
  - Added `MetricRegistry`, `MetricDefinition`, `MetricValue`, `MetricEvaluationContext`, `MetricExecutionConfig`, `MetricExecutionPlan`, `MetricExecutionResult`, `MetricValidityPolicy`, and typed registry/cycle errors (`MetricRegistryError`, `UnknownMetricError`, `MetricDependencyCycleError`).
  - Registered built-in metrics via `create_default_registry()` (`head_forward`, `head_inclination`, `trunk_inclination` sharing single-execution intermediate `"sagittal_posture_bundle"`, plus `torso_axis_tilt` and generic `knee_flexion`).
  - Enforced topological selective execution (unknown IDs & dependency cycles rejected, unrequested nodes never run), explicit `QualityResult` unavailability reasons (`display_interpolated`, `propagated` policy, missing/unreliable alternatives, degenerate geometry, coordinate mismatch, upstream dependency failures), and Stage 2 `ObservationEnvelope` evaluation (`evaluate_envelope`).
  - Added external plugin interface `MetricPlugin` and `apply_metric_plugins` (`movement_core.plugins`), runnable example (`examples/metric_registry_plugin_example.py`), and tests (`tests/unit/test_metric_registry.py`, `tests/unit/test_library_only.py`).
  - **Rollback note:** Stage 8 lives cleanly in additive modules `movement_core.metrics` and `movement_core.plugins`; direct calls to `movement_core.geometry` remain unchanged.

- **Stage 4 Optional MediaPipe & Vision Provider Interfaces (`movement_core.pose`, `movement_core.vision`):**
  - Added optional `[project.optional-dependencies] mediapipe = ["mediapipe>=0.10.14,<0.11"]` extra while keeping `numpy>=2.0,<3` as the sole base requirement (no OpenCV or PyTorch dependency).
  - Added provider-neutral pose contracts (`PoseProvider`, `PoseProviderConfig`, `MissingOptionalDependencyError`), pinned MediaPipe landmark mappings/manifest (`MEDIAPIPE_COMPAT_19_INDICES`, `MEDIAPIPE_FULL_33_INDICES`, `COMPAT_19_SKELETON_CONNECTIONS`, `MEDIAPIPE_MODEL_MANIFEST`, `verify_model_file`), factory dispatch (`create_pose_provider`, `list_pose_providers`), and lazy session-scoped `MediaPipePoseProvider` supporting raw BGR/RGB uint8 frames, monotonic VIDEO/IMAGE inference, `FrameObservation`, and Stage 2 `ObservationEnvelope` emission.
  - Added `movement_core.vision` protocol & value contracts (`BoundingBox`, `PersonDetection`, `PersonMask`, `AppearanceDescriptor`, `PersonDetector`, `PersonSegmenter`, `AppearanceExtractor`).
  - Added provider/vision unit tests (`tests/unit/test_pose_provider.py`) and updated base-only / optional-extra isolation checks (`tests/unit/test_library_only.py`).
  - **Rollback note:** Stage 4 lives in additive `movement_core.pose` and `movement_core.vision` modules; base Stage 1–3 APIs remain unaffected.

- **Stage 3 Persistent Identity Tracking (`movement_core.tracking`):**
  - Added `SessionTracker`, `track_sequence`, `TrackingConfig`, `TrackCandidate`, `TrackAnchor`, `AssignmentTrace`, `TrackedObservation`, `TrackedFrame`, `TrackingResult`, `canonical_xy`, `extract_pose_candidate`, and `filter_and_deduplicate_poses`.
  - Enforced session-isolated track ID allocation (no recycling of terminated IDs), safe `shot_cut` resets (`identity_break=True`, no silent A/B rebinding without anchors), raw-swap margin ambiguity checking even when a single feasible pair exists, and validated `TrackedFrame.to_observation_envelope()` export.
  - Added tracking unit and multi-session concurrency tests (`tests/unit/test_tracking.py`, `tests/unit/test_library_only.py`).
  - **Rollback note:** Stage 3 tracking lives in additive module `movement_core.tracking`; existing Stage 1/2 contracts remain unaffected.

- **Stage 2 Portable Contracts & Landmark Ingestion (`movement_core.contracts`):**
  - Added versioned `ObservationEnvelope`, `ObservationSequence`, `ObservationSource`, `PersonObservation`, `ContractValidationError`, and millisecond timestamp helpers (`seconds_to_timestamp_ms`, `timestamp_ms_to_seconds`).
  - Added persistent identity lifecycle types (`IdentityState`, `IdentityRecord`, `ExternalTrackIdPolicy`, `ManualAnchor`) and landmark profile / capability descriptors (`CoordinateSystem`, `LANDMARK_PROFILE_COMPAT_19`, `LANDMARK_PROFILE_MEDIAPIPE_33`, `ProviderCapabilities`).
  - Added JSON/dict serializers and legacy/base-only ingestion adapters (`frame_observation_to_envelope`, `envelope_to_frame_observation`, `ingest_observation`, `ingest_sequence`) preserving full compatibility with `v0.1.0` contracts.
  - Added Draft 2020-12 JSON Schemas under `schemas/` (`observation_envelope.v1.schema.json`, `observation_sequence.v1.schema.json`, `schemas/README.md`) and shipped `/schemas` in source distributions.
  - Added golden wire fixtures (`tests/unit/fixtures/stage2_wire_golden.json`), strict validation/round-trip tests (`tests/unit/test_wire_contracts.py`), and library-only concurrent host-isolation tests (`tests/unit/test_library_only.py`).
  - **Rollback note:** Stage 2 additions are purely additive; callers on `FrameObservation`/`v0.1.0` contracts remain unaffected and Stage 2 can be reverted cleanly at the PR commit boundary.

## [0.1.0] - 2026-11-30

### Added

- Established `movement-core` `0.1.0` package metadata (`pyproject.toml`, `hatchling`, `.python-version`, `py.typed`) and approved Apache License 2.0 (`LICENSE`, `NOTICE`).
- Implemented Slice 1 public API under `src/movement_core/`:
  - `contracts`: `CONTRACT_VERSION`, `PoseOrigin`, `VALID_POSE_ORIGINS`, `normalize_pose_origin`, `Landmark`, `infer_pose_origin`, `tag_pose_origin`, `FrameObservation`, `QualityResult`.
  - `quality`: `reliable`.
  - `geometry`: `pixel`, `wrapped`, `calculate`, `torso_axis_alignment`.
- Added unit, contract, and deterministic golden-parity tests (`tests/unit/`).
- Added self-contained `AGENTS.md`, `docs/architecture.md`, and `docs/contracts.md`.
- Added `python-checks` CI job (`ruff`, `mypy`, `pytest`, `uv build`, and isolated wheel install smoke test) alongside `scaffold-validation`.
- Added tag-driven GitHub Release and PyPI Trusted Publishing (OIDC) release workflow (`.github/workflows/release.yml`).
- Initialised `MovementCore` repository scaffold, directory boundaries, documentation placeholders, and `scaffold-validation` CI workflow.
