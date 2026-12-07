# Changelog

All notable changes to this repository will be documented in this file.

The format is based on Keep a Changelog.

## [Unreleased]

### Added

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
