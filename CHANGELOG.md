# Changelog

All notable changes to this repository will be documented in this file.

The format is based on Keep a Changelog.

## [Unreleased]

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
