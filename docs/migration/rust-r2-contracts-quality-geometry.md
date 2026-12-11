# MovementCore Rust Migration — Stage R2 Contracts, Quality & Geometry Report (`MC-RUST-001`)

> **Stage:** `R2 — Contracts, Quality & Geometry`
>
> **Specification:** `MC-RUST-001` (`MovementCore_Rust_Migration_and_TangoPosture_Integration_Spec_v1.0.md`, Section 12)
>
> **Owner:** Antigravity (`AI-003`) | **Independent QA:** Codex (`AI-004`) | **Decision Owner:** Founder
>
> **Status:** Complete locally (awaiting Codex QA sign-off and Founder approval before Stage `R3`; **zero `TangoPostureOpenCommunity` cutover changes made**)

---

## 1. Stage R2 Scope & Architecture

1. **Pure Rust Core Modules (`crates/movement-core/src/`):**
   - `contracts.rs`: Full `CONTRACT_VERSION = "1.0"` / `ENVELOPE_SCHEMA_VERSION = "1.0"` typed DTOs (`PoseOrigin`, `CoordinateSystem`, `IdentityState`, `ExternalTrackIdPolicy`, `Landmark`, `QualityResult`, `ObservationSource`, `IdentityRecord`, `PersonObservation`, `ObservationEnvelope`, `ProviderCapabilities`, `ManualAnchor`, `ObservationSequence`, `FrameObservation`, `FrameToEnvelopeOptions`), provenance helpers (`normalize_pose_origin`, `infer_pose_origin`, `tag_pose_origin`), round-ties-to-even millisecond helpers (`seconds_to_timestamp_ms`, `timestamp_ms_to_seconds` with explicit signed 64-bit integer bound `0 <= timestamp_ms <= i64::MAX`, rejecting `>= 2^63` without saturation), struct-level invariant and finiteness validation (`validate_observation_envelope`, `validate_observation_sequence`), strict/lenient JSON validation (`parse_observation_json`, `parse_sequence_json`, `serialize_observation_json`, `serialize_sequence_json`) with host input bounds (`MAX_JSON_BYTES = 16 MiB`, `MAX_METADATA_DEPTH = 32`, `NaN`/`Infinity` rejection), and bidirectional frame adapters (`frame_observation_to_envelope`, `envelope_to_frame_observation`).
   - `quality.rs`: Exact `reliable(landmark, confidence)` gating (`[0.0, 1.0]` finite bounds, `confidence <= visibility/presence <= 1.0`, missing/non-finite always `false`).
   - `geometry.rs`: Pure `f64` `pixel`, `wrapped`, `wrapped_i64`, `calculate` (`SagittalAngles` + degenerate/nonfinite error messages), and `torso_axis_alignment` (`(width - 1, height - 1)` screen-space convention, `< 1.0` px rejection).
   - Remains `#![forbid(unsafe_code)]`, MSRV `1.85` compatible (zero Rust `1.88+` let-chains), pure `serde` + `serde_json` + `thiserror` with zero Python/PyO3/NumPy/ML/GUI/network/fs dependencies, compiling cleanly for `wasm32-unknown-unknown`.
2. **PyO3 Native Extension (`crates/movement-core-python/src/lib.rs`):**
   - Exposes `reliable_landmark`, `calculate_angles`, `torso_axis_alignment_xy`, `infer_pose_origin_list`, `tag_pose_origin_entries`, `seconds_to_ms`, `ms_to_seconds`, `validate_observation_json`, `validate_sequence_json`, `frame_json_to_envelope_json`, and `envelope_json_to_frame_json` alongside Stage R1's `NativeLandmark`, `pixel_xy`, `wrapped_deg`, `normalize_pose_origin_str`, and `backend_info`.
3. **Thin Python Facade (`src/movement_core/`):**
   - `quality/landmarks.py`, `geometry/planar.py`, `contracts/pose.py`, and `contracts/envelope.py` delegate all numerical, reliability, provenance, timestamp, wire-validation, and coordinate-conversion logic directly to Rust `movement_core._native` while preserving existing frozen Python dataclass constructors, `dataclasses.replace`, equality, and `ContractValidationError` / `ValueError` exception contracts.
   - Python JSON bridge enforces bounded nesting depth (`_MAX_JSON_BRIDGE_DEPTH = 64`) and cycle detection (raising `ContractValidationError` without `RecursionError`), and `geometry.planar.calculate` validates 2D `(2,)` finite array inputs before calling Rust.
   - Added `@overload` for `SupportsIndex -> int` on `wrapped()` (resolving Stage R1's non-blocking P3 finding) and removed the `# type: ignore[arg-type]` in `tests/unit/test_native_spike.py`.

---

## 2. Observed Verification Evidence

| Check | Command | Exit Code | Observed Result |
|---|---|---|---|
| Rust formatting | `cargo fmt --all -- --check` | `0` | `PASSED` |
| Pure crate Clippy | `cargo clippy -p movement-core --all-targets --locked -- -D warnings` | `0` | `PASSED` (zero warnings) |
| Pure crate unit tests | `cargo test -p movement-core --locked` | `0` | `PASSED` (`10 passed; 0 failed`) |
| WASM compile guard | `cargo check -p movement-core --target wasm32-unknown-unknown --locked` | `0` | `PASSED` (zero warnings) |
| Pure crate dep tree | `cargo tree -p movement-core --locked` | `0` | `PASSED` (`serde`, `serde_json`, `thiserror`; zero `pyo3`) |
| Python lint | `uv run --no-sync ruff check src tests` | `0` | `PASSED` (`All checks passed!`) |
| Python typecheck | `uv run --no-sync mypy src tests/unit/test_native_spike.py tests/unit/test_stage_r2_parity.py` | `0` | `PASSED` (`no issues found in 39 source files`) |
| Python unit & golden suite | `uv run --no-sync pytest -q` | `0` | `PASSED` (`162 passed in 1.20s`, covering all `slice1_golden.json` `1e-12` geometry, `stage2_wire_golden.json`, `test_quality.py`, `test_contracts.py`, `test_wire_contracts.py`, `test_native_spike.py`, and `test_stage_r2_parity.py`) |

---

## 3. Stage R2 Handover Record

~~~yaml
stage: R2
owner: Antigravity
qa: Codex
input_commits:
  - "TangoMovementLabs/MovementCore@66a7d071a5b01f8749d1f49bafa97c19f3718297 (develop after PR #12)"
output_commits:
  - "Branch feat/mc-rust-r2-contracts-quality-geometry (exact commit SHA recorded in PR & QA handover)"
pull_requests: []
tests_run:
  - "cargo fmt --all -- --check (exit 0)"
  - "cargo clippy -p movement-core --all-targets --locked -- -D warnings (exit 0)"
  - "cargo test -p movement-core --locked (exit 0, 10 passed)"
  - "cargo check -p movement-core --target wasm32-unknown-unknown --locked (exit 0)"
  - "cargo tree -p movement-core --locked (exit 0, zero pyo3)"
  - "uv run --no-sync maturin develop --release --locked (exit 0)"
  - "uv run --no-sync ruff check src tests (exit 0)"
  - "uv run --no-sync mypy src tests/unit/test_native_spike.py tests/unit/test_stage_r2_parity.py (exit 0, 39 files)"
  - "uv run --no-sync pytest -q (exit 0, 162 passed in 1.20s)"
tests_passed:
  - "All Rust pure-crate, WASM compile, Python lint/type, Slice 1 1e-12 geometry golden, Stage 2 wire schema, and Stage R2 native parity tests"
tests_failed_or_skipped:
  - "macOS arm64 and Linux x86_64 wheel builds: NOT RUN locally (covered by GitHub Actions matrix on PR)"
parity_differences: []
artifacts_and_hashes:
  - "crates/movement-core/src/{lib,contracts,quality,geometry}.rs"
  - "crates/movement-core-python/src/lib.rs"
  - "docs/migration/rust-r2-contracts-quality-geometry.md"
known_limitations:
  - "timestamp_ms uses signed 64-bit integer milliseconds (0 <= timestamp_ms <= i64::MAX = 9_223_372_036_854_775_807); values >= 2^63 raise ContractValidationError"
  - "Tracking (R3), metrics/plugins (R4), temporal/calibration (R5), and pipelines (R6) remain in Python until their respective stages"
rollback: "Close/revert R2 PR before merge; main (6574351) and TangoPosture v0.6.0 (7000646) remain completely untouched."
acceptance_status: "pending"
founder_decision: "pending"
~~~
