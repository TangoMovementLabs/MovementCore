# MovementCore Rust Migration — Stage R4 Metrics & Plugins Report (`MC-RUST-001`)

> **Stage:** `R4 — Metrics & Plugins`
>
> **Specification:** `MC-RUST-001` (`MovementCore_Rust_Migration_and_TangoPosture_Integration_Spec_v1.0.md`, Section 12)
>
> **Owner:** Antigravity (`AI-003`) | **Independent QA:** Codex (`AI-004`) | **Decision Owner:** Founder
>
> **Status:** Complete locally (awaiting Codex QA sign-off and Founder approval before Stage `R5`; **zero `TangoPostureOpenCommunity` changes**)

---

## 1. Scope & Architecture

1. **Pure Rust Core (`crates/movement-core/src/metrics.rs`):**
   - Instance-scoped `MetricRegistry` (zero shared mutable global state), `MetricDefinition` validation, iterative post-order topological DAG planner (`resolve_plan`, no native recursion stack overflow on deep chains), supplied-plan validation, gated executor (coordinate-system, display-only, propagated, mixed-origin inference, dependency failure, landmark-set selection with preferred side, `min_torso_pixels` gate), and the five built-in metrics (`head_forward`, `head_inclination`, `trunk_inclination`, `torso_axis_tilt`, `knee_flexion`) plus the shared `sagittal_posture_bundle` intermediate.
   - Preserves `#![forbid(unsafe_code)]`, MSRV `1.85` compatibility (zero let-chains), permitted dependencies (`serde`, `serde_json`, `thiserror` only; zero `pyo3`), and `wasm32-unknown-unknown` compilation.
2. **Trusted Host Callbacks (`crates/movement-core-python/src/lib.rs`):**
   - Domain/plugin metrics execute through the `HostCompute` trait. `NativeMetricRegistry` snapshots its Rust registry before execution, matching the Python facade's snapshot of `_callbacks`, and attaches the snapshotted dependency ID (`dep_id`) on each dependency wire object so reentrant callback registrations or overwrites never corrupt the in-flight execution.
   - `NativeMetricRegistry::execute_json` executes synchronously while retaining the active Python attachment (it does not release and reacquire the GIL around callbacks).
   - Host `ValueError` maps to `quality.reason = "degenerate_geometry:{exc}"`; all other exceptions propagate unchanged with their original Python type.
   - Host overrides of `sagittal_posture_bundle` preserve their `{head_forward, head_inclination, trunk_inclination}` numeric bundle payload across the bridge so native dependent scalar metrics continue working seamlessly.
   - Every JSON boundary — including callback return JSON via `parse_host_metric_value_json` — enforces the `MAX_JSON_BYTES = 16 MiB` limit before `serde_json::from_str`.
3. **Python Facade (`src/movement_core/metrics/` & `src/movement_core/plugins/`):**
   - `metrics/registry.py` and `metrics/builtins.py` delegate registration, planning, gating, and built-in evaluation directly to Rust with zero silent Python fallback.
   - `MetricPlugin` and `apply_metric_plugins` remain unchanged and register through the facade.
   - Callbacks receive the original Python `pose` and `world_pose` mappings and a shallow copy `dict(params)` (matching the baseline Python facade).

---

## 2. Disclosed Behaviour Differences

- **Non-finite `confidence`:** Passing a non-finite `confidence` (`NaN`/`Inf`) to `MetricRegistry.execute()` raises `ValueError("confidence must be finite")` rather than flowing through as `NaN` into reliability gating.
- **Coordinate conversion in `evaluate_envelope`:** `MetricRegistry.evaluate_envelope()` still normalizes `image_pixels` coordinates in Python before calling the native executor.
- **Non-ASCII control escaping in `py_repr`:** Rust error formatting escapes ASCII/Latin-1 control characters (`< 0x20`, `0x7f..=0xa0`, `U+00AD`) and quotes identically to Python `repr()`; exotic non-ASCII unprintable Unicode categories beyond `0xa0` are passed through directly.

---

## 3. Observed Verification Evidence

| Check | Command | Exit Code | Observed Result |
|---|---|---|---|
| Rust formatting | `cargo fmt --all -- --check` | `0` | `PASSED` |
| Pure crate Clippy | `cargo clippy -p movement-core --all-targets --locked -- -D warnings` | `0` | `PASSED` (zero warnings) |
| Pure crate unit tests | `cargo test -p movement-core --locked` | `0` | `PASSED` (`16 passed; 0 failed`) |
| WASM compile guard | `cargo check -p movement-core --target wasm32-unknown-unknown --locked` | `0` | `PASSED` (zero warnings) |
| Pure crate dep tree | `cargo tree -p movement-core --locked` | `0` | `PASSED` (`serde`, `serde_json`, `thiserror`; zero `pyo3`) |
| Native wheel develop | `uv run --no-sync maturin develop --release --locked` | `0` | `PASSED` |
| Python lint | `uv run --no-sync ruff check src tests` | `0` | `PASSED` (`All checks passed!`) |
| Python typecheck | `uv run --no-sync mypy src tests/unit/test_native_spike.py tests/unit/test_stage_r2_parity.py tests/unit/test_stage_r3_parity.py tests/unit/test_stage_r4_parity.py` | `0` | `PASSED` (`no issues found in 41 source files`) |
| Python unit & parity suite | `uv run --no-sync pytest -q` | `0` | `PASSED` (`174 passed`, including unchanged `test_metric_registry.py`, `test_pipelines.py`, and `test_stage_r4_parity.py`) |

---

## 4. Stage R4 Handover Record

~~~yaml
stage: R4
owner: Antigravity
qa: Codex
input_commits:
  - "TangoMovementLabs/MovementCore@0d9423f6eb11d38b7c52b9a3257030943596a424 (develop after PR #14)"
output_commits:
  - "Branch feat/mc-rust-r4-metrics-plugins (exact commit SHA recorded in PR & QA handover)"
pull_requests: []
tests_run:
  - "cargo fmt --all -- --check (exit 0)"
  - "cargo clippy -p movement-core --all-targets --locked -- -D warnings (exit 0)"
  - "cargo test -p movement-core --locked (exit 0, 16 passed)"
  - "cargo check -p movement-core --target wasm32-unknown-unknown --locked (exit 0)"
  - "cargo tree -p movement-core --locked (exit 0, zero pyo3)"
  - "uv run --no-sync maturin develop --release --locked (exit 0)"
  - "uv run --no-sync ruff check src tests (exit 0)"
  - "uv run --no-sync mypy src tests/unit/test_native_spike.py tests/unit/test_stage_r2_parity.py tests/unit/test_stage_r3_parity.py tests/unit/test_stage_r4_parity.py (exit 0, 41 files)"
  - "uv run --no-sync pytest -q (exit 0, 174 passed)"
tests_passed:
  - "All Rust pure-crate, WASM compile, Python lint/type, Stage 8 metric registry/plugin, pipeline, and Stage R4 parity/reentrancy/boundary tests"
tests_failed_or_skipped:
  - "Workspace-wide clippy: NOT RUN locally (requires standalone Python discovery for pyo3); pure-crate clippy passed"
  - "macOS arm64 and Linux x86_64 wheel builds: NOT RUN locally (covered by GitHub Actions matrix on PR)"
parity_differences:
  - "Non-finite confidence raises ValueError('confidence must be finite') instead of flowing as NaN"
  - "evaluate_envelope normalizes image_pixels coordinates in Python before calling Rust"
  - "py_repr escapes ASCII/Latin-1 control characters (< 0x20, 0x7f..=0xa0, U+00AD) and quotes"
artifacts_and_hashes:
  - "crates/movement-core/src/metrics.rs"
  - "crates/movement-core-python/src/lib.rs"
  - "docs/migration/rust-r4-metrics-plugins.md"
known_limitations:
  - "Temporal/calibration (R5) and pipelines (R6) remain in Python until their respective stages"
rollback: "Close/revert R4 PR before merge; main (6574351) and TangoPosture v0.6.0 (7000646) remain completely untouched."
acceptance_status: "pending"
founder_decision: "pending"
~~~
