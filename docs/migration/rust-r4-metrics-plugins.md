# MovementCore Rust Migration — Stage R4 Metrics & Plugins Report (`MC-RUST-001`)

> **Stage:** `R4 — Metrics & Plugins`
>
> **Owner:** Antigravity (`AI-003`) | **Independent QA:** Codex (`AI-004`) | **Decision Owner:** Founder
>
> **Status:** Complete locally (awaiting Codex QA sign-off and Founder approval before Stage `R5`; **zero `TangoPostureOpenCommunity` changes**)

## 1. Scope

1. **Pure Rust (`crates/movement-core/src/metrics.rs`):** `MetricRegistry` (instance-scoped, no global state), `MetricDefinition` validation, deterministic dependency-first DAG planner with Python-identical cycle/unknown/duplicate messages, supplied-plan validation, gated executor (coordinate-system, display-only, propagated, mixed-origin inference, dependency failure, landmark-set selection with side preference, min-torso gate), and the five built-in metrics (`head_forward`, `head_inclination`, `trunk_inclination`, `torso_axis_tilt`, `knee_flexion`) plus the shared `sagittal_posture_bundle` intermediate.
2. **Trusted callbacks:** domain/plugin metrics execute through the `HostCompute` trait. The PyO3 layer (`NativeMetricRegistry`) invokes one Python dispatch callable per host node, re-acquiring the interpreter explicitly; `ValueError` becomes `degenerate_geometry:*`, any other exception propagates unchanged with its original type. The registry is snapshotted at execute start so callbacks may re-enter and register metrics.
3. **Python facade:** `metrics/registry.py` and `metrics/builtins.py` delegate planning, gating, and execution to Rust; `MetricPlugin` / `apply_metric_plugins` are unchanged (they register through the facade).

## 2. Known behaviour differences (disclosed)

- A non-finite `confidence` argument now raises `ValueError` (previously flowed through as NaN).
- `evaluate_envelope` still divides `image_pixels` coordinates in Python before calling the native executor.
- Host callbacks receive the original Python `pose` / `world_pose` / `params` objects; only scalars cross the bridge.

## 3. Verification

| Check | Result |
|---|---|
| `cargo fmt --all -- --check` / `cargo clippy -p movement-core --all-targets --locked -- -D warnings` | `PASSED` |
| `cargo test -p movement-core --locked` | `PASSED` (`15 passed`) |
| `uv run --no-sync maturin develop --release --locked` | `PASSED` |
| `ruff check src tests` / `mypy` (41 files) | `PASSED` |
| `pytest -q` (includes unchanged `test_metric_registry.py`, `test_pipelines.py`, new `test_stage_r4_parity.py`) | `PASSED` (`170 passed`) |

## 4. Handover

~~~yaml
stage: R4
owner: Antigravity
qa: Codex
input_commits:
  - "TangoMovementLabs/MovementCore@0d9423f6eb11d38b7c52b9a3257030943596a424 (develop after PR #14)"
tests_failed_or_skipped:
  - "Workspace-wide clippy: NOT RUN locally (requires a discoverable Python for pyo3); pure-crate clippy passed"
  - "macOS/Linux wheels: covered by GitHub Actions matrix on PR"
parity_differences:
  - "non-finite confidence now raises ValueError"
rollback: "Close/revert R4 PR before merge; main and TangoPosture v0.6.0 untouched."
acceptance_status: "pending"
founder_decision: "pending"
~~~
