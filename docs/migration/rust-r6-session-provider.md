# MovementCore Rust Migration — Stage R6 Session & Provider Facade Report (`MC-RUST-001`)

> **Stage:** `R6 — Session & Provider Facade`
>
> **Specification:** `MC-RUST-001` (`MovementCore_Rust_Migration_and_TangoPosture_Integration_Spec_v1.0.md`, Sections 6.2, 7.2, 8, 9, and 12)
>
> **Owner:** Antigravity (`AI-003`) | **Independent QA:** Codex (`AI-004`) | **Decision Owner:** Founder
>
> **Status:** Complete locally (awaiting Codex QA sign-off and Founder approval before Stage `R7`; **zero `TangoPostureOpenCommunity` changes**)

---

## 1. Stage R6 Scope & Architecture

1. **Pure Rust Session Orchestrator (`crates/movement-core/src/pipelines.rs`):**
   - Implements `AnalysisSession` (`NativePipelineSession`), `PipelineConfig`, `PipelineMetricConfig`, `EvalKey`, `KeyedTemporalEvent`, `TrackAnalysisResult`, `FrameAnalysisResult`, `PipelineError`, and `PipelineHostCompute`.
   - Converges Stage 2 `ObservationEnvelope` tracking/metrics/temporal execution with public continuous-`f64` `process_continuous_observation(...)` (preserving sub-millisecond timestamps), public `pause(reason)` segmentation (closing active events cleanly while archiving bounded cross-segment history/events with tracker-segment isolation vs shared external/slot caps and enforcing `min_next_timestamp` monotonicity), `cancel()`, `reset()`, `close()`, `events(...)`, and `events_with_metadata(...)`.
   - Enforces frame-level atomicity via O(1) `SessionTracker::snapshot_for_rollback` / `restore_rollback` in `crates/movement-core/src/tracking.rs` when any downstream metric fails mid-frame, and parses host scalar `"float"` values in `crates/movement-core/src/metrics.rs` so host domain plugins drive native `TemporalEvaluator`s directly.
   - Preserves `#![forbid(unsafe_code)]`, MSRV `1.85` compatibility (zero let-chains), `serde` + `thiserror` only (zero `pyo3`/NumPy/Vision/GUI/network/fs deps), and `wasm32-unknown-unknown` compilation.
2. **Lock-Free Reentrant-Safe PyO3 Binding & Facades (`crates/movement-core-python/src/lib.rs`, `src/movement_core/pipelines/session.py`, `src/movement_core/metrics/registry.py`, `src/movement_core/_native.pyi`):**
   - Exposes `NativeAnalysisSession` using `Mutex<Option<NativePipelineSession>>` and an RAII `SessionGuard::take` that extracts the Rust session before invoking Python host callbacks — holding **zero** Rust locks across callbacks while raising `RuntimeError("Reentrant call on active AnalysisSession is not permitted")` on any reentrant access and always restoring the session on exit/error.
   - `movement_core.pipelines.AnalysisSession` routes all `process_observation`, `process_continuous_observation`, `process_frame` (via optional Python `PoseProvider`), `process_sequence`, `pause`, `reset`, `cancel`, `close`, `events`, `events_with_metadata`, and `history` calls to Rust without duplicating temporal/tracking/metric logic in Python.
   - Clamps unbounded Python `max_history`, `max_track_evaluators`, `TemporalConfig.max_events`, and `TrackingConfig.max_history_frames` to `(1 << 63) - 1` at the PyO3 boundary without overflow or upfront allocation OOM.

---

## 2. Observed Verification Evidence

| Check | Command | Exit Code | Observed Result |
|---|---|---|---|
| Rust formatting | `cargo fmt --all -- --check` | `0` | `PASSED` |
| Pure crate Clippy | `cargo clippy -p movement-core --all-targets --locked -- -D warnings` | `0` | `PASSED` (zero warnings) |
| Pure crate unit tests | `cargo test -p movement-core --locked` | `0` | `PASSED` (`24 passed; 0 failed`) |
| WASM compile guard | `cargo check -p movement-core --target wasm32-unknown-unknown --locked` | `0` | `PASSED` (zero warnings) |
| Pure crate dep tree | `cargo tree -p movement-core --locked` | `0` | `PASSED` (`serde`, `serde_json`, `thiserror`; zero `pyo3`) |
| Native wheel develop | `uv run --no-sync maturin develop --release --locked` | `0` | `PASSED` |
| Python lint | `uv run --no-sync ruff check src tests` | `0` | `PASSED` (`All checks passed!`) |
| Python typecheck | `uv run --no-sync mypy src tests/unit/test_native_spike.py tests/unit/test_stage_r2_parity.py tests/unit/test_stage_r3_parity.py tests/unit/test_stage_r4_parity.py tests/unit/test_stage_r5_parity.py tests/unit/test_stage_r6_parity.py` | `0` | `PASSED` (`no issues found in 43 source files`) |
| Python unit & parity suite | `uv run --no-sync pytest -q` | `0` | `PASSED` (`181 passed`, covering `test_pipelines.py`, `test_pose_provider.py`, `test_library_only.py`, and `test_stage_r6_parity.py`) |

---

## 3. Stage R6 Handover Record

~~~yaml
stage: R6
owner: Antigravity
qa: Codex
input_commits:
  - "TangoMovementLabs/MovementCore@0c940491b4e500b60c0199a5a7adac54eb8e8b06 (develop after PR #16)"
output_commits:
  - "Branch feat/mc-rust-r6-session-provider (exact commit SHA recorded in PR & QA handover)"
pull_requests: []
tests_run:
  - "cargo fmt --all -- --check (exit 0)"
  - "cargo clippy -p movement-core --all-targets --locked -- -D warnings (exit 0)"
  - "cargo test -p movement-core --locked (exit 0, 24 passed)"
  - "cargo check -p movement-core --target wasm32-unknown-unknown --locked (exit 0)"
  - "cargo tree -p movement-core --locked (exit 0, zero pyo3)"
  - "uv run --no-sync maturin develop --release --locked (exit 0)"
  - "uv run --no-sync ruff check src tests (exit 0)"
  - "uv run --no-sync mypy src tests/unit/test_native_spike.py tests/unit/test_stage_r2_parity.py tests/unit/test_stage_r3_parity.py tests/unit/test_stage_r4_parity.py tests/unit/test_stage_r5_parity.py tests/unit/test_stage_r6_parity.py (exit 0, 43 files)"
  - "uv run --no-sync pytest -q (exit 0, 181 passed)"
tests_passed:
  - "All Rust pure-crate, WASM compile, Python lint/type, Stage 9A pipeline/provider, and Stage R6 continuous/pause/rollback/reentrancy/concurrency tests"
tests_failed_or_skipped:
  - "Workspace-wide clippy: NOT RUN locally (requires standalone Python discovery for pyo3); pure-crate clippy passed"
  - "macOS arm64 and Linux x86_64 wheel builds: NOT RUN locally (covered by GitHub Actions matrix on PR)"
parity_differences:
  - "PipelineConfig.max_history, max_track_evaluators, TemporalConfig.max_events, and TrackingConfig.max_history_frames above i64::MAX are clamped to (1 << 63) - 1 at the Python wrapper boundary instead of overflowing PyO3 integer conversion."
artifacts_and_hashes:
  - "crates/movement-core/src/pipelines.rs"
  - "crates/movement-core/src/tracking.rs"
  - "crates/movement-core/src/metrics.rs"
  - "crates/movement-core-python/src/lib.rs"
  - "src/movement_core/pipelines/session.py"
  - "src/movement_core/metrics/registry.py"
  - "docs/migration/rust-r6-session-provider.md"
known_limitations:
  - "TangoPostureOpenCommunity cutover (TangoAnalysisSession composition refactor and dependency pin) waits for Stage R7"
rollback: "Close/revert R6 PR before merge; main (6574351) and TangoPosture v0.6.0 (7000646) remain completely untouched."
acceptance_status: "pending"
founder_decision: "pending"
~~~
