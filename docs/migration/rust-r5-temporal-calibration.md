# MovementCore Rust Migration — Stage R5 Temporal & Calibration Report (`MC-RUST-001`)

> **Stage:** `R5 — Temporal & Calibration`
>
> **Specification:** `MC-RUST-001` (`MovementCore_Rust_Migration_and_TangoPosture_Integration_Spec_v1.0.md`, Section 12)
>
> **Owner:** Antigravity (`AI-003`) | **Independent QA:** Codex (`AI-004`) | **Decision Owner:** Founder
>
> **Status:** Complete locally (awaiting Codex QA sign-off and Founder approval before Stage `R6`; **zero `TangoPostureOpenCommunity` changes**)

---

## 1. Stage R5 Scope & Architecture

1. **Pure Rust Core Temporal Engine (`crates/movement-core/src/temporal.rs`):**
   - Implements `TemporalState`, `TemporalSemantics`, `TemporalThreshold`, `TemporalConfig`, `TemporalEvent`, `TemporalSample`, `exponential_smooth_step`, `smooth_series_causal`, `smooth_series_batch`, and session-scoped `TemporalEvaluator`.
   - Preserves gap segmentation (`max_gap_seconds`), angular wrap-around across the `±180°` seam via `geometry::wrapped`, bidirectional causal vs batch smoothing, circular and linear bounds hysteresis, `1e-9` duration tolerance, bounded `VecDeque` event eviction (`max_events`, lazily grown without upfront capacity allocation; unbounded Python ints above `i64::MAX` are clamped at the wrapper boundary to `(1 << 63) - 1`), and atomic rejection of non-increasing timestamps.
2. **Pure Rust Core Calibration Engine (`crates/movement-core/src/calibration.rs`):**
   - Implements `TimeInterval`, `BaselineConfig`, `BaselineEstimate`, `IntervalSummary`, `RepeatabilityResult`, `linear_quantile` (exact `numpy.quantile(..., method="linear")` formula rejecting non-finite inputs and using an overflow-safe convex fallback on extreme `±1e308` inputs where `b - a` is non-finite), `estimate_baseline` (exact `anchor + wrapped(v - anchor)` angular unwrapping when `anchor.abs() <= 1e12` and all differences/unwrapped values are finite, with modulo-`360°` normalization fallback outside `1e12` or on overflow, explicit non-finite value/deviation/estimate rejection, overflow-safe median + MAD dispersion, coverage gate), `summarize_intervals` (non-overlapping interval validation, quantiles, first-occurrence tie breaking for `minimum_time`/`maximum_time`), and `check_repeatability` (four-hold signal-vs-noise and return-to-neutral gate).
   - Both modules preserve `#![forbid(unsafe_code)]`, MSRV `1.85` compatibility (zero let-chains), `serde` + `thiserror` only (zero `pyo3`/NumPy/network/fs deps), and `wasm32-unknown-unknown` compilation.
3. **Typed PyO3 Bindings & Thin Python Facades (`crates/movement-core-python/src/lib.rs`, `src/movement_core/temporal/filters.py`, `src/movement_core/calibration/statistics.py`):**
   - Exposes direct typed bindings (`NativeTemporalEvaluator`, `exponential_smooth_step_py`, `smooth_series_causal_py`, `smooth_series_batch_py`, `estimate_baseline_py`, `summarize_intervals_py`, `check_repeatability_py`) with zero JSON serialization overhead.
   - `temporal/filters.py` and `calibration/statistics.py` route all temporal and calibration computation to Rust with zero silent Python fallback and zero NumPy runtime dependency in `calibration/statistics.py`.

---

## 2. Observed Verification Evidence

| Check | Command | Exit Code | Observed Result |
|---|---|---|---|
| Rust formatting | `cargo fmt --all -- --check` | `0` | `PASSED` |
| Pure crate Clippy | `cargo clippy -p movement-core --all-targets --locked -- -D warnings` | `0` | `PASSED` (zero warnings) |
| Pure crate unit tests | `cargo test -p movement-core --locked` | `0` | `PASSED` (`22 passed; 0 failed`) |
| WASM compile guard | `cargo check -p movement-core --target wasm32-unknown-unknown --locked` | `0` | `PASSED` (zero warnings) |
| Pure crate dep tree | `cargo tree -p movement-core --locked` | `0` | `PASSED` (`serde`, `serde_json`, `thiserror`; zero `pyo3`) |
| Native wheel develop | `uv run --no-sync maturin develop --release --locked` | `0` | `PASSED` |
| Python lint | `uv run --no-sync ruff check src tests` | `0` | `PASSED` (`All checks passed!`) |
| Python typecheck | `uv run --no-sync mypy src tests/unit/test_native_spike.py tests/unit/test_stage_r2_parity.py tests/unit/test_stage_r3_parity.py tests/unit/test_stage_r4_parity.py tests/unit/test_stage_r5_parity.py` | `0` | `PASSED` (`no issues found in 42 source files`) |
| Python unit & parity suite | `uv run --no-sync pytest -q` | `0` | `PASSED` (`178 passed`, covering `test_temporal.py`, `test_calibration.py`, `test_pipelines.py`, `test_library_only.py`, and `test_stage_r5_parity.py`) |

---

## 3. Stage R5 Handover Record

~~~yaml
stage: R5
owner: Antigravity
qa: Codex
input_commits:
  - "TangoMovementLabs/MovementCore@9d2ded4ec319f6c1ee5f5a0a89149e395c56df5c (develop after PR #15)"
output_commits:
  - "Branch feat/mc-rust-r5-temporal-calibration (exact commit SHA recorded in PR & QA handover)"
pull_requests: []
tests_run:
  - "cargo fmt --all -- --check (exit 0)"
  - "cargo clippy -p movement-core --all-targets --locked -- -D warnings (exit 0)"
  - "cargo test -p movement-core --locked (exit 0, 22 passed)"
  - "cargo check -p movement-core --target wasm32-unknown-unknown --locked (exit 0)"
  - "cargo tree -p movement-core --locked (exit 0, zero pyo3)"
  - "uv run --no-sync maturin develop --release --locked (exit 0)"
  - "uv run --no-sync ruff check src tests (exit 0)"
  - "uv run --no-sync mypy src tests/unit/test_native_spike.py tests/unit/test_stage_r2_parity.py tests/unit/test_stage_r3_parity.py tests/unit/test_stage_r4_parity.py tests/unit/test_stage_r5_parity.py (exit 0, 42 files)"
  - "uv run --no-sync pytest -q (exit 0, 178 passed)"
tests_passed:
  - "All Rust pure-crate, WASM compile, Python lint/type, Stage 9A temporal/calibration, pipeline, and Stage R5 1e-12 NumPy quantile/boundary parity tests"
tests_failed_or_skipped:
  - "Workspace-wide clippy: NOT RUN locally (requires standalone Python discovery for pyo3); pure-crate clippy passed"
  - "macOS arm64 and Linux x86_64 wheel builds: NOT RUN locally (covered by GitHub Actions matrix on PR)"
parity_differences:
  - "TemporalConfig.max_events above i64::MAX is clamped to (1 << 63) - 1 at the Python wrapper boundary instead of overflowing PyO3 integer conversion."
  - "calibration::linear_quantile and median_f64 reject all non-finite inputs (NaN, ±inf) — including infinite intermediate deviations such as linear [-1e308, 1e308, 1e308] — and use an overflow-safe convex fallback when extreme finite endpoints (±1e308) would otherwise overflow b - a or a + b."
  - "calibration::estimate_baseline (angular=True) uses exact anchor + wrapped(v - anchor) when anchor.abs() <= 1e12 and direct arithmetic is finite, falling back to modulo-360° normalization when anchor.abs() > 1e12 (to prevent ULP washout changing calibration acceptance at extreme magnitudes such as 1e13) or on overflow, rejecting non-finite intermediates and avoiding ±1e308 NaN outputs from the Python baseline."
artifacts_and_hashes:
  - "crates/movement-core/src/temporal.rs"
  - "crates/movement-core/src/calibration.rs"
  - "crates/movement-core-python/src/lib.rs"
  - "docs/migration/rust-r5-temporal-calibration.md"
known_limitations:
  - "Pipelines and provider session orchestration (R6) remain in Python until Stage R6"
rollback: "Close/revert R5 PR before merge; main (6574351) and TangoPosture v0.6.0 (7000646) remain completely untouched."
acceptance_status: "pending"
founder_decision: "pending"
~~~
