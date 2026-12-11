# MovementCore Rust Migration — Stage R3 Tracking Report (`MC-RUST-001`)

> **Stage:** `R3 — Tracking`
>
> **Specification:** `MC-RUST-001` (`MovementCore_Rust_Migration_and_TangoPosture_Integration_Spec_v1.0.md`, Section 12)
>
> **Owner:** Antigravity (`AI-003`) | **Independent QA:** Codex (`AI-004`) | **Decision Owner:** Founder
>
> **Status:** Complete locally (awaiting Codex QA sign-off and Founder approval before Stage `R4`; **zero `TangoPostureOpenCommunity` cutover changes made**)

---

## 1. Stage R3 Scope & Architecture

1. **Pure Rust Core Tracking Engine (`crates/movement-core/src/tracking.rs`):**
   - Implements `CORE_LANDMARKS`, `canonical_xy`, `AnalysisRegion`, `TrackingConfig` (with `validate()`), `TrackCandidate`, `TrackAnchor`, `AssignmentTrace`, `TrackedObservation`, `TrackedFrame` (with `to_observation_envelope`), `TrackingResult`, `TrackStateSnapshot`, `extract_pose_candidate`, `are_near_duplicate_candidates`, `filter_and_deduplicate_candidates`, `filter_and_deduplicate_poses`, `validate_anchors`, `SessionTracker`, and `track_sequence`.
   - Preserves deterministic stable tie-breaking, insertion-ordered active track evaluation, EMA velocity & bounded `scale_window` median scale tracking, shot-cut detection (frame gap, timestamp reset, and scene-jump fraction), ambiguity margin checks across all pairs (including single-feasible-pair swapped-cost verification), atomic anchor conflict rejection before mutating session state, bounded history (`max_history_frames` across frames, diagnostics, traces, and terminated IDs), and never-recycled session-scoped track IDs.
   - Remains `#![forbid(unsafe_code)]`, MSRV `1.85` compatible (zero Rust `1.88+` let-chains), pure `serde` + `serde_json` + `thiserror` with zero Python/PyO3/NumPy/ML/GUI/network/fs dependencies, compiling cleanly for `wasm32-unknown-unknown`.
2. **PyO3 Native Extension (`crates/movement-core-python/src/lib.rs`):**
   - Exposes `NativeSessionTracker` (stateful per-session Rust tracker with zero shared mutable global state) plus `canonical_xy_px`, `validate_tracking_config_json`, `validate_anchors_json`, `extract_pose_candidate_json`, `are_near_duplicate_candidates_json`, `filter_and_deduplicate_candidates_json`, and `filter_and_deduplicate_poses_json`.
   - Enforces the `MAX_JSON_BYTES = 16 MiB` pre-parse size bound on every JSON bridge entry point.
3. **Thin Python Facade (`src/movement_core/tracking/`):**
   - `models.py` and `session.py` route all candidate extraction, region filtering, near-duplicate suppression, anchor validation, and stateful session tracking directly to Rust `movement_core._native` with zero silent Python fallback.
   - Preserves all frozen Python dataclasses, exception types (`TypeError` for non-bool `allow_unanchored_post_cut_rebind`, `ValueError` for invalid numeric/string/anchor inputs), and read-only `_active_tracks` / `_pending_anchors` diagnostic views.

---

## 2. Annotated Real-Video Giro Disclosure

- **Synthetic 360-degree giro evidence:** Verified via `test_elliptical_360_giro_with_four_frame_gap_preserves_and_exports_valid_envelopes` in `tests/unit/test_tracking.py` (exact slot preservation, `reacquired` status, `gap_seconds == 0.40`, `visually_verified` provenance gating, and Stage 2 envelope roundtrip).
- **Real-video annotated giro corpus:** **Not present in this repository** (consistent with Stage R0 inventory in [rust-test-and-fixture-report.md](rust-test-and-fixture-report.md)). Real-video giro benchmarking remains deferred until an authorised external landmark corpus is provided.

---

## 3. Observed Verification Evidence

| Check | Command | Exit Code | Observed Result |
|---|---|---|---|
| Rust formatting | `cargo fmt --all -- --check` | `0` | `PASSED` |
| Pure crate Clippy | `cargo clippy -p movement-core --all-targets --locked -- -D warnings` | `0` | `PASSED` (zero warnings) |
| Pure crate unit tests | `cargo test -p movement-core --locked` | `0` | `PASSED` (`12 passed; 0 failed`) |
| WASM compile guard | `cargo check -p movement-core --target wasm32-unknown-unknown --locked` | `0` | `PASSED` (zero warnings) |
| Pure crate dep tree | `cargo tree -p movement-core --locked` | `0` | `PASSED` (`serde`, `serde_json`, `thiserror`; zero `pyo3`) |
| Native wheel develop | `uv run --no-sync maturin develop --release --locked` | `0` | `PASSED` |
| Python lint | `uv run --no-sync ruff check src tests` | `0` | `PASSED` (`All checks passed!`) |
| Python typecheck | `uv run --no-sync mypy src tests/unit/test_native_spike.py tests/unit/test_stage_r2_parity.py tests/unit/test_stage_r3_parity.py` | `0` | `PASSED` (`no issues found in 40 source files`) |
| Python unit & parity suite | `uv run --no-sync pytest -q` | `0` | `PASSED` (`167 passed in 1.38s`, covering `test_tracking.py`, `test_library_only.py`, `test_pipeline_session.py`, and `test_stage_r3_parity.py`) |

---

## 4. Stage R3 Handover Record

~~~yaml
stage: R3
owner: Antigravity
qa: Codex
input_commits:
  - "TangoMovementLabs/MovementCore@ff160495a664b899be2f357d0efff5dab13e8b91 (develop after PR #13)"
output_commits:
  - "Branch feat/mc-rust-r3-tracking (exact commit SHA recorded in PR & QA handover)"
pull_requests: []
tests_run:
  - "cargo fmt --all -- --check (exit 0)"
  - "cargo clippy -p movement-core --all-targets --locked -- -D warnings (exit 0)"
  - "cargo test -p movement-core --locked (exit 0, 12 passed)"
  - "cargo check -p movement-core --target wasm32-unknown-unknown --locked (exit 0)"
  - "cargo tree -p movement-core --locked (exit 0, zero pyo3)"
  - "uv run --no-sync maturin develop --release --locked (exit 0)"
  - "uv run --no-sync ruff check src tests (exit 0)"
  - "uv run --no-sync mypy src tests/unit/test_native_spike.py tests/unit/test_stage_r2_parity.py tests/unit/test_stage_r3_parity.py (exit 0, 40 files)"
  - "uv run --no-sync pytest -q (exit 0, 167 passed in 1.38s)"
tests_passed:
  - "All Rust pure-crate, WASM compile, Python lint/type, Stage 3 tracking behavioral/cut/anchor/giro/bounded-history tests, and Stage R3 native parity tests"
tests_failed_or_skipped:
  - "Annotated real-video giro corpus: NOT RUN (absent from repository; disclosed in Section 2)"
  - "macOS arm64 and Linux x86_64 wheel builds: NOT RUN locally (covered by GitHub Actions matrix on PR)"
parity_differences: []
artifacts_and_hashes:
  - "crates/movement-core/src/tracking.rs"
  - "crates/movement-core-python/src/lib.rs"
  - "docs/migration/rust-r3-tracking.md"
known_limitations:
  - "No external real-video annotated giro corpus is present in this repository (synthetic 360-degree giro with 4-frame gap verified)"
  - "Metrics/plugins (R4), temporal/calibration (R5), and pipelines (R6) remain in Python until their respective stages"
rollback: "Close/revert R3 PR before merge; main (6574351) and TangoPosture v0.6.0 (7000646) remain completely untouched."
acceptance_status: "pending"
founder_decision: "pending"
~~~
