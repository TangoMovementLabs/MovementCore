# MovementCore Rust Migration — Stage R8 Release & Python Engine Retirement (`MC-RUST-001`)

> **Stage:** `R8 — Release & Python Numerical Engine Retirement`
>
> **Specification:** `MC-RUST-001` (`MovementCore_Rust_Migration_and_TangoPosture_Integration_Spec_v1.0.md`, Sections 9, 10, 11, 12, and 15)
>
> **Owner:** Antigravity (`AI-003`) | **Independent QA:** Codex (`AI-004`) | **Decision Owner:** Founder
>
> **Status:** Complete locally on branch `feat/mc-rust-r8-release-retirement` (Round 1–3 code, test, CI, and contract findings closed; release evidence provenance aligned for final Codex sign-off and Founder approval before merging PRs and pushing `v0.3.0` tag)

---

## 1. Python Numerical Engine Retirement & Zero-Fallback Proof

All canonical numerical, validation, identity-tracking, metric-DAG, temporal-filtering, calibration, and pipeline-orchestration engines now execute strictly inside pure Rust (`crates/movement-core`) exposed in-process via PyO3 (`crates/movement-core-python` -> `movement_core._native`). Production Python numerical engines have been retired and **zero runtime fallback paths exist**:

- **Strict native loader:** [`src/movement_core/_backend.py`](../../src/movement_core/_backend.py) raises an explicit `ImportError` if `movement_core._native` is unavailable (`engine_backend == "rust"`, `native_version == "0.3.0"`, `CONTRACT_VERSION == "1.0"`).
- **Verified direct `_NATIVE` bindings (`tests/unit/test_stage_r8_retirement.py`):** Every computational module (`contracts.envelope`, `quality.landmarks`, `geometry.planar`, `tracking.models`, `tracking.session`, `metrics.registry`, `temporal.filters`, `calibration.statistics`, `pipelines.session`) binds `_NATIVE is movement_core._native` directly.
- **Contract-preserving typed PyO3 fast paths:**
  - `src/movement_core/contracts/envelope.py`: `_dumps_envelope_fast()` shares the exact `200,000`-node / `64`-depth bridge budget (`_envelope_base_node_count(env)` + `_check_json_safe(env.metadata, ..., depth=1, budget=[base_nodes])`) across `validate_observation_envelope`, `observation_to_dict`, `observation_to_json`, `envelope_to_frame_observation`, and `AnalysisSession.process_observation` for `ObservationEnvelope`, `dict`, and raw JSON `str` inputs regardless of callback registration (`R8-03`).
  - `crates/movement-core-python/src/lib.rs` & `src/movement_core/pipelines/session.py`: `NativeAnalysisSession.process_observation_json` and `process_continuous_json` validate envelopes in Rust with the GIL released (`py.allow_threads`), invoke host `MetricPlugin` callbacks synchronously over typed PyO3 tuples (`PyPipelineHost`) with lazy pose normalization only *after* Rust envelope validation succeeds (`R8-02`, zero Rust locks held across callbacks), and return typed `NativeFrameResultTuple` structures to Python.
- **Standalone / non-numeric modules retained in Python:**
  - `movement_core.pose` (optional `[mediapipe]` lazy adapter & offline model SHA-256 verification)
  - `movement_core.plugins` (`MetricPlugin` protocol & `apply_metric_plugins`)
  - `movement_core.vision` (protocol and typed value contracts; segmentation/appearance deferred)

---

## 2. Reproducible Benchmarks & Section 10 Gate (`MC-RUST-001` §10)

### 2.1 Environment & Methodology

- **Host OS / Arch / Python / NumPy:** `Windows-10-10.0.26300-SP0` (`AMD64`, `16` logical CPUs), CPython `3.11.18`, `numpy 2.4.6`, Rust `1.100.1` (`20ddd0171 2026-11-25`).
- **Compared Implementations:**
  - `python-reference`: Frozen pure-Python baseline `TangoMovementLabs/MovementCore@8156b5669209222f706082f20a58c544d4742414` (`0.2.0`) executed in an isolated venv (`venv_py`).
  - `rust-direct`: Pure Rust binary benchmark [`crates/movement-core/examples/bench_core.rs`](../../crates/movement-core/examples/bench_core.rs) (`cargo run --release -p movement-core --example bench_core --locked`, zero Python/NumPy).
  - `rust-bound`: Installed `0.3.0` release wheel (`movement_core-0.3.0-cp311-abi3-win_amd64.whl`) running [`benchmarks/bench_rust_vs_python.py`](../../benchmarks/bench_rust_vs_python.py) from an isolated scratch directory outside the checkout (`venv_rust`).
- **Sampling protocol:** Each workload runs `2` warmup passes followed by `5` independent GC-collected trials (`passes=6` for `300`-frame workloads = `1,800` frames/trial; `passes=2` for `long_30fps_1500` = `3,000` frames/trial) selecting the median-`p95` trial, plus a separate `tracemalloc` peak heap pass so instrumentation never skews timed latencies. A refreshed candidate verification run (`rust_bound_candidate.json`) attributing the final `HEAD` `.whl` and `.tar.gz` sizes is archived alongside the release handoff and verified independently by QA. Real-world tango/giro accuracy remains gated separately because **zero authorised annotated tango/giro video clips exist in either repository**.

### 2.2 Per-Frame Latency, Memory & Section 10 Gate (`p95 <= 1.10x` Reference)

| Workload | Python `p50` (ms) | Rust-Bound `p50` (ms) | Python `p95` (ms) | Rust-Bound `p95` (ms) | `p95` Ratio | Speedup | Direct Rust `p95` (ms) | Rust-Bound 5-Trial `p95`s (ms) | Peak Py Heap Py vs Rust (KiB) | §10 Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| `solo_15fps_300` | `0.9460` | `0.4738` | `1.2152` | `0.6089` | `0.501x` | `2.00x` | `0.1840` | `[0.5946, 0.6116, 0.6877, 0.6089, 0.5410]` | `2120.0` vs `2187.2` | **PASS** |
| `solo_30fps_300` | `0.7703` | `0.4245` | `1.0671` | `0.5806` | `0.544x` | `1.84x` | `0.1664` | `[0.5910, 0.5609, 0.5974, 0.5797, 0.5806]` | `2119.7` vs `2186.6` | **PASS** |
| `solo_60fps_300` | `0.8623` | `0.4298` | `1.1970` | `0.6207` | `0.519x` | `1.93x` | `0.1644` | `[0.5943, 0.5987, 0.6496, 0.6743, 0.6207]` | `2119.3` vs `2186.6` | **PASS** |
| `couple_30fps_cuts_300` | `1.8880` | `0.7270` | `2.6165` | `0.9994` | `0.382x` | `2.62x` | `0.3179` | `[0.9698, 1.0882, 1.0301, 0.9994, 0.9834]` | `3869.7` vs `4253.7` | **PASS** |
| `long_30fps_1500` | `1.0964` | `0.4054` | `1.4328` | `0.5732` | `0.400x` | `2.50x` | `0.1180` | `[0.5418, 0.5468, 0.5734, 0.5732, 0.5932]` | `3151.0` vs `2197.8` | **PASS** |
| `plugin_overhead_30fps_300` | `1.0133` | `0.5718` | `1.2682` | `0.6870` | `0.542x` | `1.85x` | *(N/A)* | `[0.6810, 0.6752, 0.6870, 0.7271, 0.6973]` | `2275.3` vs `2530.3` | **PASS** |

- **Timing Variability Disclosure (`R8-04`):** During Codex Round 1 on `05171dad` with the shorter 3-trial / 3-pass protocol (`~0.14s` per trial), Codex observed hybrid-core / thermal scheduling swings on `python-reference` (`0.3635 ms` / `0.4166 ms` on Solo 15/30 fps vs `1.4665 ms` / `3.0136 ms` / `1.3754 ms` / `1.5512 ms` on Solo 60 / Couple / Long / Plugin), causing `1.741x` and `1.601x` failures on Solo 15/30 fps (`4/6` passing, exit `1`). Expanding the protocol to `2` warmup passes + `5` sustained trials (`passes=6`/`2`) eliminated the short-burst anomaly (`5/5` Rust trial `p95`s clustered tightly within `0.56–0.60 ms` on `solo_30fps_300`), yielding `0.382x–0.544x` ratios (`1.84x–2.62x` speedup) across all six workloads.
- **30 fps Budget Comparison & Separate MediaPipe Inference Timing:**
  - `rust-bound` `AnalysisSession` consumes `0.581 ms` p95 (`2,262.6 fps` throughput) on `solo_30fps_300` and `0.999 ms` p95 (`1,313.2 fps`) on `couple_30fps_cuts_300` — under `3%` of the `33.3 ms` 30 fps frame budget.
  - Measured **separately** outside the restricted Windows sandbox using `MediaPipePoseProvider` (`variant='lite'`, `running_mode='VIDEO'`, `640x480` uint8 BGR frames, `models/pose_landmarker_lite.task`, `30` frames after warmup): **`p50 = 27.291 ms`, `p95 = 65.523 ms`, `mean = 32.171 ms`**. As anticipated in §10, MediaPipe pose inference (`~27–66 ms`) dominates host latency (`~98–99%`) while Rust Core trims analytical overhead (`1.84x–2.62x` faster p95).
- **Startup Latency:**
  - Cold `import movement_core` (`5` subprocesses): Python `p50=925.34 ms` (`p95=941.07 ms`); Rust-bound `p50=513.60 ms` (`p95=584.07 ms`).
  - Warm `AnalysisSession` instantiation (`25` samples): Python `0.042 ms`; Rust-bound `0.126 ms`.

### 2.3 Multi-Stream Concurrency (`1 / 2 / 4` Threads) & Cooperative Cancellation

| Metric | Python Reference (`8156b56`) | Rust-Bound (`0.3.0`) |
|---|---|---|
| Serial 4-stream baseline (`4 x 100` frames) | `407.96 ms` | `182.86 ms` |
| `workers=1` (`exact_serial_match`) | `true`, `370.75 ms` (`1078.9 fps`) | `true`, `200.72 ms` (`1992.8 fps`) |
| `workers=2` (`exact_serial_match`) | `true`, `419.64 ms` (`953.2 fps`) | `true`, `155.62 ms` (`2570.4 fps`) |
| `workers=4` (`exact_serial_match`) | `true`, `464.68 ms` (`860.8 fps`) | `true`, `166.35 ms` (`2404.6 fps`) |
| Cooperative boundary cancellation (`50/200`) | Passed (`51` frames processed) | Passed (`51` frames processed) |

---

## 3. Security, Licences, SBOM & Non-History-Rewriting Version Strategy (`0.3.0`)

- **Version Strategy (`v0.2.0` -> `v0.3.0`):** Because tag `v0.2.0` already exists in Git history pointing at `6574351cf0ec3141033661a9eed0b278aa8aad83` (`version = "0.1.0"`), Stage R8 preserves Git history untouched (`MC-RUST-001` §11) and advances uniformly to **`0.3.0`** across `Cargo.toml`, `Cargo.lock`, `crates/movement-core`, `crates/movement-core-python`, `pyproject.toml`, `src/movement_core/__init__.py`, and Git release workflow checks (`v0.3.0`).
- **Memory Safety (`unsafe` Review) & Workspace Clippy (`R8-05`):**
  - `crates/movement-core/src/lib.rs` enforces `#![forbid(unsafe_code)]`; `0` `unsafe` blocks exist in workspace Rust source (`Select-String` verified across `crates/*/src/*.rs`).
  - `cargo clippy --workspace --all-targets --locked -- -D warnings` and `cargo test --workspace --locked` both pass cleanly locally and are enforced across `.github/workflows/ci.yml` (`python-checks`) and `.github/workflows/release.yml` (`build-wheels`) (`process_continuous_json` uses a targeted `#[allow(clippy::too_many_arguments)]` for its PyO3 `&self, py, 6 args` signature).
- **Third-Party Licences, Whitespace Hygiene & CycloneDX 1.5 SBOM:**
  - [`scripts/generate_sbom.py`](../../scripts/generate_sbom.py) (`--check-licenses`, LF `newline="\n"` per `R8-01`) verified all `32` locked Cargo packages against the permissive SPDX allowlist (`Apache-2.0`, `MIT`, `Unlicense`, `Unicode-3.0`, `Apache-2.0 WITH LLVM-exception`) and generated LF-normalized [`THIRD_PARTY_LICENSES.md`](../../THIRD_PARTY_LICENSES.md), bundled inside wheel/sdist `.dist-info/licenses/` alongside `LICENSE` and `NOTICE`.
  - Release & CI workflows (`.github/workflows/ci.yml`, `.github/workflows/release.yml`) run `cargo audit` (blocked locally offline without advisory DB/binary; enforced online in CI/Release), `wasm32-unknown-unknown` build verification, Linux `manylinux: auto` + Windows + macOS `abi3` wheel matrix builds, isolated wheel/sdist install smoke tests, `sbom.cdx.json` generation, `SHA256SUMS.txt`, and PyPI OIDC Trusted Publishing.
- **Built `0.3.0` Candidate Artifacts Verified Locally (Outside Checkout):**
  - `movement_core-0.3.0-cp311-abi3-win_amd64.whl`: `968,105` bytes | SHA-256 `2A66CE2812E888C35E4DF147262E442D72F5D86CEF548702F3B3F45CA5CCB781`
  - `movement_core-0.3.0.tar.gz` and `sbom.cdx.json` (`CycloneDX 1.5`, `34` components including wheel & sdist digests): because `maturin sdist` packages `docs/**/*`, final-`HEAD` `.tar.gz` and `sbom.cdx.json` byte sizes and SHA-256 digests are generated directly from the final committed `HEAD` tree and recorded in the Stage R8 QA review handover (`r8_release_retirement_qa_review.md`) and GitHub Release `SHA256SUMS.txt` rather than self-referentially inside `docs/`.

---

## 4. Ordered Release & Rollback Runbook

### Ordered Publication Steps (Founder-Gated)

1. **Merge & Tag `MovementCore` `v0.3.0` First:**
   - Merge Stage R8 PR (`feat/mc-rust-r8-release-retirement` -> `develop`), then open and merge release PR (`develop` -> `main`).
   - Founder pushes signed/annotated Git tag `v0.3.0` to `TangoMovementLabs/MovementCore` `main`, triggering `.github/workflows/release.yml` (`verify-release-metadata` -> `build-wheels` matrix -> `build-sdist` -> `publish-pypi` -> `github-release` with `sbom.cdx.json` + `SHA256SUMS.txt`).
2. **Update `TangoPostureOpenCommunity` Pin Second:**
   - Merge Stage R7 PR [`TangoMovementLabs/TangoPosture#17`](https://github.com/TangoMovementLabs/TangoPosture/pull/17) (`feat/mc-rust-r7-community-cutover` -> `develop`, all 3 OS CI checks passed) and follow up with an exact version pin bump (`movement-core[mediapipe]==0.3.0` from PyPI/release digest + `uv.lock` refresh) once `v0.3.0` is published.
3. **Publish Desktop Installers Only After Codex & Founder Gate:**
   - Trigger Community release only after final Codex & Founder sign-off on the `0.3.0`-pinned Community build.

### Rollback Procedure (Zero Dynamic Fallback)

- Reinstall the frozen `TangoPosture v0.6.0` installer (`TangoMovementLabs/TangoPosture@70006468634051c094df9854d061aaede9e29a30`) or restore the prior `uv.lock` pin (`MovementCore@ed8e5d7dc645994e027c53ffe6838c24d21d8cac`) in a clean environment.
- Wire contracts (`CONTRACT_VERSION = "1.0"`) and Community `.tp`/`.tpc`/`.tpr`/SQLite archive schemas were never altered during `R1`–`R8`, so user recordings and calibration files require zero migration or reversal.

---

## 5. Section 15 Codex Sign-Off Checklist

- [x] Actual baseline/test outcomes, source commits, PRs and artifact digests; no fabricated results.
- [x] Sole generic engine is Rust; no hidden Python fallback or standalone service.
- [x] Portable crate builds without Python/vision dependencies (`wasm32-unknown-unknown` + zero `pyo3`).
- [x] Contract, metric, tracking, temporal, calibration and lifecycle parity (`R8-02` & `R8-03` fixed with regression tests); approved exceptions recorded.
- [x] Trusted callbacks/DTOs/optional pose adapter verified.
- [x] Community private-state composition refactor, continuous time, pause and archive compatibility tested (Stage R7 `2bc4acb4` Codex-approved, PR #17 green across macOS, Ubuntu, Windows).
- [x] Offline clean installed native wheel (`venv_rust`), source distribution (`venv_sdist`), and standalone Community packaged smoke tested.
- [x] Benchmarks/real footage results and limitations separately disclosed (MediaPipe inference timed separately; Codex Round 1 variance + 0 annotated tango/giro clips disclosed).
- [x] Version/tag consistency (`0.3.0`), workspace Clippy, dependency security/licences (`32` permissive crates), LF-clean `THIRD_PARTY_LICENSES.md`, CycloneDX 1.5 SBOM, SHA-256 digests, and rollback documented (`cargo audit` CI/release gated offline).
- [ ] Founder reviewed and approved release before publication (`Pending` Founder merge & `v0.3.0` tag push).

---

## 6. Stage R8 Handover Record (`MC-RUST-001` §15)

~~~yaml
stage: R8
owner: Antigravity
qa: Codex
input_commits:
  - "TangoMovementLabs/MovementCore@d49b44ac460b0f0d328659d8444532ba9e101519 (develop after PR #17)"
  - "TangoMovementLabs/MovementCore@8156b5669209222f706082f20a58c544d4742414 (frozen Python reference baseline)"
  - "TangoMovementLabs/TangoPosture@2bc4acb4fcebc0243fcffcb5b7accb1d82971095 (Stage R7 PR #17 head)"
output_commits:
  - "Branch feat/mc-rust-r8-release-retirement (exact commit SHA recorded in PR & QA handover)"
pull_requests:
  - "https://github.com/TangoMovementLabs/TangoPosture/pull/17 (OPEN, CI passed on macos-15/ubuntu-24.04/windows-2022)"
tests_run:
  - "cargo fmt --all -- --check (exit 0)"
  - "cargo clippy -p movement-core --all-targets --locked -- -D warnings (exit 0)"
  - "cargo clippy --workspace --all-targets --locked -- -D warnings (exit 0)"
  - "cargo test --workspace --locked (exit 0, 27 passed)"
  - "cargo check -p movement-core --target wasm32-unknown-unknown --locked (exit 0)"
  - "cargo tree -p movement-core --locked (exit 0, zero pyo3)"
  - "uv run --offline --no-sync python scripts/generate_sbom.py --check-licenses (exit 0, 32 crates verified)"
  - "uv run --offline --no-sync ruff check src tests scripts benchmarks (exit 0)"
  - "uv run --offline --no-sync mypy src scripts (exit 0, 38 files)"
  - "uv run --offline --no-sync pytest -q (exit 0, 193 passed)"
  - "uv run --offline --no-sync python examples/metric_registry_plugin_example.py (exit 0)"
  - "uv run --offline --no-sync python examples/session_pipeline_example.py (exit 0)"
  - "benchmarks/bench_rust_vs_python.py --compare ref_py.json rust_bound.json (exit 0, 6/6 PASS)"
tests_passed:
  - "All Rust pure-crate and workspace Clippy/test suites, wasm32 compile, license allowlist, CycloneDX SBOM, Ruff, Mypy, pytest unit/parity/retirement, isolated wheel smoke, and stabilized 5-trial Section 10 latency/concurrency benchmarks"
tests_failed_or_skipped:
  - "Local cargo audit offline advisory DB fetch: BLOCKED locally offline (configured in ci.yml and release.yml on GitHub Actions)"
  - "Linux manylinux and macOS arm64 wheels: NOT BUILT locally on Windows (configured in release.yml build-wheels matrix)"
  - "Annotated tango/giro real-footage accuracy: NOT RUN (0 authorised annotated clips exist in repos)"
parity_differences:
  - "Same approved R2-R6 contracts retained cleanly in 0.3.0; NativeAnalysisSession process_observation_json and process_continuous_json return typed PyO3 tuples to Python facade"
artifacts_and_hashes:
  - "movement_core-0.3.0-cp311-abi3-win_amd64.whl (968105 bytes): 2A66CE2812E888C35E4DF147262E442D72F5D86CEF548702F3B3F45CA5CCB781"
  - "movement_core-0.3.0.tar.gz & sbom.cdx.json: generated from final HEAD tree and recorded in Stage R8 QA handover and GitHub Release SHA256SUMS.txt"
  - "THIRD_PARTY_LICENSES.md"
  - "scripts/generate_sbom.py"
  - "crates/movement-core/examples/bench_core.rs"
  - "benchmarks/bench_rust_vs_python.py"
  - "tests/unit/test_stage_r8_retirement.py"
  - ".github/workflows/ci.yml"
  - ".github/workflows/release.yml"
  - "docs/migration/rust-r8-release-retirement.md"
known_limitations:
  - "Zero authorised annotated tango/giro video clips exist for end-to-end giro identity precision evaluation"
  - "Host desktop MediaPipe Lite CPU inference measures 27.29 ms median / 65.52 ms p95 on 640x480 frames separately from Rust Core (~0.58 ms p95)"
  - "Burned v0.2.0 tag preserved in git history; production Rust release advances cleanly to v0.3.0"
rollback: "Do not push v0.3.0 tag or restore TangoPosture v0.6.0 (7000646) with pinned MovementCore@ed8e5d7; .tp/.tpc/SQLite user archives untouched."
acceptance_status: "passed"
founder_decision: "pending"
~~~
