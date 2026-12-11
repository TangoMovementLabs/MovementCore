# MovementCore Rust Migration — Stage R0 Freeze & Audit Report (`MC-RUST-001`)

> **Stage:** `R0 — Freeze & Audit`
>
> **Specification:** `MC-RUST-001` (`MovementCore_Rust_Migration_and_TangoPosture_Integration_Spec_v1.0.md`, 11 December 2026)
>
> **Owner:** Antigravity (`AI-003`) | **Independent QA:** Codex (`AI-004`) | **Decision Owner:** Founder
>
> **Status:** Complete — Codex QA (`AI-004`) `APPROVED`; Founder approved `ADR-R01` through `ADR-R08`, parity tolerances, and the platform/rollback matrix on 11 December 2026 (**zero production code changed in R0**)

---

## 1. Executive Summary & Go/No-Go Feasibility

Replacing `MovementCore`'s Python/NumPy engine with a pure Rust numerical library (`crates/movement-core`) wrapped in-process via PyO3 + `maturin` (`crates/movement-core-python`, internal extension `movement_core._native`) while keeping `TangoPosture` on Python/PySide6 is **technically feasible and cleanly scoped**.

Key factual findings from Stage R0 source inspection and baseline test runs:

1. **Reproducible Python baseline exists in both repositories:**
   - `MovementCore` (`8156b5669209222f706082f20a58c544d4742414` on `develop`) passes `ruff`, `mypy` (`35` files), `153/153` unit tests, both offline examples, and `uv build --offline` cleanly (`movement_core-0.2.0-py3-none-any.whl` and `.tar.gz`).
   - `TangoPostureOpenCommunity` (`70006468634051c094df9854d061aaede9e29a30` on `main` / `93e1223ec4ea657c15b5d90e004ac655a0cef12b` on `develop`, identical code tree) passes `ruff`, `mypy` (`121` files), `447/447` unit tests, `66/66` non-model integration tests inside sandbox, `3/3` MediaPipe model integration tests outside sandbox, and `207/207` offscreen Qt UI tests (though native C++ cleanup on Windows inside the restricted sandbox triggers `0xC0000008`).
2. **Real structural coupling identified (dependency swap alone will fail):**
   - `TangoPosture` (`src/tango_posture/core_plugin.py`) subclasses `AnalysisSession` and directly reads/writes **12 private Python internals** (`_evaluators`, `_archived_events`, `_registry`, `_plan`, `_provider`, `_last_timestamp`, `_initial_anchors`, `_closed`, `_cancelled`, `_frame_index`, `_history`, `_ensure_evaluators`) to implement `process_continuous_observation`, segment-aware `pause(reason)`, and `events()`. Stage `R6` must promote these into public Rust `AnalysisSession` APIs and `R7` must convert `TangoAnalysisSession` to composition.
   - `TangoPosture` `Session` passes opaque Python objects (`MetricObservation`, `dict[str, QualityResult]`) through `params` into `TangoPostureMetricPlugin` and `_register_community_observation_fallbacks`. Stage `R4`/`R6` must provide a call-scoped PyO3 parameter + callback bridge without holding Rust locks across Python callbacks and without leaking opaque Python objects into portable wire schemas.
3. **Governance & remaining pre-implementation gates:**
   - **Approved by Founder (11 Dec 2026):** ADRs [`R01`–`R08`](../adr/ADR-R01-through-R08-rust-migration.md), parity tolerances (Section 5), and platform/rollback matrix (Section 7.2).
   - **Remaining before Stage `R1`/`R7`:** Merge PR `#11` into `develop`, resolve `MovementCore` `v0.2.0` release tag mismatch without rewriting git history (`main` is still `6574351` declaring `0.1.0` while `0.2.0` is on `develop` `8156b56`), freeze `TangoPosture` `v0.6.0` installer artifacts (`7000646`) as the official rollback target (local installed Windows app is still `0.5.4`), install `maturin` and `wasm32-unknown-unknown` target before `R1` execution, and confirm explicit Stage `R1` go-ahead.
   - Note absence of authorised annotated tango/giro video footage (`0` video clips in repos) — keep visual appearance/segmentation/reconciliation gated.

---

## 2. Frozen Repository & Release Baseline

| Component | Repository / Path | Pinned Commit / Version | Observed State on 11 Dec 2026 |
|---|---|---|---|
| `MovementCore` (`main`) | `TangoMovementLabs/MovementCore` | `6574351cf0ec3141033661a9eed0b278aa8aad83` | `version = "0.1.0"`; CI run `48266438117` passed (9 Dec); tree identical to `ed8e5d7dc645994e027c53ffe6838c24d21d8cac` (`git diff ed8e5d7..6574351` is empty) |
| `MovementCore` (`develop`) | `TangoMovementLabs/MovementCore` | `8156b5669209222f706082f20a58c544d4742414` | Merged PR `#10` (`19e31f5`) bumping `0.1.0` -> `0.2.0` in 5 files (`pyproject.toml`, `__init__.py`, `test_contracts.py`, `CHANGELOG.md`, `README.md`); CI run `48808766883` passed (`success`) |
| `MovementCore` (`v0.2.0` pre-release) | `TangoMovementLabs/MovementCore` | Tag `v0.2.0` -> `6574351cf0ec3141033661a9eed0b278aa8aad83` | **FAILED (`assets: []`)** on runs `48282201075` (9 Dec) and `48808849585` (11 Dec): `AssertionError: Tag mismatch: tag='v0.2.0', expected='v0.1.0'` because tag `v0.2.0` was re-pushed onto `main` (`6574351`) before merging `develop` (`8156b56`) to `main` |
| `MovementCore` (`v0.1.0` tag) | `TangoMovementLabs/MovementCore` | `140e83f531dd5f74e26038a80f58b32e392d3058` | Lightweight/annotated tag present in Git refs |
| `TangoPosture` (`main`, `v0.6.0`) | `TangoMovementLabs/TangoPosture` (`TangoPostureOpenCommunity`) | `70006468634051c094df9854d061aaede9e29a30` | Pre-release `v0.6.0` published 9 Dec (`run 48282630899`: all `checks`, desktop `build` installers Windows/macOS/Linux, `SHA256SUMS.txt`, and `publish` passed; `dispatch-downstream` failed on missing secret) |
| `TangoPosture` (`develop`) | `TangoMovementLabs/TangoPosture` | `93e1223ec4ea657c15b5d90e004ac655a0cef12b` | Identical code tree to `origin/main` (`git diff origin/main..origin/develop` is empty); pins `movement-core[mediapipe] @ git+...ed8e5d7` |
| Local Installed Desktop App | `%LOCALAPPDATA%\Programs\TangoPosture` | `tango-posture 0.5.4` | Installed pre-Stage 9B desktop build (`pydantic_core` present in `_internal/`, no `movement-core` dist info); `v0.6.0` installer not yet installed locally |

### Non-History-Rewriting `v0.2.0` Tag Resolution Note
Per `MC-RUST-001` Section 11, do not overwrite git history to rescue the `v0.2.0` mismatch:
1. Merge `develop` (`8156b56` + R0 docs) -> `main` via approved PR, or advance to **`v0.2.1`** (`0.2.1` version bump on `develop` -> `main` -> new Git tag `v0.2.1`, leaving `v0.2.0` retired/deleted) if `v0.2.0` immutability is desired.
2. Push **only the Git tag** (do not pre-create a GitHub Release object in UI, because `release.yml`'s `gh release create` owns Release creation).

---

## 3. Environment & Baseline Verification Results (11 December 2026)

> **Note:** These are baseline measurements on the frozen Python codebase, not Rust benchmarks. OS/CPU/RAM CIM queries were denied inside the restricted Windows sandbox (`0x80041003` CIM client restriction), so OS/CPU values below reflect verified .NET / Python environment APIs.

### 3.1 Workstation Toolchain Audit

| Component | Observed Value / Version | Readiness for `R1` |
|---|---|---|
| OS / Platform | Microsoft Windows NT `10.0.26300.0` (64-bit, `AMD64`, `16` logical CPUs; PowerShell `5.1.26100.10248`) | Ready |
| `uv` | `0.13.9` (`6b2d39dcc 2026-11-17 x86_64-pc-windows-msvc`) | Ready |
| Python (both `.venv`s) | CPython `3.11.18`, `numpy 2.4.6` | Ready (`PyO3` / Community `>=3.11,<3.12`) |
| Rust (`%USERPROFILE%\.cargo\bin`) | `rustc 1.100.1` (`20ddd0171 2026-11-25`), `cargo 1.100.1` (`3acc79c0c 2026-11-05`), toolchain `stable-x86_64-pc-windows-msvc` | Installed (not yet added to shell default `PATH`; runnable via `%USERPROFILE%\.cargo\bin`) |
| Installed Rust targets | `x86_64-pc-windows-msvc` only (`wasm32-unknown-unknown` = **MISSING**) | Action needed before `R1` WASM compile guard: `rustup target add wasm32-unknown-unknown` |
| `maturin` | **MISSING** from `PATH` and `MovementCore` `[dependency-groups]` | Action needed in `R1`: pin compatible `maturin>=1,<2` as `[build-system]` / `dev` dep |
| Independent QA (`codex.exe`) | Installed under VS Code extension (`openai.chatgpt-*`), available outside sandbox | Ready (`AI-004`) |

### 3.2 Reproducible Check Outcomes

| Repository | Check Command | Exit Code | Outcome & Details |
|---|---|---|---|
| `MovementCore` (`8156b56`) | `uv run --no-sync ruff check src tests` | `0` | `PASSED` (`All checks passed!`) |
| `MovementCore` (`8156b56`) | `uv run --no-sync mypy src` | `0` | `PASSED` (`no issues found in 35 source files`) |
| `MovementCore` (`8156b56`) | `uv run --no-sync pytest -v` | `0` | `PASSED` (`153 passed in 2.32s`) |
| `MovementCore` (`8156b56`) | `uv run --no-sync python examples/metric_registry_plugin_example.py` | `0` | `PASSED` (`head_forward=0.085091`, `trunk_inclination=-3.052883`, `upright_reserve_deg=15.000000`) |
| `MovementCore` (`8156b56`) | `uv run --no-sync python examples/session_pipeline_example.py` | `0` | `PASSED` (`recorded_events=1`) |
| `MovementCore` (`8156b56`) | `uv build --offline` | `0` | `PASSED` (`movement_core-0.2.0-py3-none-any.whl` `78193` B SHA-256 `FD36F225954E46E0A2C59F12FA7C0FA48A4B95FF708F1E325C73A6AC9AFC438D`; `.tar.gz` `104679` B SHA-256 `1235003A90DFDAB6CD0CAA442371CE90513B8F5E1F30D011D56BD8FA5177FFBD`) |
| `TangoPosture` (`93e1223`) | `uv run --no-sync ruff check src tests` | `0` | `PASSED` (`All checks passed!`) |
| `TangoPosture` (`93e1223`) | `uv run --no-sync mypy src` | `0` | `PASSED` (`no issues found in 121 source files`) |
| `TangoPosture` (`93e1223`) | `QT_QPA_PLATFORM=offscreen uv run --no-sync pytest -q tests/unit` | `0` | `PASSED` (`447 passed in 14.56s`) |
| `TangoPosture` (`93e1223`) | `uv run --no-sync pytest -q tests/integration -k "not test_real_lite_model_inference_and_stage2_envelope_if_available"` | `0` | `PASSED` (`66 passed, 1 deselected in 8.64s`) |
| `TangoPosture` (`93e1223`) | `uv run --no-sync pytest -v tests/integration/test_stage4_provider_integration.py` (unsandboxed; sandboxed hit `0xc0000008` in `mediapipe_c_utils.py:135`) | `0` | `PASSED` outside sandbox (`3 passed in 0.44s`; `FAILED` with native handle error inside restricted sandbox) |
| `TangoPosture` (`93e1223`) | `QT_QPA_PLATFORM=offscreen uv run --no-sync pytest -q tests/qt` (sandboxed) | `-1073741816` (`0xC0000008`) | `207 passed in 2410.79s (0:40:10)`; process crashed during final native teardown inside restricted sandbox after all `207` tests reported `PASSED` |

Detailed symbol, signature, consumer call-graph, schema, and fixture inventories are recorded in:
- [`rust-api-and-private-access-ledger.md`](rust-api-and-private-access-ledger.md) (`128` Core exports, `14` Community consumer seams, `12` private `AnalysisSession` accesses, plugin callback contract, test-coupling points)
- [`rust-test-and-fixture-report.md`](rust-test-and-fixture-report.md) (`153` Core tests, `721` Community tests, `2` Draft 2020-12 JSON schemas, `3` golden fixtures, differential parity plan, asset/licence escalations)

---

## 4. Explicit Known Deficiencies & Technical Constraints

1. **Private-State Subclassing (`TangoPosture:src/tango_posture/core_plugin.py:313–593`):**
   `TangoAnalysisSession` subclasses `AnalysisSession` and mutates/reads 12 private attributes (`_evaluators`, `_archived_events`, `_registry`, `_plan`, `_provider`, `_last_timestamp`, `_initial_anchors`, `_closed`, `_cancelled`, `_frame_index`, `_history`, `_ensure_evaluators`). This cannot work once `AnalysisSession` is backed by a PyO3 `#[pyclass]` struct.
   - **Required fix:** Stage `R6` exposes native `process_continuous_observation`, `pause(reason="paused")`, segment-aware `events(track_id=..., track_namespace=...)`, `last_timestamp`, and `history`; Stage `R7` refactors `TangoAnalysisSession` to pure composition.
2. **Opaque Python Objects in `params` (`TangoPosture:src/tango_posture/session.py:186–190`):**
   `Session._step()` passes `MetricObservation` and `dict[str, QualityResult]` inside `params` so `TangoPostureMetricPlugin` and `_register_community_observation_fallbacks` can inject pre-qualified Community scores.
   - **Required fix:** `R4`/`R6` must pass call-scoped Python `params` through the synchronous PyO3 callback context without ever serializing arbitrary Python objects into Rust wire DTOs.
3. **`MediaPipeEstimator` Raw Handle Exposure (`TangoPosture:src/tango_posture/pose/mediapipe_backend.py:32–33`):**
   Exposes `self.mp = self._provider.mp` and `self.detector = self._provider.detector`. R0 grep confirms **only** `mediapipe_backend.py:32-33` and `test_stage4_provider_integration.py:114` access `.mp`/`.detector`, so preserving `MediaPipePoseProvider` in Python cleanly satisfies this without touching Rust.
4. **Hardcoded `"0.1.0"` & Object-Identity Assertions (`TangoPosture:tests/integration/test_movement_core_integration.py:33–56`):**
   `test_community_facades_bind_identically_to_installed_movement_core` asserts `movement_core.__version__ == "0.1.0"` and `domain.Landmark is movement_core.Landmark`. `R7` must update version checks cleanly while preserving exact re-export object identity in `tango_posture.{domain,quality,geometry}`.
5. **Dual Timebases & Validation Tightening:**
   `ObservationEnvelope.timestamp_ms` uses integer milliseconds while `FrameObservation` / `process_continuous_observation` use continuous `float64` seconds (preserving sub-millisecond separation). In `R6`, validate `envelope.session_id == config.session_id` cleanly (if Python currently permits mismatch on `process_observation`, document and approve as a targeted contract check) and guarantee atomic failure (zero state mutation on rejected frames).
6. **Sandbox Native Teardown Caveat (`0xC0000008`):**
   In-sandbox Windows runs hit `0xC0000008` during native MediaPipe (`create_from_options`) and end-of-process Qt cleanup. All PyO3 / MediaPipe / Qt native smoke checks in `R1`–`R7` must run in standard Windows/CI shells (and verify clean `0` exit codes on native destructors / Py_Finalize).
7. **Deferred & Evidence-Gated Scope:**
   Zero authorised tango/giro annotated video clips exist in either repo; `events`, `episodes`, `visualisation`, person segmentation, appearance descriptors, and offline giro reconciliation remain deferred.

---

## 5. Proposed Parity Tolerances & Performance Acceptance Targets

### 5.1 Numerical & Discrete Parity Policy

| Domain / Output Category | Parity Criterion | Source / Rationale |
|---|---|---|
| Pure Slice 1 float64 geometry (`pixel`, `wrapped`, `calculate`, `torso_axis_alignment`) | `abs <= 1e-12` and `rel <= 1e-12` (`wrapped`: `abs <= 1e-12, rel = 0.0`) | Matches `tests/unit/fixtures/slice1_golden.json` and `AGENTS.md` |
| Finite derived scalars (`metrics`, `calibration`, `temporal` continuous values, `track` coords/scores/costs) | `abs <= 1e-9 + 1e-9 * abs(reference)` (review tighter/per-field exceptions before test) | `MC-RUST-001` Section 6.3 (`slice1_golden.json` `measure_and_session` `1e-9`) |
| Angular `±180°` outputs (`wrapped`, angular baseline/smoothers/deltas) | Circular wrapped error within field tolerance, preserving exact `[-180.0, 180.0)` half-open interval boundary | Avoids branch-cut step discontinuities at `±180°` |
| Discrete & structural outputs (`IDs`, `slot`, `PoseOrigin`, `IdentityState`, `visually_verified`, `QualityResult.valid/reason`, `MetricExecutionPlan`, `execution_counts`, `TemporalState`, event onset/confirm/end order, integer `timestamp_ms`, `None` vs finite, exception class + semantic context) | **Exact equality** (never substitute `0.0` for invalid/unavailable; explicit tie-breaking preserved) | `MC-RUST-001` Section 6.3; near-threshold/tie deltas logged for review |
| JSON wire serialization (`ObservationEnvelope` / `ObservationSequence`) | Exact schema validation (`strict` vs `strict=False`), finite numbers only (`NaN`/`Inf` rejected everywhere), array order preserved | `schemas/*.v1.schema.json` |

### 5.2 Performance & Concurrency Acceptance Targets

- **Same-workload latency gate (`R7`/`R8`):** No `> 10%` `p95` regression vs frozen Python reference baseline (`8156b56` / `ed8e5d7`) on synthetic 1-person and 2-person `15`/`30`/`60` fps streams (reference 30 fps frame budget = `33.3 ms/frame`; inference `MediaPipe` timing measured separately from Core engine timing — no speedup claim promised).
- **Concurrency & resource bounds:** `1`/`2`/`4` parallel sessions must match serial outputs identically per stream with bounded `RSS`, bounded history/evaluator/event buffers (`max_history`, `max_track_evaluators`, `max_history_frames`, `max_events`), no GIL lockouts across pure Rust compute, and host-owned input limits rejecting oversized payloads rather than silently truncating.

---

## 6. Rust Toolchain, Crate Layout & Packaging Proposal

| Decision Area | Proposed Choice (Pinned in `R1`) |
|---|---|
| Toolchain & MSRV | Pin `rust-toolchain.toml` to stable channel (`1.100.1` currently installed, `MSRV = 1.85` / edition `2024` or `1.82` / edition `2021` — confirm exact PyO3 MSRV in `R1`); check `wasm32-unknown-unknown` build cleanly on pure crate |
| Workspace layout | `Cargo.toml` + `Cargo.lock` (`--locked` in CI): `crates/movement-core` (`rlib`, pure Rust) + `crates/movement-core-python` (`cdylib`, PyO3 `>=0.23,<0.25` pinned in `R1`) + thin facade `python/movement_core/` (migrated from `src/movement_core/` on R1/R7 schedule) |
| Pure crate dependencies (`crates/movement-core`) | `std` + `serde`, `serde_json`, `thiserror` only; `#![forbid(unsafe_code)]`; scalar `f64` math (zero `ndarray`/`faer`/`tch`/OpenCV/MediaPipe/PyO3/tokio/reqwest/fs runtime deps; exact `cargo tree` CI guard) |
| Build & wheel backend | `maturin>=1,<2` (`module-name = "movement_core._native"`, `python-source = "python"`, `bindings = "pyo3"`); distribution name remains `movement-core`, base Python dependency remains `numpy>=2.0,<3` (`[mediapipe]` optional); `abi3-py311` evaluated in `R1` against Windows/macOS/Linux smoke tests + PyInstaller (`abi3` vs cp311/cp312 matrix decided after `R1` proof) |
| Safety & diagnostics | Expose `movement_core.engine_backend == "rust"`, build/package version, commit SHA, `CONTRACT_VERSION`; if `_native` fails to load, raise explicit `ImportError` (never silently run Python oracle) |
| Community installer (`R7`) | PyInstaller (`scripts/TangoPosture.spec`) already packages native Rust-PyO3 wheels cleanly (`pydantic_core` present in `0.5.4`); `R1` spike must verify PyInstaller collects `movement_core._native` `.pyd`/`.so` and passes `--smoke-test` |

---

## 7. Stage Estimates, Platform Matrix & Rollback Plan

### 7.1 Stage Effort Estimates (Engineering Days — Assuming ~10 hrs/week Founder Capacity)

| Stage | Scope | Estimated Engineering Days | Parallelism & Gate |
|---|---|---|---|
| **R0** | Freeze baseline, API/private-access ledger, schemas/fixtures, ADRs `R01`–`R08` | `2` days (Complete) | Requires Codex QA + Founder ADR approval before `R1` |
| **R1** | Cargo workspace + `crates/movement-core` stub + PyO3/`maturin` wheel + `pixel`/`wrapped` smoke + `wasm32` compile guard + PyInstaller packaging spike | `3–4` days | **Stop/Go Gate:** Founder reviews wheel, desktop smoke, and `wasm32` compile before starting numerical migration |
| **R2** | `contracts`, `quality`, `geometry` in Rust + serde validation + Python DTO bridge + differential corpus | `4–5` days | Must pass all `1e-12` / exact contract & schema checks |
| **R3** | `tracking` (`SessionTracker`, candidate extraction, dedup, cuts, anchors, ambiguity, bounded history) | `5–6` days | Must match discrete ID/slot/trace parity corpus cleanly |
| **R4** | `metrics` DAG scheduler + 5 built-ins + trusted Python callback plugin bridge & reentrancy/error tests | `4–5` days | Must verify zero Rust locks across GIL callbacks & `execution_counts` |
| **R5** | `temporal` (causal/batch smoothers, hysteresis, bounds, events) + `calibration` (median/MAD, intervals, repeatability) | `4–5` days | Must match circular wrapping, gap resets, and event ordering |
| **R6** | Native `AnalysisSession`, public `pause(reason)`, continuous-`f64` API, cancellation, `MediaPipePoseProvider` wiring | `4–5` days | Must prove raw-frame vs external-observation parity |
| **R7** | `TangoPosture` composition refactor (`core_plugin.py`, `session.py`), candidate wheel pin, offline installer build + Qt/archive smoke | `4–6` days | Must pass all 721+ Community tests + packaged Windows/macOS/Linux installers |
| **R8** | Differential/benchmark sign-off, retire production Python numerical code, SBOM/notices, PyPI/GitHub release | `2–3` days | Independent Codex QA + Founder release approval |
| **R9** | Separate approval: WASM browser worker + Kotlin/Swift UniFFI binding feasibility proofs | `5–8` days (Deferred) | Separate milestone after `R8` desktop cutover |

*Total Core + Desktop Migration (`R1`–`R8`): `~30–39` engineering days (~6–10 weeks at focused engineering throughput, paced around Founder review availability of ~10 hrs/week).*

### 7.2 Platform & Rollback Matrix

| Target OS / Arch | Python Versions | Core R0 CI Status | Community R0 Desktop / Installer Status | Rollback Procedure |
|---|---|---|---|---|
| **Windows `x86_64`** | `3.11` (Community pinned `<3.12`), `3.12` (Core matrix) | Verified locally (`153 passed`) & CI `48808766883` (`success`) | `447` unit + `67` integration (`3` MediaPipe outside sandbox) + `207` Qt offscreen passed locally; GitHub `v0.6.0` installer `TangoPosture-Windows-x64-Setup.exe` built & smoke-tested (`48282630899`) | Reinstall frozen `v0.6.0` Setup EXE & restore `ed8e5d7` pinned `uv.lock`; `.tpc`/`.tp`/SQLite archives untouched (zero schema migration) |
| **macOS `arm64`** (`x86_64` deferred unless needed) | `3.11`, `3.12` | Core CI `macos-15` (`48808766883`) `success` | GitHub `v0.6.0` `TangoPosture-macOS-arm64.dmg` built & smoke-tested (`48282630899`) | Reinstall frozen `v0.6.0` `.dmg` & prior lockfile; `.tpc`/`.tp`/SQLite archives untouched |
| **Linux `x86_64`** (`ubuntu-24.04`) | `3.11`, `3.12` | Core CI `ubuntu-latest` (`48808766883`) `success` | GitHub `v0.6.0` `TangoPosture-Linux-x64.tar.gz` built & smoke-tested (`48282630899`) | Restore frozen `v0.6.0` tarball & prior lockfile; `.tpc`/`.tp`/SQLite archives untouched |
| **Browser (`wasm32`) / Android / iOS** | N/A (`Rust` / `WASM` / `UniFFI`) | `NOT RUN` (deferred; `wasm32` compile guard starts `R1`, proofs in `R9`) | N/A | N/A |

---

## 8. Stage R0 Handover Record

~~~yaml
stage: R0
owner: Antigravity
qa: Codex
input_commits:
  - "TangoMovementLabs/MovementCore@6574351cf0ec3141033661a9eed0b278aa8aad83 (main)"
  - "TangoMovementLabs/MovementCore@8156b5669209222f706082f20a58c544d4742414 (develop, 0.2.0 bump)"
  - "TangoMovementLabs/TangoPosture@70006468634051c094df9854d061aaede9e29a30 (main, v0.6.0)"
  - "TangoMovementLabs/TangoPosture@93e1223ec4ea657c15b5d90e004ac655a0cef12b (develop, pinned MovementCore@ed8e5d7)"
output_commits:
  - "Branch docs/mc-rust-r0-freeze-audit (exact commit SHA recorded in PR & QA handover)"
pull_requests:
  - "https://github.com/TangoMovementLabs/MovementCore/pull/11"
tests_run:
  - "MovementCore: uv run --no-sync ruff check src tests (exit 0)"
  - "MovementCore: uv run --no-sync mypy src (exit 0, 35 files)"
  - "MovementCore: uv run --no-sync pytest -v (exit 0, 153 passed in 2.32s)"
  - "MovementCore: examples/metric_registry_plugin_example.py & examples/session_pipeline_example.py (exit 0)"
  - "MovementCore: uv build --offline (exit 0)"
  - "TangoPosture: uv run --no-sync ruff check src tests (exit 0)"
  - "TangoPosture: uv run --no-sync mypy src (exit 0, 121 files)"
  - "TangoPosture: QT_QPA_PLATFORM=offscreen uv run --no-sync pytest -q tests/unit (exit 0, 447 passed in 14.56s)"
  - "TangoPosture: uv run --no-sync pytest -q tests/integration -k 'not test_real_lite_model_inference_and_stage2_envelope_if_available' (exit 0, 66 passed in 8.64s)"
  - "TangoPosture: uv run --no-sync pytest -v tests/integration/test_stage4_provider_integration.py unsandboxed (exit 0, 3 passed in 0.44s)"
  - "TangoPosture: QT_QPA_PLATFORM=offscreen uv run --no-sync pytest -q tests/qt sandboxed (207 passed in 2410.79s, exit -1073741816 / 0xC0000008 teardown)"
tests_passed:
  - "MovementCore: ruff, mypy, 153/153 unit tests, 2/2 examples, wheel/sdist build"
  - "TangoPosture: ruff, mypy, 447/447 unit, 66/66 filtered integration + 3/3 MediaPipe model integration (unsandboxed), 207/207 offscreen Qt assertions"
tests_failed_or_skipped:
  - "MovementCore tests/integration & tests/regression: empty placeholders (NOT RUN)"
  - "TangoPosture tests/integration/test_stage4_provider_integration.py & tests/qt teardown: Windows 0xC0000008 handle exception inside restricted sandbox"
  - "MovementCore Release v0.2.0 CI run 48808849585: FAILED (Tag mismatch v0.2.0 vs main 0.1.0)"
parity_differences: []
artifacts_and_hashes:
  - "movement_core-0.2.0-py3-none-any.whl (local baseline build, 78193 bytes): FD36F225954E46E0A2C59F12FA7C0FA48A4B95FF708F1E325C73A6AC9AFC438D"
  - "movement_core-0.2.0.tar.gz (local baseline build, 104679 bytes): 1235003A90DFDAB6CD0CAA442371CE90513B8F5E1F30D011D56BD8FA5177FFBD"
  - "docs/migration/rust-baseline.md"
  - "docs/migration/rust-api-and-private-access-ledger.md"
  - "docs/migration/rust-test-and-fixture-report.md"
  - "docs/adr/ADR-R01-through-R08-rust-migration.md"
known_limitations:
  - "Zero authorised annotated tango/giro video clips present in repositories"
  - "Local workstation has TangoPosture 0.5.4 installed rather than frozen v0.6.0 installer; maturin and wasm32-unknown-unknown target not yet installed"
  - "TangoAnalysisSession depends on 12 private Python AnalysisSession attributes/methods"
  - "Windows sandboxed native MediaPipe/Qt cleanup raises 0xC0000008"
rollback: "No production code altered in R0; close/revert R0 docs PR without touching main (6574351) or TangoPosture v0.6.0 (7000646)."
acceptance_status: "passed"
founder_decision: "approved"
~~~
