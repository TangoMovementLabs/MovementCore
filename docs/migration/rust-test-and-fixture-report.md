# MovementCore & TangoPosture Test, Schema, and Fixture Inventory (`MC-RUST-001` Stage R0)

> **Status:** Frozen Stage R0 Audit (11 December 2026)
>
> **Scope:** Complete inventory of `MovementCore` tests, JSON Schemas, golden fixtures, `TangoPosture` tests/desktop verification artifacts, differential parity corpus plan, and asset/licence escalations.

---

## 1. MovementCore Baseline Test & Schema Inventory

**Audited commit:** `8156b5669209222f706082f20a58c544d4742414` (`origin/develop`, Python `3.11.18`, NumPy `2.4.6`, `movement-core 0.2.0`)

### 1.1 Automated Suite (`153` tests, `11` unit modules)

| Test File | Collected Tests | Observed Execution (`pytest -v`) | Coverage Scope | Migration Parity Role |
|---|---|---|---|---|
| `tests/unit/test_calibration.py` | `2` | `PASSED` | Linear & angular baseline median/MAD, MAD instability rejection, interval quantiles, 4-hold repeatability | Stage `R5` differential & unit checks |
| `tests/unit/test_contracts.py` | `6` | `PASSED` | `__all__` exports & version `0.2.0`, zero UI/vision imports, `PoseOrigin` normalization & inference priority, frozen `Landmark` / `FrameObservation` / `QualityResult` | Stage `R2` + binding metadata checks |
| `tests/unit/test_geometry.py` | `51` | `PASSED` | `pixel`, `wrapped`, `calculate` (`slice1_golden.json` `1e-12` parity & degenerate errors), `torso_axis_alignment` (`width - 1`/`height - 1`, invalid dims, missing/OOB) | Stage `R2` differential (`1e-12`) & unit checks |
| `tests/unit/test_library_only.py` | `5` | `PASSED` | Packaging `entry_points == []`, sole `numpy` base dep, no `__main__.py`, zero hidden `PySide6`/`cv2`/`mediapipe`/`torch`/`pydantic`, multi-thread isolation across ingestion, tracker, registry, and `AnalysisSession` | Stages `R1`–`R7` wheel & concurrency gates |
| `tests/unit/test_metric_registry.py` | `7` | `PASSED` | Built-in `create_default_registry()`, shared `"sagittal_posture_bundle"` single-execution counts, selective topological DAG execution, cycle/unknown errors, validity gating, `MetricPlugin` bridge, Stage 2 envelope evaluation | Stage `R4` plugin & DAG scheduler checks |
| `tests/unit/test_pipelines.py` | `4` | `PASSED` | `AnalysisSession` `process_frame` vs `process_observation` parity, `display_interpolated` exclusion, `lost_track_ids`, bounded LRU evaluator/history caps, `cancel()`, idempotent `close()` | Stage `R6` unified lifecycle & parity checks |
| `tests/unit/test_pose_provider.py` | `7` | `PASSED` | `MissingOptionalDependencyError` on absent MediaPipe, `verify_model_file()` checksums, monotonic VIDEO ms enforcement, BGR->RGB conversion, lazy provider factory | Stage `R6` Python adapter parity checks |
| `tests/unit/test_quality.py` | `26` | `PASSED` | `reliable()` confidence/presence/visibility boundary truth table, `[0, 1]` bounds, `NaN`/`Inf`/`None` rejection | Stage `R2` exact parity checks |
| `tests/unit/test_temporal.py` | `3` | `PASSED` | `exponential_smooth_step` linear/angular wrap, `smooth_series_causal` vs `smooth_series_batch` gap resets, `TemporalEvaluator` hysteresis, bounds, and `reset()` | Stage `R5` differential & unit checks |
| `tests/unit/test_tracking.py` | `8` | `PASSED` | Crossing/permuted order, duplicate suppression, `shot_cut` resets & retired IDs, post-cut single-B non-rebinding, conflicting anchor rejection, ambiguity margin check, 360-deg giro 4-frame gap interpolation, bounded history | Stage `R3` discrete & trace parity checks |
| `tests/unit/test_wire_contracts.py` | `34` | `PASSED` | Draft 2020-12 schema JSON validation, `stage2_wire_golden.json` round-trips, strict vs lenient unknown keys, nonfinite/`bytes`/numeric `schema_version` rejection, duplicate ID checks, ms helpers | Stage `R2` serde & validation checks |
| `tests/integration/.gitkeep` | `0` (`NOT RUN`) | Empty placeholder | Reserved for cross-module & Rust-Python binding integration tests | Stages `R1`–`R7` |
| `tests/regression/.gitkeep` | `0` (`NOT RUN`) | Empty placeholder | Reserved for real annotated giro/clip regressions once authorised footage exists | Deferred / Evidence-gated |

### 1.2 Runnable Examples & Distribution Smoke Artifacts

- `examples/metric_registry_plugin_example.py`: `PASSED` (`EX1_EXIT=0`; `head_forward=0.085091`, `trunk_inclination=-3.052883`, `upright_reserve_deg=15.000000`).
- `examples/session_pipeline_example.py`: `PASSED` (`EX2_EXIT=0`; `recorded_events=1`, `WITHIN_REFERENCE -> PENDING -> DEVIATION`).
- `uv build --offline`: `PASSED` (`movement_core-0.2.0-py3-none-any.whl` `78193` bytes, `movement_core-0.2.0.tar.gz` `104679` bytes).

### 1.3 Schemas & Frozen Synthetic Fixtures

| Path | Size (bytes) | Schema / Format | Coverage & Purpose |
|---|---|---|---|
| `schemas/observation_envelope.v1.schema.json` | `4731` | JSON Schema Draft 2020-12 (`schema_version = "1.0"`) | Single-frame `ObservationEnvelope` validation (`strict=True` matches `additionalProperties: false`) |
| `schemas/observation_sequence.v1.schema.json` | `2656` | JSON Schema Draft 2020-12 (`schema_version = "1.0"`) | Sequence payload validation (`tracking_policy`, `ProviderCapabilities`, `ManualAnchor` array) |
| `tests/unit/fixtures/slice1_golden.json` | `13401` | JSON (synthetic, `schema_version: 1`) | Baseline golden cases & explicit tolerances (`1e-12` for `pixel`, `wrapped`, `calculate`, `torso_axis_alignment`; `1e-9` for `measure_and_session`; `exact` for discrete fields) |
| `tests/unit/fixtures/stage2_wire_golden.json` | `11617` | JSON (synthetic, `schema_version: "1.0"`) | Canonical wire envelopes/sequences (`compat19_missing_landmark`, `mediapipe33_two_person`, `ordered_sequence`) |

---

## 2. TangoPosture (`TangoPostureOpenCommunity`) Test & Packaging Baseline

**Audited commit:** `70006468634051c094df9854d061aaede9e29a30` (`origin/main`, `v0.6.0`) / `93e1223ec4ea657c15b5d90e004ac655a0cef12b` (`origin/develop`, identical code tree)

**Pinned `movement-core` in Community `.venv`:** `0.1.0` from Git commit `ed8e5d7dc645994e027c53ffe6838c24d21d8cac`

### 2.1 Observed Community Suite Results (`721` total tests across `45` files)

| Suite | Collected Tests | Command & Environment | Observed Result | Notes / Exceptions |
|---|---|---|---|---|
| Static lint (`ruff`) | `src` + `tests` | `uv run --no-sync ruff check src tests` | `PASSED` (`exit=0`) | Clean |
| Static types (`mypy`) | `121` source files | `uv run --no-sync mypy src` | `PASSED` (`exit=0`) | Clean |
| Unit (`tests/unit`, `26` files) | `447` | `uv run --no-sync pytest -q tests/unit` (`QT_QPA_PLATFORM=offscreen`) | `PASSED` (`447 passed in 14.56s`, `exit=0`) | Includes `test_archive.py`, `test_couple_analysis.py`, `test_movement_core_slice1_baseline.py`, `test_temporal_calibration.py`, `test_torso_axis.py`, `test_session_state.py`, `test_models.py` |
| Integration (`tests/integration`, `6` files) | `67` | Sandboxed: `uv run --no-sync pytest -q tests/integration -k "not test_real_lite_model_inference_and_stage2_envelope_if_available"` | `PASSED` (`66 passed, 1 deselected in 8.64s`, `exit=0`) | Covers `test_movement_core_integration.py`, `test_stage3_tracking_integration.py`, `test_stage9b_community_cutover.py`, `test_app.py`, `test_storage_session.py` |
| Real MediaPipe integration (`test_stage4_provider_integration.py`) | `3` | Sandboxed: crashed (`0xc0000008` in `mediapipe_c_utils.py:135`); Unsandboxed: `uv run --no-sync pytest -v tests/integration/test_stage4_provider_integration.py` | `PASSED` outside sandbox (`3 passed in 0.44s`, `exit=0`) | Restricted Windows AppContainer sandbox triggers native MediaPipe handle exception `0xc0000008` in `pose_landmarker.create_from_options` |
| Qt UI (`tests/qt`, `13` files) | `207` | `QT_QPA_PLATFORM=offscreen uv run --no-sync pytest -q tests/qt` (sandboxed) | `207 passed in 2410.79s (0:40:10)`; **pytest exited `-1073741816` (`0xC0000008`) after `[100%]`** | All 207 Qt tests passed, then native teardown hit Windows `0xC0000008` under restricted sandbox |
| Community Fixture Inventory | `1` JSON fixture | `tests/fixtures/movement_core_slice1_golden.json` | Verified in `test_movement_core_integration.py` & `test_movement_core_slice1_baseline.py` | Covers synthetic Slice 1 vectors and `measure_side` checks |
| Installed Desktop App (local Windows host) | Installed binary | `C:\Users\corre\AppData\Local\Programs\TangoPosture\_internal` | **Version `0.5.4` installed locally** (`tango_posture-0.5.4.dist-info\METADATA`; bundles `pydantic_core`, zero `movement_core` dist) | Pre-Stage 9B `0.5.4` is on disk; GitHub `v0.6.0` pre-release (`7000646`, run `48282630899`) passed CI + built Windows/macOS/Linux installers on 9 Dec 2026 |

---

## 3. Differential Parity Corpus Plan (`R2`–`R6`)

To enforce zero silent drift (`MC-RUST-001` Sections 6.3 and 11), `tests/differential/` (new test directory added in `R2`, runnable against an out-of-tree pinned Python oracle checkout — never bundled in production wheels) will freeze and compare:

1. **Oracle Freeze:** Generate language-neutral JSON corpora from the frozen Python engine (`6574351` / `8156b56` with `Python 3.11.18` and `NumPy 2.4.6`), storing input payloads, config, Python/NumPy SHA metadata, and expected outputs under `tests/golden/` (`synthetic` vectors only). Never regenerate expected reference files from Rust outputs.
2. **Stage-by-Stage Differential Suites:**
   - **R2 (`contracts`, `quality`, `geometry`):** Expand `slice1_golden.json` + `stage2_wire_golden.json` with out-of-unit-box wire values, world-coordinate rejection, mirrored/rotated/non-unit aspect errors, `NaN`/`Inf` metadata tokens, strict vs lenient unknown keys, degenerate segments, and `width <= 1` / `height <= 1` bounds.
   - **R3 (`tracking`):** Multi-frame crossing paths, duplicate suppression ties, shot-cut resets, single-dancer post-cut unanchored tracks, contradictory `TrackAnchor` sequences, margin boundary ties (`0.15` torso lengths), 360-deg giro 4-frame occlusion gap, and bounded buffer eviction (`max_history_frames`).
   - **R4 (`metrics`, `plugins`):** Built-in 5 metrics + shared `"sagittal_posture_bundle"` intermediate reuse (`execution_counts`), unknown/cycle error cases, mixed `display_interpolated` + `propagated` gating, `min_torso_pixels` rejections, and Python plugin callbacks (including `side` overrides and exception propagation).
   - **R5 (`temporal`, `calibration`):** Irregular timestamps, `max_gap_seconds` exact boundary resets, bidirectional batch vs causal smoothing, +/-180-deg threshold wrapping vs unwrapped linear bounded hysteresis, `max_events` eviction, circular baseline unwrapping, and 4-hold repeatability rejections.
   - **R6 (`pipelines`):** Equivalent `process_frame` vs `process_observation` vs `process_sequence` traces, continuous-float sub-millisecond timestamps (`process_continuous_observation`), `pause(reason)` / resume segment preservation, LRU evaluator cap (`max_track_evaluators`), cooperative `cancel()`, and idempotent `close()`.

---

## 4. Asset, Licensing & Provenance Escalations

| Item | Observed State in R0 | Action / Escalation Required |
|---|---|---|
| **Authorised annotated tango / giro video clips** | **ABSENT** (`0` video files found in `MovementCore` or `TangoPostureOpenCommunity`; `tests/regression/` contains only `.gitkeep`) | Disclose absence per Section 12 `R0`–`R3`; keep segmentation, appearance extraction, and offline reconciliation gated until Founder supplies authorised annotated clips |
| **MediaPipe BlazePose models (`lite`/`full`/`heavy`)** | Offline checksum manifest pinned in `movement_core.pose.MEDIAPIPE_MODEL_MANIFEST` (Apache-2.0 per BlazePose model card); **zero weights shipped inside `movement-core` wheel/sdist** | Continue keeping model downloads explicit/offline-verified in host/installer packaging; Rust pure core must carry zero model weight paths |
| **Rust dependency licence compliance** | Base `movement-core` Python package is `Apache-2.0` (`LICENSE`, `NOTICE`) | All Rust crate dependencies (`serde`, `serde_json`, `thiserror`, `pyo3` for wheel binding) use permissive `MIT OR Apache-2.0` licences compatible with `Apache-2.0`; verify full tree via `cargo license` / `cargo deny` / SBOM in `R1`–`R8`. Keep Community `PySide6` (`LGPL-3.0`) strictly separated inside `TangoPosture` |
| **Historical installed app baseline (`0.5.4` vs `v0.6.0`)** | Local installed Windows desktop app is `0.5.4`, while GitHub `v0.6.0` installer artifacts (`7000646`) hold the actual pre-Rust Stage 9B baseline | Before Stage `R7` cutover, Founder should download/freeze `v0.6.0` installers + `SHA256SUMS.txt` + sample `.tpc`/`.tp`/SQLite archives from GitHub Release `v0.6.0` as the authoritative rollback artifact |
