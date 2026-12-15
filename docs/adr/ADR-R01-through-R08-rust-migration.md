# Proposed Architecture Decision Records: MovementCore Rust Migration (`MC-RUST-001`)

> **Status:** Approved & Implemented (`R0`–`R8`) — Founder approved ADRs `R01`–`R08` before Stage `R1`; Stage `R8` retires production Python numerical code and readies `0.3.0` for release.

These ADRs formalize Recommendations `R01` through `R08` of `MC-RUST-001` (`MovementCore_Rust_Migration_and_TangoPosture_Integration_Spec_v1.0.md`).

---

## ADR-R01: Single Repository & Integration Branch Policy

- **Status:** Approved & Implemented (`R0`–`R8`)
- **Context:** `MovementCore` already holds the canonical `v1.0` data contracts, schemas, tests, CI workflows, and PyPI release automation (`release.yml`). Splitting the Rust engine into a separate repository would create dual-repo version drift, duplicate issue/QA tracking, and split release provenance.
- **Decision:** Keep the Rust Cargo workspace (`crates/movement-core`, `crates/movement-core-python`), Python compatibility facade (`python/movement_core/`), schemas, and golden corpus inside the existing `TangoMovementLabs/MovementCore` repository, landing staged PRs (`R0`–`R8`) on feature branches into `develop` and preserving `main` (`6574351cf0ec3141033661a9eed0b278aa8aad83`) until an approved cutover.
- **Consequences:**
  - Single git history, unified CI/CD, and unbroken lineage from `v0.1.0`/`0.2.0`.
  - Requires keeping the Python reference oracle checked out out-of-tree (or from pinned tag/SHA) during differential parity testing rather than shipping two engines in one wheel.
- **Reversibility:** High during `R0`–`R7` (`main` untouched; additive feature branches into `develop`).

---

## ADR-R02: Pure Portable Rust Core (`movement-core`) Without Runtime Heavy Dependencies

- **Status:** Approved & Implemented (`R0`–`R8`)
- **Context:** Future targets include desktop Python (`TangoPosture`), browser (`wasm32-unknown-unknown`), mobile (`iOS`/`Android` via UniFFI), and backend workers (`MovementCloud`). Embedding Python, NumPy, OpenCV, MediaPipe, GUI, or async/network runtimes in the core numerical crate would break mobile/WASM compilation and violate library-only privacy invariants.
- **Decision:** Keep the `movement-core` Rust crate pure `std` + small audited pure-Rust dependencies (`serde`, `serde_json`, `thiserror`) using scalar `f64` arithmetic, `#![forbid(unsafe_code)]`, zero Python/PyO3/NumPy/ML/GUI/network/filesystem runtime dependencies, and no background threads or binary entry points.
- **Consequences:**
  - Same numerical engine compiles natively for `x86_64`/`aarch64` desktop/mobile and `wasm32-unknown-unknown`.
  - Every stage validates `cargo tree` feature isolation so Python/PyO3 remains strictly isolated in `crates/movement-core-python`.
- **Reversibility:** High; standard Rust crate boundary.

---

## ADR-R03: In-Process PyO3 + Maturin Native Extension Under Existing Package Names

- **Status:** Approved & Implemented (`R0`–`R8`)
- **Context:** `TangoPosture` is a PySide6 desktop application with 700+ tests, SQLite persistence, and PyInstaller installers. Rewriting the desktop app in Rust or launching an out-of-process RPC daemon would delay customer validation and duplicate serialization overhead.
- **Decision:** Expose the Rust core to Python hosts in-process via PyO3 (`crates/movement-core-python`, internal extension `movement_core._native`) built with `maturin`, retaining the PyPI distribution name `movement-core` and import package `movement_core` with a thin conversion-only Python facade (`python/movement_core/`) and diagnostic metadata (`engine_backend = "rust"`). If `movement_core._native` cannot load, raise an explicit import/packaging error — never silently fall back to the retired Python numerical code.
- **Consequences:**
  - Community integration remains strictly local/in-process with zero HTTP/IPC/CLI daemon overhead.
  - Existing PyInstaller packaging requires bundling `.pyd`/`.so` extensions (proven feasible by `pydantic_core` already bundled in the Windows installer).
- **Reversibility:** High until Stage R7/R8 cutover; rollback restores the prior frozen Python wheel/installer cleanly.

---

## ADR-R04: Preserve `CONTRACT_VERSION = "1.0"` Wire Schemas & Semantics

- **Status:** Approved & Implemented (`R0`–`R8`)
- **Context:** `schemas/observation_envelope.v1.schema.json` and `schemas/observation_sequence.v1.schema.json` define strict `1.0` DTO contracts already consumed by Stage 2–9B integration workflows.
- **Decision:** Keep `CONTRACT_VERSION = "1.0"`, `ENVELOPE_SCHEMA_VERSION = "1.0"`, field names, defaults, nullability, strict vs lenient unknown-field modes, coordinate conventions (`width`/`height` vs `width - 1`/`height - 1` overlay convention), nonfinite rejection rules, and both integer `timestamp_ms` and continuous-`f64` timebases unchanged during language migration. Any future defect fix tightening semantics (e.g., strict `session_id` match) or result-wire schema addition requires explicit Founder approval and versioning.
- **Consequences:**
  - Frozen Python reference fixtures and `TangoPosture` archives remain valid without data migration.
- **Reversibility:** High; schema files and differential parity suites enforce invariance automatically.

---

## ADR-R05: Ownership Split Between Generic Core DAG and Consumer Domain Plugins

- **Status:** Approved & Implemented (`R0`–`R8`)
- **Context:** `TangoPosture` depends on five Tango-specific metrics (`tango_head_pitch`, `tango_shoulder_clearance`, `tango_hip_offset`, `tango_knee_flexion`, `tango_torso_axis_tilt`), proprietary/open boundaries forbid putting Tango/MovementPro business logic in `MovementCore`, and `Session` feeds pre-qualified `MetricObservation` values into Core via `params`.
- **Decision:** `MovementCore` Rust owns generic `MetricRegistry` definitions, dependency resolution, cycle/unknown errors, validity gating (`display_interpolated`, `propagated`, `min_torso_pixels`), shared intermediates (`sagittal_posture_bundle`), topological execution order, and exact `execution_counts`. Consumers own domain plugins via a native trait or a synchronous, call-scoped trusted Python callback bridge (holding no Rust lock across Python calls, forbidding reentrant same-session calls, and keeping opaque Python `params` strictly outside portable serialization).
- **Consequences:**
  - Zero domain leakage into `MovementCore`; commercial `MovementPro` and open `TangoPosture` share the identical Core scheduler without duplicating DAG logic in Python.
- **Reversibility:** Medium once R4 lands; isolated behind `crates/movement-core-python/src/plugin.rs`.

---

## ADR-R06: Optional Python MediaPipe Adapter vs Host-Native Pose SDKs

- **Status:** Approved & Implemented (`R0`–`R8`)
- **Context:** On desktop, `TangoPosture` already captures OpenCV frames and runs MediaPipe (`0.10.31`) in Python via `movement_core.pose.MediaPipePoseProvider`. Future web/mobile hosts will use browser/iOS/Android native pose SDKs. Rewriting MediaPipe inference or TensorFlow/LiteRT runtime in Rust adds high cost and fragility without improving accuracy.
- **Decision:** Keep `MediaPipePoseProvider`, `MEDIAPIPE_MODEL_MANIFEST` offline SHA-256 verification, and `[mediapipe]` optional dependencies in the Python adapter layer (`python/movement_core/pose/`), delegating canonical pose output directly to the Rust `AnalysisSession` / `process_observation` path so raw pixel buffers do not need to cross into Rust on desktop. Future mobile/web hosts supply canonical observations from their native pose SDKs.
- **Consequences:**
  - Base Rust crate stays free of MediaPipe/OpenCV/ML dependencies; desktop pose latency (`MediaPipe`) remains decoupled and profiled separately from Core overhead.
- **Reversibility:** High; provider protocol (`PoseProvider`) remains provider-neutral.

---

## ADR-R07: Host-Owned Concurrency & Bounded Per-Stream Session Isolation

- **Status:** Approved & Implemented (`R0`–`R8`)
- **Context:** `AnalysisSession` and `SessionTracker` are stateful per-stream objects that must guarantee deterministic outputs across sequential frames and isolate concurrent sessions (`max_history`, `max_track_evaluators`, `max_history_frames`, `max_events`) without global mutable state or hidden thread pools.
- **Decision:** Hosts own frame/thread scheduling and cancellation checks; `MovementCore` provides one mutable, non-shared session handle per stream with bounded buffers, atomic validation (no state mutation on rejected input), cooperative cancellation at frame boundaries, and explicit `release_gil` (`Python::detach`) only during pure Rust work on owned data (never holding locks across callbacks).
- **Consequences:**
  - Multi-stream/multi-user execution is thread-safe by isolation with bounded RSS and deterministic serial-equivalent outputs.
- **Reversibility:** High; no background runtime or daemon state exists to unwind.

---

## ADR-R08: Desktop Parity First (`R0`–`R8`); Portable Mobile/Web Proofs Later (`R9`)

- **Status:** Approved & Implemented (`R0`–`R8`)
- **Context:** Founder capacity is ~10 hours/week (`MC-RUST-001` constraint: max one active migration stage, small reviewable PRs, stop/go gate after `R1`). Delivering browser WASM, Android/iOS UniFFI bindings, and desktop parity in parallel would jeopardize product usability.
- **Decision:** Sequence desktop parity and clean `TangoPosture` integration first (`R0` audit -> `R1` workspace/wheel/packaging spike + stop/go -> `R2`–`R6` module parity -> `R7` Community cutover candidate -> `R8` approved release & Python-engine retirement). Keep a cheap compile-only `wasm32-unknown-unknown` check on pure `movement-core` starting in `R1`, and defer full WASM/UniFFI host binding proofs to `R9` under separate Founder approval.
- **Consequences:**
  - Preserves usable `TangoPosture` releases throughout migration while validating portability early at near-zero cost.
- **Reversibility:** High; `R1` acts as an explicit low-cost stop/go checkpoint before full numerical migration begins.
