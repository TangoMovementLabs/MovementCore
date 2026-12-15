# MovementCore Architecture

## 1. Purpose and Scope

`MovementCore` (`movement-core`, `0.3.0`) is an open-source, UI-independent SDK whose canonical numerical, validation, tracking, metric DAG, temporal, calibration, and session pipeline engine executes natively in pure Rust (`crates/movement-core`) exposed in-process via PyO3 (`crates/movement-core-python` -> `movement_core._native`).

## 2. Crate & Module Architecture

```text
Consumer Application (e.g., TangoPosture desktop/CLI)
        │
        ▼
Compatibility Adapter / Use Case
        │
        ▼
movement_core Python Facade (src/movement_core/, conversion & optional pose/plugin callbacks)
        │  strict load_native() — zero Python numerical fallback
        ▼
movement_core._native PyO3 Bridge (crates/movement-core-python, releases GIL for Rust compute)
        │
        ▼
Pure Rust Engine (crates/movement-core, #![forbid(unsafe_code)], serde/serde_json/thiserror only)
        │
        ├─▶ contracts    (wire validation, schema v1.0, coordinates, pose origins)
        ├─▶ quality      (landmark confidence & finite-range gating)
        ├─▶ geometry     (y-up 2D kinematics & torso alignment)
        ├─▶ tracking     (session-isolated 1-to-1 tracker, cuts, anchors, rollback)
        ├─▶ metrics      (topological DAG execution, shared intermediates, host callback hook)
        ├─▶ temporal     (causal & batch exponential smoothers, hysteresis, bounded events)
        ├─▶ calibration  (median/MAD baselines, intervals, repeatability)
        └─▶ pipelines    (AnalysisSession continuous/canonical orchestration & pause segments)
```

Python-only optional/protocol modules alongside the Rust bridge:
- `movement_core.pose` (optional `[mediapipe]` lazy adapter & offline model SHA-256 verification)
- `movement_core.plugins` (`MetricPlugin` protocol & `apply_metric_plugins`)
- `movement_core.vision` (typed detection/segmentation/appearance protocols)

### Invariants

1. **No reverse imports:** `movement_core` never imports consumer applications, desktop UIs (`PySide6`), configuration schemas, or persistence/archive layers. Domain plugins (`MetricPlugin`) live outside Core and register into session-owned `MetricRegistry` instances.
2. **Base-only pure core:** `crates/movement-core` enforces `#![forbid(unsafe_code)]`, depends only on `serde`, `serde_json`, and `thiserror`, compiles cleanly for native desktop targets and `wasm32-unknown-unknown`, and excludes PyO3, NumPy, OpenCV, MediaPipe, UI, filesystem, and network dependencies. Base Python package installation depends solely on compiled `movement_core._native` plus `numpy>=2.0,<3`. `MediaPipePoseProvider` imports `mediapipe` lazily inside `__init__`, raising `MissingOptionalDependencyError` when omitted, and converts BGR frames via pure NumPy without `cv2`.
3. **Sole numerical engine (no fallback):** `movement_core._backend.load_native()` requires the compiled `movement_core._native` extension (`engine_backend == "rust"`, `native_version == __version__`) and raises an explicit `ImportError` if absent — retired Python numerical implementations are never bundled or used as fallback.
4. **Acyclic internal graph & lock-free GIL callbacks:** `pipelines` depends on `contracts`, `tracking`, `metrics`, and `temporal`; PyO3 `AnalysisSession` releases the Python GIL during pure Rust work and holds zero Rust locks when invoking trusted host `MetricPlugin` callbacks (rejecting reentrant calls explicitly).

## 3. Active vs Planned Subpackages

- **Active (`0.3.0` Rust-Backed Core):** `contracts`, `quality`, `geometry`, `tracking`, `pose`, `vision`, `metrics`, `plugins`, `temporal`, `calibration`, `pipelines` backed by `crates/movement-core` and `crates/movement-core-python`.
- **Scaffold placeholders (`.gitkeep`, not yet implemented):** `events`, `episodes`, `visualisation`.

See [migration-stage9a.md](migration-stage9a.md) and [migration/rust-r8-release-retirement.md](migration/rust-r8-release-retirement.md) for the Stage 9A mapping and Stage R8 Rust cutover/retirement record.
