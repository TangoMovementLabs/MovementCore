# MovementCore Architecture

## 1. Purpose and Scope

`MovementCore` (`movement-core`) is an open-source, UI-independent Python SDK for movement analysis. It encapsulates versioned data contracts, landmark quality gates, and pure mathematical primitives shared across downstream applications.

## 2. Dependency Direction

```text
Consumer Application (e.g., TangoPosture desktop/CLI)
        │
        ▼
Compatibility Adapter / Use Case
        │
        ▼
movement_core Public API (movement_core.__init__)
        │
        ├─▶ movement_core.contracts  (stdlib only)
        ├─▶ movement_core.quality    (stdlib + contracts)
        ├─▶ movement_core.geometry   (numpy + contracts + quality)
        ├─▶ movement_core.temporal   (geometry)
        ├─▶ movement_core.calibration (numpy + geometry)
        ├─▶ movement_core.tracking   (numpy + contracts + quality)
        ├─▶ movement_core.metrics    (numpy + contracts + quality + geometry)
        ├─▶ movement_core.plugins    (metrics; host-supplied extensions)
        ├─▶ movement_core.vision     (numpy; protocol & value contracts)
        ├─▶ movement_core.pose       (contracts; lazy optional [mediapipe] extra)
        └─▶ movement_core.pipelines  (contracts + tracking + metrics + pose + temporal)
```

### Invariants

1. **No reverse imports:** `movement_core` never imports consumer applications, desktop UIs (`PySide6`), configuration schemas, or persistence/archive layers. Domain plugins (`MetricPlugin`) live outside Core and register into session-owned `MetricRegistry` instances.
2. **Base-only pure core:** Base `movement-core` installation depends solely on Python stdlib + `numpy` (zero OpenCV, MediaPipe, PyTorch, or PySide6). `MediaPipePoseProvider` imports `mediapipe` lazily inside `__init__`, raising `MissingOptionalDependencyError` when omitted, and converts BGR frames via pure NumPy without `cv2`.
3. **Acyclic internal graph:** `pipelines` depends on `contracts`, `tracking`, `metrics`, `pose.protocols`, and `temporal`; `plugins` depends on `metrics`; `metrics` depends on `geometry`, `quality`, and `contracts`; `temporal` depends on `geometry`; `calibration` depends on `geometry`; `pose` may depend on `contracts`; `tracking` and `geometry` may depend on `quality` and `contracts`; `vision` has zero internal dependencies; `quality` may depend on `contracts`; `contracts` has zero internal dependencies.

## 3. Active vs Planned Subpackages

- **Active (`v0.1.0` + `Stage 2–4, 8, 9A`):** `contracts`, `quality`, `geometry`, `tracking`, `pose`, `vision`, `metrics`, `plugins`, `temporal`, `calibration`, `pipelines`.
- **Scaffold placeholders (`.gitkeep`, not yet implemented):** `events`, `episodes`, `visualisation`.

See [migration-stage9a.md](migration-stage9a.md) for the Stage 9A module mapping ahead of Community Stage 9B cutover.
