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
        └─▶ movement_core.tracking   (numpy + contracts + quality)
```

### Invariants

1. **No reverse imports:** `movement_core` never imports consumer applications, desktop UIs (`PySide6`), configuration schemas, or persistence/archive layers.
2. **Pure numerical core:** Slice 1 functions are deterministic and side-effect free (no global mutable state, no filesystem I/O, no network calls, no OpenCV or MediaPipe runtime required).
3. **Acyclic internal graph:** `geometry` may depend on `quality` and `contracts`; `quality` may depend on `contracts`; `contracts` has zero internal dependencies.

## 3. Active vs Planned Subpackages

- **Active (`v0.1.0` + `Stage 2–3`):** `contracts`, `quality`, `geometry`, `tracking`.
- **Scaffold placeholders (`.gitkeep`, not yet implemented):** `pose`, `calibration`, `temporal`, `metrics`, `events`, `episodes`, `pipelines`, `visualisation`, `plugins`.
