# MovementCore

> **Status:** `0.3.0` (`MC-RUST-001` Stage R8 — Release Candidate & Python Numerical Engine Retirement) — pure Rust numerical core (`crates/movement-core`, `movement_core._native`), thin Python facade across `contracts`, `quality`, `geometry`, `tracking`, `pose` (optional `[mediapipe]`), `vision` (protocol contracts), `metrics`, `plugins`, `calibration`, `temporal`, and `pipelines` (`AnalysisSession`); remaining subpackages (`events`, `episodes`, `visualisation`) are scaffolded placeholders *(conditional Stages 5–7 remain deferred pending authorised annotated video recordings)*.

Open-source, UI-independent movement analysis SDK providing standardised movement data contracts, landmark quality gates, pure 2D geometry primitives, session-scoped persistent identity tracking, configurable metric execution, and optional pose/vision/plugin interfaces.

## Architectural Boundaries

- Library package boundary only (`movement-core`) — not a deployed network service.
- Contains no UI code, no product-specific business logic, and no commercial backend responsibilities.
- Pure-math and tracking modules require only Python `>=3.11` and `numpy>=2.0,<3` (base installation has zero OpenCV, MediaPipe, PySide6, PyTorch, or Pydantic dependencies; MediaPipe inference is strictly opt-in via `movement-core[mediapipe]`).
- Builds and passes tests independently without private packages, private documentation, or private credentials.
- Domain-specific technique interpretation belongs in domain libraries/applications outside Core.

See [docs/architecture.md](docs/architecture.md) and [docs/contracts.md](docs/contracts.md) for boundary and contract details.

## Public API (`0.3.0`)

- **Backend & Diagnostics (`movement_core._backend`):** `engine_backend` (`"rust"`), `native_version` (`"0.3.0"`), `NativeLandmark`, `load_native()` *(no pure-Python fallback)*

- **Contracts (`movement_core.contracts`):** `CONTRACT_VERSION`, `PoseOrigin`, `VALID_POSE_ORIGINS`, `normalize_pose_origin`, `Landmark`, `infer_pose_origin`, `tag_pose_origin`, `FrameObservation`, `QualityResult`
- **Quality (`movement_core.quality`):** `reliable`
- **Geometry (`movement_core.geometry`):** `pixel`, `wrapped`, `calculate`, `torso_axis_alignment`
- **Tracking (`movement_core.tracking`):** `CORE_LANDMARKS`, `canonical_xy`, `TrackingConfig`, `TrackCandidate`, `TrackAnchor`, `AssignmentTrace`, `TrackedObservation`, `TrackedFrame`, `TrackingResult`, `SessionTracker`, `track_sequence`, `extract_pose_candidate`, `are_near_duplicate_candidates`, `filter_and_deduplicate_candidates`, `filter_and_deduplicate_poses`
- **Pose Providers (`movement_core.pose`):** `MEDIAPIPE_COMPAT_19_INDICES`, `MEDIAPIPE_FULL_33_INDICES`, `COMPAT_19_SKELETON_CONNECTIONS`, `MEDIAPIPE_MODEL_MANIFEST`, `SUPPORTED_POSE_PROVIDERS`, `VALID_MODEL_VARIANTS`, `ModelVariant`, `ColorFormat`, `RunningMode`, `Delegate`, `LandmarkProfileName`, `MissingOptionalDependencyError`, `PoseProviderConfig`, `PoseProvider`, `MediaPipePoseProvider`, `create_pose_provider`, `list_pose_providers`, `verify_model_file`
- **Metrics & Registry (`movement_core.metrics`):** `BUILTIN_METRIC_IDS`, `MetricComputeFn`, `MetricDefinition`, `MetricDependencyCycleError`, `MetricEvaluationContext`, `MetricExecutionConfig`, `MetricExecutionPlan`, `MetricExecutionResult`, `MetricRegistry`, `MetricRegistryError`, `MetricValidityPolicy`, `MetricValue`, `UnknownMetricError`, `create_default_registry`
- **Plugins (`movement_core.plugins`):** `MetricPlugin`, `apply_metric_plugins`
- **Calibration (`movement_core.calibration`):** `TimeInterval`, `BaselineConfig`, `BaselineEstimate`, `IntervalSummary`, `RepeatabilityResult`, `estimate_baseline`, `summarize_intervals`, `check_repeatability`
- **Temporal (`movement_core.temporal`):** `TemporalState`, `TemporalSemantics`, `TemporalThreshold`, `TemporalConfig`, `TemporalEvent`, `TemporalSample`, `exponential_smooth_step`, `smooth_series_causal`, `smooth_series_batch`, `TemporalEvaluator`
- **Pipelines (`movement_core.pipelines`):** `PipelineConfig`, `TrackAnalysisResult`, `FrameAnalysisResult`, `AnalysisSession`
- **Vision Interfaces (`movement_core.vision`):** `BoundingBox`, `PersonDetection`, `PersonMask`, `AppearanceDescriptor`, `PersonDetector`, `PersonSegmenter`, `AppearanceExtractor`

## Directory Layout

```text
src/movement_core/
  __init__.py                # Public SDK exports and __version__
  _backend.py                # Strict PyO3 loader for movement_core._native (no fallback)
  _native.pyi                # Type stubs for native Rust extension
  py.typed                   # PEP 561 type marker
  contracts/                 # Active in 0.2.0
  quality/                   # Active in 0.2.0
  geometry/                  # Active in 0.2.0
  pose/                      # Active in 0.2.0 (Stage 4 optional MediaPipe provider)
  vision/                    # Active in 0.2.0 (Stage 4 detection/segmentation/appearance protocols)
  calibration/               # Active in 0.2.0 (Stage 9A baseline and interval statistics)
  tracking/                  # Active in 0.2.0 (Stage 3 persistent identity)
  temporal/                  # Active in 0.2.0 (Stage 9A causal/batch filtering & hysteresis)
  metrics/                   # Active in 0.2.0 (Stage 8 metric registry and DAG execution)
  plugins/                   # Active in 0.2.0 (Stage 8 MetricPlugin protocol)
  events/                    # Scaffold placeholder
  episodes/                  # Scaffold placeholder
  pipelines/                 # Active in 0.2.0 (Stage 9A AnalysisSession pipeline)
  visualisation/             # Scaffold placeholder
crates/
  movement-core/             # Pure Rust engine (#![forbid(unsafe_code)], wasm32-compatible)
  movement-core-python/      # PyO3 in-process cdylib extension (movement_core._native)
scripts/                     # SBOM & third-party license verification tooling
examples/                    # Runnable offline metric registry, plugin, and pipeline examples
benchmarks/                  # Reproducible Rust-vs-Python latency, memory & concurrency harness
schemas/
docs/
tests/
  unit/                      # Active Slice 1 unit, contract & golden tests
  integration/               # Scaffold placeholder
  regression/                # Scaffold placeholder
```

## Development & Verification

Requires Python `>=3.11`, Rust (`rust-toolchain.toml` `1.100.1`), and [uv](https://github.com/astral-sh/uv):

```sh
cargo fmt --all -- --check
cargo clippy -p movement-core --all-targets --locked -- -D warnings
cargo test -p movement-core --locked
cargo check -p movement-core --target wasm32-unknown-unknown --locked
uv sync --group dev
uv run python scripts/generate_sbom.py --check-licenses
uv run ruff check src tests scripts benchmarks
uv run mypy src scripts
uv run pytest -q
uv run maturin build --release --locked --out dist
```

End-user wheel installation requires **no Rust toolchain** on supported platforms (`linux-x86_64` manylinux, `windows-x86_64`, `macos-arm64`): `pip install movement-core`. See [AGENTS.md](AGENTS.md), [docs/README.md](docs/README.md), [docs/CI_CD_PLAN.md](docs/CI_CD_PLAN.md), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), and [tests/README.md](tests/README.md) for details.

## Branching & Contribution Process

- **`main`**: stable baseline branch
- **`develop`**: integration branch
- **`feat/*`**: working branches merged via Pull Request into `develop`
- Independent QA review by Codex is required before founder merge approval.

## Security

See [SECURITY.md](SECURITY.md) for private security reporting instructions.

## Licence

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
