# MovementCore — Contributor & Agent Guide

Self-contained engineering instructions for `MovementCore` (`movement-core`).

## 1. Architectural Boundaries

- **Library-only SDK:** `MovementCore` provides pure, UI-independent data contracts, landmark quality gates, geometry primitives, and future domain-neutral movement analysis capabilities.
- **Dependency direction:** `consumer application -> adapter -> movement_core public API -> internal modules`. Never import consumer applications (`tango_posture`), GUI frameworks (`PySide6`, `tkinter`), desktop media/audio stacks, web frameworks, account/billing logic, or private packages.
- **Minimal dependencies:** Pure-math modules depend only on the Python standard library and `numpy`. Keep optional heavy inference backends decoupled from pure math.
- **Zero hidden side effects:** No import-time network requests, no global mutable state, and no hidden filesystem writes.

## 2. Movement Analysis Standards

- **Epistemic provenance:** Distinguish observed (`detected`, `crop_detected`), estimated (`propagated`, `display_interpolated`), and derived kinematic quantities explicitly via `PoseOrigin`.
- **Missing & degraded data:** Preserve missing, occluded, low-confidence, or degenerate geometry as `None` (or explicit `QualityResult(valid=False, reason=...)`), or raise `ValueError` where specified by the contract. **Never silently substitute `0.0`**.
- **Numerical stability & tolerances:** Validate numerical changes against deterministic synthetic fixtures (`tests/unit/fixtures/slice1_golden.json`) and explicit per-function tolerances (`1e-12` for pure float64 geometry).
- **Non-claims:** Outputs are informational software signals only — never medical diagnosis, clinical screening, or claims of biomechanical/artistic validity.

## 3. Development & Verification Commands

Requires Python `>=3.11`, Rust (`rust-toolchain.toml` pinning `1.100.1`, target `wasm32-unknown-unknown`), and `uv`:

```sh
cargo fmt --all -- --check
cargo clippy -p movement-core --all-targets --locked -- -D warnings
cargo test -p movement-core --locked
cargo check -p movement-core --target wasm32-unknown-unknown --locked
cargo tree -p movement-core --locked
uv sync --group dev
uv run python scripts/generate_sbom.py --check-licenses
uv run ruff check src tests scripts benchmarks
uv run mypy src scripts
uv run pytest -q
uv run maturin build --release --locked --out dist
```

Verify isolated wheel installation outside the repository checkout:

```sh
uv venv /tmp/mc-smoke
uv pip install --python /tmp/mc-smoke/bin/python dist/movement_core-*.whl
(cd /tmp && /tmp/mc-smoke/bin/python -c "import movement_core; print(movement_core.__version__, movement_core.engine_backend, movement_core.CONTRACT_VERSION)")
```

## 4. Branching, PR & Review Policy

- Work on isolated feature branches (`feat/*`, `fix/*`, `docs/*`) targeting `develop`; never commit directly to `main`.
- Preserve Apache-2.0 `LICENSE` and `NOTICE` attributions.
- Every pull request requires passing `ruff`, `mypy`, `pytest`, clean wheel build/install, and independent QA review on exact commit SHAs before merge.
