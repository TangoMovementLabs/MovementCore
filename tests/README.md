# MovementCore Tests

> **Status:** Active Slice 1 unit, contract, and deterministic golden-parity tests under `tests/unit/`. Integration and regression suites remain scaffold placeholders for upcoming slices.

## Suites

- `tests/unit/test_contracts.py` — public exports, zero UI/app/provider import checks, `PoseOrigin`, `Landmark`, `FrameObservation`, `QualityResult` contracts.
- `tests/unit/test_quality.py` — `reliable()` truth table and non-finite edge cases.
- `tests/unit/test_geometry.py` — `pixel()`, `wrapped()`, `calculate()`, and `torso_axis_alignment()` deterministic golden parity (`1e-12`), invariances, and error/missing handling.
- `tests/unit/fixtures/slice1_golden.json` — synthetic golden test vectors and justified per-function tolerances.

## Running

```sh
uv run pytest -q
```

Real CI validation runs both `scaffold-validation` and the cross-platform `python-checks` matrix in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).
