# MovementCore Rust Migration — Stage R1 Workspace & Wheel Spike Report (`MC-RUST-001`)

> **Stage:** `R1 — Workspace & Wheel Spike`
>
> **Specification:** `MC-RUST-001` (`MovementCore_Rust_Migration_and_TangoPosture_Integration_Spec_v1.0.md`, Section 12)
>
> **Owner:** Antigravity (`AI-003`) | **Independent QA:** Codex (`AI-004`) | **Decision Owner:** Founder
>
> **Status:** Complete locally (awaiting Codex QA sign-off and Founder Stop/Go decision before Stage `R2`; **zero `TangoPostureOpenCommunity` cutover changes made**)

---

## 1. Stage R1 Scope & Deliverables

1. **Pinned Rust Toolchain & Cargo Workspace:**
   - `rust-toolchain.toml`: pinned stable `1.100.1`, components `rustfmt` & `clippy`, target `wasm32-unknown-unknown`.
   - `Cargo.toml` & `Cargo.lock`: workspace with `crates/movement-core` (`rlib`) and `crates/movement-core-python` (`cdylib`), version `0.2.0`, edition `2024`, MSRV `1.85`, Apache-2.0.
2. **Pure Rust Core Crate (`crates/movement-core`):**
   - `#![forbid(unsafe_code)]`; runtime dependencies strictly `serde` (`1.0.230`) and `thiserror` (`2.0.21`) (`serde_json` in `[dev-dependencies]` for R1 tests only).
   - Zero Python, PyO3, NumPy, OpenCV, MediaPipe, GUI, network, or filesystem dependencies (`cargo tree -p movement-core --locked` verified).
   - Implements `VERSION`, `CONTRACT_VERSION`, `ENGINE_BACKEND = "rust"`, `CoreError`, `PoseOrigin`, `normalize_pose_origin`, `Landmark`, `pixel`, `wrapped_i64`, and `wrapped` (matching Python `(angle + 180) % 360 - 180` across integers and IEEE-754 `f64`, including exact `180.0` rounding for floats immediately below `-180.0`).
3. **PyO3 + `maturin` Native Extension (`crates/movement-core-python` -> `movement_core._native`):**
   - Built with `pyo3 0.24.2` (`features = ["extension-module", "abi3-py311"]`) and `maturin 1.16.0` (`pyproject.toml` `[build-system]`).
   - Reuses existing `src/movement_core/` path (`python-source = "src"`) to preserve repository scaffold invariants and zero churn on existing modules.
   - Strict native loader `src/movement_core/_backend.py` + PEP 484 stub `src/movement_core/_native.pyi`: raises actionable `ImportError` when `movement_core._native` is missing (zero silent fallback).
   - Routes `movement_core.geometry.pixel` and `movement_core.geometry.wrapped` through Rust `_native`, exposing `engine_backend = "rust"`, `native_version = "0.2.0"`, and `NativeLandmark`.
4. **CI Workflow (`.github/workflows/ci.yml`):**
   - Added `rust-pure-checks` job (`cargo fmt`, `cargo clippy -- -D warnings`, `cargo test --locked`, `cargo check --target wasm32-unknown-unknown --locked`, and `cargo tree` PyO3 exclusion check without Python).
   - Updated `python-checks` matrix to activate pinned Rust toolchain and verify `movement_core._native` inside the wheel + isolated install smoke checks.

---

## 2. Observed Verification Evidence

| Check / Proof | Command | Exit Code | Observed Result |
|---|---|---|---|
| Rust formatting | `cargo fmt --all -- --check` | `0` | `PASSED` |
| Pure crate Clippy | `cargo clippy -p movement-core --all-targets --locked -- -D warnings` | `0` | `PASSED` (zero warnings) |
| Pure crate unit tests | `cargo test -p movement-core --locked` | `0` | `PASSED` (`3 passed; 0 failed`) |
| WASM compile guard | `cargo check -p movement-core --target wasm32-unknown-unknown --locked` | `0` | `PASSED` (zero warnings) |
| Pure crate dep tree | `cargo tree -p movement-core --locked` | `0` | `PASSED` (`serde`, `thiserror` runtime; zero `pyo3`/Python/ML/GUI deps) |
| Python lint | `uv run --no-sync ruff check src tests` | `0` | `PASSED` (`All checks passed!`) |
| Python typecheck | `uv run --no-sync mypy src` | `0` | `PASSED` (`no issues found in 37 source files`) |
| Python unit suite | `uv run --no-sync pytest -q` | `0` | `PASSED` (`156 passed in 1.16s`, including `3` new tests in `tests/unit/test_native_spike.py`) |
| Wheel + sdist build | `uv run --no-sync maturin build --release --locked --sdist --out dist` | `0` | `PASSED`: `movement_core-0.2.0-cp311-abi3-win_amd64.whl` (`217,066` bytes, SHA-256 `D21A4556B6B428C829EA6CC9225E4CEC30CDBECC671BE9A37A8725C56A761396`) built from `movement_core-0.2.0.tar.gz` (`140,182` bytes, SHA-256 `0BE19A9DCA7616047F6C4B6892A7BD14DC9AD112419D0BE6E60669D589487C5C`) |
| Wheel/sdist metadata | PEP 639 + contents assertion script | `0` | `PASSED` (`WHEEL_AND_SDIST_METADATA_OK`: `py.typed`, `_native.pyd`, `licenses/LICENSE`, `licenses/NOTICE`, `License-Expression: Apache-2.0`, zero `.gitkeep`, full Rust workspace in sdist) |
| Isolated CPython 3.11 venv install | Clean `uv venv --python 3.11` outside checkout | `0` | `PASSED` (`ISOLATED_WHEEL_OK rust 0.2.0 _native.pyd`) |
| PyInstaller desktop packaging proof | `PyInstaller 6.17.0 --onedir --copy-metadata movement-core` + run standalone `.exe` outside checkout | `0` | `PASSED` (`PYINSTALLER_NATIVE_SMOKE_OK rust 0.2.0 _native.pyd`; bundled `_internal\movement_core\_native.pyd` `276,480` bytes with zero custom hooks) |

---

## 3. Stage R1 Stop/Go Assessment & Handover Record

All Stage R1 acceptance gates passed on Windows `x86_64` (CPython `3.11.18`, `abi3-py311`), and CI workflows cover Linux (`ubuntu-latest`), macOS (`macos-15`), and Windows (`windows-latest`) across Python `3.11` and `3.12`. No `TangoPostureOpenCommunity` code or dependency pins were modified.

~~~yaml
stage: R1
owner: Antigravity
qa: Codex
input_commits:
  - "TangoMovementLabs/MovementCore@a7db8a7 (develop after PR #11)"
output_commits:
  - "Branch feat/mc-rust-r1-workspace-wheel-spike (exact commit SHA recorded in PR & QA handover)"
pull_requests: []
tests_run:
  - "cargo fmt --all -- --check (exit 0)"
  - "cargo clippy -p movement-core --all-targets --locked -- -D warnings (exit 0)"
  - "cargo test -p movement-core --locked (exit 0, 3 passed)"
  - "cargo check -p movement-core --target wasm32-unknown-unknown --locked (exit 0)"
  - "cargo tree -p movement-core --locked (exit 0, zero pyo3)"
  - "uv run --no-sync ruff check src tests (exit 0)"
  - "uv run --no-sync mypy src (exit 0, 37 files)"
  - "uv run --no-sync pytest -q (exit 0, 156 passed in 1.16s)"
  - "uv run --no-sync maturin build --release --locked --sdist --out dist (exit 0)"
  - "Isolated CPython 3.11 venv wheel install smoke (exit 0)"
  - "PyInstaller 6.17.0 onedir standalone .exe packaging & execution smoke (exit 0)"
tests_passed:
  - "All Rust pure-crate, WASM compile, Python lint/type/unit, wheel/sdist metadata, isolated venv install, and PyInstaller native bundling checks"
tests_failed_or_skipped:
  - "macOS arm64 and Linux x86_64 native wheel builds: NOT RUN locally (covered by GitHub Actions matrix on PR)"
parity_differences: []
artifacts_and_hashes:
  - "movement_core-0.2.0-cp311-abi3-win_amd64.whl (217066 bytes): D21A4556B6B428C829EA6CC9225E4CEC30CDBECC671BE9A37A8725C56A761396"
  - "movement_core-0.2.0.tar.gz (140182 bytes): 0BE19A9DCA7616047F6C4B6892A7BD14DC9AD112419D0BE6E60669D589487C5C"
known_limitations:
  - "Stage R1 migrates only the DTO/geometry smoke (NativeLandmark, pixel, wrapped); remaining geometry, contracts, tracking, metrics, temporal, calibration, and pipelines migrate in R2–R6"
  - "Local packaging proof ran on Windows x86_64; macOS/Linux wheel builds verify via CI"
rollback: "Close/revert R1 PR before merge; main (6574351) and TangoPosture v0.6.0 (7000646) remain completely untouched."
acceptance_status: "pending"
founder_decision: "pending"
~~~
