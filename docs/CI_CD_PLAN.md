# CI/CD Plan — MovementCore

> **Important:** Automated CI checks and the tag-driven GitHub Release + PyPI Trusted Publishing workflow are defined in this repository. Production releases remain gated on explicit Founder tag approval (`v0.3.0`) and PyPI Pending Publisher configuration.

## 1. Active CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))

- **Triggers:** `push` (`main`, `develop`), `pull_request` (`main`, `develop`), `workflow_dispatch`
- **Permissions:** Read-only `contents: read`; `persist-credentials: false` on checkout; `pull_request_target` is never used
- **Pinned Actions:** `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1` (`v7.0.1`), `actions/setup-python@v5`, `astral-sh/setup-uv@v6`, `taiki-e/install-action@v2`, `PyO3/maturin-action@v1`, and SHA-256 verified `rhysd/actionlint` `v1.7.12`
- **`scaffold-validation` Checks:**
  - Required repository files exist (`README.md`, `CHANGELOG.md`, `LICENSE`, `NOTICE`, `AGENTS.md`, `pyproject.toml`, etc.)
  - Expected directories contain `.gitkeep`, `README.md`, or Python module files
  - Git whitespace cleanliness check (`git diff --check` from the empty tree)
  - Tracked path hygiene check for `.env`, keys, or credential filenames *(path-based hygiene only, not comprehensive secret scanning)*
  - Workflow YAML & ShellCheck syntax validation via `actionlint` `v1.7.12`
  - Relative Markdown link resolution check across tracked Markdown files
- **`rust-pure-checks` (`ubuntu-latest`, zero Python dependency):**
  - `cargo fmt --all -- --check`
  - `cargo clippy -p movement-core --all-targets --locked -- -D warnings`
  - `cargo test -p movement-core --locked`
  - `cargo check -p movement-core --target wasm32-unknown-unknown --locked`
  - `cargo tree -p movement-core --locked` (verifies zero `pyo3` dependency)
  - `python3 scripts/generate_sbom.py --check-licenses --sbom-out /tmp/movement-core-sbom.cdx.json`
  - `cargo audit` (RustSec advisory check)
- **`python-checks` Matrix (`ubuntu-latest`, `windows-latest`, `macos-15` × Python `3.11`, `3.12`):**
  - `uv sync --group dev`
  - `uv run ruff check src tests scripts benchmarks`
  - `uv run mypy src scripts`
  - `uv run pytest -q`
  - `uv build`
  - Isolated wheel install and import smoke test outside the checkout directory verifying `engine_backend == 'rust'`, `native_version == __version__`, `py.typed`, `LICENSE`, `NOTICE`, and `THIRD_PARTY_LICENSES.md`

## 2. Release & PyPI Publication ([`.github/workflows/release.yml`](../.github/workflows/release.yml))

- **Tag-Mismatch Strategy (`v0.2.0` -> `v0.3.0`):** Because Git tag `v0.2.0` was previously created on commit `6574351cf0ec3141033661a9eed0b278aa8aad83` (`0.1.0`), Git history is preserved unchanged (`MC-RUST-001` Section 11) and the first Rust-native release advances cleanly to **`0.3.0`** / **`v0.3.0`** across `Cargo.toml`, `pyproject.toml`, `src/movement_core/__init__.py`, and Git tags.
- **Tag-Triggered Release (`v*.*.*`):**
  1. **`verify-release-metadata`**: Checks exact version equality across `Cargo.toml`, `crates/movement-core`, `crates/movement-core-python`, `pyproject.toml`, `src/movement_core/__init__.py`, and pushed `v<version>` tag; runs `cargo fmt`, `cargo clippy`, `cargo test`, `wasm32` check, zero-PyO3 `cargo tree` guard, `scripts/generate_sbom.py --check-licenses`, and `cargo audit`.
  2. **`build-wheels` Matrix (`linux-x86_64`, `windows-x86_64`, `macos-arm64`)**: Runs `ruff`, `mypy`, and `pytest`, builds `abi3-py311` release wheels via `PyO3/maturin-action` (`manylinux: auto` on Linux), verifies wheel contents (`_native`, `py.typed`, `LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES.md`, PEP 639 metadata), and runs isolated clean-venv smoke outside the checkout.
  3. **`build-sdist`**: Builds `movement_core-<version>.tar.gz` via `maturin sdist`, verifies clean-venv build & import outside checkout, and emits initial CycloneDX `1.5` SBOM (`sbom.cdx.json`).
  4. **`publish-pypi`** *(optional, gated on repo variable `PYPI_TRUSTED_PUBLISHING_ENABLED == 'true'`)*: Uses PyPI Trusted Publishing (`id-token: write` inside the `pypi` GitHub environment, `skip-existing: true` for idempotency) to publish all platform `dist/*.whl` and `dist/*.tar.gz` to PyPI once configured.
  5. **`github-release`** *(runs independently of `publish-pypi` on tags or `workflow_dispatch` `github-release`)*: Generates final CycloneDX `1.5` `sbom.cdx.json` with SHA-256 hashes of all distributed wheels and sdist, generates `SHA256SUMS.txt`, extracts release notes from `CHANGELOG.md`, and idempotently creates or updates the GitHub Release (`gh release upload --clobber` + `gh release edit` if the release already exists).
- **Pre-Release & Manual Validation (`workflow_dispatch`):** Supports `verify-only` (default dry run), `testpypi`, `github-release` (idempotently populates/updates the release for the existing `v<version>` tag), and `pypi` (requires `PYPI_TRUSTED_PUBLISHING_ENABLED=true`).
- **One-Time PyPI Trusted Publisher Setup:** Register a Pending Publisher on PyPI (`https://pypi.org/manage/account/publishing/`) with:
  - **PyPI Project Name:** `movement-core`
  - **Owner:** `TangoMovementLabs`
  - **Repository name:** `MovementCore`
  - **Workflow name:** `release.yml`
  - **Environment name:** `pypi`
- **Downstream Consumer Contract:** Downstream consumers (e.g., `TangoPostureOpenCommunity`) pin released immutable versions (`movement-core[mediapipe]==0.3.0`) rather than unpublished branches.
