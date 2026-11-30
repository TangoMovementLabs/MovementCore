# CI/CD Plan — MovementCore

> **Important:** Automated CI checks and the tag-driven GitHub Release + PyPI Trusted Publishing workflow are defined in this repository. Production releases remain gated on explicit founder tag approval and PyPI Pending Publisher configuration.

## 1. Active CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))

- **Triggers:** `push` (`main`, `develop`), `pull_request` (`main`, `develop`), `workflow_dispatch`
- **Permissions:** Read-only `contents: read`; `persist-credentials: false` on checkout; `pull_request_target` is never used
- **Pinned Actions:** `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1` (`v7.0.1`), `actions/setup-python@v5`, `astral-sh/setup-uv@v6`, and SHA-256 verified `rhysd/actionlint` `v1.7.12`
- **`scaffold-validation` Checks:**
  - Required repository files exist (`README.md`, `CHANGELOG.md`, `LICENSE`, `NOTICE`, `AGENTS.md`, `pyproject.toml`, etc.)
  - Expected directories contain `.gitkeep`, `README.md`, or Python module files
  - Git whitespace cleanliness check (`git diff --check` from the empty tree)
  - Tracked path hygiene check for `.env`, keys, or credential filenames *(path-based hygiene only, not comprehensive secret scanning)*
  - Workflow YAML & ShellCheck syntax validation via `actionlint` `v1.7.12`
  - Relative Markdown link resolution check across tracked Markdown files
- **`python-checks` Matrix (`ubuntu-latest`, `windows-latest`, `macos-15` × Python `3.11`, `3.12`):**
  - `uv sync --group dev`
  - `uv run ruff check src tests`
  - `uv run mypy src`
  - `uv run pytest -q`
  - `uv build`
  - Isolated wheel install and import smoke test outside the checkout directory

## 2. Release & PyPI Publication ([`.github/workflows/release.yml`](../.github/workflows/release.yml))

- **Tag-Triggered Release (`v*.*.*`):**
  1. **`build-and-verify`**: Verifies `pyproject.toml` version matches `movement_core.__version__` and the pushed `v<version>` tag, runs `ruff`, `mypy`, `pytest`, builds the wheel and sdist (`uv build`), checks PEP 639 metadata and package contents (`py.typed`, `LICENSE`, `NOTICE`), and runs isolated wheel + sdist install smoke tests outside the checkout.
  2. **`publish-pypi`**: Uses PyPI Trusted Publishing (OIDC via `id-token: write` inside the `pypi` GitHub environment, zero stored API tokens, PEP 740 attestations enabled) to publish `dist/*.whl` and `dist/*.tar.gz` to PyPI.
  3. **`github-release`**: Generates `SHA256SUMS.txt` outside `dist/`, extracts release notes from `CHANGELOG.md`, and publishes the GitHub Release for the verified tag with wheel, sdist, and `SHA256SUMS.txt` attached.
- **Pre-Release Validation (`workflow_dispatch`):** Supports `verify-only` (default dry run of `build-and-verify`) and `testpypi` (publishes via OIDC to the `testpypi` GitHub environment).
- **One-Time PyPI Trusted Publisher Setup:** Register a Pending Publisher on PyPI (`https://pypi.org/manage/account/publishing/`) with:
  - **PyPI Project Name:** `movement-core`
  - **Owner:** `TangoMovementLabs`
  - **Repository name:** `MovementCore`
  - **Workflow name:** `release.yml`
  - **Environment name:** `pypi`
- **Downstream Consumer Contract:** Downstream consumers (e.g., `TangoPostureOpenCommunity`) pin released immutable versions (`movement-core==0.1.0`) rather than unpublished branches.
