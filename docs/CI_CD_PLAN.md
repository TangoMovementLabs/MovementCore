# CI/CD Plan — MovementCore

> **Important:** Automated checks and wheel/sdist build verification are active in CI. Package publication and CD remain gated on explicit founder approval.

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

## 2. Future CD / Release Contract (Gated)

- Versioned public wheel/sdist release (`PyPI` or GitHub Release) only after explicit founder approval and scoped release credentials.
- Downstream consumers (e.g., `TangoPostureOpenCommunity`) pin released immutable versions rather than unpublished branches.
