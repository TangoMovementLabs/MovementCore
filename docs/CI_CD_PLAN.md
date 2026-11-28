# CI/CD Plan — MovementCore

> **Important:** Only minimal scaffold validation is active today. No build, package publishing, infrastructure deployment, AI generation, or release workflow is active in this scaffold.

## 1. Active CI (`scaffold-validation`)

- **Workflow:** [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)
- **Triggers:** `push` (`main`, `develop`), `pull_request` (`main`, `develop`), `workflow_dispatch`
- **Permissions:** Read-only `contents: read`; `persist-credentials: false` on checkout; `pull_request_target` is never used
- **Pinned Actions:** `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1` (`v7.0.1`) and SHA-256 verified `rhysd/actionlint` `v1.7.12`
- **Active Checks:**
  - Required scaffold files exist, `README.md` is non-empty, `CHANGELOG.md` includes `[Unreleased]`
  - Repository-specific directories exist with expected placeholder files
  - Git whitespace cleanliness check (`git diff --check` from the empty tree)
  - Tracked path hygiene check for accidentally committed `.env`, keys, or credential filenames *(path-based hygiene only, not comprehensive secret scanning)*
  - Workflow YAML & ShellCheck syntax validation via `actionlint` `v1.7.12`
  - Relative Markdown link resolution check across tracked Markdown files

## 2. Future CI / CD Contract (Not Active)

| Stage | Planned Scope |
|---|---|
| Future CI | Language lint/type checks, unit and integration tests, numerical regression suite, schema and public API compatibility checks, and wheel build validation. |
| Future CD / Release | Versioned public wheel and GitHub release only after licence approval and package-registry approval; proposes downstream dependency update PRs rather than forcing downstream upgrades. |

## 3. Release Coordination & Approvals

- Future versioned library releases propose downstream dependency update PRs instead of forcing unreviewed upgrades.
- Approved product releases notify the documentation pipeline with repository identifier, version, commit SHA, and release URL (avoiding cyclic triggers).
- No webhooks, PATs, deployment environments, package registries, or billing configurations are enabled in this scaffold.
- Example future workflow templates belong under `docs/ci-cd/` with explicit activation checklists rather than `.github/workflows/` until real build artifacts and founder approvals exist.

## 4. Prerequisites Before Activating Future Pipelines

- Founder approval and addition of the formal `LICENSE` file (proposed Apache-2.0).
- Approved package metadata, dependency policy, and PyPI/registry publishing credentials scoped to releases.
- Real test suites and benchmark fixtures replacing `.gitkeep` placeholders.
