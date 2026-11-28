# MovementCore

> **Status:** Scaffold only — active foundation

Open-source movement analysis SDK for pose estimation, geometry, calibration, temporal analysis and standardised movement data contracts.

## Intended Purpose

Open-source, UI-independent movement analysis SDK providing standardised movement data contracts, pose abstractions, geometry, calibration, temporal analysis, metrics, events, episodes, pipelines, visualisation primitives, quality gates, and plugin interfaces.

## Architectural Boundaries

- Library package boundary only — not a separate deployed network service.
- Contains no UI code, no product-specific business logic, and no commercial backend responsibilities.
- Must build and pass tests independently without private packages, private documentation, or private credentials.
- Domain-specific technique interpretation belongs in domain libraries/plugins outside Core.

## Expected Future Dependencies

- Stack and packaging remain uninitialised in this scaffold.
- No dependencies are declared yet; runtime/library dependencies will be selected and approved in a follow-on implementation phase.

## Directory Layout

```text
src/movement_core/
  contracts/
  pose/
  geometry/
  calibration/
  tracking/
  temporal/
  metrics/
  events/
  episodes/
  pipelines/
  visualisation/
  quality/
  plugins/
examples/
benchmarks/
schemas/
docs/
tests/
  unit/
  integration/
  regression/
```

## Branching & Contribution Process

- **`main`**: stable baseline branch
- **`develop`**: integration branch (initialised at the same commit as `main`)
- **`feature/*`**: working branches merged via Pull Request into `develop` (and reviewed changes promoted to `main`)
- Independent QA review by Codex is required before founder merge approval.
- Do not create empty releases, version tags, placeholder source code, or deployment workflows in this scaffold stage.

## Current Validation & CI

Active GitHub Actions check: `scaffold-validation` in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

```sh
# Whitespace check across the full tree
git diff --check "$(git hash-object -t tree /dev/null)" HEAD

# Workflow lint (with actionlint installed)
actionlint -verbose
```

See [docs/README.md](docs/README.md), [docs/CI_CD_PLAN.md](docs/CI_CD_PLAN.md), and [tests/README.md](tests/README.md) for details.

## Security

See [SECURITY.md](SECURITY.md) for private security reporting instructions.

## Licence Status

- **Proposed licence:** Apache-2.0 (pending explicit founder approval).
- No `LICENSE` file has been committed yet, and this scaffold does **not** claim to be licensed under Apache-2.0.
- Public repository visibility does not itself grant an open-source licence until a licence is formally approved and added.
