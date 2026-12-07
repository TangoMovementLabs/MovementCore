# MovementCore JSON Schemas

Language-neutral wire schemas for external landmark ingestion and session-scoped tracking payloads (`schema_version = "1.0"`).

- [`observation_envelope.v1.schema.json`](observation_envelope.v1.schema.json): Single frame `ObservationEnvelope` contract (provider metadata, `coordinate_system`, tracked `persons`, `unassigned_detections`, `IdentityRecord`, and finite landmarks).
- [`observation_sequence.v1.schema.json`](observation_sequence.v1.schema.json): Ordered `ObservationSequence` contract (sequence metadata, `tracking_policy`, optional `ProviderCapabilities`, and `ManualAnchor` timeline).

## Compatibility & Validation Policy

- **Strict mode (`strict=True`, default):** Unknown fields are rejected on deserialization, matching `"additionalProperties": false`.
- **Forward-compatible mode (`strict=False`):** Unknown additive fields are ignored cleanly when minor clients supply newer optional attributes under `"schema_version": "1.0"`.
- **Finite values & missingness:** Non-finite numbers (`NaN`, `Inf`), booleans passed as numbers, raw binary bytes, non-monotonic sequence timestamps, contradictory anchors, and unverified visual claims are rejected by `ContractValidationError`.
- See [Contracts Reference](../docs/contracts.md) for Python adapter and coordinate semantics.
