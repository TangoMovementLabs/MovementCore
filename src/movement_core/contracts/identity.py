"""Session-scoped persistent identity lifecycle contracts and manual anchors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

IdentityState = Literal[
    "legacy_unknown",
    "tentative",
    "confirmed",
    "occluded",
    "ambiguous",
    "lost",
    "reacquired",
    "terminated",
]
VALID_IDENTITY_STATES: frozenset[str] = frozenset(
    {
        "legacy_unknown",
        "tentative",
        "confirmed",
        "occluded",
        "ambiguous",
        "lost",
        "reacquired",
        "terminated",
    }
)

ExternalTrackIdPolicy = Literal["validate_and_preserve", "reassociate", "ignore"]
VALID_EXTERNAL_TRACK_ID_POLICIES: frozenset[str] = frozenset(
    {"validate_and_preserve", "reassociate", "ignore"}
)
VISUAL_EVIDENCE_METHODS: frozenset[str] = frozenset(
    {
        "motion_continuity",
        "motion_and_appearance",
        "visual_reid",
        "appearance_template",
        "pose_visual_match",
    }
)


@dataclass(frozen=True)
class IdentityRecord:
    """Association state and audit provenance for a tracked person observation.

    ``association_score`` is a heuristic distance/cost margin score unless explicitly
    calibrated and must not be interpreted as a calibrated probability.
    """

    status: IdentityState = "legacy_unknown"
    track_namespace: str | None = None
    association_score: float | None = None
    association_margin: float | None = None
    method: str = "legacy_unverified"
    occluded: bool = False
    gap_seconds: float | None = None
    reset_reason: str | None = None
    algorithm_version: str | None = None
    visually_verified: bool = False


@dataclass(frozen=True)
class ManualAnchor:
    """Host-supplied authoritative track label assignment at a specific timestamp."""

    timestamp_ms: int
    track_id: str
    label: str
    anchor_id: str | None = None
    source: str = "user"
