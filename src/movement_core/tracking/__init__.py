"""Session-scoped 1-to-1 persistent identity tracking foundation."""

from .models import (
    CORE_LANDMARKS,
    AssignmentTrace,
    TrackAnchor,
    TrackCandidate,
    TrackedFrame,
    TrackedObservation,
    TrackingConfig,
    TrackingResult,
    are_near_duplicate_candidates,
    canonical_xy,
    extract_pose_candidate,
    filter_and_deduplicate_candidates,
    filter_and_deduplicate_poses,
)
from .session import SessionTracker, track_sequence

__all__ = [
    "CORE_LANDMARKS",
    "AssignmentTrace",
    "SessionTracker",
    "TrackAnchor",
    "TrackCandidate",
    "TrackedFrame",
    "TrackedObservation",
    "TrackingConfig",
    "TrackingResult",
    "are_near_duplicate_candidates",
    "canonical_xy",
    "extract_pose_candidate",
    "filter_and_deduplicate_candidates",
    "filter_and_deduplicate_poses",
    "track_sequence",
]
