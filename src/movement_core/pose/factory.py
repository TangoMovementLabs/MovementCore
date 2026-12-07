"""Factory and provider registry helpers for optional pose estimation backends."""

from __future__ import annotations

from .mediapipe import MediaPipePoseProvider
from .protocols import PoseProvider, PoseProviderConfig

SUPPORTED_POSE_PROVIDERS: tuple[str, ...] = ("mediapipe",)


def list_pose_providers() -> tuple[str, ...]:
    """Return supported optional pose provider identifiers."""
    return SUPPORTED_POSE_PROVIDERS


def create_pose_provider(config: PoseProviderConfig) -> PoseProvider:
    """Create a session-scoped ``PoseProvider`` for ``config.provider``."""
    if config.provider == "mediapipe":
        return MediaPipePoseProvider(config)
    raise ValueError(
        f"Unsupported pose provider {config.provider!r}; "
        f"supported providers: {SUPPORTED_POSE_PROVIDERS}"
    )
