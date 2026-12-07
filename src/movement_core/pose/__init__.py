"""Optional pose provider interfaces and lazy MediaPipe adapter."""

from .constants import (
    COMPAT_19_SKELETON_CONNECTIONS,
    MEDIAPIPE_COMPAT_19_INDICES,
    MEDIAPIPE_FULL_33_INDICES,
    MEDIAPIPE_MODEL_MANIFEST,
    VALID_MODEL_VARIANTS,
    ModelVariant,
    verify_model_file,
)
from .factory import SUPPORTED_POSE_PROVIDERS, create_pose_provider, list_pose_providers
from .mediapipe import MediaPipePoseProvider
from .protocols import (
    ColorFormat,
    Delegate,
    LandmarkProfileName,
    MissingOptionalDependencyError,
    PoseProvider,
    PoseProviderConfig,
    RunningMode,
)

__all__ = [
    "COMPAT_19_SKELETON_CONNECTIONS",
    "MEDIAPIPE_COMPAT_19_INDICES",
    "MEDIAPIPE_FULL_33_INDICES",
    "MEDIAPIPE_MODEL_MANIFEST",
    "SUPPORTED_POSE_PROVIDERS",
    "VALID_MODEL_VARIANTS",
    "ColorFormat",
    "Delegate",
    "LandmarkProfileName",
    "MediaPipePoseProvider",
    "MissingOptionalDependencyError",
    "ModelVariant",
    "PoseProvider",
    "PoseProviderConfig",
    "RunningMode",
    "create_pose_provider",
    "list_pose_providers",
    "verify_model_file",
]
