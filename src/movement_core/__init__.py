"""MovementCore — UI-independent movement analysis SDK."""

from .contracts import (
    CONTRACT_VERSION,
    VALID_POSE_ORIGINS,
    FrameObservation,
    Landmark,
    PoseOrigin,
    QualityResult,
    infer_pose_origin,
    normalize_pose_origin,
    tag_pose_origin,
)
from .geometry import calculate, pixel, torso_axis_alignment, wrapped
from .quality import reliable

__version__ = "0.1.0"

__all__ = [
    "CONTRACT_VERSION",
    "VALID_POSE_ORIGINS",
    "FrameObservation",
    "Landmark",
    "PoseOrigin",
    "QualityResult",
    "__version__",
    "calculate",
    "infer_pose_origin",
    "normalize_pose_origin",
    "pixel",
    "reliable",
    "tag_pose_origin",
    "torso_axis_alignment",
    "wrapped",
]
