"""Pure Python/NumPy contracts for optional detection, segmentation, and appearance adapters."""

from .protocols import (
    AppearanceDescriptor,
    AppearanceExtractor,
    BoundingBox,
    PersonDetection,
    PersonDetector,
    PersonMask,
    PersonSegmenter,
)

__all__ = [
    "AppearanceDescriptor",
    "AppearanceExtractor",
    "BoundingBox",
    "PersonDetection",
    "PersonDetector",
    "PersonMask",
    "PersonSegmenter",
]
