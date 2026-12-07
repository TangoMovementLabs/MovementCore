"""Optional computer-vision interface contracts for detection, segmentation, and appearance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


def _require_unit_coord(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"BoundingBox.{name} must be a finite number")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"BoundingBox.{name} must be within [0.0, 1.0]")


def _require_confidence(value: float, owner: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{owner}.confidence must be a finite number")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"{owner}.confidence must be within [0.0, 1.0]")


@dataclass(frozen=True)
class BoundingBox:
    """Normalized image-space axis-aligned bounding box ``[0.0, 1.0]``."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        _require_unit_coord(self.x_min, "x_min")
        _require_unit_coord(self.y_min, "y_min")
        _require_unit_coord(self.x_max, "x_max")
        _require_unit_coord(self.y_max, "y_max")
        if self.x_min > self.x_max or self.y_min > self.y_max:
            raise ValueError("BoundingBox requires x_min <= x_max and y_min <= y_max")


@dataclass(frozen=True)
class PersonDetection:
    """Single person detection output from an optional ``PersonDetector``."""

    detection_id: str
    bbox: BoundingBox
    confidence: float
    label: str = "person"

    def __post_init__(self) -> None:
        if not isinstance(self.detection_id, str) or not self.detection_id.strip():
            raise ValueError("PersonDetection.detection_id must be a non-empty string")
        _require_confidence(self.confidence, "PersonDetection")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("PersonDetection.label must be a non-empty string")


@dataclass(frozen=True)
class PersonMask:
    """Foreground person mask (H x W float/uint8/bool numpy array) for optional isolation."""

    detection_id: str
    mask: np.ndarray[Any, Any]
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.detection_id, str) or not self.detection_id.strip():
            raise ValueError("PersonMask.detection_id must be a non-empty string")
        if not isinstance(self.mask, np.ndarray) or self.mask.ndim != 2:
            raise ValueError("PersonMask.mask must be a 2D numpy.ndarray")
        if self.mask.shape[0] < 1 or self.mask.shape[1] < 1:
            raise ValueError("PersonMask.mask must be non-empty")
        _require_confidence(self.confidence, "PersonMask")


@dataclass(frozen=True)
class AppearanceDescriptor:
    """Compact on-device local appearance vector (never serialized into default cloud payloads)."""

    detection_id: str
    vector: np.ndarray[Any, Any]
    confidence: float
    method: str

    def __post_init__(self) -> None:
        if not isinstance(self.detection_id, str) or not self.detection_id.strip():
            raise ValueError("AppearanceDescriptor.detection_id must be a non-empty string")
        if not isinstance(self.vector, np.ndarray) or self.vector.ndim != 1 or self.vector.size < 1:
            raise ValueError("AppearanceDescriptor.vector must be a non-empty 1D numpy.ndarray")
        if not np.all(np.isfinite(self.vector)):
            raise ValueError("AppearanceDescriptor.vector must contain finite values only")
        _require_confidence(self.confidence, "AppearanceDescriptor")
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("AppearanceDescriptor.method must be a non-empty string")


@runtime_checkable
class PersonDetector(Protocol):
    """Protocol for optional person detection backends."""

    def detect_persons(self, image: Any) -> tuple[PersonDetection, ...]: ...

    def close(self) -> None: ...


@runtime_checkable
class PersonSegmenter(Protocol):
    """Protocol for optional person segmentation backends."""

    def segment_persons(
        self, image: Any, detections: tuple[PersonDetection, ...] = ()
    ) -> tuple[PersonMask, ...]: ...

    def close(self) -> None: ...


@runtime_checkable
class AppearanceExtractor(Protocol):
    """Protocol for optional local appearance descriptor extraction."""

    def extract_appearance(
        self,
        image: Any,
        detection: PersonDetection,
        *,
        mask: PersonMask | None = None,
    ) -> AppearanceDescriptor | None: ...

    def close(self) -> None: ...
