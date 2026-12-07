"""Provider-neutral pose estimation configuration, exceptions, and protocol."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, Self, runtime_checkable

from movement_core.contracts import (
    CoordinateSystem,
    FrameObservation,
    ObservationEnvelope,
    ProviderCapabilities,
)

from .constants import VALID_MODEL_VARIANTS, ModelVariant

ColorFormat = Literal["bgr", "rgb"]
RunningMode = Literal["VIDEO", "IMAGE"]
Delegate = Literal["CPU", "GPU"]
LandmarkProfileName = Literal["compat_19", "mediapipe_33"]

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class MissingOptionalDependencyError(ImportError):
    """Raised when an optional pose or vision backend extra is not installed."""


def _validate_unit_confidence(value: float | None, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"PoseProviderConfig.{name} must be a finite number in [0.0, 1.0]")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"PoseProviderConfig.{name} must be finite and within [0.0, 1.0]")


@dataclass(frozen=True)
class PoseProviderConfig:
    """Explicit configuration for optional pose-estimation providers."""

    provider: str = "mediapipe"
    model_path: str | Path | None = None
    variant: ModelVariant = "lite"
    expected_sha256: str | None = None
    verify_checksum: bool = True
    num_poses: int = 2
    running_mode: RunningMode = "VIDEO"
    delegate: Delegate = "CPU"
    landmark_profile: LandmarkProfileName = "compat_19"
    color_format: ColorFormat = "bgr"
    min_pose_detection_confidence: float | None = None
    min_pose_presence_confidence: float | None = None
    min_tracking_confidence: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("PoseProviderConfig.provider must be a non-empty string")
        if self.variant not in VALID_MODEL_VARIANTS:
            raise ValueError(f"PoseProviderConfig.variant must be one of {sorted(VALID_MODEL_VARIANTS)}")
        if not isinstance(self.verify_checksum, bool):
            raise TypeError("PoseProviderConfig.verify_checksum must be bool")
        if self.expected_sha256 is not None and (
            not isinstance(self.expected_sha256, str)
            or not _SHA256_RE.fullmatch(self.expected_sha256)
        ):
            raise ValueError(
                "PoseProviderConfig.expected_sha256 must be a 64-character hex string or None"
            )
        if isinstance(self.num_poses, bool) or not isinstance(self.num_poses, int) or self.num_poses < 1:
            raise ValueError("PoseProviderConfig.num_poses must be an integer >= 1")
        if self.running_mode not in ("VIDEO", "IMAGE"):
            raise ValueError("PoseProviderConfig.running_mode must be 'VIDEO' or 'IMAGE'")
        if self.delegate not in ("CPU", "GPU"):
            raise ValueError("PoseProviderConfig.delegate must be 'CPU' or 'GPU'")
        if self.landmark_profile not in ("compat_19", "mediapipe_33"):
            raise ValueError(
                "PoseProviderConfig.landmark_profile must be 'compat_19' or 'mediapipe_33'"
            )
        if self.color_format not in ("bgr", "rgb"):
            raise ValueError("PoseProviderConfig.color_format must be 'bgr' or 'rgb'")
        _validate_unit_confidence(self.min_pose_detection_confidence, "min_pose_detection_confidence")
        _validate_unit_confidence(self.min_pose_presence_confidence, "min_pose_presence_confidence")
        _validate_unit_confidence(self.min_tracking_confidence, "min_tracking_confidence")


@runtime_checkable
class PoseProvider(Protocol):
    """Protocol implemented by session-scoped optional pose estimation backends."""

    @property
    def capabilities(self) -> ProviderCapabilities: ...

    @property
    def model_hash(self) -> str | None: ...

    @property
    def closed(self) -> bool: ...

    def estimate(self, image: Any, timestamp: float) -> FrameObservation: ...

    def estimate_envelope(
        self,
        image: Any,
        timestamp: float,
        *,
        session_id: str,
        coordinate_system: CoordinateSystem = "image_normalized",
    ) -> ObservationEnvelope: ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None: ...
