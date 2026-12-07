"""Canonical landmark profiles, coordinate systems, and provider capabilities."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

CoordinateSystem = Literal["image_normalized", "image_pixels", "world_person_local"]
VALID_COORDINATE_SYSTEMS: frozenset[str] = frozenset(
    {"image_normalized", "image_pixels", "world_person_local"}
)

# 19-point TangoPosture compatibility profile (canonical landmark names).
LANDMARK_PROFILE_COMPAT_19: tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

# Full 33-point MediaPipe BlazePose topology in index order 0..32.
LANDMARK_PROFILE_MEDIAPIPE_33: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)


@dataclass(frozen=True)
class ProviderCapabilities:
    """Declared landmark topology and coordinate capabilities of a pose producer."""

    provider: str
    model_version: str
    landmark_schema: str
    supported_landmarks: tuple[str, ...]
    coordinate_systems: tuple[CoordinateSystem, ...] = ("image_normalized",)
    supports_world_landmarks: bool = False
    supports_multi_person: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("ProviderCapabilities.provider must be a non-empty string")
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise ValueError("ProviderCapabilities.model_version must be a non-empty string")
        if not isinstance(self.landmark_schema, str) or not self.landmark_schema.strip():
            raise ValueError("ProviderCapabilities.landmark_schema must be a non-empty string")
        if not self.supported_landmarks or not all(
            isinstance(name, str) and name.strip() for name in self.supported_landmarks
        ):
            raise ValueError(
                "ProviderCapabilities.supported_landmarks must be non-empty strings"
            )
        if not self.coordinate_systems or not all(
            coord in VALID_COORDINATE_SYSTEMS for coord in self.coordinate_systems
        ):
            raise ValueError("ProviderCapabilities.coordinate_systems contains unsupported value")
        if isinstance(self.supports_world_landmarks, bool) is False:
            raise ValueError("ProviderCapabilities.supports_world_landmarks must be bool")
        if isinstance(self.supports_multi_person, bool) is False:
            raise ValueError("ProviderCapabilities.supports_multi_person must be bool")

    def supports_landmarks(self, required: Iterable[str]) -> bool:
        """Return whether every required landmark name is supported by this provider."""
        return frozenset(required).issubset(self.supported_landmarks)
