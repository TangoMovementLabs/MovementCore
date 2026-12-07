"""Optional MediaPipe PoseLandmarker provider adapter (lazy-imported)."""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from typing import Any, Self

import numpy as np

from movement_core.contracts import (
    LANDMARK_PROFILE_COMPAT_19,
    LANDMARK_PROFILE_MEDIAPIPE_33,
    ContractValidationError,
    CoordinateSystem,
    FrameObservation,
    Landmark,
    ObservationEnvelope,
    ProviderCapabilities,
    frame_observation_to_envelope,
)

from .constants import (
    MEDIAPIPE_COMPAT_19_INDICES,
    MEDIAPIPE_FULL_33_INDICES,
    MEDIAPIPE_MODEL_MANIFEST,
    verify_model_file,
)
from .protocols import MissingOptionalDependencyError, PoseProviderConfig


def _opt_float(value: object) -> float | None:
    if value is None:
        return None
    fval = float(value)  # type: ignore[arg-type]
    return fval if math.isfinite(fval) else None


class MediaPipePoseProvider:
    """Session-scoped MediaPipe PoseLandmarker adapter with strict input and lifecycle checks."""

    def __init__(
        self,
        config: PoseProviderConfig,
        *,
        _mp_module: Any | None = None,
    ) -> None:
        if config.provider != "mediapipe":
            raise ValueError(
                f"MediaPipePoseProvider requires provider='mediapipe', got {config.provider!r}"
            )
        if config.model_path is None or not str(config.model_path).strip():
            raise ValueError("PoseProviderConfig.model_path is required for MediaPipePoseProvider")

        model_path = Path(config.model_path)
        if config.verify_checksum:
            self._model_hash: str | None = verify_model_file(
                model_path,
                expected_sha256=config.expected_sha256,
                variant=config.variant,
            )
        else:
            if not model_path.is_file():
                raise ValueError(f"Model file not found: {model_path}")
            self._model_hash = None

        if _mp_module is not None:
            mp = _mp_module
        else:
            try:
                mp = importlib.import_module("mediapipe")
            except ImportError as exc:
                raise MissingOptionalDependencyError(
                    "MediaPipe pose provider requires optional dependency 'mediapipe'. "
                    "Install with: pip install 'movement-core[mediapipe]'"
                ) from exc

        self._config = config
        self._mp: Any = mp
        self._last_ms: int = -1
        self._closed: bool = False
        self._index_map: dict[str, int] = (
            MEDIAPIPE_COMPAT_19_INDICES
            if config.landmark_profile == "compat_19"
            else MEDIAPIPE_FULL_33_INDICES
        )

        vision = mp.tasks.vision
        delegate_enum = mp.tasks.BaseOptions.Delegate
        delegate_val = delegate_enum.GPU if config.delegate == "GPU" else delegate_enum.CPU
        running_enum = vision.RunningMode
        running_val = (
            running_enum.IMAGE if config.running_mode == "IMAGE" else running_enum.VIDEO
        )
        opt_kwargs: dict[str, Any] = {
            "base_options": mp.tasks.BaseOptions(
                model_asset_path=str(model_path),
                delegate=delegate_val,
            ),
            "running_mode": running_val,
            "num_poses": config.num_poses,
        }
        if config.min_pose_detection_confidence is not None:
            opt_kwargs["min_pose_detection_confidence"] = config.min_pose_detection_confidence
        if config.min_pose_presence_confidence is not None:
            opt_kwargs["min_pose_presence_confidence"] = config.min_pose_presence_confidence
        if config.min_tracking_confidence is not None:
            opt_kwargs["min_tracking_confidence"] = config.min_tracking_confidence

        options = vision.PoseLandmarkerOptions(**opt_kwargs)
        self._detector: Any = vision.PoseLandmarker.create_from_options(options)

        supported_lms = (
            LANDMARK_PROFILE_COMPAT_19
            if config.landmark_profile == "compat_19"
            else LANDMARK_PROFILE_MEDIAPIPE_33
        )
        self._capabilities = ProviderCapabilities(
            provider="mediapipe",
            model_version=MEDIAPIPE_MODEL_MANIFEST[config.variant]["version"],
            landmark_schema=config.landmark_profile,
            supported_landmarks=supported_lms,
            coordinate_systems=("image_normalized",),
            supports_world_landmarks=True,
            supports_multi_person=config.num_poses > 1,
        )

    @property
    def config(self) -> PoseProviderConfig:
        """Configuration used to construct this provider."""
        return self._config

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Declared landmark topology and coordinate capabilities."""
        return self._capabilities

    @property
    def model_hash(self) -> str | None:
        """Verified lowercase SHA-256 hex digest when checksum verification is enabled."""
        return self._model_hash

    @property
    def closed(self) -> bool:
        """Whether ``close()`` has been called on this provider instance."""
        return self._closed

    @property
    def last_ms(self) -> int:
        """Most recent monotonic millisecond timestamp passed in VIDEO mode (``-1`` initially)."""
        return self._last_ms

    @property
    def detector(self) -> Any:
        """Underlying MediaPipe PoseLandmarker instance."""
        return self._detector

    @property
    def mp(self) -> Any:
        """Imported ``mediapipe`` module handle bound to this provider."""
        return self._mp

    def _prepare_rgb_frame(self, image: Any) -> tuple[np.ndarray[Any, Any], int, int]:
        if not isinstance(image, np.ndarray):
            raise TypeError("Input image must be a uint8 HxWx3 numpy.ndarray")
        if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] < 1 or image.shape[1] < 1:
            raise ValueError(
                f"Input image must have non-empty HxWx3 shape, got {image.shape!r}"
            )
        if image.dtype != np.uint8:
            raise ValueError(f"Input image dtype must be uint8, got {image.dtype!r}")
        height, width, _ = image.shape
        rgb = (
            np.ascontiguousarray(image[:, :, ::-1])
            if self._config.color_format == "bgr"
            else np.ascontiguousarray(image)
        )
        return rgb, width, height

    def estimate(self, image: Any, timestamp: float) -> FrameObservation:
        """Run MediaPipe pose inference on a single uint8 HxWx3 frame."""
        if self._closed:
            raise RuntimeError("MediaPipePoseProvider has been closed")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int | float):
            raise TypeError("timestamp must be a finite non-negative number")
        ts = float(timestamp)
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError(f"timestamp must be finite and >= 0.0, got {timestamp!r}")

        rgb, width, height = self._prepare_rgb_frame(image)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        if self._config.running_mode == "IMAGE":
            result = self._detector.detect(mp_image)
        else:
            ms = max(self._last_ms + 1, round(ts * 1000))
            result = self._detector.detect_for_video(mp_image, ms)
            self._last_ms = ms

        poses: list[dict[str, Landmark]] = []
        world_poses: list[dict[str, Landmark]] = []
        pose_list = getattr(result, "pose_landmarks", None) or ()
        world_list = getattr(result, "pose_world_landmarks", None) or ()

        for pose_idx, landmarks in enumerate(pose_list):
            img_pose = {
                name: Landmark(
                    float(landmarks[i].x),
                    float(landmarks[i].y),
                    _opt_float(getattr(landmarks[i], "visibility", None)),
                    _opt_float(getattr(landmarks[i], "presence", None)),
                    _opt_float(getattr(landmarks[i], "z", None)),
                    origin="detected",
                )
                for name, i in self._index_map.items()
            }
            poses.append(img_pose)

            if pose_idx < len(world_list) and world_list[pose_idx]:
                w_landmarks = world_list[pose_idx]
                world_poses.append(
                    {
                        name: Landmark(
                            float(w_landmarks[i].x),
                            float(w_landmarks[i].y),
                            _opt_float(
                                getattr(
                                    w_landmarks[i],
                                    "visibility",
                                    getattr(landmarks[i], "visibility", None),
                                )
                            ),
                            _opt_float(
                                getattr(
                                    w_landmarks[i],
                                    "presence",
                                    getattr(landmarks[i], "presence", None),
                                )
                            ),
                            _opt_float(getattr(w_landmarks[i], "z", None)),
                            origin="detected",
                        )
                        for name, i in self._index_map.items()
                    }
                )
            else:
                world_poses.append({})

        return FrameObservation(
            timestamp=ts,
            width=width,
            height=height,
            poses=poses,
            world_poses=world_poses,
            pose_origins=["detected"] * len(poses),
        )

    def estimate_envelope(
        self,
        image: Any,
        timestamp: float,
        *,
        session_id: str,
        coordinate_system: CoordinateSystem = "image_normalized",
    ) -> ObservationEnvelope:
        """Run inference and emit a strictly validated Stage 2 ``ObservationEnvelope``."""
        if self._closed:
            raise RuntimeError("MediaPipePoseProvider has been closed")
        if coordinate_system != "image_normalized":
            raise ContractValidationError(
                f"MediaPipePoseProvider.estimate_envelope only supports coordinate_system='image_normalized', got {coordinate_system!r}"
            )
        obs = self.estimate(image, timestamp)
        return frame_observation_to_envelope(
            obs,
            session_id=session_id,
            provider="mediapipe",
            model_version=self._capabilities.model_version,
            landmark_schema=self._config.landmark_profile,
            model_hash=self._model_hash,
            coordinate_system=coordinate_system,
        )

    def close(self) -> None:
        """Release the underlying MediaPipe detector (idempotent)."""
        if not self._closed:
            self._closed = True
            self._detector.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
