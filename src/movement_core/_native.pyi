"""Type stubs for the compiled Rust PyO3 extension ``movement_core._native``."""

from typing import SupportsIndex, TypeAlias, overload

ENGINE_BACKEND: str
NATIVE_VERSION: str
CONTRACT_VERSION: str

_LandmarkTuple: TypeAlias = tuple[float, float, float | None, float | None]
_FullLandmarkEntry: TypeAlias = tuple[
    str, float, float, float | None, float | None, float | None, str
]

class NativeLandmark:
    x: float
    y: float
    visibility: float | None
    presence: float | None
    z: float | None
    origin: str

    def __init__(
        self,
        x: float,
        y: float,
        visibility: float | None = None,
        presence: float | None = None,
        z: float | None = None,
        origin: str = "detected",
    ) -> None: ...
    def pixel_xy(self, width: float, height: float) -> tuple[float, float]: ...

def pixel_xy(x: float, y: float, width: float, height: float) -> tuple[float, float]: ...
@overload
def wrapped_deg(angle: SupportsIndex) -> int: ...
@overload
def wrapped_deg(angle: float) -> float: ...
def reliable_landmark(
    x: float,
    y: float,
    visibility: float | None,
    presence: float | None,
    confidence: float,
) -> bool: ...
def calculate_angles(
    ear: tuple[float, float],
    shoulder: tuple[float, float],
    hip: tuple[float, float],
    facing: str,
) -> tuple[float, float, float]: ...
def torso_axis_alignment_xy(
    left_shoulder: _LandmarkTuple | None,
    right_shoulder: _LandmarkTuple | None,
    left_hip: _LandmarkTuple | None,
    right_hip: _LandmarkTuple | None,
    width: float,
    height: float,
    confidence: float,
) -> tuple[float, float, float, float, float] | None: ...
def normalize_pose_origin_str(value: str | None, default: str = "detected") -> str: ...
def infer_pose_origin_list(origins: list[str | None], default: str = "detected") -> str: ...
def tag_pose_origin_entries(
    entries: list[_FullLandmarkEntry], origin: str
) -> list[_FullLandmarkEntry]: ...
def seconds_to_ms(seconds: float) -> int: ...
def ms_to_seconds(timestamp_ms: int) -> float: ...
def validate_observation_json(payload: str, strict: bool = True) -> str: ...
def validate_sequence_json(payload: str, strict: bool = True) -> str: ...
def frame_json_to_envelope_json(
    payload: str,
    session_id: str = "legacy",
    provider: str = "legacy",
    model_version: str = "unknown",
    landmark_schema: str = "compat_19",
    model_hash: str | None = None,
    coordinate_system: str = "image_normalized",
    calibration_ref: str | None = None,
) -> str: ...
def envelope_json_to_frame_json(payload: str) -> str: ...
def backend_info() -> tuple[str, str, str]: ...
