"""Type stubs for the compiled Rust PyO3 extension ``movement_core._native``."""

ENGINE_BACKEND: str
NATIVE_VERSION: str
CONTRACT_VERSION: str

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
def wrapped_deg(angle: float) -> float: ...
def normalize_pose_origin_str(value: str | None, default: str = "detected") -> str: ...
def backend_info() -> tuple[str, str, str]: ...
