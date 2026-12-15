"""Type stubs for the compiled Rust PyO3 extension ``movement_core._native``."""

from collections.abc import Callable
from typing import Any, SupportsIndex, TypeAlias, overload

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
class NativeSessionTracker:
    def __init__(
        self,
        session_id: str,
        config_json: str,
        anchors_json: str = "[]",
    ) -> None: ...
    def add_anchors_json(self, anchors_json: str) -> None: ...
    def process_candidates_json(
        self,
        frame_index: int,
        timestamp: float,
        width: int,
        height: int,
        candidates_json: str,
        anchors_json: str = "[]",
    ) -> str: ...
    def process_observation_json(
        self,
        frame_index: int,
        observation_json: str,
        analysis_region_json: str | None = None,
        anchors_json: str = "[]",
    ) -> str: ...
    def terminated_track_ids(self) -> list[str]: ...
    def active_track_ids(self) -> list[str]: ...
    def active_tracks_json(self) -> str: ...
    def pending_anchors_json(self) -> str: ...
    def diagnostics_json(self) -> str: ...
    def traces_json(self) -> str: ...
    def result_json(self) -> str: ...

class NativeMetricRegistry:
    def __init__(self) -> None: ...
    def register_builtins(self) -> None: ...
    def register_host_json(self, definition_json: str, overwrite: bool = False) -> None: ...
    def get_definition_json(self, metric_id: str) -> str: ...
    def list_metrics(self, include_intermediates: bool = False) -> list[str]: ...
    def resolve_plan_json(self, requested: list[str]) -> str: ...
    def execute_json(
        self,
        plan_json: str,
        pose_json: str,
        width: int,
        height: int,
        options_json: str,
        dispatch: Callable[[str, str, str], str],
    ) -> str: ...

class NativeTemporalEvaluator:
    @property
    def metric_id(self) -> str: ...
    @property
    def smoothed(self) -> float | None: ...
    @property
    def last_timestamp(self) -> float | None: ...
    @property
    def active_event(
        self,
    ) -> tuple[str, float, float, float, float | None, str | None] | None: ...
    @property
    def events(
        self,
    ) -> list[tuple[str, float, float, float, float | None, str | None]]: ...
    def __init__(
        self,
        metric_id: str,
        baseline: float = 0.0,
        smoothing_seconds: float = 0.25,
        max_gap_seconds: float = 0.5,
        entry_duration_seconds: float = 0.7,
        clear_duration_seconds: float = 0.5,
        max_events: int = 1000,
        threshold: tuple[float, float] | None = None,
        bounds: tuple[float, float] | None = None,
        angular: bool = False,
        signed_positive_only: bool = False,
    ) -> None: ...
    def close(self, reason: str, reset_filter: bool = False) -> None: ...
    def reset(self) -> None: ...
    def update(
        self, timestamp: float, raw: float | None
    ) -> tuple[float, str, float | None, float | None, float | None, str, str, bool]: ...

def canonical_xy_px(x: float, y: float, width: int, height: int) -> tuple[float, float]: ...
def validate_tracking_config_json(payload: str) -> str: ...
def validate_anchors_json(
    payload: str, max_history_frames: int | None = 4096
) -> str: ...
def extract_pose_candidate_json(
    detection_index: int,
    landmarks_json: str,
    width: int,
    height: int,
    world_landmarks_json: str | None = None,
    pose_origin: str | None = None,
    detection_id: str | None = None,
    confidence: float = 0.5,
    min_torso_fraction: float = 0.08,
) -> str: ...
def are_near_duplicate_candidates_json(
    a_json: str,
    b_json: str,
    width: int,
    height: int,
    confidence: float,
    max_dist_tl: float = 0.18,
) -> bool: ...
def filter_and_deduplicate_candidates_json(
    candidates_json: str,
    width: int,
    height: int,
    confidence: float = 0.5,
    duplicate_max_distance_torso_lengths: float = 0.18,
    analysis_region_json: str | None = None,
) -> str: ...
def filter_and_deduplicate_poses_json(
    observation_json: str,
    confidence: float = 0.5,
    min_torso_fraction: float = 0.08,
    duplicate_max_distance_torso_lengths: float = 0.18,
    analysis_region_json: str | None = None,
) -> str: ...
def exponential_smooth_step_py(
    prev: float | None,
    raw: float,
    dt: float,
    smoothing_seconds: float,
    angular: bool = False,
) -> float: ...
def smooth_series_causal_py(
    samples: list[tuple[float, float | None]],
    smoothing_seconds: float = 0.25,
    max_gap_seconds: float = 0.5,
    angular: bool = False,
) -> list[float | None]: ...
def smooth_series_batch_py(
    samples: list[tuple[float, float | None]],
    smoothing_seconds: float = 0.25,
    max_gap_seconds: float = 0.5,
    angular: bool = False,
) -> list[float | None]: ...
def estimate_baseline_py(
    metric_id: str,
    samples: list[tuple[float, float | None]],
    start_timestamp: float,
    window_duration_seconds: float = 3.0,
    min_valid_duration_seconds: float = 2.0,
    min_samples: int = 10,
    max_gap_seconds: float = 0.5,
    max_mad: float | None = None,
    angular: bool = False,
) -> tuple[str, float, float, float, float, int, bool]: ...
def summarize_intervals_py(
    samples: list[tuple[float, float | None]],
    intervals: list[tuple[float, float]],
    max_gap_seconds: float,
    lower: float | None = None,
    upper: float | None = None,
    lower_percentile: float = 10.0,
    upper_percentile: float = 90.0,
    min_usable_samples: int = 2,
) -> tuple[float, float, float, float, float, float, float, int, float, float, float]: ...
def check_repeatability_py(
    samples: list[tuple[float, float | None]],
    holds: list[tuple[float, float]],
    max_gap_seconds: float,
    min_hold_valid_duration: float = 0.5,
    min_hold_valid_fraction: float = 0.6,
) -> tuple[bool, str, list[float], float | None]: ...
def backend_info() -> tuple[str, str, str]: ...

class NativeAnalysisSession:
    def __init__(
        self,
        config_json: str,
        registry: NativeMetricRegistry,
        anchors_json: str,
    ) -> None: ...
    @property
    def closed(self) -> bool: ...
    @property
    def cancelled(self) -> bool: ...
    @property
    def frame_index(self) -> int: ...
    @property
    def segment_index(self) -> int: ...
    @property
    def last_timestamp(self) -> float | None: ...
    @property
    def history_len(self) -> int: ...
    def check_not_busy(self) -> None: ...
    def cancel(self) -> None: ...
    def reset(self) -> None: ...
    def pause(self, reason: str) -> None: ...
    def close(self) -> None: ...
    def events_list(
        self,
        track_id: str | None = None,
        track_namespace: str | None = None,
    ) -> list[tuple[str, float, float, float, float | None, str | None]]: ...
    def events_with_metadata_json(
        self,
        track_id: str | None = None,
        track_namespace: str | None = None,
    ) -> str: ...
    def process_observation_json(
        self,
        envelope_json: str,
        anchors_json: str,
        preferred_side: str | None,
        dispatch: Callable[..., Any],
    ) -> tuple[
        str,
        int,
        float,
        int,
        int,
        list[Any],
        list[str],
        bool,
        str | None,
    ]: ...
    def process_continuous_json(
        self,
        timestamp: float,
        width: int,
        height: int,
        poses_json: str,
        preferred_side: str | None,
        dispatch: Callable[..., Any],
    ) -> tuple[
        str,
        int,
        float,
        int,
        int,
        list[Any],
        list[str],
        bool,
        str | None,
    ]: ...
