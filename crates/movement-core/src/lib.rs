#![forbid(unsafe_code)]

//! Pure Rust, UI-independent movement analysis core (`MC-RUST-001` Stage R6).
//!
//! This crate intentionally excludes Python/PyO3, NumPy, ML inference, GUI,
//! network, and filesystem runtime dependencies so the same numerical engine
//! compiles across desktop, WebAssembly (`wasm32-unknown-unknown`), and mobile targets.

pub mod calibration;
pub mod contracts;
pub mod geometry;
pub mod metrics;
pub mod pipelines;
pub mod quality;
pub mod temporal;
pub mod tracking;

use thiserror::Error;

pub use calibration::{
    BaselineConfig, BaselineEstimate, IntervalSummary, RepeatabilityResult, TimeInterval,
    check_repeatability, estimate_baseline, linear_quantile, summarize_intervals,
};
pub use contracts::{
    CONTRACT_VERSION, CoordinateSystem, ENVELOPE_SCHEMA_VERSION, ExternalTrackIdPolicy,
    FrameObservation, FrameToEnvelopeOptions, IdentityRecord, IdentityState,
    LANDMARK_PROFILE_COMPAT_19, LANDMARK_PROFILE_MEDIAPIPE_33, Landmark, ManualAnchor,
    ObservationEnvelope, ObservationSequence, ObservationSource, PersonObservation, PoseOrigin,
    ProviderCapabilities, QualityResult, VISUAL_EVIDENCE_METHODS, envelope_to_frame_observation,
    frame_observation_to_envelope, infer_pose_origin, normalize_pose_origin,
    parse_observation_json, parse_sequence_json, seconds_to_timestamp_ms,
    serialize_observation_json, serialize_sequence_json, tag_pose_origin, timestamp_ms_to_seconds,
    validate_observation_envelope, validate_observation_sequence,
};
pub use geometry::{
    SagittalAngles, TorsoAxisAlignment, calculate, pixel, torso_axis_alignment, wrapped,
    wrapped_i64,
};
pub use pipelines::{
    AnalysisSession as NativePipelineSession, EvalKey, FrameAnalysisResult as PipelineFrameResult,
    KeyedTemporalEvent, NoPipelineHost, PipelineConfig, PipelineError, PipelineHostCompute,
    PipelineMetricConfig, TrackAnalysisResult as PipelineTrackResult,
};
pub use quality::reliable;
pub use temporal::{
    TemporalConfig, TemporalEvaluator, TemporalEvent, TemporalSample, TemporalSemantics,
    TemporalState, TemporalThreshold, exponential_smooth_step, smooth_series_batch,
    smooth_series_causal,
};
pub use tracking::{
    AnalysisRegion, AssignmentTrace, CORE_LANDMARKS, SessionTracker, TrackAnchor, TrackCandidate,
    TrackStateSnapshot, TrackedFrame, TrackedObservation, TrackingConfig, TrackingResult,
    are_near_duplicate_candidates, canonical_xy, extract_pose_candidate,
    filter_and_deduplicate_candidates, filter_and_deduplicate_poses,
    parse_tracking_frame_observation_json, parse_tracking_landmark_map_json, track_sequence,
    validate_anchors,
};

/// Semantic package version matching workspace `Cargo.toml` and `pyproject.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Diagnostic backend identifier exposed through host bindings.
pub const ENGINE_BACKEND: &str = "rust";

/// Typed error hierarchy for MovementCore native operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum CoreError {
    /// A numeric input was NaN or infinite.
    #[error("non-finite numeric value for {field}")]
    NonFiniteValue {
        /// Name of the offending field.
        field: String,
    },
    /// Frame dimensions were invalid.
    #[error("invalid frame dimensions: width={width}, height={height}")]
    InvalidDimensions {
        /// Frame width in pixels.
        width: i64,
        /// Frame height in pixels.
        height: i64,
    },
    /// Degenerate or non-finite geometry input in kinematic calculations.
    #[error("{0}")]
    DegenerateGeometry(String),
    /// Wire contract or schema validation failure.
    #[error("{0}")]
    ContractValidation(String),
}
