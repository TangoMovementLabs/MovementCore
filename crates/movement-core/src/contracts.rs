//! Versioned pose contracts, strict wire validation, and JSON adapters (`MC-RUST-001` Stage R2).

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::CoreError;

/// Structural data-contract version preserved from MovementCore v1.0.
pub const CONTRACT_VERSION: &str = "1.0";

/// Portable wire envelope schema version.
pub const ENVELOPE_SCHEMA_VERSION: &str = "1.0";

/// Maximum JSON payload byte length accepted by wire parsers (`16 MiB`).
pub const MAX_JSON_BYTES: usize = 16 * 1024 * 1024;

/// Maximum recursive nesting depth for arbitrary `metadata` JSON values.
pub const MAX_METADATA_DEPTH: usize = 32;

/// Approved visual identity methods permitted when `visually_verified == true`.
pub const VISUAL_EVIDENCE_METHODS: &[&str] = &[
    "motion_continuity",
    "motion_and_appearance",
    "visual_reid",
    "appearance_template",
    "pose_visual_match",
];

/// 19-point legacy TangoPosture landmark profile.
pub const LANDMARK_PROFILE_COMPAT_19: &[&str] = &[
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
];

/// Full 33-point MediaPipe BlazePose landmark profile.
pub const LANDMARK_PROFILE_MEDIAPIPE_33: &[&str] = &[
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
];

const ENVELOPE_KEYS: &[&str] = &[
    "schema_version",
    "session_id",
    "timestamp_ms",
    "source",
    "coordinate_system",
    "persons",
    "unassigned_detections",
    "calibration_ref",
    "metadata",
];

const SOURCE_KEYS: &[&str] = &[
    "provider",
    "model_version",
    "landmark_schema",
    "width",
    "height",
    "model_hash",
    "orientation_degrees",
    "mirrored",
    "pixel_aspect_ratio",
];

const PERSON_KEYS: &[&str] = &[
    "track_id",
    "detection_id",
    "identity",
    "pose_origin",
    "landmarks",
    "world_landmarks",
];

const IDENTITY_KEYS: &[&str] = &[
    "status",
    "track_namespace",
    "association_score",
    "association_margin",
    "method",
    "occluded",
    "gap_seconds",
    "reset_reason",
    "algorithm_version",
    "visually_verified",
];

const LANDMARK_KEYS: &[&str] = &["x", "y", "z", "visibility", "presence", "origin"];

const SEQUENCE_KEYS: &[&str] = &[
    "schema_version",
    "session_id",
    "source",
    "observations",
    "tracking_policy",
    "capabilities",
    "anchors",
];

const CAPABILITY_KEYS: &[&str] = &[
    "provider",
    "model_version",
    "landmark_schema",
    "supported_landmarks",
    "coordinate_systems",
    "supports_world_landmarks",
    "supports_multi_person",
];

const ANCHOR_KEYS: &[&str] = &["timestamp_ms", "track_id", "label", "anchor_id", "source"];

/// Epistemic provenance of a pose or landmark sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PoseOrigin {
    /// Directly detected from full frame.
    #[default]
    Detected,
    /// Detected from a cropped region of interest.
    CropDetected,
    /// Propagated across short occlusion/tracking gap (estimated).
    Propagated,
    /// Interpolated purely for visual display (not measurable).
    DisplayInterpolated,
}

impl PoseOrigin {
    /// Canonical lowercase string representation matching Python `VALID_POSE_ORIGINS`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Detected => "detected",
            Self::CropDetected => "crop_detected",
            Self::Propagated => "propagated",
            Self::DisplayInterpolated => "display_interpolated",
        }
    }

    /// Parse a canonical origin string, returning `None` if unrecognized.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "detected" => Some(Self::Detected),
            "crop_detected" => Some(Self::CropDetected),
            "propagated" => Some(Self::Propagated),
            "display_interpolated" => Some(Self::DisplayInterpolated),
            _ => None,
        }
    }
}

/// Normalize an optional provenance string, falling back to `default`.
#[must_use]
pub fn normalize_pose_origin(value: Option<&str>, default: PoseOrigin) -> PoseOrigin {
    value.and_then(PoseOrigin::parse).unwrap_or(default)
}

/// Infer pose-level provenance from constituent landmark origins using priority
/// `propagated > crop_detected > detected > display_interpolated`.
#[must_use]
pub fn infer_pose_origin(origins: &[Option<&str>], default: PoseOrigin) -> PoseOrigin {
    if origins.is_empty() {
        return default;
    }
    let mut has_propagated = false;
    let mut has_crop = false;
    let mut has_detected = false;
    let mut has_display = false;
    for raw in origins {
        match raw.and_then(PoseOrigin::parse) {
            Some(PoseOrigin::Propagated) => has_propagated = true,
            Some(PoseOrigin::CropDetected) => has_crop = true,
            Some(PoseOrigin::Detected) => has_detected = true,
            Some(PoseOrigin::DisplayInterpolated) => has_display = true,
            None => {}
        }
    }
    if has_propagated {
        PoseOrigin::Propagated
    } else if has_crop {
        PoseOrigin::CropDetected
    } else if has_detected {
        PoseOrigin::Detected
    } else if has_display {
        PoseOrigin::DisplayInterpolated
    } else {
        default
    }
}

/// Return a copy of `pose` with every landmark stamped with `origin`.
#[must_use]
pub fn tag_pose_origin(
    pose: &BTreeMap<String, Landmark>,
    origin: PoseOrigin,
) -> BTreeMap<String, Landmark> {
    pose.iter()
        .map(|(name, lm)| (name.clone(), Landmark { origin, ..*lm }))
        .collect()
}

/// Coordinate space of a wire `ObservationEnvelope`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateSystem {
    /// Normalized `[0, 1]` top-left origin image coordinates (`+x` right, `+y` down).
    #[default]
    ImageNormalized,
    /// Unnormalized pixel coordinates scoped to `source.width` x `source.height`.
    ImagePixels,
    /// Person-local metric world coordinates (separate origin per person).
    WorldPersonLocal,
}

impl CoordinateSystem {
    /// Parse a canonical coordinate-system string.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "image_normalized" => Some(Self::ImageNormalized),
            "image_pixels" => Some(Self::ImagePixels),
            "world_person_local" => Some(Self::WorldPersonLocal),
            _ => None,
        }
    }
}

/// Persistent identity lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum IdentityState {
    #[default]
    LegacyUnknown,
    Tentative,
    Confirmed,
    Occluded,
    Ambiguous,
    Lost,
    Reacquired,
    Terminated,
}

impl IdentityState {
    /// Parse a canonical identity-state string.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "legacy_unknown" => Some(Self::LegacyUnknown),
            "tentative" => Some(Self::Tentative),
            "confirmed" => Some(Self::Confirmed),
            "occluded" => Some(Self::Occluded),
            "ambiguous" => Some(Self::Ambiguous),
            "lost" => Some(Self::Lost),
            "reacquired" => Some(Self::Reacquired),
            "terminated" => Some(Self::Terminated),
            _ => None,
        }
    }
}

/// Policy for handling host-supplied external track IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExternalTrackIdPolicy {
    #[default]
    ValidateAndPreserve,
    Reassociate,
    Ignore,
}

impl ExternalTrackIdPolicy {
    /// Parse a canonical tracking-policy string.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "validate_and_preserve" => Some(Self::ValidateAndPreserve),
            "reassociate" => Some(Self::Reassociate),
            "ignore" => Some(Self::Ignore),
            _ => None,
        }
    }
}

/// Canonical 2D/3D pose landmark DTO matching `movement_core.contracts.Landmark`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Landmark {
    /// Normalized image x coordinate (`[0.0, 1.0]`, left-to-right).
    pub x: f64,
    /// Normalized image y coordinate (`[0.0, 1.0]`, top-to-bottom).
    pub y: f64,
    /// Optional relative depth coordinate.
    pub z: Option<f64>,
    /// Optional landmark visibility confidence in `[0.0, 1.0]`.
    pub visibility: Option<f64>,
    /// Optional landmark presence confidence in `[0.0, 1.0]`.
    pub presence: Option<f64>,
    /// Epistemic provenance of the landmark.
    #[serde(default)]
    pub origin: PoseOrigin,
}

impl Landmark {
    /// Construct a new `Landmark` with explicit optional fields.
    #[must_use]
    pub const fn new(
        x: f64,
        y: f64,
        visibility: Option<f64>,
        presence: Option<f64>,
        z: Option<f64>,
        origin: PoseOrigin,
    ) -> Self {
        Self {
            x,
            y,
            z,
            visibility,
            presence,
            origin,
        }
    }
}

/// Validity flag, diagnostic reason, and optional view-width ratio.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityResult {
    pub valid: bool,
    pub reason: String,
    pub view_width: Option<f64>,
}

/// Producer and image-geometry metadata for a frame or sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationSource {
    pub provider: String,
    pub model_version: String,
    pub landmark_schema: String,
    pub width: i64,
    pub height: i64,
    pub model_hash: Option<String>,
    pub orientation_degrees: i64,
    pub mirrored: bool,
    pub pixel_aspect_ratio: f64,
}

/// Association state and audit provenance for a tracked person observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdentityRecord {
    pub status: IdentityState,
    pub track_namespace: Option<String>,
    pub association_score: Option<f64>,
    pub association_margin: Option<f64>,
    pub method: String,
    pub occluded: bool,
    pub gap_seconds: Option<f64>,
    pub reset_reason: Option<String>,
    pub algorithm_version: Option<String>,
    pub visually_verified: bool,
}

impl Default for IdentityRecord {
    fn default() -> Self {
        Self {
            status: IdentityState::LegacyUnknown,
            track_namespace: None,
            association_score: None,
            association_margin: None,
            method: "legacy_unverified".to_owned(),
            occluded: false,
            gap_seconds: None,
            reset_reason: None,
            algorithm_version: None,
            visually_verified: false,
        }
    }
}

/// Tracked or unassigned single-person landmark observation within a frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonObservation {
    pub track_id: Option<String>,
    pub detection_id: Option<String>,
    pub identity: IdentityRecord,
    pub pose_origin: PoseOrigin,
    pub landmarks: BTreeMap<String, Landmark>,
    pub world_landmarks: Option<BTreeMap<String, Landmark>>,
}

/// Versioned, provider-independent frame observation wire envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationEnvelope {
    pub schema_version: String,
    pub session_id: String,
    pub timestamp_ms: i64,
    pub source: ObservationSource,
    pub coordinate_system: CoordinateSystem,
    pub persons: Vec<PersonObservation>,
    pub unassigned_detections: Vec<PersonObservation>,
    pub calibration_ref: Option<String>,
    pub metadata: Map<String, Value>,
}

/// Declared landmark topology and coordinate capabilities of a pose producer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderCapabilities {
    pub provider: String,
    pub model_version: String,
    pub landmark_schema: String,
    pub supported_landmarks: Vec<String>,
    pub coordinate_systems: Vec<CoordinateSystem>,
    pub supports_world_landmarks: bool,
    pub supports_multi_person: bool,
}

/// Host-supplied authoritative track label assignment at a specific timestamp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManualAnchor {
    pub timestamp_ms: i64,
    pub track_id: String,
    pub label: String,
    pub anchor_id: Option<String>,
    pub source: String,
}

/// Ordered sequence of portable frame envelopes with policy and manual anchors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationSequence {
    pub schema_version: String,
    pub session_id: String,
    pub source: ObservationSource,
    pub observations: Vec<ObservationEnvelope>,
    pub tracking_policy: ExternalTrackIdPolicy,
    pub capabilities: Option<ProviderCapabilities>,
    pub anchors: Vec<ManualAnchor>,
}

/// Legacy continuous-seconds frame observation container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameObservation {
    pub timestamp: f64,
    pub width: i64,
    pub height: i64,
    pub poses: Vec<BTreeMap<String, Landmark>>,
    #[serde(default)]
    pub world_poses: Vec<BTreeMap<String, Landmark>>,
    #[serde(default)]
    pub pose_origins: Vec<PoseOrigin>,
}

impl FrameObservation {
    /// Return explicit pose origin at `index`, or infer from landmarks if omitted.
    #[must_use]
    pub fn pose_origin_at(&self, index: usize) -> PoseOrigin {
        if let Some(&origin) = self.pose_origins.get(index) {
            return origin;
        }
        if let Some(pose) = self.poses.get(index) {
            let origins: Vec<Option<&str>> =
                pose.values().map(|lm| Some(lm.origin.as_str())).collect();
            return infer_pose_origin(&origins, PoseOrigin::Detected);
        }
        PoseOrigin::Detected
    }
}

/// Options for adapting a legacy [`FrameObservation`] into an [`ObservationEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameToEnvelopeOptions {
    pub session_id: String,
    pub provider: String,
    pub model_version: String,
    pub landmark_schema: String,
    pub model_hash: Option<String>,
    pub coordinate_system: CoordinateSystem,
    pub calibration_ref: Option<String>,
}

impl Default for FrameToEnvelopeOptions {
    fn default() -> Self {
        Self {
            session_id: "legacy".to_owned(),
            provider: "legacy".to_owned(),
            model_version: "unknown".to_owned(),
            landmark_schema: "compat_19".to_owned(),
            model_hash: None,
            coordinate_system: CoordinateSystem::ImageNormalized,
            calibration_ref: None,
        }
    }
}

/// Exact `2^63` in IEEE-754 `f64`. Any scaled millisecond value `>=` this constant
/// cannot fit in signed 64-bit `i64` without saturating on `as i64`.
const MAX_EXCLUSIVE_TIMESTAMP_MS_F64: f64 = 9_223_372_036_854_775_808.0;

/// Convert non-negative finite seconds into integer milliseconds using IEEE-754
/// round-ties-to-even (matching Python `round(seconds * 1000.0)`).
pub fn seconds_to_timestamp_ms(seconds: f64) -> Result<i64, CoreError> {
    if !seconds.is_finite() {
        return Err(CoreError::ContractValidation(format!(
            "timestamp_seconds must be finite (got {seconds})"
        )));
    }
    if seconds < 0.0 {
        return Err(CoreError::ContractValidation(
            "timestamp_seconds must be >= 0.0".to_owned(),
        ));
    }
    let scaled = seconds * 1000.0;
    if !scaled.is_finite() || scaled >= MAX_EXCLUSIVE_TIMESTAMP_MS_F64 {
        return Err(CoreError::ContractValidation(
            "timestamp_seconds exceeds supported millisecond range".to_owned(),
        ));
    }
    let rounded = scaled.round_ties_even();
    if !rounded.is_finite() || rounded >= MAX_EXCLUSIVE_TIMESTAMP_MS_F64 {
        return Err(CoreError::ContractValidation(
            "timestamp_seconds exceeds supported millisecond range".to_owned(),
        ));
    }
    Ok(rounded as i64)
}

/// Convert non-negative integer milliseconds into seconds.
pub fn timestamp_ms_to_seconds(timestamp_ms: i64) -> Result<f64, CoreError> {
    if timestamp_ms < 0 {
        return Err(CoreError::ContractValidation(
            "timestamp_ms must be >= 0".to_owned(),
        ));
    }
    Ok((timestamp_ms as f64) / 1000.0)
}

fn cverr(msg: impl Into<String>) -> CoreError {
    CoreError::ContractValidation(msg.into())
}

fn require_non_empty_str<'a>(value: &'a Value, field: &str) -> Result<&'a str, CoreError> {
    match value.as_str() {
        Some(s) if !s.trim().is_empty() => Ok(s),
        _ => Err(cverr(format!("{field} must be a non-empty string"))),
    }
}

fn require_optional_non_empty_str(
    value: Option<&Value>,
    field: &str,
) -> Result<Option<String>, CoreError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(require_non_empty_str(v, field)?.to_owned())),
    }
}

fn require_bool(value: &Value, field: &str) -> Result<bool, CoreError> {
    value
        .as_bool()
        .ok_or_else(|| cverr(format!("{field} must be a boolean")))
}

fn require_int(value: &Value, field: &str, min: Option<i64>) -> Result<i64, CoreError> {
    let n = value
        .as_i64()
        .ok_or_else(|| cverr(format!("{field} must be an integer")))?;
    if let Some(m) = min {
        if n < m {
            return Err(cverr(format!("{field} must be >= {m}")));
        }
    }
    Ok(n)
}

fn require_finite_f64(
    value: &Value,
    field: &str,
    min: Option<f64>,
    max: Option<f64>,
    strictly_positive: bool,
) -> Result<f64, CoreError> {
    let num = value
        .as_f64()
        .ok_or_else(|| cverr(format!("{field} must be a finite number")))?;
    if !num.is_finite() {
        return Err(cverr(format!("{field} must be finite")));
    }
    if strictly_positive && num <= 0.0 {
        return Err(cverr(format!("{field} must be > 0")));
    }
    if let Some(m) = min {
        if num < m {
            return Err(cverr(format!("{field} must be >= {m}")));
        }
    }
    if let Some(m) = max {
        if num > m {
            return Err(cverr(format!("{field} must be <= {m}")));
        }
    }
    Ok(num)
}

fn require_optional_finite_f64(
    value: Option<&Value>,
    field: &str,
    min: Option<f64>,
    max: Option<f64>,
) -> Result<Option<f64>, CoreError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(require_finite_f64(v, field, min, max, false)?)),
    }
}

fn check_known_keys(
    obj: &Map<String, Value>,
    allowed: &[&str],
    context: &str,
    strict: bool,
) -> Result<(), CoreError> {
    if !strict {
        return Ok(());
    }
    let mut unknown: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return Err(cverr(format!(
            "Unknown field(s) in {context}: {}",
            unknown.join(", ")
        )));
    }
    Ok(())
}

fn validate_metadata_map(
    map: &Map<String, Value>,
    path: &str,
    depth: usize,
) -> Result<(), CoreError> {
    if depth > MAX_METADATA_DEPTH {
        return Err(cverr(format!(
            "{path} exceeds maximum nesting depth ({MAX_METADATA_DEPTH})"
        )));
    }
    for (k, v) in map {
        validate_metadata_value(v, &format!("{path}.{k}"), depth + 1)?;
    }
    Ok(())
}

fn validate_metadata_value(value: &Value, path: &str, depth: usize) -> Result<(), CoreError> {
    if depth > MAX_METADATA_DEPTH {
        return Err(cverr(format!(
            "{path} exceeds maximum nesting depth ({MAX_METADATA_DEPTH})"
        )));
    }
    match value {
        Value::Null | Value::Bool(_) | Value::String(_) => Ok(()),
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(cverr(format!("{path} must not contain non-finite float")));
                }
            }
            Ok(())
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                validate_metadata_value(item, &format!("{path}[{i}]"), depth + 1)?;
            }
            Ok(())
        }
        Value::Object(map) => validate_metadata_map(map, path, depth),
    }
}

fn parse_landmark_value(value: &Value, path: &str, strict: bool) -> Result<Landmark, CoreError> {
    let obj = value
        .as_object()
        .ok_or_else(|| cverr(format!("{path} must be an object/mapping")))?;
    check_known_keys(obj, LANDMARK_KEYS, path, strict)?;
    let x_val = obj
        .get("x")
        .ok_or_else(|| cverr(format!("{path} must contain 'x' and 'y'")))?;
    let y_val = obj
        .get("y")
        .ok_or_else(|| cverr(format!("{path} must contain 'x' and 'y'")))?;
    let x = require_finite_f64(x_val, &format!("{path}.x"), None, None, false)?;
    let y = require_finite_f64(y_val, &format!("{path}.y"), None, None, false)?;
    let z = require_optional_finite_f64(obj.get("z"), &format!("{path}.z"), None, None)?;
    let visibility = require_optional_finite_f64(
        obj.get("visibility"),
        &format!("{path}.visibility"),
        Some(0.0),
        Some(1.0),
    )?;
    let presence = require_optional_finite_f64(
        obj.get("presence"),
        &format!("{path}.presence"),
        Some(0.0),
        Some(1.0),
    )?;
    let origin = match obj.get("origin") {
        None => PoseOrigin::Detected,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| cverr(format!("{path}.origin unsupported: {v}")))?;
            PoseOrigin::parse(s)
                .ok_or_else(|| cverr(format!("{path}.origin unsupported: {s:?}")))?
        }
    };
    Ok(Landmark {
        x,
        y,
        z,
        visibility,
        presence,
        origin,
    })
}

fn parse_landmark_map(
    value: &Value,
    path: &str,
    strict: bool,
) -> Result<BTreeMap<String, Landmark>, CoreError> {
    let obj = value
        .as_object()
        .ok_or_else(|| cverr(format!("{path} must be an object/mapping")))?;
    let mut out = BTreeMap::new();
    for (name, lm_val) in obj {
        if name.trim().is_empty() {
            return Err(cverr(format!("{path} landmark name must be non-empty")));
        }
        let lm = parse_landmark_value(lm_val, &format!("{path}.{name}"), strict)?;
        out.insert(name.clone(), lm);
    }
    Ok(out)
}

fn parse_source_value(value: &Value, strict: bool) -> Result<ObservationSource, CoreError> {
    let obj = value
        .as_object()
        .ok_or_else(|| cverr("source must be an object/mapping"))?;
    check_known_keys(obj, SOURCE_KEYS, "source", strict)?;
    for req in [
        "provider",
        "model_version",
        "landmark_schema",
        "width",
        "height",
    ] {
        if !obj.contains_key(req) {
            return Err(cverr(format!("source.{req} is required")));
        }
    }
    let provider = require_non_empty_str(&obj["provider"], "source.provider")?.to_owned();
    let model_version =
        require_non_empty_str(&obj["model_version"], "source.model_version")?.to_owned();
    let landmark_schema =
        require_non_empty_str(&obj["landmark_schema"], "source.landmark_schema")?.to_owned();
    let width = require_int(&obj["width"], "source.width", Some(1))?;
    let height = require_int(&obj["height"], "source.height", Some(1))?;
    let model_hash = require_optional_non_empty_str(obj.get("model_hash"), "source.model_hash")?;
    let orientation_degrees = match obj.get("orientation_degrees") {
        None => 0,
        Some(v) => require_int(v, "source.orientation_degrees", None)?,
    };
    if !matches!(orientation_degrees, 0 | 90 | 180 | 270) {
        return Err(cverr(
            "source.orientation_degrees must be one of 0, 90, 180, 270",
        ));
    }
    let mirrored = match obj.get("mirrored") {
        None => false,
        Some(v) => require_bool(v, "source.mirrored")?,
    };
    let pixel_aspect_ratio = match obj.get("pixel_aspect_ratio") {
        None => 1.0,
        Some(v) => require_finite_f64(v, "source.pixel_aspect_ratio", None, None, true)?,
    };
    Ok(ObservationSource {
        provider,
        model_version,
        landmark_schema,
        width,
        height,
        model_hash,
        orientation_degrees,
        mirrored,
        pixel_aspect_ratio,
    })
}

fn parse_identity_value(
    value: Option<&Value>,
    path: &str,
    strict: bool,
) -> Result<IdentityRecord, CoreError> {
    let Some(val) = value else {
        return Ok(IdentityRecord::default());
    };
    if val.is_null() {
        return Ok(IdentityRecord::default());
    }
    let obj = val
        .as_object()
        .ok_or_else(|| cverr(format!("{path} must be an object/mapping")))?;
    check_known_keys(obj, IDENTITY_KEYS, path, strict)?;
    let status = match obj.get("status") {
        None => IdentityState::LegacyUnknown,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| cverr(format!("{path}.status unsupported: {v}")))?;
            IdentityState::parse(s)
                .ok_or_else(|| cverr(format!("{path}.status unsupported: {s:?}")))?
        }
    };
    let track_namespace = require_optional_non_empty_str(
        obj.get("track_namespace"),
        &format!("{path}.track_namespace"),
    )?;
    let association_score = require_optional_finite_f64(
        obj.get("association_score"),
        &format!("{path}.association_score"),
        None,
        None,
    )?;
    let association_margin = require_optional_finite_f64(
        obj.get("association_margin"),
        &format!("{path}.association_margin"),
        None,
        None,
    )?;
    let method = match obj.get("method") {
        None => "legacy_unverified".to_owned(),
        Some(v) => require_non_empty_str(v, &format!("{path}.method"))?.to_owned(),
    };
    let occluded = match obj.get("occluded") {
        None => false,
        Some(v) => require_bool(v, &format!("{path}.occluded"))?,
    };
    let gap_seconds = require_optional_finite_f64(
        obj.get("gap_seconds"),
        &format!("{path}.gap_seconds"),
        Some(0.0),
        None,
    )?;
    let reset_reason =
        require_optional_non_empty_str(obj.get("reset_reason"), &format!("{path}.reset_reason"))?;
    let algorithm_version = require_optional_non_empty_str(
        obj.get("algorithm_version"),
        &format!("{path}.algorithm_version"),
    )?;
    let visually_verified = match obj.get("visually_verified") {
        None => false,
        Some(v) => require_bool(v, &format!("{path}.visually_verified"))?,
    };
    if visually_verified {
        if !matches!(status, IdentityState::Confirmed | IdentityState::Reacquired) {
            return Err(cverr(format!(
                "{path}.visually_verified requires status 'confirmed' or 'reacquired'"
            )));
        }
        if occluded {
            return Err(cverr(format!(
                "{path}.visually_verified cannot be True when occluded is True"
            )));
        }
        if !VISUAL_EVIDENCE_METHODS.contains(&method.as_str()) {
            return Err(cverr(format!(
                "{path}.visually_verified requires an approved visual method (got {method:?})"
            )));
        }
        if algorithm_version.is_none() || association_score.is_none() {
            return Err(cverr(format!(
                "{path}.visually_verified requires non-null algorithm_version and association_score"
            )));
        }
    }
    Ok(IdentityRecord {
        status,
        track_namespace,
        association_score,
        association_margin,
        method,
        occluded,
        gap_seconds,
        reset_reason,
        algorithm_version,
        visually_verified,
    })
}

fn parse_person_value(
    value: &Value,
    path: &str,
    strict: bool,
    allow_track_id: bool,
) -> Result<PersonObservation, CoreError> {
    let obj = value
        .as_object()
        .ok_or_else(|| cverr(format!("{path} must be an object/mapping")))?;
    check_known_keys(obj, PERSON_KEYS, path, strict)?;
    let lm_raw = obj
        .get("landmarks")
        .ok_or_else(|| cverr(format!("{path}.landmarks is required")))?;
    let landmarks = parse_landmark_map(lm_raw, &format!("{path}.landmarks"), strict)?;
    let world_landmarks = match obj.get("world_landmarks") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_landmark_map(
            v,
            &format!("{path}.world_landmarks"),
            strict,
        )?),
    };
    let track_id =
        require_optional_non_empty_str(obj.get("track_id"), &format!("{path}.track_id"))?;
    if !allow_track_id && track_id.is_some() {
        return Err(cverr(format!(
            "{path}.track_id must be None for unassigned_detections"
        )));
    }
    let detection_id =
        require_optional_non_empty_str(obj.get("detection_id"), &format!("{path}.detection_id"))?;
    let identity = parse_identity_value(obj.get("identity"), &format!("{path}.identity"), strict)?;
    if track_id.is_some() && identity.track_namespace.is_none() {
        return Err(cverr(format!(
            "{path}.identity.track_namespace is required when track_id is non-null"
        )));
    }
    let pose_origin = match obj.get("pose_origin") {
        None => PoseOrigin::Detected,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| cverr(format!("{path}.pose_origin unsupported: {v}")))?;
            PoseOrigin::parse(s)
                .ok_or_else(|| cverr(format!("{path}.pose_origin unsupported: {s:?}")))?
        }
    };
    if identity.visually_verified {
        if track_id.is_none() {
            return Err(cverr(format!(
                "{path}.identity.visually_verified requires non-null track_id"
            )));
        }
        if !matches!(pose_origin, PoseOrigin::Detected | PoseOrigin::CropDetected) {
            return Err(cverr(format!(
                "{path}.identity.visually_verified requires observed pose_origin ('detected' or 'crop_detected')"
            )));
        }
        let has_observed_lm = landmarks
            .values()
            .any(|lm| matches!(lm.origin, PoseOrigin::Detected | PoseOrigin::CropDetected));
        if !has_observed_lm {
            return Err(cverr(format!(
                "{path}.identity.visually_verified requires at least one observed landmark"
            )));
        }
    }
    Ok(PersonObservation {
        track_id,
        detection_id,
        identity,
        pose_origin,
        landmarks,
        world_landmarks,
    })
}

fn parse_envelope_value(value: &Value, strict: bool) -> Result<ObservationEnvelope, CoreError> {
    let obj = value
        .as_object()
        .ok_or_else(|| cverr("observation must be an object/mapping"))?;
    check_known_keys(obj, ENVELOPE_KEYS, "observation", strict)?;
    for req in ["schema_version", "session_id", "timestamp_ms", "source"] {
        if !obj.contains_key(req) {
            return Err(cverr(format!("observation.{req} is required")));
        }
    }
    let schema_version =
        require_non_empty_str(&obj["schema_version"], "observation.schema_version")?.to_owned();
    if schema_version != ENVELOPE_SCHEMA_VERSION {
        return Err(cverr(format!(
            "Unsupported schema_version: {schema_version:?}"
        )));
    }
    let session_id = require_non_empty_str(&obj["session_id"], "session_id")?.to_owned();
    let timestamp_ms = require_int(&obj["timestamp_ms"], "timestamp_ms", Some(0))?;
    let source = parse_source_value(&obj["source"], strict)?;
    let coordinate_system = match obj.get("coordinate_system") {
        None => CoordinateSystem::ImageNormalized,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| cverr(format!("Unsupported coordinate_system: {v}")))?;
            CoordinateSystem::parse(s)
                .ok_or_else(|| cverr(format!("Unsupported coordinate_system: {s:?}")))?
        }
    };
    let persons_raw = match obj.get("persons") {
        None => &[][..],
        Some(v) => v
            .as_array()
            .ok_or_else(|| cverr("observation.persons must be a list"))?
            .as_slice(),
    };
    let unassigned_raw = match obj.get("unassigned_detections") {
        None => &[][..],
        Some(v) => v
            .as_array()
            .ok_or_else(|| cverr("observation.unassigned_detections must be a list"))?
            .as_slice(),
    };
    let calibration_ref =
        require_optional_non_empty_str(obj.get("calibration_ref"), "calibration_ref")?;
    let metadata = match obj.get("metadata") {
        None => Map::new(),
        Some(v) => {
            let m = v
                .as_object()
                .ok_or_else(|| cverr("observation.metadata must be an object/mapping"))?;
            validate_metadata_value(v, "metadata", 0)?;
            m.clone()
        }
    };

    let mut seen_track_ids = HashSet::new();
    let mut persons = Vec::with_capacity(persons_raw.len());
    for (idx, p) in persons_raw.iter().enumerate() {
        let vp = parse_person_value(p, &format!("persons[{idx}]"), strict, true)?;
        if let Some(ref tid) = vp.track_id {
            if !seen_track_ids.insert(tid.clone()) {
                return Err(cverr(format!("Duplicate track_id in frame: {tid:?}")));
            }
        }
        persons.push(vp);
    }

    let mut unassigned_detections = Vec::with_capacity(unassigned_raw.len());
    for (idx, d) in unassigned_raw.iter().enumerate() {
        unassigned_detections.push(parse_person_value(
            d,
            &format!("unassigned_detections[{idx}]"),
            strict,
            false,
        )?);
    }

    Ok(ObservationEnvelope {
        schema_version,
        session_id,
        timestamp_ms,
        source,
        coordinate_system,
        persons,
        unassigned_detections,
        calibration_ref,
        metadata,
    })
}

fn parse_capabilities_value(
    value: &Value,
    strict: bool,
) -> Result<ProviderCapabilities, CoreError> {
    let obj = value
        .as_object()
        .ok_or_else(|| cverr("capabilities must be an object/mapping"))?;
    check_known_keys(obj, CAPABILITY_KEYS, "capabilities", strict)?;
    for req in [
        "provider",
        "model_version",
        "landmark_schema",
        "supported_landmarks",
    ] {
        if !obj.contains_key(req) {
            return Err(cverr(format!("capabilities.{req} is required")));
        }
    }
    let provider =
        require_non_empty_str(&obj["provider"], "ProviderCapabilities.provider")?.to_owned();
    let model_version =
        require_non_empty_str(&obj["model_version"], "ProviderCapabilities.model_version")?
            .to_owned();
    let landmark_schema = require_non_empty_str(
        &obj["landmark_schema"],
        "ProviderCapabilities.landmark_schema",
    )?
    .to_owned();
    let lm_arr = obj["supported_landmarks"]
        .as_array()
        .ok_or_else(|| cverr("capabilities.supported_landmarks must be a list"))?;
    if lm_arr.is_empty() {
        return Err(cverr(
            "ProviderCapabilities.supported_landmarks must be non-empty strings",
        ));
    }
    let mut supported_landmarks = Vec::with_capacity(lm_arr.len());
    for item in lm_arr {
        supported_landmarks.push(
            require_non_empty_str(item, "ProviderCapabilities.supported_landmarks")?.to_owned(),
        );
    }
    let coords_raw = match obj.get("coordinate_systems") {
        None => vec![CoordinateSystem::ImageNormalized],
        Some(v) => {
            let arr = v
                .as_array()
                .ok_or_else(|| cverr("capabilities.coordinate_systems must be a list"))?;
            if arr.is_empty() {
                return Err(cverr(
                    "ProviderCapabilities.coordinate_systems contains unsupported value",
                ));
            }
            let mut cs = Vec::with_capacity(arr.len());
            for c in arr {
                let s = c.as_str().ok_or_else(|| {
                    cverr("ProviderCapabilities.coordinate_systems contains unsupported value")
                })?;
                cs.push(CoordinateSystem::parse(s).ok_or_else(|| {
                    cverr("ProviderCapabilities.coordinate_systems contains unsupported value")
                })?);
            }
            cs
        }
    };
    let supports_world_landmarks = match obj.get("supports_world_landmarks") {
        None => false,
        Some(v) => require_bool(v, "ProviderCapabilities.supports_world_landmarks")?,
    };
    let supports_multi_person = match obj.get("supports_multi_person") {
        None => true,
        Some(v) => require_bool(v, "ProviderCapabilities.supports_multi_person")?,
    };
    Ok(ProviderCapabilities {
        provider,
        model_version,
        landmark_schema,
        supported_landmarks,
        coordinate_systems: coords_raw,
        supports_world_landmarks,
        supports_multi_person,
    })
}

fn parse_anchor_value(value: &Value, idx: usize, strict: bool) -> Result<ManualAnchor, CoreError> {
    let path = format!("anchors[{idx}]");
    let obj = value
        .as_object()
        .ok_or_else(|| cverr(format!("{path} must be an object/mapping")))?;
    check_known_keys(obj, ANCHOR_KEYS, &path, strict)?;
    for req in ["timestamp_ms", "track_id", "label"] {
        if !obj.contains_key(req) {
            return Err(cverr(format!("{path}.{req} is required")));
        }
    }
    let timestamp_ms = require_int(
        &obj["timestamp_ms"],
        &format!("{path}.timestamp_ms"),
        Some(0),
    )?;
    let track_id = require_non_empty_str(&obj["track_id"], &format!("{path}.track_id"))?.to_owned();
    let label = require_non_empty_str(&obj["label"], &format!("{path}.label"))?.to_owned();
    let anchor_id =
        require_optional_non_empty_str(obj.get("anchor_id"), &format!("{path}.anchor_id"))?;
    let source = match obj.get("source") {
        None => "user".to_owned(),
        Some(v) => require_non_empty_str(v, &format!("{path}.source"))?.to_owned(),
    };
    Ok(ManualAnchor {
        timestamp_ms,
        track_id,
        label,
        anchor_id,
        source,
    })
}

fn map_json_parse_err(payload: &str, err: &serde_json::Error, label: &str) -> CoreError {
    if err.is_syntax() {
        let line_idx = err.line().saturating_sub(1);
        let col_idx = err.column().saturating_sub(1);
        if let Some(line_str) = payload.lines().nth(line_idx) {
            if let Some(tail) = line_str.get(col_idx..) {
                let trimmed = tail.trim_start();
                for token in ["NaN", "Infinity", "-Infinity"] {
                    if trimmed.starts_with(token) {
                        return cverr(format!(
                            "Non-standard JSON numeric constant {token:?} is forbidden"
                        ));
                    }
                }
            }
        }
    }
    cverr(format!("Invalid {label} JSON: {err}"))
}

/// Parse and strictly/leniently validate a JSON string into an [`ObservationEnvelope`].
pub fn parse_observation_json(
    payload: &str,
    strict: bool,
) -> Result<ObservationEnvelope, CoreError> {
    if payload.len() > MAX_JSON_BYTES {
        return Err(cverr(format!(
            "Observation JSON exceeds maximum size ({MAX_JSON_BYTES} bytes)"
        )));
    }
    let parsed: Value = serde_json::from_str(payload)
        .map_err(|e| map_json_parse_err(payload, &e, "observation"))?;
    parse_envelope_value(&parsed, strict)
}

fn check_non_empty_str(s: &str, field: &str) -> Result<(), CoreError> {
    if s.trim().is_empty() {
        return Err(cverr(format!("{field} must be a non-empty string")));
    }
    Ok(())
}

fn check_optional_non_empty_str(s: Option<&str>, field: &str) -> Result<(), CoreError> {
    if let Some(v) = s {
        check_non_empty_str(v, field)?;
    }
    Ok(())
}

fn check_finite_f64(
    num: f64,
    field: &str,
    min: Option<f64>,
    max: Option<f64>,
    strictly_positive: bool,
) -> Result<(), CoreError> {
    if !num.is_finite() {
        return Err(cverr(format!("{field} must be finite")));
    }
    if strictly_positive && num <= 0.0 {
        return Err(cverr(format!("{field} must be > 0")));
    }
    if let Some(m) = min {
        if num < m {
            return Err(cverr(format!("{field} must be >= {m}")));
        }
    }
    if let Some(m) = max {
        if num > m {
            return Err(cverr(format!("{field} must be <= {m}")));
        }
    }
    Ok(())
}

fn validate_source_struct(source: &ObservationSource) -> Result<(), CoreError> {
    check_non_empty_str(&source.provider, "source.provider")?;
    check_non_empty_str(&source.model_version, "source.model_version")?;
    check_non_empty_str(&source.landmark_schema, "source.landmark_schema")?;
    if source.width < 1 {
        return Err(cverr("source.width must be >= 1"));
    }
    if source.height < 1 {
        return Err(cverr("source.height must be >= 1"));
    }
    check_optional_non_empty_str(source.model_hash.as_deref(), "source.model_hash")?;
    if !matches!(source.orientation_degrees, 0 | 90 | 180 | 270) {
        return Err(cverr(
            "source.orientation_degrees must be one of 0, 90, 180, 270",
        ));
    }
    check_finite_f64(
        source.pixel_aspect_ratio,
        "source.pixel_aspect_ratio",
        None,
        None,
        true,
    )?;
    Ok(())
}

fn validate_landmark_struct(lm: &Landmark, path: &str) -> Result<(), CoreError> {
    check_finite_f64(lm.x, &format!("{path}.x"), None, None, false)?;
    check_finite_f64(lm.y, &format!("{path}.y"), None, None, false)?;
    if let Some(z) = lm.z {
        check_finite_f64(z, &format!("{path}.z"), None, None, false)?;
    }
    if let Some(v) = lm.visibility {
        check_finite_f64(
            v,
            &format!("{path}.visibility"),
            Some(0.0),
            Some(1.0),
            false,
        )?;
    }
    if let Some(p) = lm.presence {
        check_finite_f64(p, &format!("{path}.presence"), Some(0.0), Some(1.0), false)?;
    }
    Ok(())
}

fn validate_landmark_map_struct(
    landmarks: &BTreeMap<String, Landmark>,
    path: &str,
) -> Result<(), CoreError> {
    for (k, lm) in landmarks {
        if k.trim().is_empty() {
            return Err(cverr(format!(
                "{path} landmark name must be a non-empty string"
            )));
        }
        validate_landmark_struct(lm, &format!("{path}.{k}"))?;
    }
    Ok(())
}

fn validate_identity_struct(id: &IdentityRecord, path: &str) -> Result<(), CoreError> {
    check_optional_non_empty_str(
        id.track_namespace.as_deref(),
        &format!("{path}.track_namespace"),
    )?;
    if let Some(score) = id.association_score {
        check_finite_f64(
            score,
            &format!("{path}.association_score"),
            None,
            None,
            false,
        )?;
    }
    if let Some(margin) = id.association_margin {
        check_finite_f64(
            margin,
            &format!("{path}.association_margin"),
            None,
            None,
            false,
        )?;
    }
    check_non_empty_str(&id.method, &format!("{path}.method"))?;
    if let Some(gap) = id.gap_seconds {
        check_finite_f64(gap, &format!("{path}.gap_seconds"), Some(0.0), None, false)?;
    }
    check_optional_non_empty_str(id.reset_reason.as_deref(), &format!("{path}.reset_reason"))?;
    check_optional_non_empty_str(
        id.algorithm_version.as_deref(),
        &format!("{path}.algorithm_version"),
    )?;
    if id.visually_verified {
        if !matches!(
            id.status,
            IdentityState::Confirmed | IdentityState::Reacquired
        ) {
            return Err(cverr(format!(
                "{path}.visually_verified requires status 'confirmed' or 'reacquired'"
            )));
        }
        if id.occluded {
            return Err(cverr(format!(
                "{path}.visually_verified cannot be True when occluded is True"
            )));
        }
        if !VISUAL_EVIDENCE_METHODS.contains(&id.method.as_str()) {
            return Err(cverr(format!(
                "{path}.visually_verified requires an approved visual method (got {:?})",
                id.method
            )));
        }
        if id.algorithm_version.is_none() || id.association_score.is_none() {
            return Err(cverr(format!(
                "{path}.visually_verified requires non-null algorithm_version and association_score"
            )));
        }
    }
    Ok(())
}

fn validate_person_struct(
    person: &PersonObservation,
    path: &str,
    allow_track_id: bool,
) -> Result<(), CoreError> {
    if !allow_track_id && person.track_id.is_some() {
        return Err(cverr(format!(
            "{path}.track_id must be None for unassigned_detections"
        )));
    }
    check_optional_non_empty_str(person.track_id.as_deref(), &format!("{path}.track_id"))?;
    check_optional_non_empty_str(
        person.detection_id.as_deref(),
        &format!("{path}.detection_id"),
    )?;
    validate_identity_struct(&person.identity, &format!("{path}.identity"))?;
    if person.track_id.is_some() && person.identity.track_namespace.is_none() {
        return Err(cverr(format!(
            "{path}.identity.track_namespace is required when track_id is non-null"
        )));
    }
    validate_landmark_map_struct(&person.landmarks, &format!("{path}.landmarks"))?;
    if let Some(ref wl) = person.world_landmarks {
        validate_landmark_map_struct(wl, &format!("{path}.world_landmarks"))?;
    }
    if person.identity.visually_verified {
        if person.track_id.is_none() {
            return Err(cverr(format!(
                "{path}.identity.visually_verified requires non-null track_id"
            )));
        }
        if !matches!(
            person.pose_origin,
            PoseOrigin::Detected | PoseOrigin::CropDetected
        ) {
            return Err(cverr(format!(
                "{path}.identity.visually_verified requires observed pose_origin ('detected' or 'crop_detected')"
            )));
        }
        let has_observed_lm = person
            .landmarks
            .values()
            .any(|lm| matches!(lm.origin, PoseOrigin::Detected | PoseOrigin::CropDetected));
        if !has_observed_lm {
            return Err(cverr(format!(
                "{path}.identity.visually_verified requires at least one observed landmark"
            )));
        }
    }
    Ok(())
}

/// Validate all contract invariants and float finiteness on an [`ObservationEnvelope`].
pub fn validate_observation_envelope(env: &ObservationEnvelope) -> Result<(), CoreError> {
    check_non_empty_str(&env.schema_version, "observation.schema_version")?;
    if env.schema_version != ENVELOPE_SCHEMA_VERSION {
        return Err(cverr(format!(
            "Unsupported schema_version: {:?}",
            env.schema_version
        )));
    }
    check_non_empty_str(&env.session_id, "session_id")?;
    if env.timestamp_ms < 0 {
        return Err(cverr("timestamp_ms must be >= 0"));
    }
    validate_source_struct(&env.source)?;
    let mut seen_track_ids = HashSet::new();
    for (idx, p) in env.persons.iter().enumerate() {
        validate_person_struct(p, &format!("persons[{idx}]"), true)?;
        if let Some(ref tid) = p.track_id {
            if !seen_track_ids.insert(tid.clone()) {
                return Err(cverr(format!("Duplicate track_id in frame: {tid:?}")));
            }
        }
    }
    for (idx, d) in env.unassigned_detections.iter().enumerate() {
        validate_person_struct(d, &format!("unassigned_detections[{idx}]"), false)?;
    }
    check_optional_non_empty_str(env.calibration_ref.as_deref(), "calibration_ref")?;
    validate_metadata_map(&env.metadata, "metadata", 0)?;
    Ok(())
}

/// Validate all contract invariants and float finiteness on an [`ObservationSequence`].
pub fn validate_observation_sequence(seq: &ObservationSequence) -> Result<(), CoreError> {
    check_non_empty_str(&seq.schema_version, "sequence.schema_version")?;
    if seq.schema_version != ENVELOPE_SCHEMA_VERSION {
        return Err(cverr(format!(
            "Unsupported schema_version: {:?}",
            seq.schema_version
        )));
    }
    check_non_empty_str(&seq.session_id, "session_id")?;
    validate_source_struct(&seq.source)?;
    if let Some(ref cap) = seq.capabilities {
        check_non_empty_str(&cap.provider, "ProviderCapabilities.provider")?;
        check_non_empty_str(&cap.model_version, "ProviderCapabilities.model_version")?;
        check_non_empty_str(&cap.landmark_schema, "ProviderCapabilities.landmark_schema")?;
        if cap.supported_landmarks.is_empty() {
            return Err(cverr(
                "ProviderCapabilities.supported_landmarks must be non-empty strings",
            ));
        }
        for lm in &cap.supported_landmarks {
            check_non_empty_str(lm, "ProviderCapabilities.supported_landmarks")?;
        }
        if cap.coordinate_systems.is_empty() {
            return Err(cverr(
                "ProviderCapabilities.coordinate_systems contains unsupported value",
            ));
        }
    }
    let mut prev_ts: Option<i64> = None;
    for (idx, obs) in seq.observations.iter().enumerate() {
        validate_observation_envelope(obs)?;
        if obs.session_id != seq.session_id {
            return Err(cverr(format!(
                "observations[{idx}].session_id ({:?}) != {:?}",
                obs.session_id, seq.session_id
            )));
        }
        if let Some(prev) = prev_ts {
            if obs.timestamp_ms < prev {
                return Err(cverr(format!(
                    "Non-monotonic timestamps in sequence at index {idx}: {} < {prev}",
                    obs.timestamp_ms
                )));
            }
        }
        prev_ts = Some(obs.timestamp_ms);
    }
    let mut track_to_label: HashMap<(i64, String), String> = HashMap::new();
    let mut label_to_track: HashMap<(i64, String), String> = HashMap::new();
    for (idx, va) in seq.anchors.iter().enumerate() {
        let path = format!("anchors[{idx}]");
        if va.timestamp_ms < 0 {
            return Err(cverr(format!("{path}.timestamp_ms must be >= 0")));
        }
        check_non_empty_str(&va.track_id, &format!("{path}.track_id"))?;
        check_non_empty_str(&va.label, &format!("{path}.label"))?;
        check_optional_non_empty_str(va.anchor_id.as_deref(), &format!("{path}.anchor_id"))?;
        check_non_empty_str(&va.source, &format!("{path}.source"))?;
        let tk_key = (va.timestamp_ms, va.track_id.clone());
        let lb_key = (va.timestamp_ms, va.label.clone());
        if let Some(existing) = track_to_label.get(&tk_key) {
            if existing != &va.label {
                return Err(cverr(format!(
                    "Contradictory anchor for track_id={:?} at {}ms",
                    va.track_id, va.timestamp_ms
                )));
            }
        }
        if let Some(existing) = label_to_track.get(&lb_key) {
            if existing != &va.track_id {
                return Err(cverr(format!(
                    "Contradictory anchor for label={:?} at {}ms",
                    va.label, va.timestamp_ms
                )));
            }
        }
        track_to_label.insert(tk_key, va.label.clone());
        label_to_track.insert(lb_key, va.track_id.clone());
    }
    Ok(())
}

/// Serialize a validated [`ObservationEnvelope`] to strict finite JSON.
pub fn serialize_observation_json(env: &ObservationEnvelope) -> Result<String, CoreError> {
    validate_observation_envelope(env)?;
    serde_json::to_string(env).map_err(|e| cverr(format!("Failed to serialize observation: {e}")))
}

/// Parse and strictly/leniently validate a JSON string into an [`ObservationSequence`].
pub fn parse_sequence_json(payload: &str, strict: bool) -> Result<ObservationSequence, CoreError> {
    if payload.len() > MAX_JSON_BYTES {
        return Err(cverr(format!(
            "Sequence JSON exceeds maximum size ({MAX_JSON_BYTES} bytes)"
        )));
    }
    let parsed: Value =
        serde_json::from_str(payload).map_err(|e| map_json_parse_err(payload, &e, "sequence"))?;
    let obj = parsed
        .as_object()
        .ok_or_else(|| cverr("sequence must be an object/mapping"))?;
    check_known_keys(obj, SEQUENCE_KEYS, "sequence", strict)?;
    for req in ["schema_version", "session_id", "source", "observations"] {
        if !obj.contains_key(req) {
            return Err(cverr(format!("sequence.{req} is required")));
        }
    }
    let schema_version =
        require_non_empty_str(&obj["schema_version"], "sequence.schema_version")?.to_owned();
    if schema_version != ENVELOPE_SCHEMA_VERSION {
        return Err(cverr(format!(
            "Unsupported schema_version: {schema_version:?}"
        )));
    }
    let session_id = require_non_empty_str(&obj["session_id"], "session_id")?.to_owned();
    let source = parse_source_value(&obj["source"], strict)?;
    let obs_arr = obj["observations"]
        .as_array()
        .ok_or_else(|| cverr("sequence.observations must be a list"))?;
    let tracking_policy = match obj.get("tracking_policy") {
        None => ExternalTrackIdPolicy::ValidateAndPreserve,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| cverr(format!("Unsupported tracking_policy: {v}")))?;
            ExternalTrackIdPolicy::parse(s)
                .ok_or_else(|| cverr(format!("Unsupported tracking_policy: {s:?}")))?
        }
    };
    let capabilities = match obj.get("capabilities") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_capabilities_value(v, strict)?),
    };
    let anchors_raw = match obj.get("anchors") {
        None => &[][..],
        Some(v) => v
            .as_array()
            .ok_or_else(|| cverr("sequence.anchors must be a list"))?
            .as_slice(),
    };

    let mut observations = Vec::with_capacity(obs_arr.len());
    let mut prev_ts: Option<i64> = None;
    for (idx, item) in obs_arr.iter().enumerate() {
        let vobs = parse_envelope_value(item, strict)?;
        if vobs.session_id != session_id {
            return Err(cverr(format!(
                "observations[{idx}].session_id ({:?}) != {:?}",
                vobs.session_id, session_id
            )));
        }
        if let Some(prev) = prev_ts {
            if vobs.timestamp_ms < prev {
                return Err(cverr(format!(
                    "Non-monotonic timestamps in sequence at index {idx}: {} < {prev}",
                    vobs.timestamp_ms
                )));
            }
        }
        prev_ts = Some(vobs.timestamp_ms);
        observations.push(vobs);
    }

    let mut anchors = Vec::with_capacity(anchors_raw.len());
    let mut track_to_label: HashMap<(i64, String), String> = HashMap::new();
    let mut label_to_track: HashMap<(i64, String), String> = HashMap::new();
    for (idx, a) in anchors_raw.iter().enumerate() {
        let va = parse_anchor_value(a, idx, strict)?;
        let tk_key = (va.timestamp_ms, va.track_id.clone());
        let lb_key = (va.timestamp_ms, va.label.clone());
        if let Some(existing) = track_to_label.get(&tk_key) {
            if existing != &va.label {
                return Err(cverr(format!(
                    "Contradictory anchor for track_id={:?} at {}ms",
                    va.track_id, va.timestamp_ms
                )));
            }
        }
        if let Some(existing) = label_to_track.get(&lb_key) {
            if existing != &va.track_id {
                return Err(cverr(format!(
                    "Contradictory anchor for label={:?} at {}ms",
                    va.label, va.timestamp_ms
                )));
            }
        }
        track_to_label.insert(tk_key, va.label.clone());
        label_to_track.insert(lb_key, va.track_id.clone());
        anchors.push(va);
    }

    Ok(ObservationSequence {
        schema_version,
        session_id,
        source,
        observations,
        tracking_policy,
        capabilities,
        anchors,
    })
}

/// Serialize a validated [`ObservationSequence`] to strict finite JSON.
pub fn serialize_sequence_json(seq: &ObservationSequence) -> Result<String, CoreError> {
    validate_observation_sequence(seq)?;
    serde_json::to_string(seq).map_err(|e| cverr(format!("Failed to serialize sequence: {e}")))
}

/// Adapt a legacy [`FrameObservation`] into a validated [`ObservationEnvelope`].
pub fn frame_observation_to_envelope(
    obs: &FrameObservation,
    opts: &FrameToEnvelopeOptions,
) -> Result<ObservationEnvelope, CoreError> {
    if opts.coordinate_system != CoordinateSystem::ImageNormalized {
        return Err(cverr(
            "frame_observation_to_envelope only supports coordinate_system='image_normalized'",
        ));
    }
    let timestamp_ms = seconds_to_timestamp_ms(obs.timestamp)?;
    let mut persons = Vec::with_capacity(obs.poses.len());
    let mut inferred_indices: Vec<Value> = Vec::new();
    for (idx, pose) in obs.poses.iter().enumerate() {
        if idx >= obs.pose_origins.len() {
            inferred_indices.push(Value::from(idx as u64));
        }
        let world_landmarks = obs
            .world_poses
            .get(idx)
            .filter(|wp| !wp.is_empty())
            .cloned();
        persons.push(PersonObservation {
            track_id: None,
            detection_id: Some(format!("det-{idx}")),
            identity: IdentityRecord::default(),
            pose_origin: obs.pose_origin_at(idx),
            landmarks: pose.clone(),
            world_landmarks,
        });
    }
    let mut metadata = Map::new();
    if !inferred_indices.is_empty() {
        metadata.insert(
            "inferred_pose_origin_indices".to_owned(),
            Value::Array(inferred_indices),
        );
    }
    let env = ObservationEnvelope {
        schema_version: ENVELOPE_SCHEMA_VERSION.to_owned(),
        session_id: opts.session_id.clone(),
        timestamp_ms,
        source: ObservationSource {
            provider: opts.provider.clone(),
            model_version: opts.model_version.clone(),
            landmark_schema: opts.landmark_schema.clone(),
            width: obs.width,
            height: obs.height,
            model_hash: opts.model_hash.clone(),
            orientation_degrees: 0,
            mirrored: false,
            pixel_aspect_ratio: 1.0,
        },
        coordinate_system: opts.coordinate_system,
        persons,
        unassigned_detections: Vec::new(),
        calibration_ref: opts.calibration_ref.clone(),
        metadata,
    };
    validate_observation_envelope(&env)?;
    Ok(env)
}

/// Convert a validated image-space [`ObservationEnvelope`] into a legacy [`FrameObservation`].
pub fn envelope_to_frame_observation(
    env: &ObservationEnvelope,
) -> Result<FrameObservation, CoreError> {
    validate_observation_envelope(env)?;
    if env.coordinate_system == CoordinateSystem::WorldPersonLocal {
        return Err(cverr(
            "coordinate_system 'world_person_local' cannot be converted to FrameObservation",
        ));
    }
    if env.source.orientation_degrees != 0 || env.source.mirrored {
        return Err(cverr(
            "Legacy FrameObservation requires orientation_degrees=0 and mirrored=False",
        ));
    }
    if (env.source.pixel_aspect_ratio - 1.0).abs() > 1e-9 {
        return Err(cverr(
            "Legacy FrameObservation conversion requires pixel_aspect_ratio == 1.0",
        ));
    }

    let w = env.source.width as f64;
    let h = env.source.height as f64;
    let poses: Vec<BTreeMap<String, Landmark>> =
        if env.coordinate_system == CoordinateSystem::ImagePixels {
            env.persons
                .iter()
                .map(|p| {
                    p.landmarks
                        .iter()
                        .map(|(k, lm)| {
                            (
                                k.clone(),
                                Landmark {
                                    x: lm.x / w,
                                    y: lm.y / h,
                                    ..*lm
                                },
                            )
                        })
                        .collect()
                })
                .collect()
        } else {
            env.persons.iter().map(|p| p.landmarks.clone()).collect()
        };

    let inferred_indices: Vec<usize> = env
        .metadata
        .get("inferred_pose_origin_indices")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().and_then(|u| usize::try_from(u).ok()))
                .filter(|&i| i < env.persons.len())
                .collect()
        })
        .unwrap_or_default();

    let pose_origins: Vec<PoseOrigin> = if !inferred_indices.is_empty() {
        let inferred_set: HashSet<usize> = inferred_indices.into_iter().collect();
        let first_inferred = *inferred_set.iter().min().unwrap_or(&0);
        let expected_suffix: HashSet<usize> = (first_inferred..env.persons.len()).collect();
        if inferred_set != expected_suffix {
            return Err(cverr(
                "Cannot convert sparse inferred_pose_origin_indices to FrameObservation without dropping authoritative pose_origin",
            ));
        }
        env.persons[..first_inferred]
            .iter()
            .map(|p| p.pose_origin)
            .collect()
    } else {
        env.persons.iter().map(|p| p.pose_origin).collect()
    };

    let has_world = env.persons.iter().any(|p| p.world_landmarks.is_some());
    let world_poses: Vec<BTreeMap<String, Landmark>> = if has_world {
        env.persons
            .iter()
            .map(|p| p.world_landmarks.clone().unwrap_or_default())
            .collect()
    } else {
        Vec::new()
    };

    Ok(FrameObservation {
        timestamp: timestamp_ms_to_seconds(env.timestamp_ms)?,
        width: env.source.width,
        height: env.source.height,
        poses,
        world_poses,
        pose_origins,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_pose_origin_priority_and_normalization() {
        assert_eq!(
            normalize_pose_origin(Some("crop_detected"), PoseOrigin::Detected),
            PoseOrigin::CropDetected
        );
        assert_eq!(
            normalize_pose_origin(Some("unknown"), PoseOrigin::Propagated),
            PoseOrigin::Propagated
        );
        assert_eq!(
            infer_pose_origin(
                &[Some("detected"), Some("propagated")],
                PoseOrigin::Detected
            ),
            PoseOrigin::Propagated
        );
        assert_eq!(
            infer_pose_origin(&[Some("display_interpolated")], PoseOrigin::Detected),
            PoseOrigin::DisplayInterpolated
        );
    }

    #[test]
    fn timestamp_helpers_use_round_ties_even() {
        assert_eq!(seconds_to_timestamp_ms(0.0005).unwrap(), 0);
        assert_eq!(seconds_to_timestamp_ms(0.0015).unwrap(), 2);
        assert_eq!(seconds_to_timestamp_ms(1.53).unwrap(), 1530);
        assert!(seconds_to_timestamp_ms(-0.1).is_err());
        assert!(seconds_to_timestamp_ms(f64::NAN).is_err());
        assert_eq!(timestamp_ms_to_seconds(1530).unwrap(), 1.53);
        assert!(timestamp_ms_to_seconds(-1).is_err());
        // Exact 2^63 ms must be rejected instead of saturating via `as i64`.
        assert!(seconds_to_timestamp_ms(9_223_372_036_854_775_808.0 / 1000.0).is_err());
    }

    #[test]
    fn serialize_rejects_non_finite_structs() {
        let mut landmarks = BTreeMap::new();
        landmarks.insert(
            "nose".to_owned(),
            Landmark::new(
                f64::NAN,
                0.5,
                Some(0.9),
                Some(0.9),
                None,
                PoseOrigin::Detected,
            ),
        );
        let env = ObservationEnvelope {
            schema_version: ENVELOPE_SCHEMA_VERSION.to_owned(),
            session_id: "s1".to_owned(),
            timestamp_ms: 0,
            source: ObservationSource {
                provider: "mediapipe".to_owned(),
                model_version: "v1".to_owned(),
                landmark_schema: "compat_19".to_owned(),
                width: 640,
                height: 480,
                model_hash: None,
                orientation_degrees: 0,
                mirrored: false,
                pixel_aspect_ratio: 1.0,
            },
            coordinate_system: CoordinateSystem::ImageNormalized,
            persons: vec![PersonObservation {
                track_id: Some("p1".to_owned()),
                detection_id: None,
                identity: IdentityRecord::default(),
                pose_origin: PoseOrigin::Detected,
                landmarks,
                world_landmarks: None,
            }],
            unassigned_detections: Vec::new(),
            calibration_ref: None,
            metadata: Map::new(),
        };
        assert!(serialize_observation_json(&env).is_err());
        let seq = ObservationSequence {
            schema_version: ENVELOPE_SCHEMA_VERSION.to_owned(),
            session_id: "s1".to_owned(),
            source: env.source.clone(),
            observations: vec![env],
            tracking_policy: ExternalTrackIdPolicy::ValidateAndPreserve,
            capabilities: None,
            anchors: Vec::new(),
        };
        assert!(serialize_sequence_json(&seq).is_err());
    }

    #[test]
    fn tag_pose_origin_and_frame_to_envelope_roundtrip() {
        let mut pose = BTreeMap::new();
        pose.insert(
            "nose".to_owned(),
            Landmark::new(0.5, 0.4, Some(0.9), Some(0.9), None, PoseOrigin::Detected),
        );
        let tagged = tag_pose_origin(&pose, PoseOrigin::Propagated);
        assert_eq!(tagged["nose"].origin, PoseOrigin::Propagated);

        let frame = FrameObservation {
            timestamp: 1.25,
            width: 1280,
            height: 720,
            poses: vec![tagged],
            world_poses: Vec::new(),
            pose_origins: Vec::new(),
        };
        let env = frame_observation_to_envelope(&frame, &FrameToEnvelopeOptions::default())
            .expect("convert frame");
        assert_eq!(env.timestamp_ms, 1250);
        assert_eq!(env.persons[0].pose_origin, PoseOrigin::Propagated);
        assert_eq!(
            env.metadata.get("inferred_pose_origin_indices"),
            Some(&Value::Array(vec![Value::from(0_u64)]))
        );
        let roundtrip = envelope_to_frame_observation(&env).expect("roundtrip");
        assert!(roundtrip.pose_origins.is_empty());
        assert!((roundtrip.timestamp - 1.25).abs() <= 1e-12);
    }

    #[test]
    fn envelope_strict_vs_lenient_and_coordinate_conversion() {
        let raw = r#"{
            "schema_version": "1.0",
            "session_id": "s1",
            "timestamp_ms": 1000,
            "source": {
                "provider": "mediapipe",
                "model_version": "v1",
                "landmark_schema": "compat_19",
                "width": 640,
                "height": 480
            },
            "coordinate_system": "image_pixels",
            "persons": [{
                "landmarks": {
                    "nose": {"x": 320.0, "y": 240.0, "visibility": 0.9, "presence": 0.9}
                }
            }],
            "future_extra": 123
        }"#;
        assert!(parse_observation_json(raw, true).is_err());
        let env = parse_observation_json(raw, false).expect("lenient parse");
        let frame = envelope_to_frame_observation(&env).expect("convert pixels");
        assert!((frame.poses[0]["nose"].x - 0.5).abs() <= 1e-12);
        assert!((frame.poses[0]["nose"].y - 0.5).abs() <= 1e-12);
    }
}
