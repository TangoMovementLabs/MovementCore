//! Session-scoped 1-to-1 persistent identity tracking engine (`MC-RUST-001` Stage R3).
//!
//! Pure Rust, UI-independent, deterministic tracker with bounded history,
//! shot-cut safety, ambiguity rejection, and atomic manual anchor resolution.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::CoreError;
use crate::contracts::{
    CoordinateSystem, ENVELOPE_SCHEMA_VERSION, FrameObservation, IdentityRecord, IdentityState,
    Landmark, ObservationEnvelope, ObservationSource, PersonObservation, PoseOrigin,
    VISUAL_EVIDENCE_METHODS, infer_pose_origin, seconds_to_timestamp_ms,
    validate_observation_envelope,
};
use crate::quality::reliable;

/// Core body landmarks used for confidence scoring and duplicate-candidate suppression.
pub const CORE_LANDMARKS: &[&str] = &[
    "left_hip",
    "right_hip",
    "left_shoulder",
    "right_shoulder",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
];

fn origin_priority(origin: PoseOrigin) -> u8 {
    match origin {
        PoseOrigin::Detected => 3,
        PoseOrigin::CropDetected => 2,
        PoseOrigin::Propagated => 1,
        PoseOrigin::DisplayInterpolated => 0,
    }
}

/// Convert normalized image coordinates `(x, y)` to canonical `(X right, Y up)` pixels.
#[must_use]
pub fn canonical_xy(x: f64, y: f64, width: i64, height: i64) -> [f64; 2] {
    let w = width.saturating_sub(1).max(1) as f64;
    let h = height.saturating_sub(1).max(1) as f64;
    [x * w, -y * h]
}

fn canonical_f64_bits(value: f64) -> u64 {
    let r = round6(value);
    if r == 0.0 {
        0.0_f64.to_bits()
    } else {
        r.to_bits()
    }
}

/// Parse a JSON number or a non-finite string (`"NaN"`, `"Infinity"`, `"-Infinity"`) into `f64`.
pub(crate) fn parse_nonfinite_f64(v: &serde_json::Value) -> Result<f64, String> {
    serde_f64_nonfinite::parse_value(v)
}

mod serde_f64_nonfinite {
    use serde::Serializer;

    pub fn serialize<S: Serializer>(val: &f64, s: S) -> Result<S::Ok, S::Error> {
        if val.is_nan() {
            s.serialize_str("NaN")
        } else if *val == f64::INFINITY {
            s.serialize_str("Infinity")
        } else if *val == f64::NEG_INFINITY {
            s.serialize_str("-Infinity")
        } else {
            s.serialize_f64(*val)
        }
    }

    pub fn parse_value(v: &serde_json::Value) -> Result<f64, String> {
        match v {
            serde_json::Value::Number(n) => n
                .as_f64()
                .ok_or_else(|| format!("number out of f64 range: {n}")),
            serde_json::Value::String(s) => match s.as_str() {
                "NaN" => Ok(f64::NAN),
                "Infinity" => Ok(f64::INFINITY),
                "-Infinity" => Ok(f64::NEG_INFINITY),
                other => Err(format!("invalid non-finite float string: {other:?}")),
            },
            other => Err(format!("expected float or non-finite string, got {other}")),
        }
    }
}

mod serde_opt_f64_nonfinite {
    use serde::{Deserialize, Deserializer, Serializer, de};

    use super::serde_f64_nonfinite;

    pub fn serialize<S: Serializer>(val: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
        match val {
            None => s.serialize_none(),
            Some(v) => serde_f64_nonfinite::serialize(v, s),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        if v.is_null() {
            Ok(None)
        } else {
            serde_f64_nonfinite::parse_value(&v)
                .map(Some)
                .map_err(de::Error::custom)
        }
    }
}

mod serde_cost_map_nonfinite {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Deserializer, Serializer, de, ser::SerializeMap};

    use super::serde_f64_nonfinite;

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<String, BTreeMap<String, f64>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let mut outer = s.serialize_map(Some(map.len()))?;
        for (tid, inner_map) in map {
            let mut encoded_inner = serde_json::Map::new();
            for (cid, &cost) in inner_map {
                let val = if cost.is_nan() {
                    serde_json::Value::String("NaN".to_owned())
                } else if cost == f64::INFINITY {
                    serde_json::Value::String("Infinity".to_owned())
                } else if cost == f64::NEG_INFINITY {
                    serde_json::Value::String("-Infinity".to_owned())
                } else {
                    serde_json::Value::from(cost)
                };
                encoded_inner.insert(cid.clone(), val);
            }
            outer.serialize_entry(tid, &serde_json::Value::Object(encoded_inner))?;
        }
        outer.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<String, BTreeMap<String, f64>>, D::Error> {
        let raw: BTreeMap<String, BTreeMap<String, serde_json::Value>> = BTreeMap::deserialize(d)?;
        let mut out = BTreeMap::new();
        for (tid, inner_raw) in raw {
            let mut inner = BTreeMap::new();
            for (cid, v) in inner_raw {
                let f = serde_f64_nonfinite::parse_value(&v).map_err(de::Error::custom)?;
                inner.insert(cid, f);
            }
            out.insert(tid, inner);
        }
        Ok(out)
    }
}

mod serde_landmark_map_nonfinite {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Deserializer, Serializer, de, ser::SerializeMap};

    use crate::contracts::{Landmark, PoseOrigin};

    use super::serde_f64_nonfinite;

    fn encode_f64(v: f64) -> serde_json::Value {
        if v.is_nan() {
            serde_json::Value::String("NaN".to_owned())
        } else if v == f64::INFINITY {
            serde_json::Value::String("Infinity".to_owned())
        } else if v == f64::NEG_INFINITY {
            serde_json::Value::String("-Infinity".to_owned())
        } else {
            serde_json::Value::from(v)
        }
    }

    fn encode_opt_f64(v: Option<f64>) -> serde_json::Value {
        match v {
            None => serde_json::Value::Null,
            Some(f) => encode_f64(f),
        }
    }

    pub fn encode_landmark(lm: &Landmark) -> serde_json::Value {
        let mut obj = serde_json::Map::new();
        obj.insert("x".to_owned(), encode_f64(lm.x));
        obj.insert("y".to_owned(), encode_f64(lm.y));
        obj.insert("z".to_owned(), encode_opt_f64(lm.z));
        obj.insert("visibility".to_owned(), encode_opt_f64(lm.visibility));
        obj.insert("presence".to_owned(), encode_opt_f64(lm.presence));
        obj.insert(
            "origin".to_owned(),
            serde_json::Value::String(lm.origin.as_str().to_owned()),
        );
        serde_json::Value::Object(obj)
    }

    pub fn decode_landmark(v: &serde_json::Value) -> Result<Landmark, String> {
        let obj = v
            .as_object()
            .ok_or_else(|| "landmark must be an object".to_owned())?;
        let x = serde_f64_nonfinite::parse_value(
            obj.get("x")
                .ok_or_else(|| "landmark.x required".to_owned())?,
        )?;
        let y = serde_f64_nonfinite::parse_value(
            obj.get("y")
                .ok_or_else(|| "landmark.y required".to_owned())?,
        )?;
        let parse_opt = |key: &str| -> Result<Option<f64>, String> {
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(val) => serde_f64_nonfinite::parse_value(val).map(Some),
            }
        };
        let z = parse_opt("z")?;
        let visibility = parse_opt("visibility")?;
        let presence = parse_opt("presence")?;
        let origin = match obj.get("origin").and_then(serde_json::Value::as_str) {
            Some(s) => PoseOrigin::parse(s).unwrap_or(PoseOrigin::Detected),
            None => PoseOrigin::Detected,
        };
        Ok(Landmark::new(x, y, visibility, presence, z, origin))
    }

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<String, Landmark>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(Some(map.len()))?;
        for (k, lm) in map {
            m.serialize_entry(k, &encode_landmark(lm))?;
        }
        m.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<String, Landmark>, D::Error> {
        let raw: BTreeMap<String, serde_json::Value> = BTreeMap::deserialize(d)?;
        let mut out = BTreeMap::new();
        for (k, v) in raw {
            let lm = decode_landmark(&v).map_err(de::Error::custom)?;
            out.insert(k, lm);
        }
        Ok(out)
    }
}

mod serde_opt_landmark_map_nonfinite {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Deserializer, Serializer, de};

    use crate::contracts::Landmark;

    use super::serde_landmark_map_nonfinite;

    pub fn serialize<S: Serializer>(
        val: &Option<BTreeMap<String, Landmark>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        match val {
            None => s.serialize_none(),
            Some(map) => serde_landmark_map_nonfinite::serialize(map, s),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Option<BTreeMap<String, Landmark>>, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        if v.is_null() {
            return Ok(None);
        }
        let obj = v
            .as_object()
            .ok_or_else(|| de::Error::custom("world_landmarks must be an object or null"))?;
        let mut out = BTreeMap::new();
        for (k, lv) in obj {
            let lm =
                serde_landmark_map_nonfinite::decode_landmark(lv).map_err(de::Error::custom)?;
            out.insert(k.clone(), lm);
        }
        Ok(Some(out))
    }
}

/// Parse a landmark map JSON payload that may contain non-finite float strings (`"NaN"`, `"Infinity"`, `"-Infinity"`).
pub fn parse_tracking_landmark_map_json(
    payload: &str,
) -> Result<BTreeMap<String, Landmark>, CoreError> {
    let raw: BTreeMap<String, serde_json::Value> = serde_json::from_str(payload)
        .map_err(|e| CoreError::ContractValidation(format!("Invalid landmarks JSON: {e}")))?;
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        let lm = serde_landmark_map_nonfinite::decode_landmark(&v)
            .map_err(CoreError::ContractValidation)?;
        out.insert(k, lm);
    }
    Ok(out)
}

/// Parse a `FrameObservation` JSON payload for tracking that may contain non-finite landmark floats.
pub fn parse_tracking_frame_observation_json(payload: &str) -> Result<FrameObservation, CoreError> {
    #[derive(Deserialize)]
    struct RawFrame {
        timestamp: f64,
        width: i64,
        height: i64,
        poses: Vec<BTreeMap<String, serde_json::Value>>,
        #[serde(default)]
        world_poses: Vec<BTreeMap<String, serde_json::Value>>,
        #[serde(default)]
        pose_origins: Vec<PoseOrigin>,
    }
    let raw: RawFrame = serde_json::from_str(payload).map_err(|e| {
        CoreError::ContractValidation(format!("Invalid FrameObservation JSON: {e}"))
    })?;
    let decode_poses = |list: Vec<BTreeMap<String, serde_json::Value>>| -> Result<Vec<BTreeMap<String, Landmark>>, CoreError> {
        let mut out = Vec::with_capacity(list.len());
        for pose in list {
            let mut decoded = BTreeMap::new();
            for (k, v) in pose {
                let lm = serde_landmark_map_nonfinite::decode_landmark(&v)
                    .map_err(CoreError::ContractValidation)?;
                decoded.insert(k, lm);
            }
            out.push(decoded);
        }
        Ok(out)
    };
    Ok(FrameObservation {
        timestamp: raw.timestamp,
        width: raw.width,
        height: raw.height,
        poses: decode_poses(raw.poses)?,
        world_poses: decode_poses(raw.world_poses)?,
        pose_origins: raw.pose_origins,
    })
}

fn round_decimals(value: f64, scale: f64) -> f64 {
    (value * scale).round_ties_even() / scale
}

fn round6(value: f64) -> f64 {
    round_decimals(value, 1_000_000.0)
}

fn median_f64(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn check_finite_nonneg(value: f64, name: &str, strictly_positive: bool) -> Result<(), CoreError> {
    if !value.is_finite() {
        return Err(CoreError::ContractValidation(format!(
            "TrackingConfig.{name} must be finite"
        )));
    }
    if strictly_positive && value <= 0.0 {
        return Err(CoreError::ContractValidation(format!(
            "TrackingConfig.{name} must be > 0"
        )));
    }
    if value < 0.0 {
        return Err(CoreError::ContractValidation(format!(
            "TrackingConfig.{name} must be >= 0"
        )));
    }
    Ok(())
}

/// Normalized image-space analysis region filter (`[0, 1]` bounds).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AnalysisRegion {
    #[serde(default = "default_zero")]
    pub x_min: f64,
    #[serde(default = "default_one")]
    pub x_max: f64,
    #[serde(default = "default_zero")]
    pub y_min: f64,
    #[serde(default = "default_one")]
    pub y_max: f64,
}

fn default_zero() -> f64 {
    0.0
}

fn default_one() -> f64 {
    1.0
}

impl Default for AnalysisRegion {
    fn default() -> Self {
        Self {
            x_min: 0.0,
            x_max: 1.0,
            y_min: 0.0,
            y_max: 1.0,
        }
    }
}

impl AnalysisRegion {
    #[must_use]
    pub fn contains(&self, pt: [f64; 2]) -> bool {
        self.x_min <= pt[0] && pt[0] <= self.x_max && self.y_min <= pt[1] && pt[1] <= self.y_max
    }
}

/// Explicit configuration for session-scoped 1-to-1 persistent identity tracking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackingConfig {
    pub confidence: f64,
    pub min_torso_fraction: f64,
    pub duplicate_max_distance_torso_lengths: f64,
    pub max_innovation_torso_lengths: f64,
    pub min_margin_torso_lengths: f64,
    pub max_observation_gap_s: f64,
    pub velocity_ema_alpha: f64,
    pub velocity_max_dt_s: f64,
    pub scale_window: usize,
    pub scale_weight: f64,
    pub shot_cut_max_frame_gap_s: f64,
    pub shot_cut_jump_torso_lengths: f64,
    pub shot_cut_jump_fraction: f64,
    pub max_tracks: usize,
    pub max_history_frames: Option<usize>,
    pub algorithm_version: String,
    pub allow_unanchored_post_cut_rebind: bool,
}

impl Default for TrackingConfig {
    fn default() -> Self {
        Self {
            confidence: 0.5,
            min_torso_fraction: 0.08,
            duplicate_max_distance_torso_lengths: 0.18,
            max_innovation_torso_lengths: 1.65,
            min_margin_torso_lengths: 0.15,
            max_observation_gap_s: 0.55,
            velocity_ema_alpha: 0.5,
            velocity_max_dt_s: 0.60,
            scale_window: 15,
            scale_weight: 0.35,
            shot_cut_max_frame_gap_s: 1.50,
            shot_cut_jump_torso_lengths: 1.50,
            shot_cut_jump_fraction: 0.60,
            max_tracks: 2,
            max_history_frames: Some(4096),
            algorithm_version: "mc_motion_v1".to_owned(),
            allow_unanchored_post_cut_rebind: false,
        }
    }
}

impl TrackingConfig {
    /// Validate all numerical, window, and string invariants on `TrackingConfig`.
    pub fn validate(&self) -> Result<(), CoreError> {
        check_finite_nonneg(self.confidence, "confidence", false)?;
        if self.confidence > 1.0 {
            return Err(CoreError::ContractValidation(
                "TrackingConfig.confidence must be <= 1.0".to_owned(),
            ));
        }
        check_finite_nonneg(self.min_torso_fraction, "min_torso_fraction", false)?;
        check_finite_nonneg(
            self.duplicate_max_distance_torso_lengths,
            "duplicate_max_distance_torso_lengths",
            false,
        )?;
        check_finite_nonneg(
            self.max_innovation_torso_lengths,
            "max_innovation_torso_lengths",
            true,
        )?;
        check_finite_nonneg(
            self.min_margin_torso_lengths,
            "min_margin_torso_lengths",
            false,
        )?;
        check_finite_nonneg(self.max_observation_gap_s, "max_observation_gap_s", false)?;
        check_finite_nonneg(self.velocity_ema_alpha, "velocity_ema_alpha", false)?;
        if self.velocity_ema_alpha > 1.0 {
            return Err(CoreError::ContractValidation(
                "TrackingConfig.velocity_ema_alpha must be <= 1.0".to_owned(),
            ));
        }
        check_finite_nonneg(self.velocity_max_dt_s, "velocity_max_dt_s", false)?;
        if self.scale_window < 1 {
            return Err(CoreError::ContractValidation(
                "TrackingConfig.scale_window must be >= 1".to_owned(),
            ));
        }
        check_finite_nonneg(self.scale_weight, "scale_weight", false)?;
        check_finite_nonneg(
            self.shot_cut_max_frame_gap_s,
            "shot_cut_max_frame_gap_s",
            true,
        )?;
        check_finite_nonneg(
            self.shot_cut_jump_torso_lengths,
            "shot_cut_jump_torso_lengths",
            true,
        )?;
        check_finite_nonneg(self.shot_cut_jump_fraction, "shot_cut_jump_fraction", true)?;
        if self.shot_cut_jump_fraction > 1.0 {
            return Err(CoreError::ContractValidation(
                "TrackingConfig.shot_cut_jump_fraction must be <= 1.0".to_owned(),
            ));
        }
        if self.max_tracks < 1 {
            return Err(CoreError::ContractValidation(
                "TrackingConfig.max_tracks must be >= 1".to_owned(),
            ));
        }
        if self.algorithm_version.trim().is_empty() {
            return Err(CoreError::ContractValidation(
                "TrackingConfig.algorithm_version must be a non-empty string".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Extracted anatomical features and provenance for a single pose detection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackCandidate {
    pub detection_index: i64,
    pub detection_id: String,
    #[serde(with = "serde_landmark_map_nonfinite")]
    pub landmarks: BTreeMap<String, Landmark>,
    #[serde(default, with = "serde_opt_landmark_map_nonfinite")]
    pub world_landmarks: Option<BTreeMap<String, Landmark>>,
    pub hip_norm: Option<[f64; 2]>,
    pub hip_px: Option<[f64; 2]>,
    pub shoulder_px: Option<[f64; 2]>,
    pub torso_length_px: Option<f64>,
    pub hip_eligible: bool,
    pub torso_eligible: bool,
    pub head_eligible: bool,
    pub bbox: [f64; 4],
    pub confidence: f64,
    #[serde(default)]
    pub pose_origin: PoseOrigin,
}

/// Host-supplied manual anchor binding a logical slot (e.g. `"A"`/`"B"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackAnchor {
    pub slot: String,
    pub timestamp: f64,
    #[serde(default)]
    pub frame_index: Option<i64>,
    #[serde(default)]
    pub hip_xy: Option<[f64; 2]>,
    #[serde(default)]
    pub pose_index: Option<i64>,
}

/// Per-frame audit trace of candidate IDs, costs, margins, resets, and rejections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssignmentTrace {
    pub frame_index: i64,
    pub timestamp: f64,
    pub candidate_ids: Vec<String>,
    #[serde(with = "serde_cost_map_nonfinite")]
    pub candidate_costs: BTreeMap<String, BTreeMap<String, f64>>,
    pub chosen_assignments: BTreeMap<String, String>,
    pub unassigned_detection_ids: Vec<String>,
    #[serde(default, with = "serde_opt_f64_nonfinite")]
    pub margin: Option<f64>,
    pub shot_cut: bool,
    pub identity_break: bool,
    pub rejection_reasons: Vec<String>,
}

/// Single tracked person in a frame linking persistent `track_id` and `slot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackedObservation {
    pub track_id: String,
    pub slot: Option<String>,
    pub detection_index: i64,
    pub detection_id: String,
    pub candidate: TrackCandidate,
    pub identity: IdentityRecord,
    #[serde(default, with = "serde_opt_f64_nonfinite")]
    pub innovation: Option<f64>,
    #[serde(default, with = "serde_opt_f64_nonfinite")]
    pub margin: Option<f64>,
}

/// Per-frame tracking output convertible to a Stage 2 `ObservationEnvelope`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackedFrame {
    pub frame_index: i64,
    pub timestamp: f64,
    pub width: i64,
    pub height: i64,
    pub tracks: Vec<TrackedObservation>,
    #[serde(default)]
    pub unassigned_candidates: Vec<TrackCandidate>,
    #[serde(default)]
    pub slot_map: BTreeMap<String, String>,
    #[serde(default)]
    pub shot_cut: bool,
    #[serde(default)]
    pub identity_break: bool,
    #[serde(default)]
    pub diagnostics: Vec<Map<String, Value>>,
    #[serde(default)]
    pub trace: Option<AssignmentTrace>,
}

impl TrackedFrame {
    /// Convert this tracked frame into a strictly validated Stage 2 [`ObservationEnvelope`].
    pub fn to_observation_envelope(
        &self,
        session_id: &str,
        source: ObservationSource,
        coordinate_system: CoordinateSystem,
        calibration_ref: Option<String>,
    ) -> Result<ObservationEnvelope, CoreError> {
        let persons: Vec<PersonObservation> = self
            .tracks
            .iter()
            .map(|tr| PersonObservation {
                landmarks: tr.candidate.landmarks.clone(),
                track_id: Some(tr.track_id.clone()),
                detection_id: Some(tr.detection_id.clone()),
                identity: tr.identity.clone(),
                pose_origin: tr.candidate.pose_origin,
                world_landmarks: tr.candidate.world_landmarks.clone(),
            })
            .collect();
        let unassigned: Vec<PersonObservation> = self
            .unassigned_candidates
            .iter()
            .map(|uc| PersonObservation {
                landmarks: uc.landmarks.clone(),
                track_id: None,
                detection_id: Some(uc.detection_id.clone()),
                identity: IdentityRecord {
                    status: IdentityState::Tentative,
                    track_namespace: Some(session_id.to_owned()),
                    association_score: None,
                    association_margin: None,
                    method: "unmatched_detection".to_owned(),
                    occluded: false,
                    gap_seconds: None,
                    reset_reason: None,
                    algorithm_version: None,
                    visually_verified: false,
                },
                pose_origin: uc.pose_origin,
                world_landmarks: uc.world_landmarks.clone(),
            })
            .collect();
        let mut slot_obj = Map::new();
        for (k, v) in &self.slot_map {
            slot_obj.insert(k.clone(), Value::String(v.clone()));
        }
        let mut metadata = Map::new();
        metadata.insert("frame_index".to_owned(), Value::from(self.frame_index));
        metadata.insert("shot_cut".to_owned(), Value::from(self.shot_cut));
        metadata.insert(
            "identity_break".to_owned(),
            Value::from(self.identity_break),
        );
        metadata.insert("slot_map".to_owned(), Value::Object(slot_obj));

        let env = ObservationEnvelope {
            schema_version: ENVELOPE_SCHEMA_VERSION.to_owned(),
            session_id: session_id.to_owned(),
            timestamp_ms: seconds_to_timestamp_ms(self.timestamp.max(0.0))?,
            source,
            coordinate_system,
            persons,
            unassigned_detections: unassigned,
            calibration_ref,
            metadata,
        };
        validate_observation_envelope(&env)?;
        Ok(env)
    }
}

/// Complete timeline produced by [`SessionTracker`] / [`track_sequence`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackingResult {
    pub session_id: String,
    pub frames: Vec<TrackedFrame>,
    pub diagnostics: Vec<Map<String, Value>>,
    pub traces: Vec<AssignmentTrace>,
    pub terminated_track_ids: Vec<String>,
}

/// Read-only snapshot of an active track's internal state for diagnostics and inspection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackStateSnapshot {
    pub track_id: String,
    pub slot: Option<String>,
    pub status: IdentityState,
    pub last_time: Option<f64>,
    pub last_hip_px: Option<[f64; 2]>,
    pub vel_px: [f64; 2],
    pub scale_history: Vec<f64>,
    pub gap_broken: bool,
    pub gap_seconds: Option<f64>,
    pub reset_reason: Option<String>,
}

fn core_confidence(pose: &BTreeMap<String, Landmark>) -> f64 {
    let mut vis: Vec<f64> = Vec::new();
    for name in CORE_LANDMARKS {
        if let Some(lm) = pose.get(*name) {
            if let Some(v) = lm.visibility {
                if v.is_finite() {
                    vis.push(v);
                }
            }
        }
    }
    if vis.is_empty() {
        for lm in pose.values() {
            if let Some(v) = lm.visibility {
                if v.is_finite() {
                    vis.push(v);
                }
            }
        }
    }
    if vis.is_empty() {
        0.0
    } else {
        vis.iter().sum::<f64>() / (vis.len() as f64)
    }
}

/// Extract canonical pixel features and eligibility flags for one pose detection.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn extract_pose_candidate(
    detection_index: i64,
    landmarks: &BTreeMap<String, Landmark>,
    width: i64,
    height: i64,
    world_landmarks: Option<&BTreeMap<String, Landmark>>,
    pose_origin: Option<PoseOrigin>,
    detection_id: Option<&str>,
    confidence: f64,
    min_torso_fraction: f64,
) -> TrackCandidate {
    let resolved_origin = match pose_origin {
        Some(orig) => orig,
        None => {
            let origins: Vec<Option<&str>> = landmarks
                .values()
                .map(|lm| Some(lm.origin.as_str()))
                .collect();
            infer_pose_origin(&origins, PoseOrigin::Detected)
        }
    };

    let l_hip = landmarks.get("left_hip");
    let r_hip = landmarks.get("right_hip");
    let hips_ok = reliable(l_hip, confidence) && reliable(r_hip, confidence);
    let mut hip_norm: Option<[f64; 2]> = None;
    let mut hip_px: Option<[f64; 2]> = None;
    if hips_ok {
        if let (Some(lh), Some(rh)) = (l_hip, r_hip) {
            let hx_n = 0.5 * (lh.x + rh.x);
            let hy_n = 0.5 * (lh.y + rh.y);
            hip_norm = Some([hx_n, hy_n]);
            hip_px = Some(canonical_xy(hx_n, hy_n, width, height));
        }
    }

    let l_sh = landmarks.get("left_shoulder");
    let r_sh = landmarks.get("right_shoulder");
    let sh_ok = reliable(l_sh, confidence) && reliable(r_sh, confidence);
    let mut shoulder_px: Option<[f64; 2]> = None;
    if sh_ok {
        if let (Some(ls), Some(rs)) = (l_sh, r_sh) {
            let sx_n = 0.5 * (ls.x + rs.x);
            let sy_n = 0.5 * (ls.y + rs.y);
            shoulder_px = Some(canonical_xy(sx_n, sy_n, width, height));
        }
    }

    let mut torso_length_px: Option<f64> = None;
    let min_torso_px = (0.5 * min_torso_fraction * (height.max(1) as f64)).max(8.0);
    if let (Some(hp), Some(sp)) = (hip_px, shoulder_px) {
        let len = (sp[0] - hp[0]).hypot(sp[1] - hp[1]);
        if len.is_finite() && len >= min_torso_px {
            torso_length_px = Some(len);
        }
    }

    let torso_eligible = hips_ok && sh_ok && torso_length_px.is_some();
    let nose = landmarks.get("nose");
    let l_ear = landmarks.get("left_ear");
    let r_ear = landmarks.get("right_ear");
    let head_eligible =
        reliable(nose, confidence) && (reliable(l_ear, confidence) || reliable(r_ear, confidence));

    let reliable_pts: Vec<&Landmark> = landmarks
        .values()
        .filter(|lm| reliable(Some(*lm), confidence))
        .collect();
    let bbox = if !reliable_pts.is_empty() {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for lm in reliable_pts {
            if lm.x < min_x {
                min_x = lm.x;
            }
            if lm.y < min_y {
                min_y = lm.y;
            }
            if lm.x > max_x {
                max_x = lm.x;
            }
            if lm.y > max_y {
                max_y = lm.y;
            }
        }
        [min_x, min_y, max_x, max_y]
    } else if let Some(hn) = hip_norm {
        [hn[0], hn[1], hn[0], hn[1]]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    };

    let det_id = match detection_id {
        Some(id) if !id.is_empty() => id.to_owned(),
        _ => format!("det-{detection_index}"),
    };

    TrackCandidate {
        detection_index,
        detection_id: det_id,
        landmarks: landmarks.clone(),
        world_landmarks: world_landmarks.cloned(),
        hip_norm,
        hip_px,
        shoulder_px,
        torso_length_px,
        hip_eligible: hips_ok,
        torso_eligible,
        head_eligible,
        bbox,
        confidence: core_confidence(landmarks),
        pose_origin: resolved_origin,
    }
}

/// Return `true` when two detections share nearly coincident joint coordinates.
#[must_use]
pub fn are_near_duplicate_candidates(
    a: &TrackCandidate,
    b: &TrackCandidate,
    width: i64,
    height: i64,
    confidence: f64,
    max_dist_tl: f64,
) -> bool {
    let mut dists: Vec<f64> = Vec::with_capacity(CORE_LANDMARKS.len());
    for name in CORE_LANDMARKS {
        if let (Some(la), Some(lb)) = (a.landmarks.get(*name), b.landmarks.get(*name)) {
            if reliable(Some(la), confidence) && reliable(Some(lb), confidence) {
                let ap = canonical_xy(la.x, la.y, width, height);
                let bp = canonical_xy(lb.x, lb.y, width, height);
                dists.push((ap[0] - bp[0]).hypot(ap[1] - bp[1]));
            }
        }
    }
    if dists.len() < 3 {
        return false;
    }
    let scale = a
        .torso_length_px
        .filter(|&v| v != 0.0)
        .or_else(|| b.torso_length_px.filter(|&v| v != 0.0))
        .unwrap_or_else(|| (0.15 * (height.max(1) as f64)).max(20.0));
    let median_dist = median_f64(&dists);
    median_dist < max_dist_tl * scale
}

/// Filter eligible candidates by analysis region and suppress near-duplicate detections.
#[must_use]
pub fn filter_and_deduplicate_candidates(
    candidates: &[TrackCandidate],
    width: i64,
    height: i64,
    confidence: f64,
    duplicate_max_distance_torso_lengths: f64,
    analysis_region: Option<AnalysisRegion>,
) -> Vec<TrackCandidate> {
    let mut eligible: Vec<TrackCandidate> = Vec::new();
    for cand in candidates {
        if !cand.hip_eligible && !cand.torso_eligible {
            continue;
        }
        if let Some(region) = analysis_region {
            let ref_pt = cand.hip_norm.unwrap_or([
                0.5 * (cand.bbox[0] + cand.bbox[2]),
                0.5 * (cand.bbox[1] + cand.bbox[3]),
            ]);
            if !region.contains(ref_pt) {
                continue;
            }
        }
        eligible.push(cand.clone());
    }

    if eligible.len() <= 1 {
        return eligible;
    }

    eligible.sort_by(|a, b| {
        origin_priority(b.pose_origin)
            .cmp(&origin_priority(a.pose_origin))
            .then_with(|| b.confidence.total_cmp(&a.confidence))
    });

    let mut kept: Vec<TrackCandidate> = Vec::new();
    for cand in eligible {
        let is_dup = kept.iter().any(|prev| {
            are_near_duplicate_candidates(
                &cand,
                prev,
                width,
                height,
                confidence,
                duplicate_max_distance_torso_lengths,
            )
        });
        if !is_dup {
            kept.push(cand);
        }
    }
    kept.sort_by_key(|c| c.detection_index);
    kept
}

/// Extract, region-filter, and deduplicate candidates from a [`FrameObservation`].
#[must_use]
pub fn filter_and_deduplicate_poses(
    obs: &FrameObservation,
    confidence: f64,
    min_torso_fraction: f64,
    duplicate_max_distance_torso_lengths: f64,
    analysis_region: Option<AnalysisRegion>,
) -> Vec<TrackCandidate> {
    let raw: Vec<TrackCandidate> = obs
        .poses
        .iter()
        .enumerate()
        .map(|(idx, pose)| {
            extract_pose_candidate(
                idx as i64,
                pose,
                obs.width,
                obs.height,
                obs.world_poses.get(idx),
                Some(obs.pose_origin_at(idx)),
                None,
                confidence,
                min_torso_fraction,
            )
        })
        .collect();
    filter_and_deduplicate_candidates(
        &raw,
        obs.width,
        obs.height,
        confidence,
        duplicate_max_distance_torso_lengths,
        analysis_region,
    )
}

#[derive(Debug, Clone)]
struct TrackState {
    track_id: String,
    slot: Option<String>,
    status: IdentityState,
    last_time: Option<f64>,
    last_hip_px: Option<[f64; 2]>,
    vel_px: [f64; 2],
    scale_history: Vec<f64>,
    gap_broken: bool,
    gap_seconds: Option<f64>,
    reset_reason: Option<String>,
}

impl TrackState {
    fn new(
        track_id: String,
        slot: Option<String>,
        status: IdentityState,
        reset_reason: Option<String>,
    ) -> Self {
        Self {
            track_id,
            slot,
            status,
            last_time: None,
            last_hip_px: None,
            vel_px: [0.0, 0.0],
            scale_history: Vec::new(),
            gap_broken: false,
            gap_seconds: None,
            reset_reason,
        }
    }

    fn predicted_hip(&self, timestamp: f64, max_gap_s: f64) -> Option<[f64; 2]> {
        let last_hip = self.last_hip_px?;
        let last_t = self.last_time?;
        let dt = (timestamp - last_t).clamp(0.0, max_gap_s);
        Some([
            last_hip[0] + self.vel_px[0] * dt,
            last_hip[1] + self.vel_px[1] * dt,
        ])
    }

    fn current_scale(&self, default_px: f64, window: usize) -> f64 {
        if self.scale_history.is_empty() {
            return default_px;
        }
        let start = self.scale_history.len().saturating_sub(window);
        median_f64(&self.scale_history[start..])
    }

    fn update(&mut self, timestamp: f64, cand: &TrackCandidate, cfg: &TrackingConfig) {
        let Some(hip_px) = cand.hip_px else {
            return;
        };
        if let (Some(last_hip), Some(last_t)) = (self.last_hip_px, self.last_time) {
            let dt = timestamp - last_t;
            if dt > 1e-4 && dt <= cfg.velocity_max_dt_s {
                let vx = (hip_px[0] - last_hip[0]) / dt;
                let vy = (hip_px[1] - last_hip[1]) / dt;
                let a = cfg.velocity_ema_alpha;
                self.vel_px = [
                    (1.0 - a) * self.vel_px[0] + a * vx,
                    (1.0 - a) * self.vel_px[1] + a * vy,
                ];
            } else {
                self.vel_px = [0.0, 0.0];
            }
        } else {
            self.vel_px = [0.0, 0.0];
        }
        self.last_hip_px = Some(hip_px);
        self.last_time = Some(timestamp);
        if let Some(tl) = cand.torso_length_px {
            self.scale_history.push(tl);
            if self.scale_history.len() > cfg.scale_window {
                let excess = self.scale_history.len() - cfg.scale_window;
                self.scale_history.drain(..excess);
            }
        }
        self.gap_broken = false;
    }

    fn snapshot(&self) -> TrackStateSnapshot {
        TrackStateSnapshot {
            track_id: self.track_id.clone(),
            slot: self.slot.clone(),
            status: self.status,
            last_time: self.last_time,
            last_hip_px: self.last_hip_px,
            vel_px: self.vel_px,
            scale_history: self.scale_history.clone(),
            gap_broken: self.gap_broken,
            gap_seconds: self.gap_seconds,
            reset_reason: self.reset_reason.clone(),
        }
    }
}

fn assignment_cost(
    track: &TrackState,
    cand: &TrackCandidate,
    timestamp: f64,
    default_scale_px: f64,
    cfg: &TrackingConfig,
) -> f64 {
    let Some(pred) = track.predicted_hip(timestamp, cfg.max_observation_gap_s) else {
        return f64::INFINITY;
    };
    let Some(hip_px) = cand.hip_px else {
        return f64::INFINITY;
    };
    let scale = track
        .current_scale(default_scale_px, cfg.scale_window)
        .max(8.0);
    let dist_norm = (hip_px[0] - pred[0]).hypot(hip_px[1] - pred[1]) / scale;
    let mut size_pen = 0.0;
    if let Some(tl) = cand.torso_length_px {
        if !track.scale_history.is_empty() {
            size_pen = cfg.scale_weight * (tl - scale).abs() / scale;
        }
    }
    dist_norm + size_pen
}

fn match_anchor_to_candidate(
    anchor: &TrackAnchor,
    candidates: &[TrackCandidate],
    width: i64,
    height: i64,
) -> Option<usize> {
    if candidates.is_empty() {
        return None;
    }
    if let Some(pi) = anchor.pose_index {
        if let Some(pos) = candidates.iter().position(|c| c.detection_index == pi) {
            return Some(pos);
        }
    }
    if let Some(hxy) = anchor.hip_xy {
        let [ax_px, ay_px] = canonical_xy(hxy[0], hxy[1], width, height);
        let mut best_pos: Option<usize> = None;
        let mut best_dist = f64::INFINITY;
        for (pos, c) in candidates.iter().enumerate() {
            if let Some(hp) = c.hip_px {
                let d = (hp[0] - ax_px).hypot(hp[1] - ay_px);
                if d < best_dist {
                    best_dist = d;
                    best_pos = Some(pos);
                }
            }
        }
        if best_pos.is_some() {
            return best_pos;
        }
    }
    None
}

fn validate_anchors_inner(anchors: &[TrackAnchor]) -> Result<Vec<TrackAnchor>, CoreError> {
    let mut ordered = anchors.to_vec();
    ordered.sort_by(|a, b| {
        a.timestamp
            .total_cmp(&b.timestamp)
            .then_with(|| {
                a.frame_index
                    .unwrap_or(-1)
                    .cmp(&b.frame_index.unwrap_or(-1))
            })
            .then_with(|| a.slot.cmp(&b.slot))
    });

    type AnchorTargetKey = (Option<i64>, u64, Option<i64>, Option<(u64, u64)>);
    let mut by_slot_time: HashMap<(String, Option<i64>, u64), TrackAnchor> = HashMap::new();
    let mut by_target_time: HashMap<AnchorTargetKey, String> = HashMap::new();

    for anc in &ordered {
        if anc.slot.trim().is_empty() {
            return Err(CoreError::ContractValidation(
                "TrackAnchor.slot must be a non-empty string".to_owned(),
            ));
        }
        if !anc.timestamp.is_finite() {
            return Err(CoreError::ContractValidation(
                "TrackAnchor.timestamp must be finite".to_owned(),
            ));
        }
        let ts_key = canonical_f64_bits(anc.timestamp);
        let key = (anc.slot.clone(), anc.frame_index, ts_key);
        if let Some(prev) = by_slot_time.get(&key) {
            let same_pose = anc.pose_index == prev.pose_index;
            let same_hip = match (anc.hip_xy, prev.hip_xy) {
                (None, None) => true,
                (Some(a), Some(b)) => (a[0] - b[0]).hypot(a[1] - b[1]) <= 1e-6,
                _ => false,
            };
            if !(same_pose && same_hip) {
                return Err(CoreError::ContractValidation(format!(
                    "Contradictory anchors for slot {:?} at t={}",
                    anc.slot, anc.timestamp
                )));
            }
        }
        by_slot_time.insert(key, anc.clone());

        if anc.pose_index.is_some() || anc.hip_xy.is_some() {
            let norm_hip = anc
                .hip_xy
                .map(|h| (canonical_f64_bits(h[0]), canonical_f64_bits(h[1])));
            let tkey = (anc.frame_index, ts_key, anc.pose_index, norm_hip);
            if let Some(existing_slot) = by_target_time.get(&tkey) {
                if existing_slot != &anc.slot {
                    return Err(CoreError::ContractValidation(format!(
                        "Contradictory anchors assign multiple slots to same target at t={}",
                        anc.timestamp
                    )));
                }
            }
            by_target_time.insert(tkey, anc.slot.clone());
        }
    }
    Ok(ordered)
}

/// Validate anchor ordering, target consistency, and finite-history cap.
pub fn validate_anchors(
    anchors: &[TrackAnchor],
    max_history_frames: Option<usize>,
) -> Result<Vec<TrackAnchor>, CoreError> {
    if let Some(m) = max_history_frames {
        let cap = m.max(64);
        if anchors.len() > cap {
            return Err(CoreError::ContractValidation(format!(
                "Pending anchors exceed configured cap ({cap})"
            )));
        }
    }
    validate_anchors_inner(anchors)
}

#[derive(Debug, Clone)]
struct DequeUndo<T> {
    orig_remaining: usize,
    pushed_live: usize,
    evicted_orig: Vec<T>,
}

impl<T> DequeUndo<T> {
    fn new(orig_len: usize) -> Self {
        Self {
            orig_remaining: orig_len,
            pushed_live: 0,
            evicted_orig: Vec::new(),
        }
    }

    fn push_bounded(&mut self, buf: &mut VecDeque<T>, item: T, cap: Option<usize>) {
        if let Some(limit) = cap {
            if limit == 0 {
                while let Some(old) = buf.pop_front() {
                    if self.orig_remaining > 0 {
                        self.orig_remaining -= 1;
                        self.evicted_orig.push(old);
                    } else {
                        self.pushed_live = self.pushed_live.saturating_sub(1);
                    }
                }
                return;
            }
            while buf.len() >= limit {
                if let Some(old) = buf.pop_front() {
                    if self.orig_remaining > 0 {
                        self.orig_remaining -= 1;
                        self.evicted_orig.push(old);
                    } else {
                        self.pushed_live = self.pushed_live.saturating_sub(1);
                    }
                }
            }
        }
        buf.push_back(item);
        self.pushed_live += 1;
    }

    fn rollback(self, buf: &mut VecDeque<T>) {
        for _ in 0..self.pushed_live {
            buf.pop_back();
        }
        for old in self.evicted_orig.into_iter().rev() {
            buf.push_front(old);
        }
    }
}

fn push_bounded_tracked<T>(
    buf: &mut VecDeque<T>,
    undo: Option<&mut DequeUndo<T>>,
    item: T,
    cap: Option<usize>,
) {
    if let Some(u) = undo {
        u.push_bounded(buf, item, cap);
    } else {
        push_bounded(buf, item, cap);
    }
}

fn push_bounded<T>(buf: &mut VecDeque<T>, item: T, cap: Option<usize>) {
    if let Some(limit) = cap {
        if limit == 0 {
            buf.clear();
            return;
        }
        while buf.len() >= limit {
            buf.pop_front();
        }
    }
    buf.push_back(item);
}

fn diag_obj(
    diag_type: &str,
    timestamp: f64,
    frame_index: i64,
    message: String,
    margin: Option<f64>,
) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("type".to_owned(), Value::String(diag_type.to_owned()));
    m.insert("timestamp".to_owned(), Value::from(timestamp));
    m.insert("frame_index".to_owned(), Value::from(frame_index));
    if let Some(mg) = margin {
        m.insert("margin".to_owned(), Value::from(mg));
    }
    m.insert("message".to_owned(), Value::String(message));
    m
}

/// Strictly session-scoped persistent 1-to-1 tracker for one analysis stream.
#[derive(Debug, Clone)]
pub struct SessionTracker {
    session_id: String,
    config: TrackingConfig,
    pending_anchors: Vec<TrackAnchor>,
    next_track_seq: u64,
    active_tracks: Vec<TrackState>,
    slot_to_track: BTreeMap<String, String>,
    terminated_ids: VecDeque<String>,
    has_seen_any_track: bool,
    cut_blocked_slots: BTreeSet<String>,
    prev_ts: Option<f64>,
    frames: VecDeque<TrackedFrame>,
    diagnostics: VecDeque<Map<String, Value>>,
    traces: VecDeque<AssignmentTrace>,
    active_tx: Option<TrackerTx>,
}

impl SessionTracker {
    /// Construct a new session-scoped tracker after validating config and initial anchors.
    pub fn new(
        session_id: impl Into<String>,
        config: TrackingConfig,
        anchors: &[TrackAnchor],
    ) -> Result<Self, CoreError> {
        let sid = session_id.into();
        if sid.trim().is_empty() {
            return Err(CoreError::ContractValidation(
                "SessionTracker.session_id must be a non-empty string".to_owned(),
            ));
        }
        config.validate()?;
        let pending_anchors = if anchors.is_empty() {
            Vec::new()
        } else {
            validate_anchors(anchors, config.max_history_frames)?
        };
        Ok(Self {
            session_id: sid,
            config,
            pending_anchors,
            next_track_seq: 1,
            active_tracks: Vec::new(),
            slot_to_track: BTreeMap::new(),
            terminated_ids: VecDeque::new(),
            has_seen_any_track: false,
            cut_blocked_slots: BTreeSet::new(),
            prev_ts: None,
            frames: VecDeque::new(),
            diagnostics: VecDeque::new(),
            traces: VecDeque::new(),
            active_tx: None,
        })
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    #[must_use]
    pub fn config(&self) -> &TrackingConfig {
        &self.config
    }

    /// Append, validate, and cap pending manual anchors for upcoming frames.
    pub fn add_anchors(&mut self, incoming: &[TrackAnchor]) -> Result<(), CoreError> {
        if incoming.is_empty() {
            return Ok(());
        }
        let mut combined = Vec::with_capacity(self.pending_anchors.len() + incoming.len());
        combined.extend(self.pending_anchors.iter().cloned());
        combined.extend(incoming.iter().cloned());
        self.pending_anchors = validate_anchors(&combined, self.config.max_history_frames)?;
        Ok(())
    }

    #[must_use]
    pub fn pending_anchors(&self) -> &[TrackAnchor] {
        &self.pending_anchors
    }

    #[must_use]
    pub fn active_track_ids(&self) -> Vec<String> {
        self.active_tracks
            .iter()
            .map(|st| st.track_id.clone())
            .collect()
    }

    #[must_use]
    pub fn active_tracks_snapshot(&self) -> BTreeMap<String, TrackStateSnapshot> {
        self.active_tracks
            .iter()
            .map(|st| (st.track_id.clone(), st.snapshot()))
            .collect()
    }

    #[must_use]
    pub fn terminated_track_ids(&self) -> Vec<String> {
        self.terminated_ids.iter().cloned().collect()
    }

    #[must_use]
    pub fn diagnostics(&self) -> Vec<Map<String, Value>> {
        self.diagnostics.iter().cloned().collect()
    }

    #[must_use]
    pub fn traces(&self) -> Vec<AssignmentTrace> {
        self.traces.iter().cloned().collect()
    }

    #[must_use]
    pub fn result(&self) -> TrackingResult {
        TrackingResult {
            session_id: self.session_id.clone(),
            frames: self.frames.iter().cloned().collect(),
            diagnostics: self.diagnostics.iter().cloned().collect(),
            traces: self.traces.iter().cloned().collect(),
            terminated_track_ids: self.terminated_ids.iter().cloned().collect(),
        }
    }

    fn allocate_track_id(&mut self) -> String {
        let tid = format!("t{:03}", self.next_track_seq);
        self.next_track_seq += 1;
        tid
    }

    fn find_track_pos(&self, tid: &str) -> Option<usize> {
        self.active_tracks.iter().position(|st| st.track_id == tid)
    }

    fn terminate_track(&mut self, tid: &str, reason: &str) {
        let Some(pos) = self.find_track_pos(tid) else {
            return;
        };
        let mut st = self.active_tracks.remove(pos);
        st.status = IdentityState::Terminated;
        st.reset_reason = Some(reason.to_owned());
        if let Some(ref slot) = st.slot {
            if self.slot_to_track.get(slot).map(String::as_str) == Some(tid) {
                self.slot_to_track.remove(slot);
            }
        }
        let cap = self.config.max_history_frames;
        let undo = self.active_tx.as_mut().map(|tx| &mut tx.terminated_ids);
        push_bounded_tracked(&mut self.terminated_ids, undo, st.track_id, cap);
    }

    fn terminate_all_active(&mut self, reason: &str) {
        let tids: Vec<String> = self
            .active_tracks
            .iter()
            .map(|st| st.track_id.clone())
            .collect();
        for tid in tids {
            self.terminate_track(&tid, reason);
        }
        self.slot_to_track.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn build_identity(
        &self,
        status: IdentityState,
        method: &str,
        occluded: bool,
        cand: &TrackCandidate,
        innov: Option<f64>,
        margin: Option<f64>,
        gap_seconds: Option<f64>,
        reset_reason: Option<&str>,
    ) -> IdentityRecord {
        let score = innov.map(|v| round6(1.0 / (1.0 + v.max(0.0))));
        let has_observed_lm = cand
            .landmarks
            .values()
            .any(|lm| matches!(lm.origin, PoseOrigin::Detected | PoseOrigin::CropDetected));
        let visually_verified =
            matches!(status, IdentityState::Confirmed | IdentityState::Reacquired)
                && !occluded
                && VISUAL_EVIDENCE_METHODS.contains(&method)
                && matches!(
                    cand.pose_origin,
                    PoseOrigin::Detected | PoseOrigin::CropDetected
                )
                && has_observed_lm
                && score.is_some();
        let clean_margin = margin.filter(|m| m.is_finite());
        IdentityRecord {
            status,
            track_namespace: Some(self.session_id.clone()),
            association_score: score,
            association_margin: clean_margin,
            method: method.to_owned(),
            occluded,
            gap_seconds,
            reset_reason: reset_reason.map(str::to_owned),
            algorithm_version: Some(self.config.algorithm_version.clone()),
            visually_verified,
        }
    }

    fn create_track(
        &mut self,
        t: f64,
        cand: &TrackCandidate,
        slot: Option<String>,
        status: IdentityState,
        reset_reason: Option<String>,
    ) -> usize {
        let tid = self.allocate_track_id();
        let mut st = TrackState::new(tid.clone(), slot.clone(), status, reset_reason);
        st.update(t, cand, &self.config);
        if let Some(s) = slot {
            self.slot_to_track.insert(s, tid);
        }
        self.active_tracks.push(st);
        self.has_seen_any_track = true;
        self.active_tracks.len() - 1
    }

    fn make_obs(
        &self,
        st: &TrackState,
        cand: &TrackCandidate,
        method: &str,
        innov: Option<f64>,
        margin: Option<f64>,
        gap_seconds: Option<f64>,
    ) -> TrackedObservation {
        let identity = self.build_identity(
            st.status,
            method,
            false,
            cand,
            innov,
            margin,
            gap_seconds,
            st.reset_reason.as_deref(),
        );
        TrackedObservation {
            track_id: st.track_id.clone(),
            slot: st.slot.clone(),
            detection_index: cand.detection_index,
            detection_id: cand.detection_id.clone(),
            candidate: cand.clone(),
            identity,
            innovation: innov,
            margin,
        }
    }

    /// Process pre-extracted, deduplicated candidates for one video frame.
    pub fn process_candidates(
        &mut self,
        frame_index: i64,
        timestamp: f64,
        width: i64,
        height: i64,
        candidates: &[TrackCandidate],
        anchors: &[TrackAnchor],
    ) -> Result<TrackedFrame, CoreError> {
        let t = timestamp;
        if !t.is_finite() {
            return Err(CoreError::NonFiniteValue {
                field: "timestamp".to_owned(),
            });
        }
        let cfg = self.config.clone();
        let default_scale = (0.22 * (height.max(1) as f64)).max(20.0);
        let mut frame_diags: Vec<Map<String, Value>> = Vec::new();
        let mut rejection_reasons: Vec<String> = Vec::new();

        let all_frame_anchors: Vec<TrackAnchor> = if !anchors.is_empty() {
            let mut combined = Vec::with_capacity(self.pending_anchors.len() + anchors.len());
            combined.extend(self.pending_anchors.iter().cloned());
            combined.extend(anchors.iter().cloned());
            validate_anchors(&combined, cfg.max_history_frames)?;
            let validated_incoming = validate_anchors_inner(anchors)?;
            let mut all = Vec::with_capacity(self.pending_anchors.len() + validated_incoming.len());
            all.extend(self.pending_anchors.iter().cloned());
            all.extend(validated_incoming);
            all
        } else {
            self.pending_anchors.clone()
        };

        // Resolve and validate explicit anchors BEFORE mutating any session timing, cut, or track state.
        let mut matched_anchors: Vec<(usize, TrackAnchor, usize)> = Vec::new();
        let mut claimed_by_det: HashMap<i64, TrackAnchor> = HashMap::new();
        let mut claimed_by_slot: HashMap<String, i64> = HashMap::new();
        for (idx_a, anc) in all_frame_anchors.iter().enumerate() {
            let matches_frame = match anc.frame_index {
                Some(fi) => fi == frame_index,
                None => (anc.timestamp - t).abs() <= 0.15,
            };
            if !matches_frame {
                continue;
            }
            let Some(cand_pos) = match_anchor_to_candidate(anc, candidates, width, height) else {
                continue;
            };
            let matched = &candidates[cand_pos];
            if let Some(prev_anc) = claimed_by_det.get(&matched.detection_index) {
                if prev_anc.slot != anc.slot {
                    return Err(CoreError::ContractValidation(format!(
                        "Contradictory anchors resolve slots {:?} and {:?} to the same detection {} at frame {frame_index}",
                        prev_anc.slot, anc.slot, matched.detection_index
                    )));
                }
            }
            if let Some(&prev_det) = claimed_by_slot.get(&anc.slot) {
                if prev_det != matched.detection_index {
                    return Err(CoreError::ContractValidation(format!(
                        "Contradictory anchors resolve slot {:?} to multiple detections at frame {frame_index}",
                        anc.slot
                    )));
                }
            }
            claimed_by_det.insert(matched.detection_index, anc.clone());
            claimed_by_slot.insert(anc.slot.clone(), matched.detection_index);
            matched_anchors.push((idx_a, anc.clone(), cand_pos));
        }

        let was_ts_reset = match self.prev_ts {
            Some(prev) => t <= prev,
            None => false,
        };
        let mut shot_cut = match self.prev_ts {
            Some(prev) => t <= prev || (t - prev) > cfg.shot_cut_max_frame_gap_s,
            None => false,
        };
        let long_gap = match self.prev_ts {
            Some(prev) => (t - prev) > cfg.max_observation_gap_s,
            None => false,
        };
        let mut cut_reason: Option<&'static str> = if shot_cut { Some("frame_gap") } else { None };
        self.prev_ts = Some(t);

        if shot_cut {
            frame_diags.push(diag_obj(
                "shot_cut",
                t,
                frame_index,
                format!("Shot or camera cut detected (gap/timestamp reset) at {t:.2}s."),
                None,
            ));
        } else if !candidates.is_empty() && !self.active_tracks.is_empty() {
            let active_hips: Vec<&TrackState> = self
                .active_tracks
                .iter()
                .filter(|st| st.last_hip_px.is_some())
                .collect();
            let cand_hips: Vec<[f64; 2]> = candidates.iter().filter_map(|c| c.hip_px).collect();
            if !active_hips.is_empty() && !cand_hips.is_empty() {
                let mut jumped: usize = 0;
                for st in &active_hips {
                    if let Some(last_hip) = st.last_hip_px {
                        let sc = st.current_scale(default_scale, cfg.scale_window).max(8.0);
                        let mut nearest = f64::INFINITY;
                        for ch in &cand_hips {
                            let d = (ch[0] - last_hip[0]).hypot(ch[1] - last_hip[1]) / sc;
                            if d < nearest {
                                nearest = d;
                            }
                        }
                        if nearest >= cfg.shot_cut_jump_torso_lengths {
                            jumped += 1;
                        }
                    }
                }
                if (jumped as f64) / (active_hips.len() as f64) >= cfg.shot_cut_jump_fraction {
                    shot_cut = true;
                    cut_reason = Some("scene_jump");
                    frame_diags.push(diag_obj(
                        "shot_cut",
                        t,
                        frame_index,
                        format!("Shot or camera cut detected at {t:.2}s."),
                        None,
                    ));
                }
            }
        }

        if shot_cut {
            self.terminate_all_active(cut_reason.unwrap_or("shot_cut"));
            rejection_reasons.push("shot_cut_terminated_tracks".to_owned());
            if self.has_seen_any_track && !cfg.allow_unanchored_post_cut_rebind {
                self.cut_blocked_slots.insert("A".to_owned());
                self.cut_blocked_slots.insert("B".to_owned());
            }
        }

        // Decay stale tracks that were already unobserved across long intervals.
        for st in &mut self.active_tracks {
            if let Some(last_t) = st.last_time {
                let dt = t - last_t;
                if dt > cfg.max_observation_gap_s {
                    st.gap_broken = true;
                    if dt > (3.0 * cfg.max_observation_gap_s).max(0.60) {
                        st.vel_px = [0.0, 0.0];
                    }
                }
            }
        }

        // Preserve first-seen slot order matching Python dict insertion order.
        let mut anchored_by_slot: Vec<(String, usize)> = Vec::new();
        let mut anchored_slot_set: HashSet<String> = HashSet::new();
        let mut consumed_idx: HashSet<usize> = HashSet::new();
        for (idx_a, anc, cand_pos) in matched_anchors {
            consumed_idx.insert(idx_a);
            if anchored_slot_set.insert(anc.slot.clone()) {
                anchored_by_slot.push((anc.slot, cand_pos));
            }
        }

        let pending_count = self.pending_anchors.len();
        let mut next_pending: Vec<TrackAnchor> = Vec::new();
        for (idx_a, anc) in self.pending_anchors.iter().enumerate() {
            if consumed_idx.contains(&idx_a) {
                continue;
            }
            if let Some(fi) = anc.frame_index {
                if fi < frame_index {
                    continue;
                }
            } else if !was_ts_reset && anc.timestamp < t - 0.15 {
                continue;
            }
            next_pending.push(anc.clone());
        }
        for (offset, anc) in all_frame_anchors[pending_count..].iter().enumerate() {
            let idx_off = pending_count + offset;
            if consumed_idx.contains(&idx_off) {
                continue;
            }
            if let Some(fi) = anc.frame_index {
                if fi <= frame_index {
                    continue;
                }
            } else if !was_ts_reset && anc.timestamp < t - 0.15 {
                continue;
            }
            next_pending.push(anc.clone());
        }
        self.pending_anchors = next_pending;

        let mut used_indices: HashSet<i64> = HashSet::new();
        let mut tracks_out: Vec<TrackedObservation> = Vec::new();
        let mut assigned_tids: HashSet<String> = HashSet::new();
        let mut candidate_costs: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        let mut chosen_map: BTreeMap<String, String> = BTreeMap::new();
        let mut pair_margin: Option<f64> = None;
        let mut identity_break = false;

        // Apply explicit anchors first (binding or re-anchoring slots explicitly).
        let had_anchors = !anchored_by_slot.is_empty();
        for (slot_name, cand_pos) in anchored_by_slot {
            let anc_cand = &candidates[cand_pos];
            self.cut_blocked_slots.remove(&slot_name);
            let existing_pos = self
                .slot_to_track
                .get(&slot_name)
                .cloned()
                .and_then(|tid| self.find_track_pos(&tid));
            let (st_pos, gap_s) = if let Some(pos) = existing_pos {
                let st = &mut self.active_tracks[pos];
                let prev_t = st.last_time;
                let gs = prev_t.map(|pt| (t - pt).max(0.0));
                st.status = if matches!(st.status, IdentityState::Occluded | IdentityState::Lost) {
                    IdentityState::Reacquired
                } else {
                    IdentityState::Confirmed
                };
                st.update(t, anc_cand, &cfg);
                (pos, gs)
            } else {
                let mut unanchored_cands: Vec<(f64, String)> = self
                    .active_tracks
                    .iter()
                    .filter(|ust| ust.slot.is_none())
                    .map(|ust| {
                        (
                            assignment_cost(ust, anc_cand, t, default_scale, &cfg),
                            ust.track_id.clone(),
                        )
                    })
                    .collect();
                unanchored_cands.sort_by(|a, b| a.0.total_cmp(&b.0));
                if let Some((best_cost, best_tid)) = unanchored_cands.first() {
                    if *best_cost <= cfg.max_innovation_torso_lengths * 2.0 {
                        let tid_owned = best_tid.clone();
                        self.terminate_track(&tid_owned, "manual_anchor_rebound");
                    }
                }
                let pos = self.create_track(
                    t,
                    anc_cand,
                    Some(slot_name),
                    IdentityState::Confirmed,
                    Some("manual_anchor".to_owned()),
                );
                (pos, None)
            };

            let st_tid = self.active_tracks[st_pos].track_id.clone();
            used_indices.insert(anc_cand.detection_index);
            assigned_tids.insert(st_tid.clone());
            chosen_map.insert(st_tid, anc_cand.detection_id.clone());
            let obs = self.make_obs(
                &self.active_tracks[st_pos],
                anc_cand,
                "manual_anchor",
                Some(0.0),
                Some(1.0),
                gap_s,
            );
            tracks_out.push(obs);
        }

        if had_anchors {
            let unanchored_ids: Vec<String> = self
                .active_tracks
                .iter()
                .filter(|st| st.slot.is_none())
                .map(|st| st.track_id.clone())
                .collect();
            if self.cut_blocked_slots.is_empty() {
                for tid in unanchored_ids {
                    self.terminate_track(&tid, "superseded_by_manual_anchor");
                }
            } else if self.active_tracks.len() > cfg.max_tracks {
                for tid in unanchored_ids {
                    if self.active_tracks.len() <= cfg.max_tracks {
                        break;
                    }
                    self.terminate_track(&tid, "superseded_by_manual_anchor");
                }
            }
        }

        let rem_cands: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| !used_indices.contains(&c.detection_index))
            .map(|(i, _)| i)
            .collect();
        let unmatched_active: Vec<String> = self
            .active_tracks
            .iter()
            .filter(|st| !assigned_tids.contains(&st.track_id))
            .map(|st| st.track_id.clone())
            .collect();

        // Record costs for trace visibility (preserving `+inf` matching Python `round(inf, 6)`).
        for tid in &unmatched_active {
            if let Some(pos) = self.find_track_pos(tid) {
                let st = &self.active_tracks[pos];
                let mut per_cand = BTreeMap::new();
                for &ci in &rem_cands {
                    let c = &candidates[ci];
                    let cost = assignment_cost(st, c, t, default_scale, &cfg);
                    let recorded = if cost.is_finite() { round6(cost) } else { cost };
                    per_cand.insert(c.detection_id.clone(), recorded);
                }
                candidate_costs.insert(tid.clone(), per_cand);
            }
        }

        // Standard gated 1-to-1 association across existing active tracks.
        if unmatched_active.len() == 2 && rem_cands.len() >= 2 {
            let pos0 = self.find_track_pos(&unmatched_active[0]).unwrap();
            let pos1 = self.find_track_pos(&unmatched_active[1]).unwrap();
            let gate0 = cfg.max_innovation_torso_lengths
                * if self.active_tracks[pos0].gap_broken {
                    1.6
                } else {
                    1.0
                };
            let gate1 = cfg.max_innovation_torso_lengths
                * if self.active_tracks[pos1].gap_broken {
                    1.6
                } else {
                    1.0
                };

            let mut feasible: Vec<(f64, usize, usize, f64, f64)> = Vec::new();
            let mut all_pairs: Vec<(f64, usize, usize)> = Vec::new();
            for &ca_idx in &rem_cands {
                let ca = &candidates[ca_idx];
                let c0 = assignment_cost(&self.active_tracks[pos0], ca, t, default_scale, &cfg);
                for &cb_idx in &rem_cands {
                    let cb = &candidates[cb_idx];
                    if cb.detection_index == ca.detection_index {
                        continue;
                    }
                    let c1 = assignment_cost(&self.active_tracks[pos1], cb, t, default_scale, &cfg);
                    if c0.is_finite() && c1.is_finite() {
                        all_pairs.push((c0 + c1, ca_idx, cb_idx));
                    }
                    if c0 <= gate0 && c1 <= gate1 {
                        feasible.push((c0 + c1, ca_idx, cb_idx, c0, c1));
                    }
                }
            }

            feasible.sort_by(|a, b| a.0.total_cmp(&b.0));
            all_pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            if let Some(&(best_total, best_a_idx, best_b_idx, cost_a, cost_b)) = feasible.first() {
                let best_a_det = candidates[best_a_idx].detection_index;
                let best_b_det = candidates[best_b_idx].detection_index;
                let mut alt_cost = f64::INFINITY;
                for &(tot, pa_idx, pb_idx) in &all_pairs {
                    if candidates[pa_idx].detection_index != best_a_det
                        || candidates[pb_idx].detection_index != best_b_det
                    {
                        alt_cost = tot;
                        break;
                    }
                }
                let margin = alt_cost - best_total;
                pair_margin = if margin.is_finite() {
                    Some(margin)
                } else {
                    None
                };
                if margin.is_finite() && margin < cfg.min_margin_torso_lengths {
                    identity_break = true;
                    self.active_tracks[pos0].status = IdentityState::Ambiguous;
                    self.active_tracks[pos1].status = IdentityState::Ambiguous;
                    rejection_reasons.push("ambiguous_identity_margin".to_owned());
                    frame_diags.push(diag_obj(
                        "ambiguous_identity",
                        t,
                        frame_index,
                        format!(
                            "Identity crossing ambiguous at {t:.2}s (margin {margin:.2} < {:.2}); marked unknown.",
                            cfg.min_margin_torso_lengths
                        ),
                        Some(margin),
                    ));
                } else {
                    for (pos, chosen_idx, innov) in
                        [(pos0, best_a_idx, cost_a), (pos1, best_b_idx, cost_b)]
                    {
                        let chosen = &candidates[chosen_idx];
                        let st = &mut self.active_tracks[pos];
                        let prev_t = st.last_time;
                        let gap_s = prev_t.map(|pt| (t - pt).max(0.0));
                        let was_missing = matches!(
                            st.status,
                            IdentityState::Occluded
                                | IdentityState::Lost
                                | IdentityState::Ambiguous
                        );
                        st.status = if was_missing {
                            IdentityState::Reacquired
                        } else {
                            IdentityState::Confirmed
                        };
                        st.gap_seconds = if was_missing { gap_s } else { None };
                        st.update(t, chosen, &cfg);
                        let st_tid = st.track_id.clone();
                        let method_lbl = if st.slot.is_some() {
                            "motion_continuity"
                        } else {
                            "post_cut_unanchored"
                        };
                        let st_gap = st.gap_seconds;
                        used_indices.insert(chosen.detection_index);
                        assigned_tids.insert(st_tid.clone());
                        chosen_map.insert(st_tid, chosen.detection_id.clone());
                        let obs = self.make_obs(
                            &self.active_tracks[pos],
                            chosen,
                            method_lbl,
                            Some(innov),
                            pair_margin,
                            st_gap,
                        );
                        tracks_out.push(obs);
                    }
                }
            } else if long_gap || shot_cut {
                identity_break = true;
                rejection_reasons.push("no_feasible_pair_within_gate".to_owned());
            }
        } else if !rem_cands.is_empty() && !unmatched_active.is_empty() {
            if unmatched_active.len() == 1 {
                let pos = self.find_track_pos(&unmatched_active[0]).unwrap();
                let gate = cfg.max_innovation_torso_lengths
                    * if self.active_tracks[pos].gap_broken {
                        1.6
                    } else {
                        1.0
                    };
                let mut scored: Vec<(f64, usize)> = rem_cands
                    .iter()
                    .map(|&ci| {
                        (
                            assignment_cost(
                                &self.active_tracks[pos],
                                &candidates[ci],
                                t,
                                default_scale,
                                &cfg,
                            ),
                            ci,
                        )
                    })
                    .collect();
                scored.sort_by(|a, b| a.0.total_cmp(&b.0));
                let (cost, chosen_idx) = scored[0];
                if cost <= gate {
                    let chosen = &candidates[chosen_idx];
                    let st = &mut self.active_tracks[pos];
                    let prev_t = st.last_time;
                    let gap_s = prev_t.map(|pt| (t - pt).max(0.0));
                    let was_missing = matches!(
                        st.status,
                        IdentityState::Occluded | IdentityState::Lost | IdentityState::Ambiguous
                    );
                    st.status = if was_missing {
                        IdentityState::Reacquired
                    } else {
                        IdentityState::Confirmed
                    };
                    st.gap_seconds = if was_missing { gap_s } else { None };
                    st.update(t, chosen, &cfg);
                    let st_tid = st.track_id.clone();
                    let method_lbl = if st.slot.is_some() {
                        "motion_continuity"
                    } else {
                        "post_cut_unanchored"
                    };
                    let st_gap = st.gap_seconds;
                    used_indices.insert(chosen.detection_index);
                    assigned_tids.insert(st_tid.clone());
                    chosen_map.insert(st_tid, chosen.detection_id.clone());
                    let obs = self.make_obs(
                        &self.active_tracks[pos],
                        chosen,
                        method_lbl,
                        Some(cost),
                        None,
                        st_gap,
                    );
                    tracks_out.push(obs);
                } else {
                    rejection_reasons.push("single_track_gate_exceeded".to_owned());
                }
            } else if unmatched_active.len() == 2 && rem_cands.len() == 1 {
                let pos0 = self.find_track_pos(&unmatched_active[0]).unwrap();
                let pos1 = self.find_track_pos(&unmatched_active[1]).unwrap();
                let cand = &candidates[rem_cands[0]];
                let c0 = assignment_cost(&self.active_tracks[pos0], cand, t, default_scale, &cfg);
                let c1 = assignment_cost(&self.active_tracks[pos1], cand, t, default_scale, &cfg);
                let diff = (c0 - c1).abs();
                pair_margin = if diff.is_finite() { Some(diff) } else { None };
                if c0.min(c1) <= cfg.max_innovation_torso_lengths
                    && diff >= cfg.min_margin_torso_lengths
                {
                    let (pos, innov) = if c0 < c1 { (pos0, c0) } else { (pos1, c1) };
                    let st = &mut self.active_tracks[pos];
                    let prev_t = st.last_time;
                    let gap_s = prev_t.map(|pt| (t - pt).max(0.0));
                    let was_missing = matches!(
                        st.status,
                        IdentityState::Occluded | IdentityState::Lost | IdentityState::Ambiguous
                    );
                    st.status = if was_missing {
                        IdentityState::Reacquired
                    } else {
                        IdentityState::Confirmed
                    };
                    st.gap_seconds = if was_missing { gap_s } else { None };
                    st.update(t, cand, &cfg);
                    let st_tid = st.track_id.clone();
                    let method_lbl = if st.slot.is_some() {
                        "motion_continuity"
                    } else {
                        "post_cut_unanchored"
                    };
                    let st_gap = st.gap_seconds;
                    used_indices.insert(cand.detection_index);
                    assigned_tids.insert(st_tid.clone());
                    chosen_map.insert(st_tid, cand.detection_id.clone());
                    let obs = self.make_obs(
                        &self.active_tracks[pos],
                        cand,
                        method_lbl,
                        Some(innov),
                        Some(diff),
                        st_gap,
                    );
                    tracks_out.push(obs);
                } else {
                    identity_break = true;
                    self.active_tracks[pos0].status = IdentityState::Ambiguous;
                    self.active_tracks[pos1].status = IdentityState::Ambiguous;
                    rejection_reasons.push("single_candidate_ambiguous_between_tracks".to_owned());
                }
            }
        }

        // Update unobserved active tracks as occluded or lost.
        for st in &mut self.active_tracks {
            if !assigned_tids.contains(&st.track_id) && st.status != IdentityState::Ambiguous {
                let gap_s = st.last_time.map_or(0.0, |lt| (t - lt).max(0.0));
                st.gap_seconds = Some(gap_s);
                st.status = if gap_s <= cfg.max_observation_gap_s {
                    IdentityState::Occluded
                } else {
                    IdentityState::Lost
                };
                if st.status == IdentityState::Lost {
                    st.gap_broken = true;
                }
            }
        }

        // Initialize new tracks for unused candidates.
        let mut ordered_unused: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| !used_indices.contains(&c.detection_index))
            .map(|(i, _)| i)
            .collect();
        if !ordered_unused.is_empty() {
            ordered_unused.sort_by(|&ia, &ib| {
                let ca = &candidates[ia];
                let cb = &candidates[ib];
                let xa = ca.hip_px.map_or(ca.bbox[0], |h| h[0]);
                let xb = cb.hip_px.map_or(cb.bbox[0], |h| h[0]);
                xa.total_cmp(&xb)
                    .then_with(|| ca.detection_index.cmp(&cb.detection_index))
            });
            let mut cursor = 0;
            if !self.cut_blocked_slots.is_empty() {
                identity_break = true;
                rejection_reasons.push("post_cut_unanchored_slots".to_owned());
                while cursor < ordered_unused.len() && self.active_tracks.len() < cfg.max_tracks {
                    let chosen = &candidates[ordered_unused[cursor]];
                    cursor += 1;
                    let pos = self.create_track(
                        t,
                        chosen,
                        None,
                        IdentityState::Tentative,
                        Some(cut_reason.unwrap_or("post_cut").to_owned()),
                    );
                    let st_tid = self.active_tracks[pos].track_id.clone();
                    used_indices.insert(chosen.detection_index);
                    assigned_tids.insert(st_tid.clone());
                    chosen_map.insert(st_tid, chosen.detection_id.clone());
                    let obs = self.make_obs(
                        &self.active_tracks[pos],
                        chosen,
                        "post_cut_unanchored",
                        None,
                        None,
                        None,
                    );
                    tracks_out.push(obs);
                }
            } else {
                if !self.slot_to_track.contains_key("A") && cursor < ordered_unused.len() {
                    let chosen_a = &candidates[ordered_unused[cursor]];
                    cursor += 1;
                    let pos_a = self.create_track(
                        t,
                        chosen_a,
                        Some("A".to_owned()),
                        IdentityState::Confirmed,
                        None,
                    );
                    let st_tid = self.active_tracks[pos_a].track_id.clone();
                    used_indices.insert(chosen_a.detection_index);
                    assigned_tids.insert(st_tid.clone());
                    chosen_map.insert(st_tid, chosen_a.detection_id.clone());
                    let obs = self.make_obs(
                        &self.active_tracks[pos_a],
                        chosen_a,
                        "motion_continuity",
                        Some(0.0),
                        None,
                        None,
                    );
                    tracks_out.push(obs);
                }
                if !self.slot_to_track.contains_key("B")
                    && cursor < ordered_unused.len()
                    && self.active_tracks.len() < cfg.max_tracks
                {
                    let chosen_b = &candidates[ordered_unused[cursor]];
                    let pos_b = self.create_track(
                        t,
                        chosen_b,
                        Some("B".to_owned()),
                        IdentityState::Confirmed,
                        None,
                    );
                    let st_tid = self.active_tracks[pos_b].track_id.clone();
                    used_indices.insert(chosen_b.detection_index);
                    assigned_tids.insert(st_tid.clone());
                    chosen_map.insert(st_tid, chosen_b.detection_id.clone());
                    let obs = self.make_obs(
                        &self.active_tracks[pos_b],
                        chosen_b,
                        "motion_continuity",
                        Some(0.0),
                        None,
                        None,
                    );
                    tracks_out.push(obs);
                }
            }
        }

        if !self.cut_blocked_slots.is_empty()
            && (shot_cut || tracks_out.iter().any(|tr| tr.slot.is_none()))
        {
            identity_break = true;
        }

        let remaining_unassigned: Vec<TrackCandidate> = candidates
            .iter()
            .filter(|c| !used_indices.contains(&c.detection_index))
            .cloned()
            .collect();
        let trace = AssignmentTrace {
            frame_index,
            timestamp: t,
            candidate_ids: candidates.iter().map(|c| c.detection_id.clone()).collect(),
            candidate_costs,
            chosen_assignments: chosen_map,
            unassigned_detection_ids: remaining_unassigned
                .iter()
                .map(|c| c.detection_id.clone())
                .collect(),
            margin: pair_margin,
            shot_cut,
            identity_break,
            rejection_reasons,
        };
        let frame = TrackedFrame {
            frame_index,
            timestamp: t,
            width,
            height,
            tracks: tracks_out,
            unassigned_candidates: remaining_unassigned,
            slot_map: self.slot_to_track.clone(),
            shot_cut,
            identity_break,
            diagnostics: frame_diags.clone(),
            trace: Some(trace.clone()),
        };

        let cap = self.config.max_history_frames;
        {
            let frames_undo = self.active_tx.as_mut().map(|tx| &mut tx.frames);
            push_bounded_tracked(&mut self.frames, frames_undo, frame.clone(), cap);
        }
        for d in frame_diags {
            let diag_undo = self.active_tx.as_mut().map(|tx| &mut tx.diagnostics);
            push_bounded_tracked(&mut self.diagnostics, diag_undo, d, cap);
        }
        {
            let trace_undo = self.active_tx.as_mut().map(|tx| &mut tx.traces);
            push_bounded_tracked(&mut self.traces, trace_undo, trace, cap);
        }
        Ok(frame)
    }

    /// Filter, deduplicate, and track poses from a [`FrameObservation`].
    pub fn process_observation(
        &mut self,
        frame_index: i64,
        observation: &FrameObservation,
        analysis_region: Option<AnalysisRegion>,
        anchors: &[TrackAnchor],
    ) -> Result<TrackedFrame, CoreError> {
        let cands = filter_and_deduplicate_poses(
            observation,
            self.config.confidence,
            self.config.min_torso_fraction,
            self.config.duplicate_max_distance_torso_lengths,
            analysis_region,
        );
        self.process_candidates(
            frame_index,
            observation.timestamp,
            observation.width,
            observation.height,
            &cands,
            anchors,
        )
    }

    /// Begin an O(delta)-history transaction prior to processing one frame and downstream callbacks.
    pub(crate) fn begin_rollback_tx(&mut self) {
        self.active_tx = Some(TrackerTx {
            pending_anchors: self.pending_anchors.clone(),
            next_track_seq: self.next_track_seq,
            active_tracks: self.active_tracks.clone(),
            slot_to_track: self.slot_to_track.clone(),
            has_seen_any_track: self.has_seen_any_track,
            cut_blocked_slots: self.cut_blocked_slots.clone(),
            prev_ts: self.prev_ts,
            terminated_ids: DequeUndo::new(self.terminated_ids.len()),
            frames: DequeUndo::new(self.frames.len()),
            diagnostics: DequeUndo::new(self.diagnostics.len()),
            traces: DequeUndo::new(self.traces.len()),
        });
    }

    /// Commit the active transaction cleanly once all downstream per-frame operations succeed.
    pub(crate) fn commit_rollback_tx(&mut self) {
        self.active_tx = None;
    }

    /// Restore tracker state cleanly when a downstream per-frame operation fails mid-frame.
    pub(crate) fn rollback_tx(&mut self) {
        let Some(tx) = self.active_tx.take() else {
            return;
        };
        self.pending_anchors = tx.pending_anchors;
        self.next_track_seq = tx.next_track_seq;
        self.active_tracks = tx.active_tracks;
        self.slot_to_track = tx.slot_to_track;
        self.has_seen_any_track = tx.has_seen_any_track;
        self.cut_blocked_slots = tx.cut_blocked_slots;
        self.prev_ts = tx.prev_ts;
        tx.terminated_ids.rollback(&mut self.terminated_ids);
        tx.frames.rollback(&mut self.frames);
        tx.diagnostics.rollback(&mut self.diagnostics);
        tx.traces.rollback(&mut self.traces);
    }
}

/// Delta transaction enabling O(per-frame delta) rollback of a [`SessionTracker`] step.
#[derive(Debug, Clone)]
struct TrackerTx {
    pending_anchors: Vec<TrackAnchor>,
    next_track_seq: u64,
    active_tracks: Vec<TrackState>,
    slot_to_track: BTreeMap<String, String>,
    has_seen_any_track: bool,
    cut_blocked_slots: BTreeSet<String>,
    prev_ts: Option<f64>,
    terminated_ids: DequeUndo<String>,
    frames: DequeUndo<TrackedFrame>,
    diagnostics: DequeUndo<Map<String, Value>>,
    traces: DequeUndo<AssignmentTrace>,
}

/// Track persistent identities across an ordered sequence of `(frame_index, FrameObservation)`.
pub fn track_sequence(
    observations: &[(i64, FrameObservation)],
    session_id: &str,
    config: TrackingConfig,
    anchors: &[TrackAnchor],
    analysis_region: Option<AnalysisRegion>,
) -> Result<TrackingResult, CoreError> {
    let mut tracker = SessionTracker::new(session_id, config, anchors)?;
    let mut indexed: Vec<usize> = (0..observations.len()).collect();
    indexed.sort_by(|&a, &b| {
        observations[a]
            .1
            .timestamp
            .total_cmp(&observations[b].1.timestamp)
            .then_with(|| observations[a].0.cmp(&observations[b].0))
    });

    let mut frames_acc: Vec<TrackedFrame> = Vec::with_capacity(observations.len());
    let mut diags_acc: Vec<Map<String, Value>> = Vec::new();
    let mut traces_acc: Vec<AssignmentTrace> = Vec::with_capacity(observations.len());
    let mut seen_track_order: Vec<String> = Vec::new();
    let mut seen_track_set: HashSet<String> = HashSet::new();

    for idx in indexed {
        let (frame_index, ref obs) = observations[idx];
        let fr = tracker.process_observation(frame_index, obs, analysis_region, &[])?;
        diags_acc.extend(fr.diagnostics.iter().cloned());
        if let Some(ref tr) = fr.trace {
            traces_acc.push(tr.clone());
        }
        for tr in &fr.tracks {
            if seen_track_set.insert(tr.track_id.clone()) {
                seen_track_order.push(tr.track_id.clone());
            }
        }
        frames_acc.push(fr);
    }

    let active_at_end: HashSet<String> = tracker.active_track_ids().into_iter().collect();
    let terminated: Vec<String> = seen_track_order
        .into_iter()
        .filter(|tid| !active_at_end.contains(tid))
        .collect();

    Ok(TrackingResult {
        session_id: tracker.session_id().to_owned(),
        frames: frames_acc,
        diagnostics: diags_acc,
        traces: traces_acc,
        terminated_track_ids: terminated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_pose(
        cx: f64,
        cy: f64,
        torso_h: f64,
        origin: PoseOrigin,
    ) -> BTreeMap<String, Landmark> {
        let sy = cy - torso_h * 0.5;
        let hy = cy + torso_h * 0.5;
        let sw = 0.08;
        let mut m = BTreeMap::new();
        let lm = |x: f64, y: f64, v: f64| Landmark::new(x, y, Some(v), Some(v), None, origin);
        m.insert("nose".to_owned(), lm(cx, sy - 0.08, 0.98));
        m.insert("left_ear".to_owned(), lm(cx - 0.02, sy - 0.08, 0.96));
        m.insert("right_ear".to_owned(), lm(cx + 0.02, sy - 0.08, 0.96));
        m.insert("left_shoulder".to_owned(), lm(cx - sw * 0.5, sy, 0.98));
        m.insert("right_shoulder".to_owned(), lm(cx + sw * 0.5, sy, 0.98));
        m.insert("left_hip".to_owned(), lm(cx - sw * 0.45, hy, 0.98));
        m.insert("right_hip".to_owned(), lm(cx + sw * 0.45, hy, 0.98));
        m.insert("left_knee".to_owned(), lm(cx - 0.03, hy + 0.14, 0.95));
        m.insert("right_knee".to_owned(), lm(cx + 0.03, hy + 0.14, 0.95));
        m.insert("left_ankle".to_owned(), lm(cx - 0.03, hy + 0.28, 0.94));
        m.insert("right_ankle".to_owned(), lm(cx + 0.03, hy + 0.28, 0.94));
        m
    }

    #[test]
    fn crossing_and_duplicate_suppression_preserves_slots() {
        let mut obs_list = Vec::new();
        for i in 0..25 {
            let t = (i as f64) * 0.1;
            let xa = 0.20 + 0.02 * (i as f64);
            let xb = 0.78 - 0.02 * (i as f64);
            let pa = sample_pose(xa, 0.47, 0.24, PoseOrigin::Detected);
            let pb = sample_pose(xb, 0.53, 0.20, PoseOrigin::Detected);
            let mut poses = if i % 2 == 1 {
                vec![pb, pa]
            } else {
                vec![pa, pb]
            };
            if i == 5 {
                poses.push(sample_pose(xa + 0.004, 0.474, 0.24, PoseOrigin::Detected));
            }
            obs_list.push((
                i,
                FrameObservation {
                    timestamp: t,
                    width: 640,
                    height: 480,
                    poses,
                    world_poses: Vec::new(),
                    pose_origins: Vec::new(),
                },
            ));
        }
        let res = track_sequence(
            &obs_list,
            "cross-rust",
            TrackingConfig::default(),
            &[],
            None,
        )
        .expect("track_sequence");
        assert_eq!(res.frames.len(), 25);
        assert!(res.terminated_track_ids.is_empty());
        for (i, fr) in res.frames.iter().enumerate() {
            let expected_xa = (0.20 + 0.02 * (i as f64)) * 639.0;
            let expected_xb = (0.78 - 0.02 * (i as f64)) * 639.0;
            let tr_a = fr
                .tracks
                .iter()
                .find(|tr| tr.slot.as_deref() == Some("A"))
                .unwrap();
            let tr_b = fr
                .tracks
                .iter()
                .find(|tr| tr.slot.as_deref() == Some("B"))
                .unwrap();
            assert!((tr_a.candidate.hip_px.unwrap()[0] - expected_xa).abs() < 1e-6);
            assert!((tr_b.candidate.hip_px.unwrap()[0] - expected_xb).abs() < 1e-6);
        }
    }

    #[test]
    fn shot_cut_retires_ids_and_atomic_anchor_conflict_preserves_state() {
        let anchors = vec![
            TrackAnchor {
                slot: "A".to_owned(),
                timestamp: 2.5,
                frame_index: Some(1),
                hip_xy: None,
                pose_index: Some(0),
            },
            TrackAnchor {
                slot: "B".to_owned(),
                timestamp: 2.5,
                frame_index: Some(1),
                hip_xy: Some([0.70, 0.62]),
                pose_index: None,
            },
        ];
        let mut tr =
            SessionTracker::new("atomic-cut", TrackingConfig::default(), &anchors).expect("init");
        let f0 = FrameObservation {
            timestamp: 0.0,
            width: 640,
            height: 480,
            poses: vec![
                sample_pose(0.30, 0.50, 0.24, PoseOrigin::Detected),
                sample_pose(0.70, 0.50, 0.24, PoseOrigin::Detected),
            ],
            world_poses: Vec::new(),
            pose_origins: Vec::new(),
        };
        tr.process_observation(0, &f0, None, &[]).expect("f0");

        let f1_conflict = FrameObservation {
            timestamp: 2.5,
            width: 640,
            height: 480,
            poses: vec![
                sample_pose(0.70, 0.50, 0.24, PoseOrigin::Detected),
                sample_pose(0.30, 0.50, 0.24, PoseOrigin::Detected),
            ],
            world_poses: Vec::new(),
            pose_origins: Vec::new(),
        };
        assert!(tr.process_observation(1, &f1_conflict, None, &[]).is_err());
        assert!(tr.terminated_track_ids().is_empty());

        let f1_ok = FrameObservation {
            timestamp: 2.5,
            width: 640,
            height: 480,
            poses: vec![
                sample_pose(0.30, 0.50, 0.24, PoseOrigin::Detected),
                sample_pose(0.70, 0.50, 0.24, PoseOrigin::Detected),
            ],
            world_poses: Vec::new(),
            pose_origins: Vec::new(),
        };
        let cut_ok = tr.process_observation(1, &f1_ok, None, &[]).expect("f1_ok");
        assert!(cut_ok.shot_cut);
        assert!(!cut_ok.identity_break);
        assert_eq!(cut_ok.slot_map.get("A").map(String::as_str), Some("t003"));
        assert_eq!(cut_ok.slot_map.get("B").map(String::as_str), Some("t004"));
        assert_eq!(tr.terminated_track_ids(), vec!["t001", "t002"]);
    }

    #[test]
    fn tx_rollback_preserves_exact_deques_across_caps_and_unbounded_churn() {
        for cap in [None, Some(2), Some(1), Some(0)] {
            let cfg = TrackingConfig {
                max_history_frames: cap,
                ..TrackingConfig::default()
            };
            let mut tr = SessionTracker::new("tx-cap", cfg, &[]).expect("init");
            let p_pair = FrameObservation {
                timestamp: 0.0,
                width: 640,
                height: 480,
                poses: vec![
                    sample_pose(0.25, 0.50, 0.24, PoseOrigin::Detected),
                    sample_pose(0.75, 0.50, 0.24, PoseOrigin::Detected),
                ],
                world_poses: Vec::new(),
                pose_origins: Vec::new(),
            };
            tr.process_observation(0, &p_pair, None, &[]).expect("f0");
            // Frame 1 at +2.0s triggers shot_cut -> terminates t001 & t002 + emits diagnostic.
            let p_cut1 = FrameObservation {
                timestamp: 2.0,
                width: 640,
                height: 480,
                poses: vec![
                    sample_pose(0.25, 0.50, 0.24, PoseOrigin::Detected),
                    sample_pose(0.75, 0.50, 0.24, PoseOrigin::Detected),
                ],
                world_poses: Vec::new(),
                pose_origins: Vec::new(),
            };
            tr.process_observation(1, &p_cut1, None, &[]).expect("f1");

            let before_terminated = tr.terminated_track_ids();
            let before_active = tr.active_track_ids();
            let before_diags = tr.diagnostics();
            let before_traces = tr.traces();
            let before_result = tr.result();

            tr.begin_rollback_tx();
            let p_cut2 = FrameObservation {
                timestamp: 4.0,
                width: 640,
                height: 480,
                poses: vec![
                    sample_pose(0.25, 0.50, 0.24, PoseOrigin::Detected),
                    sample_pose(0.75, 0.50, 0.24, PoseOrigin::Detected),
                ],
                world_poses: Vec::new(),
                pose_origins: Vec::new(),
            };
            tr.process_observation(2, &p_cut2, None, &[]).expect("f2");
            tr.rollback_tx();

            assert_eq!(tr.terminated_track_ids(), before_terminated);
            assert_eq!(tr.active_track_ids(), before_active);
            assert_eq!(tr.diagnostics(), before_diags);
            assert_eq!(tr.traces(), before_traces);
            assert_eq!(tr.result().frames.len(), before_result.frames.len());
        }

        // Unbounded churn regression: > 2,000 terminated tracks under max_history_frames=None,
        // then rollback a multi-termination frame cleanly.
        let cfg_unbounded = TrackingConfig {
            max_history_frames: None,
            ..TrackingConfig::default()
        };
        let mut churn = SessionTracker::new("tx-churn", cfg_unbounded, &[]).expect("init");
        for step in 0_i64..1050 {
            let obs = FrameObservation {
                timestamp: (step as f64) * 2.0,
                width: 640,
                height: 480,
                poses: vec![
                    sample_pose(0.25, 0.50, 0.24, PoseOrigin::Detected),
                    sample_pose(0.75, 0.50, 0.24, PoseOrigin::Detected),
                ],
                world_poses: Vec::new(),
                pose_origins: Vec::new(),
            };
            churn
                .process_observation(step, &obs, None, &[])
                .expect("step");
        }
        let term_before = churn.terminated_track_ids();
        assert!(term_before.len() >= 2000);
        let frames_before = churn.result().frames.len();
        let diags_before = churn.diagnostics().len();

        churn.begin_rollback_tx();
        let extra = FrameObservation {
            timestamp: 1050.0 * 2.0,
            width: 640,
            height: 480,
            poses: vec![
                sample_pose(0.25, 0.50, 0.24, PoseOrigin::Detected),
                sample_pose(0.75, 0.50, 0.24, PoseOrigin::Detected),
            ],
            world_poses: Vec::new(),
            pose_origins: Vec::new(),
        };
        churn
            .process_observation(1050, &extra, None, &[])
            .expect("extra");
        assert!(churn.terminated_track_ids().len() > term_before.len());
        churn.rollback_tx();

        assert_eq!(churn.terminated_track_ids().len(), term_before.len());
        assert_eq!(churn.terminated_track_ids(), term_before);
        assert_eq!(churn.result().frames.len(), frames_before);
        assert_eq!(churn.diagnostics().len(), diags_before);
    }
}
