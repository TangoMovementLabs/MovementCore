//! PyO3 native extension (`movement_core._native`) for MovementCore (`MC-RUST-001` Stage R6).

use std::collections::BTreeMap;
use std::sync::Mutex;

use movement_core::{
    AnalysisRegion, BaselineConfig, CONTRACT_VERSION, CoordinateSystem, CoreError, ENGINE_BACKEND,
    EvalKey, FrameObservation, FrameToEnvelopeOptions, IdentityState, KeyedTemporalEvent, Landmark,
    NativePipelineSession, PipelineConfig, PipelineError, PipelineFrameResult, PipelineHostCompute,
    PoseOrigin, QualityResult, SagittalAngles, SessionTracker, TemporalConfig, TemporalEvaluator,
    TemporalEvent, TemporalThreshold, TimeInterval, TrackAnchor, TrackCandidate, TrackingConfig,
    VERSION, are_near_duplicate_candidates, calculate, canonical_xy, check_repeatability,
    envelope_to_frame_observation, estimate_baseline, exponential_smooth_step,
    extract_pose_candidate, filter_and_deduplicate_candidates, filter_and_deduplicate_poses,
    frame_observation_to_envelope, infer_pose_origin, normalize_pose_origin,
    parse_observation_json, parse_sequence_json, parse_tracking_frame_observation_json,
    parse_tracking_landmark_map_json, pixel, reliable, seconds_to_timestamp_ms,
    serialize_observation_json, serialize_sequence_json, smooth_series_batch, smooth_series_causal,
    summarize_intervals, tag_pose_origin, timestamp_ms_to_seconds, torso_axis_alignment,
    validate_anchors, wrapped, wrapped_i64,
};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use movement_core::metrics::{
    ComputeError, EvalContext, ExecOptions, HostCompute, MetricDefinition, MetricError,
    MetricExecutionPlan, MetricPayload, MetricRegistry, MetricValue, parse_host_metric_value_json,
    parse_metric_pose_json,
};

type LandmarkTuple = (f64, f64, Option<f64>, Option<f64>);
type FullLandmarkEntry = (
    String,
    f64,
    f64,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    String,
);

fn core_err_to_py(err: CoreError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn check_json_size(payload: &str, label: &str) -> PyResult<()> {
    if payload.len() > movement_core::contracts::MAX_JSON_BYTES {
        return Err(PyValueError::new_err(format!(
            "{label} JSON exceeds maximum size ({} bytes)",
            movement_core::contracts::MAX_JSON_BYTES
        )));
    }
    Ok(())
}

fn tuple_to_landmark(t: LandmarkTuple) -> Landmark {
    Landmark::new(t.0, t.1, t.2, t.3, None, PoseOrigin::Detected)
}

/// Immutable native landmark DTO exposed from Rust.
#[pyclass(frozen, get_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct NativeLandmark {
    pub x: f64,
    pub y: f64,
    pub visibility: Option<f64>,
    pub presence: Option<f64>,
    pub z: Option<f64>,
    pub origin: String,
}

#[pymethods]
impl NativeLandmark {
    #[new]
    #[pyo3(signature = (x, y, visibility=None, presence=None, z=None, origin="detected"))]
    fn new(
        x: f64,
        y: f64,
        visibility: Option<f64>,
        presence: Option<f64>,
        z: Option<f64>,
        origin: &str,
    ) -> Self {
        let normalized = normalize_pose_origin(Some(origin), PoseOrigin::Detected);
        Self {
            x,
            y,
            visibility,
            presence,
            z,
            origin: normalized.as_str().to_owned(),
        }
    }

    fn pixel_xy(&self, width: f64, height: f64) -> (f64, f64) {
        let lm = Landmark::new(
            self.x,
            self.y,
            self.visibility,
            self.presence,
            self.z,
            normalize_pose_origin(Some(&self.origin), PoseOrigin::Detected),
        );
        let [px, py] = pixel(&lm, width, height);
        (px, py)
    }
}

/// Convert normalized `(x, y)` into y-up pixel coordinates `(x * width, -y * height)`.
#[pyfunction]
fn pixel_xy(x: f64, y: f64, width: f64, height: f64) -> (f64, f64) {
    let lm = Landmark::new(x, y, None, None, None, PoseOrigin::Detected);
    let [px, py] = pixel(&lm, width, height);
    (px, py)
}

/// Wrap an angle in degrees matching Python `(angle + 180) % 360 - 180`.
///
/// Preserves exact integer modulo semantics for all Python `__index__` integer types
/// (`int`, `bool`, NumPy integer scalars including `np.int64`/`np.uint64` beyond `2^53`)
/// and IEEE-754 `f64` semantics for floats.
#[pyfunction]
fn wrapped_deg(py: Python<'_>, angle: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    if angle.hasattr("__index__")? {
        let py_int = angle.call_method0("__index__")?;
        let reduced: i64 = if let Ok(v) = py_int.extract::<i64>() {
            v
        } else {
            py_int.rem(360_i64)?.extract::<i64>()?
        };
        return wrapped_i64(reduced).into_py_any(py);
    }
    let f = angle.extract::<f64>()?;
    wrapped(f).into_py_any(py)
}

/// Evaluate landmark reliability gate in Rust.
#[pyfunction]
fn reliable_landmark(
    x: f64,
    y: f64,
    visibility: Option<f64>,
    presence: Option<f64>,
    confidence: f64,
) -> bool {
    let lm = Landmark::new(x, y, visibility, presence, None, PoseOrigin::Detected);
    reliable(Some(&lm), confidence)
}

/// Compute sagittal posture angles `(head_forward, head_inclination, trunk_inclination)` in Rust.
#[pyfunction]
fn calculate_angles(
    ear: (f64, f64),
    shoulder: (f64, f64),
    hip: (f64, f64),
    facing: &str,
) -> PyResult<(f64, f64, f64)> {
    let res = calculate(
        [ear.0, ear.1],
        [shoulder.0, shoulder.1],
        [hip.0, hip.1],
        facing,
    )
    .map_err(core_err_to_py)?;
    Ok((
        res.head_forward,
        res.head_inclination,
        res.trunk_inclination,
    ))
}

/// Compute screen-space torso-axis alignment `(tilt, sh_x, sh_y, hip_x, hip_y)` in Rust.
#[pyfunction]
fn torso_axis_alignment_xy(
    left_shoulder: Option<LandmarkTuple>,
    right_shoulder: Option<LandmarkTuple>,
    left_hip: Option<LandmarkTuple>,
    right_hip: Option<LandmarkTuple>,
    width: f64,
    height: f64,
    confidence: f64,
) -> Option<(f64, f64, f64, f64, f64)> {
    let ls = left_shoulder.map(tuple_to_landmark);
    let rs = right_shoulder.map(tuple_to_landmark);
    let lh = left_hip.map(tuple_to_landmark);
    let rh = right_hip.map(tuple_to_landmark);
    let res = torso_axis_alignment(
        ls.as_ref(),
        rs.as_ref(),
        lh.as_ref(),
        rh.as_ref(),
        width,
        height,
        confidence,
    )?;
    Some((
        res.tilt_degrees,
        res.shoulder_midpoint.x,
        res.shoulder_midpoint.y,
        res.hip_midpoint.x,
        res.hip_midpoint.y,
    ))
}

/// Normalize an optional pose provenance string into a canonical `PoseOrigin` string.
#[pyfunction]
#[pyo3(signature = (value, default="detected"))]
fn normalize_pose_origin_str(value: Option<&str>, default: &str) -> String {
    let fallback = PoseOrigin::parse(default).unwrap_or(PoseOrigin::Detected);
    normalize_pose_origin(value, fallback).as_str().to_owned()
}

/// Infer pose-level provenance from constituent landmark origin strings.
#[pyfunction]
#[pyo3(signature = (origins, default="detected"))]
fn infer_pose_origin_list(origins: Vec<Option<String>>, default: &str) -> String {
    let fallback = PoseOrigin::parse(default).unwrap_or(PoseOrigin::Detected);
    let refs: Vec<Option<&str>> = origins.iter().map(|o| o.as_deref()).collect();
    infer_pose_origin(&refs, fallback).as_str().to_owned()
}

/// Stamp every landmark entry in a pose with canonicalized `origin` in Rust.
#[pyfunction]
fn tag_pose_origin_entries(
    entries: Vec<FullLandmarkEntry>,
    origin: &str,
) -> PyResult<Vec<FullLandmarkEntry>> {
    let target = PoseOrigin::parse(origin)
        .ok_or_else(|| PyValueError::new_err(format!("Unsupported pose_origin: {origin:?}")))?;
    let mut pose = BTreeMap::new();
    for (name, x, y, vis, pres, z, orig) in entries {
        pose.insert(
            name,
            Landmark::new(
                x,
                y,
                vis,
                pres,
                z,
                normalize_pose_origin(Some(&orig), PoseOrigin::Detected),
            ),
        );
    }
    let tagged = tag_pose_origin(&pose, target);
    Ok(tagged
        .into_iter()
        .map(|(name, lm)| {
            (
                name,
                lm.x,
                lm.y,
                lm.visibility,
                lm.presence,
                lm.z,
                lm.origin.as_str().to_owned(),
            )
        })
        .collect())
}

/// Convert non-negative finite seconds into integer milliseconds (round-ties-to-even).
#[pyfunction]
fn seconds_to_ms(seconds: f64) -> PyResult<i64> {
    seconds_to_timestamp_ms(seconds).map_err(core_err_to_py)
}

/// Convert non-negative integer milliseconds into seconds.
#[pyfunction]
fn ms_to_seconds(timestamp_ms: i64) -> PyResult<f64> {
    timestamp_ms_to_seconds(timestamp_ms).map_err(core_err_to_py)
}

/// Parse, validate, and canonically re-serialize an `ObservationEnvelope` JSON payload in Rust.
#[pyfunction]
#[pyo3(signature = (payload, strict=true))]
fn validate_observation_json(payload: &str, strict: bool) -> PyResult<String> {
    let env = parse_observation_json(payload, strict).map_err(core_err_to_py)?;
    serialize_observation_json(&env).map_err(core_err_to_py)
}

/// Parse, validate, and canonically re-serialize an `ObservationSequence` JSON payload in Rust.
#[pyfunction]
#[pyo3(signature = (payload, strict=true))]
fn validate_sequence_json(payload: &str, strict: bool) -> PyResult<String> {
    let seq = parse_sequence_json(payload, strict).map_err(core_err_to_py)?;
    serialize_sequence_json(&seq).map_err(core_err_to_py)
}

/// Adapt a legacy `FrameObservation` JSON payload into a validated `ObservationEnvelope` JSON string in Rust.
#[pyfunction]
#[pyo3(signature = (
    payload,
    session_id="legacy",
    provider="legacy",
    model_version="unknown",
    landmark_schema="compat_19",
    model_hash=None,
    coordinate_system="image_normalized",
    calibration_ref=None
))]
#[allow(clippy::too_many_arguments)]
fn frame_json_to_envelope_json(
    payload: &str,
    session_id: &str,
    provider: &str,
    model_version: &str,
    landmark_schema: &str,
    model_hash: Option<&str>,
    coordinate_system: &str,
    calibration_ref: Option<&str>,
) -> PyResult<String> {
    if payload.len() > movement_core::contracts::MAX_JSON_BYTES {
        return Err(PyValueError::new_err(format!(
            "FrameObservation JSON exceeds maximum size ({} bytes)",
            movement_core::contracts::MAX_JSON_BYTES
        )));
    }
    let cs = CoordinateSystem::parse(coordinate_system).ok_or_else(|| {
        PyValueError::new_err(format!(
            "frame_observation_to_envelope only supports coordinate_system='image_normalized' (got {coordinate_system:?})"
        ))
    })?;
    let frame: FrameObservation = serde_json::from_str(payload)
        .map_err(|e| PyValueError::new_err(format!("Invalid FrameObservation payload: {e}")))?;
    let opts = FrameToEnvelopeOptions {
        session_id: session_id.to_owned(),
        provider: provider.to_owned(),
        model_version: model_version.to_owned(),
        landmark_schema: landmark_schema.to_owned(),
        model_hash: model_hash.map(str::to_owned),
        coordinate_system: cs,
        calibration_ref: calibration_ref.map(str::to_owned),
    };
    let env = frame_observation_to_envelope(&frame, &opts).map_err(core_err_to_py)?;
    serialize_observation_json(&env).map_err(core_err_to_py)
}

/// Validate an `ObservationEnvelope` JSON payload and convert to `FrameObservation` JSON in Rust.
#[pyfunction]
fn envelope_json_to_frame_json(payload: &str) -> PyResult<String> {
    let env = parse_observation_json(payload, true).map_err(core_err_to_py)?;
    let frame = envelope_to_frame_observation(&env).map_err(core_err_to_py)?;
    serde_json::to_string(&frame)
        .map_err(|e| PyValueError::new_err(format!("Failed to serialize FrameObservation: {e}")))
}

/// Convert normalized `(x, y)` to canonical `(X right, Y up)` pixel coordinates in Rust.
#[pyfunction]
fn canonical_xy_px(x: f64, y: f64, width: i64, height: i64) -> (f64, f64) {
    let [cx, cy] = canonical_xy(x, y, width, height);
    (cx, cy)
}

/// Validate a `TrackingConfig` JSON payload in Rust.
#[pyfunction]
fn validate_tracking_config_json(payload: &str) -> PyResult<String> {
    check_json_size(payload, "TrackingConfig")?;
    let cfg: TrackingConfig = serde_json::from_str(payload)
        .map_err(|e| PyValueError::new_err(format!("Invalid TrackingConfig JSON: {e}")))?;
    cfg.validate().map_err(core_err_to_py)?;
    serde_json::to_string(&cfg)
        .map_err(|e| PyValueError::new_err(format!("Failed to serialize TrackingConfig: {e}")))
}

#[derive(Debug, Clone, Copy)]
enum AnchorCapArg {
    Bounded(usize),
    Unbounded,
}

impl<'a, 'py> FromPyObject<'a, 'py> for AnchorCapArg {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if ob.is_none() {
            return Ok(Self::Unbounded);
        }
        if ob.is_instance_of::<pyo3::types::PyBool>() || !ob.is_instance_of::<pyo3::types::PyInt>()
        {
            return Err(PyValueError::new_err(
                "max_history_frames must be an int or None",
            ));
        }
        if let Ok(u) = ob.extract::<usize>() {
            return Ok(Self::Bounded(u.max(64)));
        }
        // Call built-in `int.__lt__(ob, 0)` directly so int subclasses cannot hijack `__lt__`.
        let int_type = ob.py().get_type::<pyo3::types::PyInt>();
        let is_neg: bool = int_type.getattr("__lt__")?.call1((ob, 0_i64))?.extract()?;
        if is_neg {
            Ok(Self::Bounded(64))
        } else {
            // Positive integer > usize::MAX cannot be exceeded by an in-memory Vec.
            Ok(Self::Unbounded)
        }
    }
}

/// Validate and canonically sort a `Vec<TrackAnchor>` JSON payload in Rust.
#[pyfunction]
#[pyo3(signature = (payload, max_history_frames=AnchorCapArg::Bounded(4096)))]
fn validate_anchors_json(payload: &str, max_history_frames: AnchorCapArg) -> PyResult<String> {
    check_json_size(payload, "TrackAnchor list")?;
    let anchors: Vec<TrackAnchor> = serde_json::from_str(payload)
        .map_err(|e| PyValueError::new_err(format!("Invalid TrackAnchor JSON: {e}")))?;
    let effective_cap = match max_history_frames {
        AnchorCapArg::Bounded(cap) => Some(cap),
        AnchorCapArg::Unbounded => None,
    };
    let validated = validate_anchors(&anchors, effective_cap).map_err(core_err_to_py)?;
    serde_json::to_string(&validated)
        .map_err(|e| PyValueError::new_err(format!("Failed to serialize anchors: {e}")))
}

/// Extract canonical pixel features and eligibility flags for one pose detection in Rust.
#[pyfunction]
#[pyo3(signature = (
    detection_index,
    landmarks_json,
    width,
    height,
    world_landmarks_json=None,
    pose_origin=None,
    detection_id=None,
    confidence=0.5,
    min_torso_fraction=0.08
))]
#[allow(clippy::too_many_arguments)]
fn extract_pose_candidate_json(
    detection_index: i64,
    landmarks_json: &str,
    width: i64,
    height: i64,
    world_landmarks_json: Option<&str>,
    pose_origin: Option<&str>,
    detection_id: Option<&str>,
    confidence: f64,
    min_torso_fraction: f64,
) -> PyResult<String> {
    check_json_size(landmarks_json, "landmarks")?;
    let landmarks = parse_tracking_landmark_map_json(landmarks_json).map_err(core_err_to_py)?;
    let world_landmarks: Option<BTreeMap<String, Landmark>> = match world_landmarks_json {
        None => None,
        Some(raw) => {
            check_json_size(raw, "world_landmarks")?;
            Some(parse_tracking_landmark_map_json(raw).map_err(core_err_to_py)?)
        }
    };
    let origin = pose_origin.map(|o| normalize_pose_origin(Some(o), PoseOrigin::Detected));
    let cand = extract_pose_candidate(
        detection_index,
        &landmarks,
        width,
        height,
        world_landmarks.as_ref(),
        origin,
        detection_id,
        confidence,
        min_torso_fraction,
    );
    serde_json::to_string(&cand)
        .map_err(|e| PyValueError::new_err(format!("Failed to serialize TrackCandidate: {e}")))
}

/// Return `true` when two serialized `TrackCandidate` objects are near-duplicates in Rust.
#[pyfunction]
#[pyo3(signature = (a_json, b_json, width, height, confidence, max_dist_tl=0.18))]
fn are_near_duplicate_candidates_json(
    a_json: &str,
    b_json: &str,
    width: i64,
    height: i64,
    confidence: f64,
    max_dist_tl: f64,
) -> PyResult<bool> {
    check_json_size(a_json, "TrackCandidate")?;
    check_json_size(b_json, "TrackCandidate")?;
    let a: TrackCandidate = serde_json::from_str(a_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid TrackCandidate JSON: {e}")))?;
    let b: TrackCandidate = serde_json::from_str(b_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid TrackCandidate JSON: {e}")))?;
    Ok(are_near_duplicate_candidates(
        &a,
        &b,
        width,
        height,
        confidence,
        max_dist_tl,
    ))
}

/// Filter eligible candidates by analysis region and suppress near-duplicates in Rust.
#[pyfunction]
#[pyo3(signature = (
    candidates_json,
    width,
    height,
    confidence=0.5,
    duplicate_max_distance_torso_lengths=0.18,
    analysis_region_json=None
))]
fn filter_and_deduplicate_candidates_json(
    candidates_json: &str,
    width: i64,
    height: i64,
    confidence: f64,
    duplicate_max_distance_torso_lengths: f64,
    analysis_region_json: Option<&str>,
) -> PyResult<String> {
    check_json_size(candidates_json, "TrackCandidate list")?;
    let cands: Vec<TrackCandidate> = serde_json::from_str(candidates_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid TrackCandidate list JSON: {e}")))?;
    let region: Option<AnalysisRegion> =
        match analysis_region_json {
            None => None,
            Some(raw) => {
                check_json_size(raw, "analysis_region")?;
                Some(serde_json::from_str(raw).map_err(|e| {
                    PyValueError::new_err(format!("Invalid analysis_region JSON: {e}"))
                })?)
            }
        };
    let kept = filter_and_deduplicate_candidates(
        &cands,
        width,
        height,
        confidence,
        duplicate_max_distance_torso_lengths,
        region,
    );
    serde_json::to_string(&kept)
        .map_err(|e| PyValueError::new_err(format!("Failed to serialize candidates: {e}")))
}

/// Extract, region-filter, and deduplicate candidates from a `FrameObservation` JSON in Rust.
#[pyfunction]
#[pyo3(signature = (
    observation_json,
    confidence=0.5,
    min_torso_fraction=0.08,
    duplicate_max_distance_torso_lengths=0.18,
    analysis_region_json=None
))]
fn filter_and_deduplicate_poses_json(
    observation_json: &str,
    confidence: f64,
    min_torso_fraction: f64,
    duplicate_max_distance_torso_lengths: f64,
    analysis_region_json: Option<&str>,
) -> PyResult<String> {
    check_json_size(observation_json, "FrameObservation")?;
    let obs = parse_tracking_frame_observation_json(observation_json).map_err(core_err_to_py)?;
    let region: Option<AnalysisRegion> =
        match analysis_region_json {
            None => None,
            Some(raw) => {
                check_json_size(raw, "analysis_region")?;
                Some(serde_json::from_str(raw).map_err(|e| {
                    PyValueError::new_err(format!("Invalid analysis_region JSON: {e}"))
                })?)
            }
        };
    let kept = filter_and_deduplicate_poses(
        &obs,
        confidence,
        min_torso_fraction,
        duplicate_max_distance_torso_lengths,
        region,
    );
    serde_json::to_string(&kept)
        .map_err(|e| PyValueError::new_err(format!("Failed to serialize candidates: {e}")))
}

/// Session-scoped native Rust tracker backing `movement_core.tracking.SessionTracker`.
#[pyclass]
pub struct NativeSessionTracker {
    inner: SessionTracker,
}

#[pymethods]
impl NativeSessionTracker {
    #[new]
    #[pyo3(signature = (session_id, config_json, anchors_json="[]"))]
    fn new(session_id: &str, config_json: &str, anchors_json: &str) -> PyResult<Self> {
        check_json_size(config_json, "TrackingConfig")?;
        check_json_size(anchors_json, "TrackAnchor list")?;
        let cfg: TrackingConfig = serde_json::from_str(config_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid TrackingConfig JSON: {e}")))?;
        let anchors: Vec<TrackAnchor> = serde_json::from_str(anchors_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid TrackAnchor JSON: {e}")))?;
        let inner = SessionTracker::new(session_id, cfg, &anchors).map_err(core_err_to_py)?;
        Ok(Self { inner })
    }

    fn add_anchors_json(&mut self, anchors_json: &str) -> PyResult<()> {
        check_json_size(anchors_json, "TrackAnchor list")?;
        let anchors: Vec<TrackAnchor> = serde_json::from_str(anchors_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid TrackAnchor JSON: {e}")))?;
        self.inner.add_anchors(&anchors).map_err(core_err_to_py)
    }

    #[pyo3(signature = (frame_index, timestamp, width, height, candidates_json, anchors_json="[]"))]
    fn process_candidates_json(
        &mut self,
        frame_index: i64,
        timestamp: f64,
        width: i64,
        height: i64,
        candidates_json: &str,
        anchors_json: &str,
    ) -> PyResult<String> {
        check_json_size(candidates_json, "TrackCandidate list")?;
        check_json_size(anchors_json, "TrackAnchor list")?;
        let cands: Vec<TrackCandidate> = serde_json::from_str(candidates_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid TrackCandidate list JSON: {e}")))?;
        let anchors: Vec<TrackAnchor> = serde_json::from_str(anchors_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid TrackAnchor JSON: {e}")))?;
        let frame = self
            .inner
            .process_candidates(frame_index, timestamp, width, height, &cands, &anchors)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&frame)
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize TrackedFrame: {e}")))
    }

    #[pyo3(signature = (frame_index, observation_json, analysis_region_json=None, anchors_json="[]"))]
    fn process_observation_json(
        &mut self,
        frame_index: i64,
        observation_json: &str,
        analysis_region_json: Option<&str>,
        anchors_json: &str,
    ) -> PyResult<String> {
        check_json_size(observation_json, "FrameObservation")?;
        check_json_size(anchors_json, "TrackAnchor list")?;
        let obs =
            parse_tracking_frame_observation_json(observation_json).map_err(core_err_to_py)?;
        let region: Option<AnalysisRegion> = match analysis_region_json {
            None => None,
            Some(raw) => {
                check_json_size(raw, "analysis_region")?;
                Some(serde_json::from_str(raw).map_err(|e| {
                    PyValueError::new_err(format!("Invalid analysis_region JSON: {e}"))
                })?)
            }
        };
        let anchors: Vec<TrackAnchor> = serde_json::from_str(anchors_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid TrackAnchor JSON: {e}")))?;
        let frame = self
            .inner
            .process_observation(frame_index, &obs, region, &anchors)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&frame)
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize TrackedFrame: {e}")))
    }

    fn terminated_track_ids(&self) -> Vec<String> {
        self.inner.terminated_track_ids()
    }

    fn active_track_ids(&self) -> Vec<String> {
        self.inner.active_track_ids()
    }

    fn active_tracks_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.active_tracks_snapshot())
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize active tracks: {e}")))
    }

    fn pending_anchors_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.pending_anchors())
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize pending anchors: {e}")))
    }

    fn diagnostics_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.diagnostics())
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize diagnostics: {e}")))
    }

    fn traces_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.traces())
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize traces: {e}")))
    }

    fn result_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.result())
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize TrackingResult: {e}")))
    }
}

/// Convert a typed metric error into a tagged `ValueError` the Python facade maps to a class.
fn metric_err_to_py(err: &MetricError) -> PyErr {
    PyValueError::new_err(format!("MCERR|{}|{}", err.kind(), err.message()))
}

/// Trusted Python dispatch callback implementing [`HostCompute`].
struct PyHostCompute<'py> {
    dispatch: Bound<'py, PyAny>,
    error: Option<PyErr>,
}

impl HostCompute for PyHostCompute<'_> {
    fn compute(
        &mut self,
        defn: &MetricDefinition,
        ctx: &EvalContext,
        deps: &[MetricValue],
    ) -> Result<MetricValue, ComputeError> {
        let ctx_json = serde_json::json!({
            "width": ctx.width,
            "height": ctx.height,
            "facing": ctx.facing,
            "confidence": ctx.confidence,
            "pose_origin": ctx.pose_origin.as_str(),
            "coordinate_system": ctx.coordinate_system,
            "selected_landmark_set": ctx.selected_landmark_set,
        })
        .to_string();
        let deps_json = serde_json::Value::Array(
            deps.iter()
                .zip(defn.dependencies.iter())
                .map(|(dep, dep_id)| {
                    let mut wire = dep.to_wire();
                    if let Some(obj) = wire.as_object_mut() {
                        obj.insert(
                            "dep_id".to_owned(),
                            serde_json::Value::String(dep_id.clone()),
                        );
                    }
                    wire
                })
                .collect(),
        )
        .to_string();
        let py = self.dispatch.py();
        let raw = match self
            .dispatch
            .call1((defn.metric_id.as_str(), ctx_json, deps_json))
        {
            Ok(obj) => obj,
            Err(err) => {
                if err.is_instance_of::<PyValueError>(py) {
                    return Err(ComputeError::Value(err.value(py).to_string()));
                }
                self.error = Some(err);
                return Err(ComputeError::Fatal(
                    "host metric callback raised".to_owned(),
                ));
            }
        };
        let text: String = match raw.extract() {
            Ok(t) => t,
            Err(err) => {
                self.error = Some(err);
                return Err(ComputeError::Fatal(
                    "host metric dispatch returned non-str".to_owned(),
                ));
            }
        };
        parse_host_metric_value_json(&text).map_err(ComputeError::Fatal)
    }
}

/// Instance-scoped native metric registry and deterministic DAG executor.
#[pyclass]
pub struct NativeMetricRegistry {
    inner: MetricRegistry,
}

#[pymethods]
impl NativeMetricRegistry {
    #[new]
    fn new() -> Self {
        Self {
            inner: MetricRegistry::new(),
        }
    }

    fn register_builtins(&mut self) {
        self.inner.register_builtins();
    }

    #[pyo3(signature = (definition_json, overwrite=false))]
    fn register_host_json(&mut self, definition_json: &str, overwrite: bool) -> PyResult<()> {
        check_json_size(definition_json, "MetricDefinition")?;
        let defn: MetricDefinition = serde_json::from_str(definition_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid MetricDefinition JSON: {e}")))?;
        self.inner
            .register_host(defn, overwrite)
            .map_err(|e| metric_err_to_py(&e))
    }

    fn get_definition_json(&self, metric_id: &str) -> PyResult<String> {
        let defn = self
            .inner
            .get_definition(metric_id)
            .map_err(|e| metric_err_to_py(&e))?;
        serde_json::to_string(defn)
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize definition: {e}")))
    }

    #[pyo3(signature = (include_intermediates=false))]
    fn list_metrics(&self, include_intermediates: bool) -> Vec<String> {
        self.inner.list_metrics(include_intermediates)
    }

    fn resolve_plan_json(&self, requested: Vec<String>) -> PyResult<String> {
        let plan = self
            .inner
            .resolve_plan(&requested)
            .map_err(|e| metric_err_to_py(&e))?;
        serde_json::to_string(&plan)
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize plan: {e}")))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_json(
        slf: &Bound<'_, Self>,
        plan_json: &str,
        pose_json: &str,
        width: i64,
        height: i64,
        options_json: &str,
        dispatch: Bound<'_, PyAny>,
    ) -> PyResult<String> {
        check_json_size(plan_json, "MetricExecutionPlan")?;
        check_json_size(pose_json, "pose")?;
        check_json_size(options_json, "ExecOptions")?;
        // Snapshot so host callbacks may re-enter and mutate the Python-visible registry.
        let registry = slf.borrow().inner.clone();
        let plan: MetricExecutionPlan = serde_json::from_str(plan_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid plan JSON: {e}")))?;
        let pose = parse_metric_pose_json(pose_json).map_err(core_err_to_py)?;
        let opts: ExecOptions = serde_json::from_str(options_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid options JSON: {e}")))?;
        let mut host = PyHostCompute {
            dispatch,
            error: None,
        };
        let outcome = registry.execute(&plan, &pose, width, height, &opts, &mut host);
        if let Some(err) = host.error.take() {
            return Err(err);
        }
        let result = outcome.map_err(|e| metric_err_to_py(&e))?;
        let counts: serde_json::Map<String, serde_json::Value> = result
            .execution_counts
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::Value::from(*v)))
            .collect();
        let body = serde_json::json!({
            "plan": result.plan,
            "result_ids": result.result_ids,
            "results": result.results.iter().map(MetricValue::to_wire).collect::<Vec<_>>(),
            "execution_counts": counts,
        });
        Ok(body.to_string())
    }
}

type NativeEventTuple = (String, f64, f64, f64, Option<f64>, Option<String>);
type NativeSampleTuple = (
    f64,
    String,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    String,
    String,
    bool,
);
type NativeIntervalSummaryTuple = (f64, f64, f64, f64, f64, f64, f64, usize, f64, f64, f64);

fn event_to_tuple(ev: &TemporalEvent) -> NativeEventTuple {
    (
        ev.metric_id.clone(),
        ev.start_timestamp,
        ev.confirmed_timestamp,
        ev.peak_deviation,
        ev.end_timestamp,
        ev.end_reason.clone(),
    )
}

/// Advance an exponential filter by `dt` seconds with optional angle wrapping in Rust.
#[pyfunction]
#[pyo3(signature = (prev, raw, dt, smoothing_seconds, angular=false))]
fn exponential_smooth_step_py(
    prev: Option<f64>,
    raw: f64,
    dt: f64,
    smoothing_seconds: f64,
    angular: bool,
) -> PyResult<f64> {
    exponential_smooth_step(prev, raw, dt, smoothing_seconds, angular).map_err(core_err_to_py)
}

/// Smooth `(timestamp, value)` pairs strictly causally in Rust.
#[pyfunction]
#[pyo3(signature = (samples, smoothing_seconds=0.25, max_gap_seconds=0.5, angular=false))]
fn smooth_series_causal_py(
    samples: Vec<(f64, Option<f64>)>,
    smoothing_seconds: f64,
    max_gap_seconds: f64,
    angular: bool,
) -> PyResult<Vec<Option<f64>>> {
    smooth_series_causal(&samples, smoothing_seconds, max_gap_seconds, angular)
        .map_err(core_err_to_py)
}

/// Smooth `(timestamp, value)` pairs bidirectionally (forward-then-backward) per segment in Rust.
#[pyfunction]
#[pyo3(signature = (samples, smoothing_seconds=0.25, max_gap_seconds=0.5, angular=false))]
fn smooth_series_batch_py(
    samples: Vec<(f64, Option<f64>)>,
    smoothing_seconds: f64,
    max_gap_seconds: f64,
    angular: bool,
) -> PyResult<Vec<Option<f64>>> {
    smooth_series_batch(&samples, smoothing_seconds, max_gap_seconds, angular)
        .map_err(core_err_to_py)
}

/// Session-scoped native Rust temporal smoother and hysteresis evaluator.
#[pyclass]
pub struct NativeTemporalEvaluator {
    inner: TemporalEvaluator,
}

#[pymethods]
impl NativeTemporalEvaluator {
    #[new]
    #[pyo3(signature = (
        metric_id,
        baseline=0.0,
        smoothing_seconds=0.25,
        max_gap_seconds=0.5,
        entry_duration_seconds=0.7,
        clear_duration_seconds=0.5,
        max_events=1000,
        threshold=None,
        bounds=None,
        angular=false,
        signed_positive_only=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        metric_id: &str,
        baseline: f64,
        smoothing_seconds: f64,
        max_gap_seconds: f64,
        entry_duration_seconds: f64,
        clear_duration_seconds: f64,
        max_events: usize,
        threshold: Option<(f64, f64)>,
        bounds: Option<(f64, f64)>,
        angular: bool,
        signed_positive_only: bool,
    ) -> PyResult<Self> {
        let cfg = TemporalConfig {
            smoothing_seconds,
            max_gap_seconds,
            entry_duration_seconds,
            clear_duration_seconds,
            max_events,
        };
        let th = threshold.map(|(entry, clear)| TemporalThreshold { entry, clear });
        let inner = TemporalEvaluator::new(
            metric_id,
            baseline,
            cfg,
            th,
            bounds,
            angular,
            signed_positive_only,
        )
        .map_err(core_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn metric_id(&self) -> &str {
        self.inner.metric_id()
    }

    #[getter]
    fn smoothed(&self) -> Option<f64> {
        self.inner.smoothed()
    }

    #[getter]
    fn last_timestamp(&self) -> Option<f64> {
        self.inner.last_timestamp()
    }

    #[getter]
    fn active_event(&self) -> Option<NativeEventTuple> {
        self.inner.active_event().map(event_to_tuple)
    }

    #[getter]
    fn events(&self) -> Vec<NativeEventTuple> {
        self.inner.events().iter().map(event_to_tuple).collect()
    }

    #[pyo3(signature = (reason, reset_filter=false))]
    fn close(&mut self, reason: &str, reset_filter: bool) {
        self.inner.close(reason, reset_filter);
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn update(&mut self, timestamp: f64, raw: Option<f64>) -> PyResult<NativeSampleTuple> {
        let s = self.inner.update(timestamp, raw).map_err(core_err_to_py)?;
        Ok((
            s.timestamp,
            s.metric_id,
            s.raw,
            s.smoothed,
            s.delta,
            s.state.as_str().to_owned(),
            s.semantics.as_str().to_owned(),
            s.gap_reset,
        ))
    }
}

/// Estimate robust median + MAD baseline over a finite time window in Rust.
#[pyfunction]
#[pyo3(signature = (
    metric_id,
    samples,
    start_timestamp,
    window_duration_seconds=3.0,
    min_valid_duration_seconds=2.0,
    min_samples=10,
    max_gap_seconds=0.5,
    max_mad=None,
    angular=false
))]
#[allow(clippy::too_many_arguments)]
fn estimate_baseline_py(
    metric_id: &str,
    samples: Vec<(f64, Option<f64>)>,
    start_timestamp: f64,
    window_duration_seconds: f64,
    min_valid_duration_seconds: f64,
    min_samples: usize,
    max_gap_seconds: f64,
    max_mad: Option<f64>,
    angular: bool,
) -> PyResult<(String, f64, f64, f64, f64, usize, bool)> {
    let cfg = BaselineConfig {
        window_duration_seconds,
        min_valid_duration_seconds,
        min_samples,
        max_gap_seconds,
        max_mad,
        angular,
    };
    let est =
        estimate_baseline(metric_id, &samples, start_timestamp, &cfg).map_err(core_err_to_py)?;
    Ok((
        est.metric_id,
        est.baseline,
        est.mad,
        est.valid_duration,
        est.valid_coverage,
        est.sample_count,
        est.angular,
    ))
}

/// Summarize quantile bounds and reliable coverage across non-overlapping intervals in Rust.
#[pyfunction]
#[pyo3(signature = (
    samples,
    intervals,
    max_gap_seconds,
    lower=None,
    upper=None,
    lower_percentile=10.0,
    upper_percentile=90.0,
    min_usable_samples=2
))]
#[allow(clippy::too_many_arguments)]
fn summarize_intervals_py(
    samples: Vec<(f64, Option<f64>)>,
    intervals: Vec<(f64, f64)>,
    max_gap_seconds: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    lower_percentile: f64,
    upper_percentile: f64,
    min_usable_samples: i64,
) -> PyResult<NativeIntervalSummaryTuple> {
    let ivs: Vec<TimeInterval> = intervals
        .into_iter()
        .map(|(start, end)| TimeInterval { start, end })
        .collect();
    let sum = summarize_intervals(
        &samples,
        &ivs,
        max_gap_seconds,
        lower,
        upper,
        lower_percentile,
        upper_percentile,
        min_usable_samples,
    )
    .map_err(core_err_to_py)?;
    Ok((
        sum.median,
        sum.lower_quantile,
        sum.upper_quantile,
        sum.lower,
        sum.upper,
        sum.valid_duration,
        sum.selected_duration,
        sum.sample_count,
        sum.inside_fraction,
        sum.minimum_time,
        sum.maximum_time,
    ))
}

/// Verify repeated change and return exceed within-hold variation across 4 holds in Rust.
#[pyfunction]
#[pyo3(signature = (
    samples,
    holds,
    max_gap_seconds,
    min_hold_valid_duration=0.5,
    min_hold_valid_fraction=0.6
))]
fn check_repeatability_py(
    samples: Vec<(f64, Option<f64>)>,
    holds: Vec<(f64, f64)>,
    max_gap_seconds: f64,
    min_hold_valid_duration: f64,
    min_hold_valid_fraction: f64,
) -> PyResult<(bool, String, Vec<f64>, Option<f64>)> {
    let ivs: Vec<TimeInterval> = holds
        .into_iter()
        .map(|(start, end)| TimeInterval { start, end })
        .collect();
    let res = check_repeatability(
        &samples,
        &ivs,
        max_gap_seconds,
        min_hold_valid_duration,
        min_hold_valid_fraction,
    )
    .map_err(core_err_to_py)?;
    Ok((res.passed, res.reason, res.medians, res.noise))
}

/// Return diagnostic metadata about the loaded Rust native extension.
#[pyfunction]
fn backend_info() -> (&'static str, &'static str, &'static str) {
    (ENGINE_BACKEND, VERSION, CONTRACT_VERSION)
}

fn pipeline_err_to_py(err: &PipelineError) -> PyErr {
    match err {
        PipelineError::ContractValidation(msg) => {
            PyValueError::new_err(format!("MCCONTRACT|{msg}"))
        }
        PipelineError::Metric(merr) => metric_err_to_py(merr),
        PipelineError::SessionState(msg) => PyRuntimeError::new_err(msg.clone()),
        PipelineError::Validation(msg) => PyValueError::new_err(msg.clone()),
    }
}

type NativeBundleTuple = (f64, f64, f64);
type NativeDepTuple = (
    String,
    String,
    String,
    String,
    Option<f64>,
    Option<NativeBundleTuple>,
    bool,
    String,
    Option<f64>,
    Option<Vec<String>>,
    String,
    Option<u64>,
);
type NativeHostMetricReturn = (
    Option<NativeBundleTuple>,
    Option<f64>,
    String,
    String,
    String,
    bool,
    String,
    Option<f64>,
    Option<Vec<String>>,
    String,
    u64,
);
type NativeIdentityTuple = (
    String,
    Option<String>,
    Option<f64>,
    Option<f64>,
    String,
    bool,
    Option<f64>,
    Option<String>,
    Option<String>,
    bool,
);
type NativeMetricValTuple = (
    String,
    String,
    String,
    Option<f64>,
    Option<NativeBundleTuple>,
    bool,
    String,
    Option<f64>,
    Option<Vec<String>>,
    String,
    Option<u64>,
);
type NativeTemporalSampleTuple = (
    String,
    f64,
    String,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    String,
    String,
    bool,
);
type NativeTrackResultTuple = (
    Option<usize>,
    Option<String>,
    Option<String>,
    NativeIdentityTuple,
    String,
    Vec<String>,
    Vec<NativeMetricValTuple>,
    Vec<(String, usize)>,
    Vec<NativeTemporalSampleTuple>,
    bool,
);
type NativeFrameResultTuple = (
    String,
    i64,
    f64,
    i64,
    i64,
    Vec<NativeTrackResultTuple>,
    Vec<String>,
    bool,
    Option<String>,
);

fn identity_state_str(state: IdentityState) -> &'static str {
    match state {
        IdentityState::LegacyUnknown => "legacy_unknown",
        IdentityState::Tentative => "tentative",
        IdentityState::Confirmed => "confirmed",
        IdentityState::Occluded => "occluded",
        IdentityState::Ambiguous => "ambiguous",
        IdentityState::Lost => "lost",
        IdentityState::Reacquired => "reacquired",
        IdentityState::Terminated => "terminated",
    }
}

fn metric_payload_parts(val: &MetricValue) -> (Option<f64>, Option<NativeBundleTuple>) {
    match &val.value {
        None => (None, None),
        Some(MetricPayload::Float(f)) => (Some(*f), None),
        Some(MetricPayload::Bundle(b)) => (
            None,
            Some((b.head_forward, b.head_inclination, b.trunk_inclination)),
        ),
    }
}

/// Trusted Python dispatch callback for [`NativeAnalysisSession`] parameterized by `pose_index`.
struct PyPipelineHost<'a> {
    dispatch: &'a Py<PyAny>,
    error: Option<PyErr>,
}

impl PipelineHostCompute for PyPipelineHost<'_> {
    fn compute(
        &mut self,
        pose_index: usize,
        defn: &MetricDefinition,
        ctx: &EvalContext,
        deps: &[MetricValue],
    ) -> Result<MetricValue, ComputeError> {
        let ctx_tuple = (
            ctx.width,
            ctx.height,
            ctx.facing.as_str(),
            ctx.confidence,
            ctx.pose_origin.as_str(),
            ctx.coordinate_system.as_str(),
            ctx.selected_landmark_set.clone(),
        );
        let deps_vec: Vec<NativeDepTuple> = deps
            .iter()
            .zip(defn.dependencies.iter())
            .map(|(dep, dep_id)| {
                let (opt_float, opt_bundle) = metric_payload_parts(dep);
                (
                    dep_id.clone(),
                    dep.metric_id.clone(),
                    dep.version.clone(),
                    dep.unit.clone(),
                    opt_float,
                    opt_bundle,
                    dep.quality.valid,
                    dep.quality.reason.clone(),
                    dep.quality.view_width,
                    dep.landmark_set_used.clone(),
                    dep.pose_origin.as_str().to_owned(),
                    dep.host_handle,
                )
            })
            .collect();
        let metric_id = defn.metric_id.as_str();
        let callback_res: Result<NativeHostMetricReturn, Result<String, PyErr>> =
            Python::attach(|py| {
                let raw = match self
                    .dispatch
                    .bind(py)
                    .call1((pose_index, metric_id, ctx_tuple, deps_vec))
                {
                    Ok(obj) => obj,
                    Err(err) => {
                        if err.is_instance_of::<PyValueError>(py) {
                            return Err(Ok(err.value(py).to_string()));
                        }
                        return Err(Err(err));
                    }
                };
                raw.extract::<NativeHostMetricReturn>().map_err(Err)
            });
        let ret = match callback_res {
            Ok(parsed) => parsed,
            Err(Ok(val_msg)) => return Err(ComputeError::Value(val_msg)),
            Err(Err(err)) => {
                self.error = Some(err);
                return Err(ComputeError::Fatal(
                    "host metric callback raised".to_owned(),
                ));
            }
        };
        let (
            opt_bundle,
            opt_float,
            ret_metric_id,
            ret_version,
            ret_unit,
            quality_valid,
            quality_reason,
            quality_view_width,
            landmark_set_used,
            pose_origin_str,
            handle,
        ) = ret;
        let payload = if let Some((hf, hi, ti)) = opt_bundle {
            if hf.is_finite() && hi.is_finite() && ti.is_finite() {
                Some(MetricPayload::Bundle(SagittalAngles {
                    head_forward: hf,
                    head_inclination: hi,
                    trunk_inclination: ti,
                }))
            } else {
                None
            }
        } else if let Some(f) = opt_float {
            f.is_finite().then_some(MetricPayload::Float(f))
        } else {
            None
        };
        Ok(MetricValue {
            metric_id: ret_metric_id,
            version: ret_version,
            unit: ret_unit,
            value: payload,
            quality: QualityResult {
                valid: quality_valid,
                reason: quality_reason,
                view_width: quality_view_width.filter(|v| v.is_finite()),
            },
            landmark_set_used,
            pose_origin: normalize_pose_origin(Some(&pose_origin_str), PoseOrigin::Detected),
            host_handle: Some(handle),
        })
    }
}

enum DetachedStepErr {
    Contract(String),
    Value(String),
    Pipeline(PipelineError),
    HostPy(PyErr),
}

fn detached_err_to_py(err: DetachedStepErr) -> PyErr {
    match err {
        DetachedStepErr::Contract(msg) => PyValueError::new_err(format!("MCCONTRACT|{msg}")),
        DetachedStepErr::Value(msg) => PyValueError::new_err(msg),
        DetachedStepErr::Pipeline(perr) => pipeline_err_to_py(&perr),
        DetachedStepErr::HostPy(pyerr) => pyerr,
    }
}

/// RAII guard temporarily removing [`NativePipelineSession`] from its `Mutex` so ZERO
/// Rust locks or borrows remain held across Python host callbacks.
struct SessionGuard<'a> {
    slot: &'a Mutex<Option<NativePipelineSession>>,
    value: Option<NativePipelineSession>,
}

impl<'a> SessionGuard<'a> {
    fn take(slot: &'a Mutex<Option<NativePipelineSession>>) -> PyResult<Self> {
        let mut locked = slot.try_lock().map_err(|_| {
            PyRuntimeError::new_err("Reentrant call on active AnalysisSession is not permitted")
        })?;
        let sess = locked.take().ok_or_else(|| {
            PyRuntimeError::new_err("Reentrant call on active AnalysisSession is not permitted")
        })?;
        Ok(Self {
            slot,
            value: Some(sess),
        })
    }

    fn as_ref(&self) -> &NativePipelineSession {
        self.value
            .as_ref()
            .expect("session present while guard live")
    }

    fn as_mut(&mut self) -> &mut NativePipelineSession {
        self.value
            .as_mut()
            .expect("session present while guard live")
    }
}

impl Drop for SessionGuard<'_> {
    fn drop(&mut self) {
        if let Some(sess) = self.value.take() {
            if let Ok(mut locked) = self.slot.lock() {
                *locked = Some(sess);
            }
        }
    }
}

fn frame_result_to_tuple(res: &PipelineFrameResult) -> NativeFrameResultTuple {
    let mut tracks_out: Vec<NativeTrackResultTuple> = Vec::with_capacity(res.tracks.len());
    for tr in &res.tracks {
        let ident = &tr.identity;
        let ident_tuple: NativeIdentityTuple = (
            identity_state_str(ident.status).to_owned(),
            ident.track_namespace.clone(),
            ident.association_score,
            ident.association_margin,
            ident.method.clone(),
            ident.occluded,
            ident.gap_seconds,
            ident.reset_reason.clone(),
            ident.algorithm_version.clone(),
            ident.visually_verified,
        );
        let metric_vals: Vec<NativeMetricValTuple> = tr
            .metrics
            .results
            .iter()
            .map(|mv| {
                let (opt_float, opt_bundle) = metric_payload_parts(mv);
                (
                    mv.metric_id.clone(),
                    mv.version.clone(),
                    mv.unit.clone(),
                    opt_float,
                    opt_bundle,
                    mv.quality.valid,
                    mv.quality.reason.clone(),
                    mv.quality.view_width,
                    mv.landmark_set_used.clone(),
                    mv.pose_origin.as_str().to_owned(),
                    mv.host_handle,
                )
            })
            .collect();
        let exec_counts: Vec<(String, usize)> = tr
            .metrics
            .execution_counts
            .iter()
            .map(|(k, v)| (k.clone(), *v as usize))
            .collect();
        let temporal_samples: Vec<NativeTemporalSampleTuple> = tr
            .temporal
            .iter()
            .map(|(mid, s)| {
                (
                    mid.clone(),
                    s.timestamp,
                    s.metric_id.clone(),
                    s.raw,
                    s.smoothed,
                    s.delta,
                    s.state.as_str().to_owned(),
                    s.semantics.as_str().to_owned(),
                    s.gap_reset,
                )
            })
            .collect();
        tracks_out.push((
            tr.orig_index,
            tr.track_id.clone(),
            tr.slot.clone(),
            ident_tuple,
            tr.pose_origin.as_str().to_owned(),
            tr.metrics.result_ids.clone(),
            metric_vals,
            exec_counts,
            temporal_samples,
            tr.display_only,
        ));
    }
    (
        res.session_id.clone(),
        res.frame_index,
        res.timestamp,
        res.width,
        res.height,
        tracks_out,
        res.lost_track_ids.clone(),
        res.cancelled,
        res.error.clone(),
    )
}

fn eval_key_to_wire(key: &EvalKey) -> serde_json::Value {
    match key {
        EvalKey::External {
            namespace,
            track_id,
        } => serde_json::json!({
            "kind": "ext",
            "namespace": namespace,
            "track_id": track_id,
            "index": serde_json::Value::Null,
        }),
        EvalKey::Tracker {
            namespace,
            track_id,
        } => serde_json::json!({
            "kind": "tracker",
            "namespace": namespace,
            "track_id": track_id,
            "index": serde_json::Value::Null,
        }),
        EvalKey::Slot { index } => serde_json::json!({
            "kind": "slot",
            "namespace": "",
            "track_id": serde_json::Value::Null,
            "index": index,
        }),
    }
}

fn event_to_json_val(ev: &TemporalEvent) -> serde_json::Value {
    serde_json::json!({
        "metric_id": ev.metric_id,
        "start_timestamp": ev.start_timestamp,
        "confirmed_timestamp": ev.confirmed_timestamp,
        "peak_deviation": ev.peak_deviation,
        "end_timestamp": ev.end_timestamp,
        "end_reason": ev.end_reason,
    })
}

fn keyed_event_to_json_val(entry: &KeyedTemporalEvent) -> serde_json::Value {
    serde_json::json!({
        "segment_index": entry.segment_index,
        "key": eval_key_to_wire(&entry.key),
        "event": event_to_json_val(&entry.event),
    })
}

/// Session-scoped native analysis orchestrator bridging tracking, DAG metrics, and temporal state.
#[pyclass]
pub struct NativeAnalysisSession {
    inner: Mutex<Option<NativePipelineSession>>,
}

#[pymethods]
impl NativeAnalysisSession {
    #[new]
    fn new(
        config_json: &str,
        registry: &NativeMetricRegistry,
        anchors_json: &str,
    ) -> PyResult<Self> {
        check_json_size(config_json, "PipelineConfig")?;
        check_json_size(anchors_json, "TrackAnchor list")?;
        let config: PipelineConfig = serde_json::from_str(config_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid PipelineConfig JSON: {e}")))?;
        let anchors: Vec<TrackAnchor> = serde_json::from_str(anchors_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid TrackAnchor JSON: {e}")))?;
        let sess = NativePipelineSession::new(config, registry.inner.clone(), &anchors)
            .map_err(|e| pipeline_err_to_py(&e))?;
        Ok(Self {
            inner: Mutex::new(Some(sess)),
        })
    }

    #[getter]
    fn closed(&self) -> PyResult<bool> {
        let guard = SessionGuard::take(&self.inner)?;
        Ok(guard.as_ref().closed())
    }

    #[getter]
    fn cancelled(&self) -> PyResult<bool> {
        let guard = SessionGuard::take(&self.inner)?;
        Ok(guard.as_ref().cancelled())
    }

    #[getter]
    fn frame_index(&self) -> PyResult<i64> {
        let guard = SessionGuard::take(&self.inner)?;
        Ok(guard.as_ref().frame_index())
    }

    #[getter]
    fn segment_index(&self) -> PyResult<usize> {
        let guard = SessionGuard::take(&self.inner)?;
        Ok(guard.as_ref().segment_index())
    }

    #[getter]
    fn last_timestamp(&self) -> PyResult<Option<f64>> {
        let guard = SessionGuard::take(&self.inner)?;
        Ok(guard.as_ref().last_timestamp())
    }

    #[getter]
    fn history_len(&self) -> PyResult<usize> {
        let guard = SessionGuard::take(&self.inner)?;
        Ok(guard.as_ref().history().len())
    }

    fn check_not_busy(&self) -> PyResult<()> {
        let _guard = SessionGuard::take(&self.inner)?;
        Ok(())
    }

    fn cancel(&self) -> PyResult<()> {
        let mut guard = SessionGuard::take(&self.inner)?;
        guard.as_mut().cancel();
        Ok(())
    }

    fn reset(&self, py: Python<'_>) -> PyResult<()> {
        let mut guard = SessionGuard::take(&self.inner)?;
        py.detach(|| guard.as_mut().reset())
            .map_err(|e| pipeline_err_to_py(&e))
    }

    fn pause(&self, py: Python<'_>, reason: &str) -> PyResult<()> {
        let reason_owned = reason.to_owned();
        let mut guard = SessionGuard::take(&self.inner)?;
        py.detach(move || guard.as_mut().pause(&reason_owned))
            .map_err(|e| pipeline_err_to_py(&e))
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let mut guard = SessionGuard::take(&self.inner)?;
        py.detach(|| {
            guard.as_mut().close();
        });
        Ok(())
    }

    #[pyo3(signature = (track_id=None, track_namespace=None))]
    fn events_list(
        &self,
        track_id: Option<&str>,
        track_namespace: Option<&str>,
    ) -> PyResult<Vec<NativeEventTuple>> {
        let guard = SessionGuard::take(&self.inner)?;
        Ok(guard
            .as_ref()
            .events(track_id, track_namespace)
            .iter()
            .map(event_to_tuple)
            .collect())
    }

    #[pyo3(signature = (track_id=None, track_namespace=None))]
    fn events_with_metadata_json(
        &self,
        py: Python<'_>,
        track_id: Option<&str>,
        track_namespace: Option<&str>,
    ) -> PyResult<String> {
        let tid_owned = track_id.map(str::to_owned);
        let ns_owned = track_namespace.map(str::to_owned);
        let guard = SessionGuard::take(&self.inner)?;
        Ok(py.detach(move || {
            let entries: Vec<serde_json::Value> = guard
                .as_ref()
                .events_with_metadata(tid_owned.as_deref(), ns_owned.as_deref())
                .iter()
                .map(keyed_event_to_json_val)
                .collect();
            serde_json::Value::Array(entries).to_string()
        }))
    }

    #[pyo3(signature = (envelope_json, anchors_json, preferred_side, dispatch))]
    fn process_observation_json(
        &self,
        py: Python<'_>,
        envelope_json: &str,
        anchors_json: &str,
        preferred_side: Option<&str>,
        dispatch: Bound<'_, PyAny>,
    ) -> PyResult<NativeFrameResultTuple> {
        check_json_size(envelope_json, "ObservationEnvelope")?;
        check_json_size(anchors_json, "TrackAnchor list")?;
        let env_owned = envelope_json.to_owned();
        let anchors_owned = anchors_json.to_owned();
        let side_owned = preferred_side.map(str::to_owned);
        let dispatch_py: Py<PyAny> = dispatch.unbind();
        let mut guard = SessionGuard::take(&self.inner)?;
        let result: Result<NativeFrameResultTuple, DetachedStepErr> = py.detach(|| {
            let env = parse_observation_json(&env_owned, true)
                .map_err(|e| DetachedStepErr::Contract(e.to_string()))?;
            let anchors: Vec<TrackAnchor> = serde_json::from_str(&anchors_owned)
                .map_err(|e| DetachedStepErr::Value(format!("Invalid TrackAnchor JSON: {e}")))?;
            let mut host = PyPipelineHost {
                dispatch: &dispatch_py,
                error: None,
            };
            let outcome = guard.as_mut().process_observation_envelope(
                &env,
                &anchors,
                side_owned.as_deref(),
                &mut host,
            );
            if let Some(err) = host.error.take() {
                return Err(DetachedStepErr::HostPy(err));
            }
            let res = outcome.map_err(DetachedStepErr::Pipeline)?;
            Ok(frame_result_to_tuple(&res))
        });
        drop(dispatch_py);
        result.map_err(detached_err_to_py)
    }

    #[pyo3(signature = (timestamp, width, height, poses_json, preferred_side, dispatch))]
    #[allow(clippy::too_many_arguments)]
    fn process_continuous_json(
        &self,
        py: Python<'_>,
        timestamp: f64,
        width: i64,
        height: i64,
        poses_json: &str,
        preferred_side: Option<&str>,
        dispatch: Bound<'_, PyAny>,
    ) -> PyResult<NativeFrameResultTuple> {
        check_json_size(poses_json, "poses")?;
        let poses_owned = poses_json.to_owned();
        let side_owned = preferred_side.map(str::to_owned);
        let dispatch_py: Py<PyAny> = dispatch.unbind();
        let mut guard = SessionGuard::take(&self.inner)?;
        let result: Result<NativeFrameResultTuple, DetachedStepErr> = py.detach(|| {
            let raw_poses: Vec<String> = {
                let arr: Vec<serde_json::Value> = serde_json::from_str(&poses_owned)
                    .map_err(|e| DetachedStepErr::Value(format!("Invalid poses JSON: {e}")))?;
                arr.into_iter().map(|v| v.to_string()).collect()
            };
            let mut poses: Vec<BTreeMap<String, Landmark>> = Vec::with_capacity(raw_poses.len());
            for raw_pose in raw_poses {
                poses.push(
                    parse_tracking_landmark_map_json(&raw_pose)
                        .map_err(|e| DetachedStepErr::Value(e.to_string()))?,
                );
            }
            let mut host = PyPipelineHost {
                dispatch: &dispatch_py,
                error: None,
            };
            let outcome = guard.as_mut().process_continuous_observation(
                timestamp,
                width,
                height,
                &poses,
                side_owned.as_deref(),
                &mut host,
            );
            if let Some(err) = host.error.take() {
                return Err(DetachedStepErr::HostPy(err));
            }
            let res = outcome.map_err(DetachedStepErr::Pipeline)?;
            Ok(frame_result_to_tuple(&res))
        });
        drop(dispatch_py);
        result.map_err(detached_err_to_py)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ENGINE_BACKEND", ENGINE_BACKEND)?;
    m.add("NATIVE_VERSION", VERSION)?;
    m.add("CONTRACT_VERSION", CONTRACT_VERSION)?;
    m.add_class::<NativeLandmark>()?;
    m.add_class::<NativeSessionTracker>()?;
    m.add_class::<NativeMetricRegistry>()?;
    m.add_class::<NativeTemporalEvaluator>()?;
    m.add_class::<NativeAnalysisSession>()?;
    m.add_function(wrap_pyfunction!(pixel_xy, m)?)?;
    m.add_function(wrap_pyfunction!(wrapped_deg, m)?)?;
    m.add_function(wrap_pyfunction!(reliable_landmark, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_angles, m)?)?;
    m.add_function(wrap_pyfunction!(torso_axis_alignment_xy, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_pose_origin_str, m)?)?;
    m.add_function(wrap_pyfunction!(infer_pose_origin_list, m)?)?;
    m.add_function(wrap_pyfunction!(tag_pose_origin_entries, m)?)?;
    m.add_function(wrap_pyfunction!(seconds_to_ms, m)?)?;
    m.add_function(wrap_pyfunction!(ms_to_seconds, m)?)?;
    m.add_function(wrap_pyfunction!(validate_observation_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_sequence_json, m)?)?;
    m.add_function(wrap_pyfunction!(frame_json_to_envelope_json, m)?)?;
    m.add_function(wrap_pyfunction!(envelope_json_to_frame_json, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_xy_px, m)?)?;
    m.add_function(wrap_pyfunction!(validate_tracking_config_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_anchors_json, m)?)?;
    m.add_function(wrap_pyfunction!(extract_pose_candidate_json, m)?)?;
    m.add_function(wrap_pyfunction!(are_near_duplicate_candidates_json, m)?)?;
    m.add_function(wrap_pyfunction!(filter_and_deduplicate_candidates_json, m)?)?;
    m.add_function(wrap_pyfunction!(filter_and_deduplicate_poses_json, m)?)?;
    m.add_function(wrap_pyfunction!(exponential_smooth_step_py, m)?)?;
    m.add_function(wrap_pyfunction!(smooth_series_causal_py, m)?)?;
    m.add_function(wrap_pyfunction!(smooth_series_batch_py, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_baseline_py, m)?)?;
    m.add_function(wrap_pyfunction!(summarize_intervals_py, m)?)?;
    m.add_function(wrap_pyfunction!(check_repeatability_py, m)?)?;
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    Ok(())
}
