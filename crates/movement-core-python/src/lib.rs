//! PyO3 native extension (`movement_core._native`) for MovementCore (`MC-RUST-001` Stage R2).

use std::collections::BTreeMap;

use movement_core::{
    CONTRACT_VERSION, CoordinateSystem, CoreError, ENGINE_BACKEND, FrameObservation,
    FrameToEnvelopeOptions, Landmark, PoseOrigin, VERSION, calculate,
    envelope_to_frame_observation, frame_observation_to_envelope, infer_pose_origin,
    normalize_pose_origin, parse_observation_json, parse_sequence_json, pixel, reliable,
    seconds_to_timestamp_ms, serialize_observation_json, serialize_sequence_json, tag_pose_origin,
    timestamp_ms_to_seconds, torso_axis_alignment, wrapped, wrapped_i64,
};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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

fn tuple_to_landmark(t: LandmarkTuple) -> Landmark {
    Landmark::new(t.0, t.1, t.2, t.3, None, PoseOrigin::Detected)
}

/// Immutable native landmark DTO exposed from Rust.
#[pyclass(frozen, get_all)]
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

/// Return diagnostic metadata about the loaded Rust native extension.
#[pyfunction]
fn backend_info() -> (&'static str, &'static str, &'static str) {
    (ENGINE_BACKEND, VERSION, CONTRACT_VERSION)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ENGINE_BACKEND", ENGINE_BACKEND)?;
    m.add("NATIVE_VERSION", VERSION)?;
    m.add("CONTRACT_VERSION", CONTRACT_VERSION)?;
    m.add_class::<NativeLandmark>()?;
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
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    Ok(())
}
