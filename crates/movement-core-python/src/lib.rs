//! PyO3 native extension (`movement_core._native`) for MovementCore (`MC-RUST-001` Stage R1).

use movement_core::{
    CONTRACT_VERSION, ENGINE_BACKEND, Landmark, PoseOrigin, VERSION, normalize_pose_origin, pixel,
    wrapped, wrapped_i64,
};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;

/// Immutable native landmark DTO smoke class exposed from Rust.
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

/// Normalize an optional pose provenance string into a canonical `PoseOrigin` string.
#[pyfunction]
#[pyo3(signature = (value, default="detected"))]
fn normalize_pose_origin_str(value: Option<&str>, default: &str) -> String {
    let fallback = PoseOrigin::parse(default).unwrap_or(PoseOrigin::Detected);
    normalize_pose_origin(value, fallback).as_str().to_owned()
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
    m.add_function(wrap_pyfunction!(normalize_pose_origin_str, m)?)?;
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    Ok(())
}
