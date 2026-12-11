#![forbid(unsafe_code)]

//! Pure Rust, UI-independent movement analysis core (`MC-RUST-001` Stage R1).
//!
//! This crate intentionally excludes Python/PyO3, NumPy, ML inference, GUI,
//! network, and filesystem runtime dependencies so the same numerical engine
//! compiles across desktop, WebAssembly (`wasm32-unknown-unknown`), and mobile targets.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Semantic package version matching workspace `Cargo.toml` and `pyproject.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Structural data-contract version preserved from MovementCore v1.0.
pub const CONTRACT_VERSION: &str = "1.0";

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
}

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

/// Canonical 2D/3D pose landmark DTO matching `movement_core.contracts.Landmark`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Landmark {
    /// Normalized image x coordinate (`[0.0, 1.0]`, left-to-right).
    pub x: f64,
    /// Normalized image y coordinate (`[0.0, 1.0]`, top-to-bottom).
    pub y: f64,
    /// Optional landmark visibility confidence in `[0.0, 1.0]`.
    pub visibility: Option<f64>,
    /// Optional landmark presence confidence in `[0.0, 1.0]`.
    pub presence: Option<f64>,
    /// Optional relative depth coordinate.
    pub z: Option<f64>,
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
            visibility,
            presence,
            z,
            origin,
        }
    }
}

/// Convert normalized image `(x, y)` into y-up pixel coordinates `[x * width, -y * height]`.
#[must_use]
pub fn pixel(landmark: &Landmark, width: f64, height: f64) -> [f64; 2] {
    [landmark.x * width, -landmark.y * height]
}

/// Wrap an integer angle in degrees into `[-180, 180)` without overflow.
#[must_use]
pub fn wrapped_i64(angle: i64) -> i64 {
    (angle.rem_euclid(360) + 180).rem_euclid(360) - 180
}

/// Wrap an angle in degrees matching Python `(angle + 180.0) % 360.0 - 180.0` in IEEE-754 `f64`.
#[must_use]
pub fn wrapped(angle: f64) -> f64 {
    if !angle.is_finite() {
        return f64::NAN;
    }
    (angle + 180.0).rem_euclid(360.0) - 180.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_matches_slice1_golden_vectors() {
        let cases = [
            ((0.0, 0.0), (640.0, 480.0), [0.0, 0.0]),
            ((1.0, 1.0), (640.0, 480.0), [640.0, -480.0]),
            ((0.25, 0.75), (640.0, 480.0), [160.0, -360.0]),
            ((0.25, 0.75), (1280.0, 720.0), [320.0, -540.0]),
            (
                (0.25, 0.75),
                (9223372036854775808.0, 480.0),
                [2.305843009213694e18, -360.0],
            ),
        ];
        for ((x, y), (w, h), expected) in cases {
            let lm = Landmark::new(x, y, Some(0.95), Some(0.95), None, PoseOrigin::Detected);
            let out = pixel(&lm, w, h);
            assert!((out[0] - expected[0]).abs() <= 1e-12);
            assert!((out[1] - expected[1]).abs() <= 1e-12);
        }
    }

    #[test]
    fn wrapped_matches_slice1_golden_vectors() {
        let cases = [
            (-540.0, -180.0),
            (-360.0, 0.0),
            (-181.0, 179.0),
            (-180.0, -180.0),
            (-179.5, -179.5),
            (-1.0, -1.0),
            (0.0, 0.0),
            (1.0, 1.0),
            (179.5, 179.5),
            (180.0, -180.0),
            (181.0, -179.0),
            (359.0, -1.0),
            (360.0, 0.0),
            (540.0, -180.0),
        ];
        for (input, expected) in cases {
            let actual = wrapped(input);
            assert!(
                (actual - expected).abs() <= 1e-12,
                "wrapped({input}) = {actual}, expected {expected}"
            );
            assert!((-180.0..180.0).contains(&actual));
        }

        // Exact IEEE-754 parity with Python `(a + 180) % 360 - 180` for nextafter(-180.0, -inf).
        // Use bit manipulation for MSRV 1.85 compatibility (f64::next_down stabilized in 1.86).
        let below_neg_180 = f64::from_bits((-180.0_f64).to_bits() + 1);
        assert!(below_neg_180 < -180.0);
        assert_eq!(wrapped(below_neg_180), 180.0);

        // Exact integer modulo beyond 2^53 precision and near i64 bounds.
        assert_eq!(wrapped_i64((1_i64 << 53) + 1), 33);
        assert_eq!(wrapped_i64(i64::MAX), 7);
        assert_eq!(wrapped_i64(i64::MIN), -8);
    }

    #[test]
    fn pose_origin_normalization_and_serde_round_trip() {
        assert_eq!(
            normalize_pose_origin(Some("crop_detected"), PoseOrigin::Detected),
            PoseOrigin::CropDetected
        );
        assert_eq!(
            normalize_pose_origin(Some("unknown"), PoseOrigin::Propagated),
            PoseOrigin::Propagated
        );
        let lm = Landmark::new(
            0.5,
            0.25,
            Some(0.9),
            Some(0.8),
            Some(-0.1),
            PoseOrigin::Detected,
        );
        let json = serde_json::to_string(&lm).expect("serialize landmark");
        let parsed: Landmark = serde_json::from_str(&json).expect("deserialize landmark");
        assert_eq!(parsed, lm);
    }
}
