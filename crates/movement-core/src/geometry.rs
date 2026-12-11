//! Pure 2D landmark geometry and angle primitives (`MC-RUST-001` Stage R2).

use crate::CoreError;
use crate::contracts::{Landmark, PoseOrigin};
use crate::quality::reliable;

/// Sagittal posture angles returned by [`calculate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SagittalAngles {
    /// Dimensionless forward-head projection in torso lengths.
    pub head_forward: f64,
    /// Head inclination angle in degrees.
    pub head_inclination: f64,
    /// Trunk inclination angle in degrees.
    pub trunk_inclination: f64,
}

/// Projected torso-axis alignment returned by [`torso_axis_alignment`].
#[derive(Debug, Clone, PartialEq)]
pub struct TorsoAxisAlignment {
    /// Tilt angle in degrees from image-up, positive toward camera-right.
    pub tilt_degrees: f64,
    /// Midpoint of left and right shoulders in normalized image coordinates.
    pub shoulder_midpoint: Landmark,
    /// Midpoint of left and right hips in normalized image coordinates.
    pub hip_midpoint: Landmark,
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

/// Compute `head_forward`, `head_inclination`, and `trunk_inclination` from 2D y-up vectors.
///
/// Matches `movement_core.geometry.calculate` semantics and error messages.
pub fn calculate(
    ear: [f64; 2],
    shoulder: [f64; 2],
    hip: [f64; 2],
    facing: &str,
) -> Result<SagittalAngles, CoreError> {
    if !ear[0].is_finite()
        || !ear[1].is_finite()
        || !shoulder[0].is_finite()
        || !shoulder[1].is_finite()
        || !hip[0].is_finite()
        || !hip[1].is_finite()
    {
        return Err(CoreError::DegenerateGeometry(
            "Nonfinite or degenerate geometry".to_owned(),
        ));
    }
    let torso_dx = shoulder[0] - hip[0];
    let torso_dy = shoulder[1] - hip[1];
    let length = torso_dx.hypot(torso_dy);
    if !length.is_finite() || length <= 0.0 {
        return Err(CoreError::DegenerateGeometry(
            "Nonfinite or degenerate geometry".to_owned(),
        ));
    }
    let tx = torso_dx / length;
    let ty = torso_dy / length;
    let f = if facing == "right" { 1.0 } else { -1.0 };
    let nx = f * ty;
    let ny = -f * tx;

    let hx = ear[0] - shoulder[0];
    let hy = ear[1] - shoulder[1];
    let h_len = hx.hypot(hy);
    if !h_len.is_finite() || h_len <= 0.0 {
        return Err(CoreError::DegenerateGeometry(
            "Degenerate shoulder-to-ear segment".to_owned(),
        ));
    }

    let h_dot_n = hx * nx + hy * ny;
    let h_dot_t = hx * tx + hy * ty;

    Ok(SagittalAngles {
        head_forward: h_dot_n / length,
        head_inclination: h_dot_n.atan2(h_dot_t).to_degrees(),
        trunk_inclination: (f * tx).atan2(ty).to_degrees(),
    })
}

/// Compute screen-space torso-axis tilt (`(width - 1, height - 1)` convention) and midpoints.
///
/// Returns `None` if dimensions are `<= 1`, any of the four torso landmarks fails [`reliable`],
/// or the projected torso length is `< 1.0` pixel.
#[must_use]
pub fn torso_axis_alignment(
    left_shoulder: Option<&Landmark>,
    right_shoulder: Option<&Landmark>,
    left_hip: Option<&Landmark>,
    right_hip: Option<&Landmark>,
    width: f64,
    height: f64,
    confidence: f64,
) -> Option<TorsoAxisAlignment> {
    if !width.is_finite()
        || !height.is_finite()
        || width <= 1.0
        || height <= 1.0
        || !reliable(left_shoulder, confidence)
        || !reliable(right_shoulder, confidence)
        || !reliable(left_hip, confidence)
        || !reliable(right_hip, confidence)
    {
        return None;
    }
    let ls = left_shoulder?;
    let rs = right_shoulder?;
    let lh = left_hip?;
    let rh = right_hip?;

    let shoulder = Landmark::new(
        (ls.x + rs.x) / 2.0,
        (ls.y + rs.y) / 2.0,
        None,
        None,
        None,
        PoseOrigin::Detected,
    );
    let hip = Landmark::new(
        (lh.x + rh.x) / 2.0,
        (lh.y + rh.y) / 2.0,
        None,
        None,
        None,
        PoseOrigin::Detected,
    );

    let dx = (shoulder.x - hip.x) * (width - 1.0);
    let dy = (hip.y - shoulder.y) * (height - 1.0);
    if !dx.is_finite() || !dy.is_finite() || dx.hypot(dy) < 1.0 {
        return None;
    }

    Some(TorsoAxisAlignment {
        tilt_degrees: dx.atan2(dy).to_degrees(),
        shoulder_midpoint: shoulder,
        hip_midpoint: hip,
    })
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
    fn wrapped_matches_slice1_golden_and_boundary_vectors() {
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
            assert!((actual - expected).abs() <= 1e-12);
        }
        let below_neg_180 = f64::from_bits((-180.0_f64).to_bits() + 1);
        assert!(below_neg_180 < -180.0);
        assert_eq!(wrapped(below_neg_180), 180.0);

        assert_eq!(wrapped_i64((1_i64 << 53) + 1), 33);
        assert_eq!(wrapped_i64(i64::MAX), 7);
        assert_eq!(wrapped_i64(i64::MIN), -8);
    }

    #[test]
    fn calculate_upright_and_degenerate_cases() {
        let res = calculate([0.0, 60.0], [0.0, 0.0], [0.0, -200.0], "right").expect("upright");
        assert!((res.head_forward - 0.0).abs() <= 1e-12);
        assert!((res.head_inclination - 0.0).abs() <= 1e-12);
        assert!((res.trunk_inclination - 0.0).abs() <= 1e-12);

        let err_torso = calculate([0.0, 60.0], [0.0, 0.0], [0.0, 0.0], "right").unwrap_err();
        assert!(err_torso.to_string().contains("Nonfinite or degenerate"));

        let err_head = calculate([0.0, 0.0], [0.0, 0.0], [0.0, -200.0], "right").unwrap_err();
        assert!(err_head.to_string().contains("Degenerate shoulder-to-ear"));
    }

    #[test]
    fn torso_axis_alignment_handles_upright_and_invalid_dims() {
        let ls = Landmark::new(0.45, 0.25, Some(0.9), Some(0.9), None, PoseOrigin::Detected);
        let rs = Landmark::new(0.55, 0.25, Some(0.9), Some(0.9), None, PoseOrigin::Detected);
        let lh = Landmark::new(0.45, 0.65, Some(0.9), Some(0.9), None, PoseOrigin::Detected);
        let rh = Landmark::new(0.55, 0.65, Some(0.9), Some(0.9), None, PoseOrigin::Detected);
        let aligned = torso_axis_alignment(
            Some(&ls),
            Some(&rs),
            Some(&lh),
            Some(&rh),
            640.0,
            480.0,
            0.5,
        )
        .expect("aligned");
        assert!(aligned.tilt_degrees.abs() <= 1e-12);
        assert!((aligned.shoulder_midpoint.x - 0.5).abs() <= 1e-12);
        assert!((aligned.hip_midpoint.y - 0.65).abs() <= 1e-12);

        assert!(
            torso_axis_alignment(Some(&ls), Some(&rs), Some(&lh), Some(&rh), 1.0, 480.0, 0.5)
                .is_none()
        );
    }
}
