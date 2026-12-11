//! Landmark reliability gating primitives (`MC-RUST-001` Stage R2).

use crate::contracts::Landmark;

/// Return whether `landmark` has finite `[0.0, 1.0]` coordinates and visibility/presence
/// meeting `confidence <= v <= 1.0`. Missing or non-finite values always return `false`.
#[must_use]
pub fn reliable(landmark: Option<&Landmark>, confidence: f64) -> bool {
    let Some(p) = landmark else {
        return false;
    };
    let (Some(vis), Some(pres)) = (p.visibility, p.presence) else {
        return false;
    };
    p.x.is_finite()
        && p.y.is_finite()
        && vis.is_finite()
        && pres.is_finite()
        && confidence.is_finite()
        && (0.0..=1.0).contains(&p.x)
        && (0.0..=1.0).contains(&p.y)
        && (confidence..=1.0).contains(&vis)
        && (confidence..=1.0).contains(&pres)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::PoseOrigin;

    fn mk(x: f64, y: f64, vis: Option<f64>, pres: Option<f64>) -> Landmark {
        Landmark::new(x, y, vis, pres, None, PoseOrigin::Detected)
    }

    #[test]
    fn reliable_boundaries_and_missingness() {
        assert!(!reliable(None, 0.5));
        assert!(reliable(Some(&mk(0.0, 0.0, Some(0.5), Some(0.5))), 0.5));
        assert!(reliable(Some(&mk(1.0, 1.0, Some(1.0), Some(1.0))), 0.5));
        assert!(!reliable(Some(&mk(-0.01, 0.5, Some(0.9), Some(0.9))), 0.5));
        assert!(!reliable(Some(&mk(1.01, 0.5, Some(0.9), Some(0.9))), 0.5));
        assert!(!reliable(Some(&mk(0.5, 0.5, None, Some(0.9))), 0.5));
        assert!(!reliable(Some(&mk(0.5, 0.5, Some(0.9), None)), 0.5));
        assert!(!reliable(Some(&mk(0.5, 0.5, Some(0.49), Some(0.9))), 0.5));
        assert!(!reliable(Some(&mk(0.5, 0.5, Some(0.9), Some(1.01))), 0.5));
        assert!(!reliable(
            Some(&mk(f64::NAN, 0.5, Some(0.9), Some(0.9))),
            0.5
        ));
        assert!(!reliable(
            Some(&mk(0.5, f64::INFINITY, Some(0.9), Some(0.9))),
            0.5
        ));
        assert!(!reliable(
            Some(&mk(0.5, 0.5, Some(0.9), Some(0.9))),
            f64::NAN
        ));
    }
}
