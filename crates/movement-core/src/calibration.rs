//! Generic robust baseline calibration, interval summaries, and repeatability checks (`MC-RUST-001` Stage R5).
//!
//! Pure Rust implementation with zero Python/PyO3/NumPy/ML/GUI/network/fs dependencies.
//! Matches `numpy.quantile(..., method="linear")` and `numpy.median` semantics to `1e-12`.

use serde::{Deserialize, Serialize};

use crate::CoreError;
use crate::geometry::wrapped;

fn require_finite(value: f64, name: &str) -> Result<f64, CoreError> {
    if !value.is_finite() {
        return Err(CoreError::ContractValidation(format!(
            "{name} must be finite"
        )));
    }
    Ok(value)
}

/// Format an `f64` with Python-like trailing `.0` for exact integer floats in error strings.
fn py_float(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

/// Half-open `[start, end)` timestamp interval used for passage summaries.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TimeInterval {
    pub start: f64,
    pub end: f64,
}

impl TimeInterval {
    /// Validate finiteness and strict ordering (`start < end`).
    pub fn validate(&self) -> Result<(), CoreError> {
        let start = require_finite(self.start, "TimeInterval.start")?;
        let end = require_finite(self.end, "TimeInterval.end")?;
        if start >= end {
            return Err(CoreError::ContractValidation(
                "TimeInterval.start must be strictly less than TimeInterval.end".to_owned(),
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn duration(&self) -> f64 {
        self.end - self.start
    }
}

/// Parameters governing baseline calibration windowing, gap handling, and stability.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BaselineConfig {
    pub window_duration_seconds: f64,
    pub min_valid_duration_seconds: f64,
    pub min_samples: usize,
    pub max_gap_seconds: f64,
    pub max_mad: Option<f64>,
    pub angular: bool,
}

impl Default for BaselineConfig {
    fn default() -> Self {
        Self {
            window_duration_seconds: 3.0,
            min_valid_duration_seconds: 2.0,
            min_samples: 10,
            max_gap_seconds: 0.5,
            max_mad: None,
            angular: false,
        }
    }
}

impl BaselineConfig {
    /// Validate finite bounds, sample thresholds, and optional MAD cap.
    pub fn validate(&self) -> Result<(), CoreError> {
        let win = require_finite(
            self.window_duration_seconds,
            "BaselineConfig.window_duration_seconds",
        )?;
        let min_dur = require_finite(
            self.min_valid_duration_seconds,
            "BaselineConfig.min_valid_duration_seconds",
        )?;
        let max_gap = require_finite(self.max_gap_seconds, "BaselineConfig.max_gap_seconds")?;
        if win <= 0.0 {
            return Err(CoreError::ContractValidation(
                "BaselineConfig.window_duration_seconds must be > 0".to_owned(),
            ));
        }
        if min_dur < 0.0 {
            return Err(CoreError::ContractValidation(
                "BaselineConfig.min_valid_duration_seconds must be >= 0".to_owned(),
            ));
        }
        if max_gap <= 0.0 {
            return Err(CoreError::ContractValidation(
                "BaselineConfig.max_gap_seconds must be > 0".to_owned(),
            ));
        }
        if self.min_samples < 1 {
            return Err(CoreError::ContractValidation(
                "BaselineConfig.min_samples must be an int >= 1".to_owned(),
            ));
        }
        if let Some(raw_mad) = self.max_mad {
            let mad = require_finite(raw_mad, "BaselineConfig.max_mad")?;
            if mad < 0.0 {
                return Err(CoreError::ContractValidation(
                    "BaselineConfig.max_mad must be >= 0".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// Estimated robust median baseline, MAD dispersion, and valid coverage statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaselineEstimate {
    pub metric_id: String,
    pub baseline: f64,
    pub mad: f64,
    pub valid_duration: f64,
    pub valid_coverage: f64,
    pub sample_count: usize,
    pub angular: bool,
}

/// Distribution and continuous-duration summary over one or more [`TimeInterval`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntervalSummary {
    pub median: f64,
    pub lower_quantile: f64,
    pub upper_quantile: f64,
    pub lower: f64,
    pub upper: f64,
    pub valid_duration: f64,
    pub selected_duration: f64,
    pub sample_count: usize,
    pub inside_fraction: f64,
    pub minimum_time: f64,
    pub maximum_time: f64,
}

/// Outcome of the four-hold repeatability check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepeatabilityResult {
    pub passed: bool,
    pub reason: String,
    pub medians: Vec<f64>,
    pub noise: Option<f64>,
}

fn validate_monotonic_samples(samples: &[(f64, Option<f64>)]) -> Result<(), CoreError> {
    let mut prev_t: Option<f64> = None;
    for (idx, (ts, _val)) in samples.iter().enumerate() {
        let fts = require_finite(*ts, &format!("samples[{idx}][0]"))?;
        if let Some(pt) = prev_t {
            if fts <= pt {
                return Err(CoreError::ContractValidation(
                    "Sample timestamps must be finite and strictly increasing".to_owned(),
                ));
            }
        }
        prev_t = Some(fts);
    }
    Ok(())
}

fn wrap_angle_safe(angle: f64) -> f64 {
    if !angle.is_finite() {
        return f64::NAN;
    }
    let reduced = angle.rem_euclid(360.0);
    (reduced + 180.0).rem_euclid(360.0) - 180.0
}

/// Exact NumPy `method="linear"` quantile over a pre-sorted finite non-empty slice (`0.0 <= q <= 1.0`).
///
/// Uses NumPy's `_lerp` upper/lower branches when `b - a` is finite and falls back to a convex
/// combination when `b - a` overflows (e.g., opposite-sign `±1e308` inputs).
pub fn linear_quantile(sorted: &[f64], q: f64) -> Result<f64, CoreError> {
    if sorted.is_empty() {
        return Err(CoreError::ContractValidation(
            "sorted quantile slice must be non-empty".to_owned(),
        ));
    }
    if sorted.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::ContractValidation(
            "sorted quantile slice must contain only finite values".to_owned(),
        ));
    }
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return Err(CoreError::ContractValidation(
            "quantile q must be finite and in [0.0, 1.0]".to_owned(),
        ));
    }
    let n = sorted.len();
    if n == 1 {
        return Ok(sorted[0]);
    }
    let pos = q * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (pos.ceil() as usize).min(n - 1);
    if lo == hi {
        return Ok(sorted[lo]);
    }
    let a = sorted[lo];
    let b = sorted[hi];
    let frac = pos - (lo as f64);
    let diff = b - a;
    if diff.is_finite() {
        if frac < 0.5 {
            Ok(a + diff * frac)
        } else {
            Ok(b - diff * (1.0 - frac))
        }
    } else {
        Ok((1.0 - frac) * a + frac * b)
    }
}

fn median_f64(values: &[f64]) -> Result<f64, CoreError> {
    if values.is_empty() {
        return Err(CoreError::ContractValidation(
            "median requires at least one value".to_owned(),
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::ContractValidation(
            "median inputs must contain only finite values".to_owned(),
        ));
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        Ok(sorted[n / 2])
    } else {
        let a = sorted[n / 2 - 1];
        let b = sorted[n / 2];
        let sum = a + b;
        if sum.is_finite() {
            Ok(0.5 * sum)
        } else {
            Ok(0.5 * a + 0.5 * b)
        }
    }
}

/// Estimate a robust median + MAD baseline over a finite time window.
pub fn estimate_baseline(
    metric_id: &str,
    samples: &[(f64, Option<f64>)],
    start_timestamp: f64,
    config: &BaselineConfig,
) -> Result<BaselineEstimate, CoreError> {
    if metric_id.trim().is_empty() {
        return Err(CoreError::ContractValidation(
            "metric_id must be a non-empty string".to_owned(),
        ));
    }
    config.validate()?;
    let start = require_finite(start_timestamp, "start_timestamp")?;
    validate_monotonic_samples(samples)?;

    let end = start + config.window_duration_seconds;
    let window: Vec<(f64, Option<f64>)> = samples
        .iter()
        .copied()
        .filter(|&(ts, _)| ts >= start && ts <= end)
        .collect();
    let valid: Vec<(f64, f64)> = window
        .iter()
        .filter_map(|&(ts, val)| val.filter(|v| v.is_finite()).map(|v| (ts, v)))
        .collect();

    let mut duration = 0.0;
    for pair in window.windows(2) {
        let (ta, va_opt) = pair[0];
        let (tb, vb_opt) = pair[1];
        if let (Some(va), Some(vb)) = (va_opt, vb_opt) {
            if va.is_finite() && vb.is_finite() {
                let dt = tb - ta;
                if dt > 0.0 && dt <= config.max_gap_seconds {
                    duration += dt;
                }
            }
        }
    }

    if valid.len() < config.min_samples || duration + 1e-8 < config.min_valid_duration_seconds {
        return Err(CoreError::ContractValidation(format!(
            "Calibration rejected for {metric_id}: {duration:.2}s valid, {} samples; need {}s and {}",
            valid.len(),
            py_float(config.min_valid_duration_seconds),
            config.min_samples,
        )));
    }

    let mut values: Vec<f64> = valid.iter().map(|&(_, v)| v).collect();
    if config.angular {
        let anchor = values[0];
        let direct_safe = anchor.abs() <= 1e12
            && values.iter().all(|&v| {
                let diff = v - anchor;
                diff.is_finite() && (anchor + wrapped(diff)).is_finite()
            });
        if direct_safe {
            for v in &mut values {
                *v = anchor + wrapped(*v - anchor);
            }
        } else {
            let wrapped_anchor = wrap_angle_safe(anchor);
            for v in &mut values {
                let w = wrap_angle_safe(*v);
                *v = wrapped_anchor + wrapped(w - wrapped_anchor);
            }
        }
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::ContractValidation(format!(
            "Calibration rejected: non-finite values for {metric_id}"
        )));
    }
    let med = median_f64(&values)?;
    let deviations: Vec<f64> = values.iter().map(|v| (v - med).abs()).collect();
    let mad = median_f64(&deviations)?;
    let baseline = if config.angular { wrapped(med) } else { med };
    if !baseline.is_finite() || !mad.is_finite() {
        return Err(CoreError::ContractValidation(format!(
            "Calibration rejected: non-finite estimate for {metric_id}"
        )));
    }
    if let Some(max_mad) = config.max_mad {
        if mad > max_mad {
            return Err(CoreError::ContractValidation(format!(
                "Calibration rejected: unstable {metric_id} (MAD {mad:.3})"
            )));
        }
    }

    Ok(BaselineEstimate {
        metric_id: metric_id.to_owned(),
        baseline,
        mad,
        valid_duration: duration,
        valid_coverage: duration / config.window_duration_seconds,
        sample_count: valid.len(),
        angular: config.angular,
    })
}

/// Summarize quantile bounds and reliable coverage across non-overlapping intervals.
#[allow(clippy::too_many_arguments)]
pub fn summarize_intervals(
    samples: &[(f64, Option<f64>)],
    intervals: &[TimeInterval],
    max_gap_seconds: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    lower_percentile: f64,
    upper_percentile: f64,
    min_usable_samples: i64,
) -> Result<IntervalSummary, CoreError> {
    let max_gap = require_finite(max_gap_seconds, "max_gap_seconds")?;
    if max_gap <= 0.0 {
        return Err(CoreError::ContractValidation(
            "Maximum tracking gap must be finite and positive".to_owned(),
        ));
    }
    let lo_pct = require_finite(lower_percentile, "lower_percentile")?;
    let hi_pct = require_finite(upper_percentile, "upper_percentile")?;
    if !(0.0 <= lo_pct && lo_pct < hi_pct && hi_pct <= 100.0) {
        return Err(CoreError::ContractValidation(
            "Suggested percentiles must satisfy 0 <= lower < upper <= 100".to_owned(),
        ));
    }
    validate_monotonic_samples(samples)?;
    if intervals.is_empty() {
        return Err(CoreError::ContractValidation(
            "At least one interval is required".to_owned(),
        ));
    }

    for iv in intervals {
        iv.validate()?;
    }
    let mut ordered = intervals.to_vec();
    ordered.sort_by(|a, b| a.start.total_cmp(&b.start));
    for pair in ordered.windows(2) {
        if pair[0].end > pair[1].start {
            return Err(CoreError::ContractValidation(
                "Example intervals must not overlap".to_owned(),
            ));
        }
    }

    let selected: Vec<(f64, Option<f64>)> = samples
        .iter()
        .copied()
        .filter(|&(ts, _)| ordered.iter().any(|iv| iv.start <= ts && ts < iv.end))
        .collect();
    let valid: Vec<(f64, f64)> = selected
        .iter()
        .filter_map(|&(ts, val)| val.filter(|v| v.is_finite()).map(|v| (ts, v)))
        .collect();

    let min_req = if min_usable_samples <= 2 {
        2_usize
    } else {
        usize::try_from(min_usable_samples).unwrap_or(usize::MAX)
    };
    if valid.len() < min_req {
        return Err(CoreError::ContractValidation(
            "Not enough reliable samples; choose another passage or skip this metric".to_owned(),
        ));
    }

    let mut raw_values: Vec<f64> = valid.iter().map(|&(_, v)| v).collect();
    let mut sorted_values = raw_values.clone();
    sorted_values.sort_by(f64::total_cmp);
    let p_lo = linear_quantile(&sorted_values, lo_pct / 100.0)?;
    let median = linear_quantile(&sorted_values, 0.5)?;
    let p_hi = linear_quantile(&sorted_values, hi_pct / 100.0)?;

    let lo = match lower {
        None => p_lo,
        Some(v) => require_finite(v, "lower")?,
    };
    let hi = match upper {
        None => p_hi,
        Some(v) => require_finite(v, "upper")?,
    };
    if lo > hi {
        return Err(CoreError::ContractValidation(
            "Acceptable range must have finite, ordered limits".to_owned(),
        ));
    }

    let mut duration = 0.0;
    for pair in selected.windows(2) {
        let (ta, va_opt) = pair[0];
        let (tb, vb_opt) = pair[1];
        if let (Some(va), Some(vb)) = (va_opt, vb_opt) {
            if va.is_finite() && vb.is_finite() {
                let dt = tb - ta;
                if dt > 0.0
                    && dt <= max_gap
                    && ordered.iter().any(|iv| iv.start <= ta && tb < iv.end)
                {
                    duration += dt;
                }
            }
        }
    }
    if duration <= 0.0 {
        return Err(CoreError::ContractValidation(
            "No continuous reliable footage; select a longer stable passage".to_owned(),
        ));
    }

    let selected_duration: f64 = ordered.iter().map(TimeInterval::duration).sum();
    let inside_count = raw_values.iter().filter(|&&v| lo <= v && v <= hi).count();
    let inside_fraction = (inside_count as f64) / (raw_values.len() as f64);

    // Match Python `min(valid, key=lambda item: item[1])` / `max(...)`: first occurrence wins ties.
    let mut min_item = valid[0];
    let mut max_item = valid[0];
    for &item in &valid[1..] {
        if item.1 < min_item.1 {
            min_item = item;
        }
        if item.1 > max_item.1 {
            max_item = item;
        }
    }
    raw_values.clear();

    Ok(IntervalSummary {
        median,
        lower_quantile: p_lo,
        upper_quantile: p_hi,
        lower: lo,
        upper: hi,
        valid_duration: duration,
        selected_duration,
        sample_count: valid.len(),
        inside_fraction,
        minimum_time: min_item.0,
        maximum_time: max_item.0,
    })
}

/// Verify repeated change and return exceed within-hold variation across 4 holds.
pub fn check_repeatability(
    samples: &[(f64, Option<f64>)],
    holds: &[TimeInterval],
    max_gap_seconds: f64,
    min_hold_valid_duration: f64,
    min_hold_valid_fraction: f64,
) -> Result<RepeatabilityResult, CoreError> {
    if holds.len() != 4 {
        return Ok(RepeatabilityResult {
            passed: false,
            reason: "Capture neutral, change, return, and a fresh repetition".to_owned(),
            medians: Vec::new(),
            noise: None,
        });
    }
    let min_dur = require_finite(min_hold_valid_duration, "min_hold_valid_duration")?;
    let min_frac = require_finite(min_hold_valid_fraction, "min_hold_valid_fraction")?;

    let mut stats: Vec<IntervalSummary> = Vec::with_capacity(4);
    for hold in holds {
        match summarize_intervals(
            samples,
            &[*hold],
            max_gap_seconds,
            None,
            None,
            10.0,
            90.0,
            2,
        ) {
            Ok(s) => stats.push(s),
            Err(err) => {
                return Ok(RepeatabilityResult {
                    passed: false,
                    reason: err.to_string(),
                    medians: Vec::new(),
                    noise: None,
                });
            }
        }
    }

    let medians: Vec<f64> = stats.iter().map(|s| s.median).collect();
    if stats
        .iter()
        .any(|s| s.valid_duration < min_dur || (s.valid_duration / s.selected_duration) < min_frac)
    {
        return Ok(RepeatabilityResult {
            passed: false,
            reason: "Too little reliable footage in a hold; adjust framing, then retry or skip"
                .to_owned(),
            medians,
            noise: None,
        });
    }

    let mut noise = 0.0_f64;
    for s in &stats {
        let spread = s.upper_quantile - s.lower_quantile;
        if spread > noise {
            noise = spread;
        }
    }
    let change = medians[1] - medians[0];
    let repeated = medians[3] - medians[2];
    if change.abs().min(repeated.abs()) <= (2.0 * noise).max(1e-6) || change * repeated <= 0.0 {
        return Ok(RepeatabilityResult {
            passed: false,
            reason:
                "Changes were not distinguishable from hold variation; adjust framing and retry"
                    .to_owned(),
            medians,
            noise: Some(noise),
        });
    }
    if (medians[2] - medians[0]).abs() > (2.0 * noise).max(change.abs() * 0.25).max(1e-6) {
        return Ok(RepeatabilityResult {
            passed: false,
            reason: "Return to neutral did not match the first hold; retry or skip this metric"
                .to_owned(),
            medians,
            noise: Some(noise),
        });
    }

    Ok(RepeatabilityResult {
        passed: true,
        reason: "Repeated change and return distinguished from within-hold variation".to_owned(),
        medians,
        noise: Some(noise),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_baseline_linear_angular_and_mad_rejection() {
        let linear: Vec<(f64, Option<f64>)> = (0..12)
            .map(|i| {
                (
                    (i as f64) * 0.25,
                    Some(0.10 + if i % 2 == 1 { 0.01 } else { -0.01 }),
                )
            })
            .collect();
        let cfg = BaselineConfig {
            max_mad: Some(0.05),
            ..BaselineConfig::default()
        };
        let est = estimate_baseline("head_forward", &linear, 0.0, &cfg).unwrap();
        assert!((est.baseline - 0.10).abs() < 1e-12);
        assert!((est.mad - 0.01).abs() < 1e-12);
        assert_eq!(est.sample_count, 12);
        assert!((est.valid_duration - 2.75).abs() < 1e-12);

        let angular: Vec<(f64, Option<f64>)> = (0..12)
            .map(|i| {
                (
                    (i as f64) * 0.25,
                    Some(if i % 2 == 0 { 179.0 } else { -179.0 }),
                )
            })
            .collect();
        let ang_cfg = BaselineConfig {
            max_mad: Some(5.0),
            angular: true,
            ..BaselineConfig::default()
        };
        let ang_est = estimate_baseline("torso_axis_tilt", &angular, 0.0, &ang_cfg).unwrap();
        assert!((ang_est.baseline.abs() - 180.0).abs() <= 1.0 + 1e-9);
        assert!((ang_est.mad - 1.0).abs() < 1e-12);

        let noisy: Vec<(f64, Option<f64>)> = (0..12)
            .map(|i| ((i as f64) * 0.2, Some(if i % 2 == 0 { 5.0 } else { -5.0 })))
            .collect();
        let noisy_cfg = BaselineConfig {
            window_duration_seconds: 2.5,
            max_mad: Some(1.0),
            ..BaselineConfig::default()
        };
        let err = estimate_baseline("trunk_inclination", &noisy, 0.0, &noisy_cfg).unwrap_err();
        assert!(err.to_string().contains("unstable"));
    }

    #[test]
    fn summarize_intervals_and_repeatability_cases() {
        let samples: Vec<(f64, Option<f64>)> = (0..40)
            .map(|step| {
                let t = (step as f64) * 0.1;
                let val = if t < 1.0 || (2.0..3.0).contains(&t) {
                    (step % 2) as f64 * 0.2
                } else {
                    15.0 + (step % 2) as f64 * 0.2
                };
                (t, Some(val))
            })
            .collect();
        let holds = vec![
            TimeInterval {
                start: 0.0,
                end: 1.0,
            },
            TimeInterval {
                start: 1.0,
                end: 2.0,
            },
            TimeInterval {
                start: 2.0,
                end: 3.0,
            },
            TimeInterval {
                start: 3.0,
                end: 4.0,
            },
        ];
        let sum = summarize_intervals(
            &samples,
            &[holds[0], holds[2]],
            0.5,
            None,
            None,
            10.0,
            90.0,
            2,
        )
        .unwrap();
        assert_eq!(sum.sample_count, 20);
        assert!((sum.inside_fraction - 1.0).abs() < 1e-12);
        // Tie breaking: first minimum is t=0.0, first maximum is t=0.1.
        assert!((sum.minimum_time - 0.0).abs() < 1e-12);
        assert!((sum.maximum_time - 0.1).abs() < 1e-12);

        let rep = check_repeatability(&samples, &holds, 0.5, 0.5, 0.6).unwrap();
        assert!(rep.passed);
        assert_eq!(rep.medians.len(), 4);

        let bad_samples: Vec<(f64, Option<f64>)> = samples
            .iter()
            .map(|&(t, v)| {
                (
                    t,
                    if (2.0..3.0).contains(&t) {
                        Some(14.0)
                    } else {
                        v
                    },
                )
            })
            .collect();
        let bad_rep = check_repeatability(&bad_samples, &holds, 0.5, 0.5, 0.6).unwrap();
        assert!(!bad_rep.passed);
        assert!(bad_rep.reason.contains("Return to neutral"));
    }

    #[test]
    fn linear_quantile_and_median_handle_errors_and_extreme_values() {
        assert!(linear_quantile(&[], 0.5).is_err());
        assert!(linear_quantile(&[1.0], f64::NAN).is_err());
        assert!(linear_quantile(&[1.0], -0.01).is_err());
        assert!(linear_quantile(&[1.0], 1.01).is_err());

        let q_opp = linear_quantile(&[-1e308, 1e308], 0.5).unwrap();
        assert!(q_opp.is_finite() && q_opp.abs() < 1e292);
        let q_opp_quarter = linear_quantile(&[-1e308, 1e308], 0.25).unwrap();
        assert!(q_opp_quarter.is_finite() && (q_opp_quarter + 0.5e308).abs() < 1e293);
        let q_same = linear_quantile(&[1e308, 1e308], 0.5).unwrap();
        assert_eq!(q_same, 1e308);

        assert!(median_f64(&[]).is_err());
        assert_eq!(median_f64(&[1e308, 1e308]).unwrap(), 1e308);
        assert_eq!(median_f64(&[-1e308, 1e308]).unwrap(), 0.0);

        let extreme_samples = [(0.0, Some(-1e308)), (0.5, Some(1e308))];
        let cfg = BaselineConfig {
            window_duration_seconds: 1.0,
            min_valid_duration_seconds: 0.4,
            min_samples: 2,
            max_gap_seconds: 0.6,
            max_mad: None,
            angular: false,
        };
        let est = estimate_baseline("extreme", &extreme_samples, 0.0, &cfg).unwrap();
        assert_eq!(est.baseline, 0.0);
        assert_eq!(est.mad, 1e308);

        let iv = [TimeInterval {
            start: 0.0,
            end: 1.0,
        }];
        let summary =
            summarize_intervals(&extreme_samples, &iv, 0.6, None, None, 10.0, 90.0, 2).unwrap();
        assert_eq!(summary.median, 0.0);
        assert!(summary.lower_quantile.is_finite());
        assert!(summary.upper_quantile.is_finite());

        assert!(linear_quantile(&[f64::NAN, 1.0], 0.5).is_err());
        assert!(median_f64(&[f64::NAN, 1.0]).is_err());

        let ang2 = [(0.0, Some(1e308)), (0.5, Some(-1e308))];
        let ang_cfg = BaselineConfig {
            angular: true,
            min_samples: 2,
            min_valid_duration_seconds: 0.25,
            max_mad: None,
            ..BaselineConfig::default()
        };
        let ang2_est = estimate_baseline("ang2", &ang2, 0.0, &ang_cfg).unwrap();
        assert!(ang2_est.baseline.is_finite());
        assert!(ang2_est.mad.is_finite() && ang2_est.mad > 0.0);

        let ang3 = [(0.0, Some(1e308)), (0.25, Some(-1e308)), (0.5, Some(0.0))];
        let ang3_est = estimate_baseline("ang3", &ang3, 0.0, &ang_cfg).unwrap();
        assert!(ang3_est.baseline.is_finite());
        assert!(ang3_est.mad.is_finite() && ang3_est.mad > 0.0);

        let ang3_strict = BaselineConfig {
            max_mad: Some(0.0),
            ..ang_cfg
        };
        assert!(estimate_baseline("ang3", &ang3, 0.0, &ang3_strict).is_err());

        // P1-02: antipodal ordinary angles preserve exact Python baseline/MAD and max_mad rejection.
        let antipodal = [(0.0, Some(-27.8)), (0.25, Some(152.2)), (0.5, Some(100.0))];
        let antipodal_est = estimate_baseline("antipodal", &antipodal, 0.0, &ang_cfg).unwrap();
        assert!((antipodal_est.baseline - (-27.8)).abs() < 1e-12);
        assert!((antipodal_est.mad - 127.8).abs() < 1e-12);
        let antipodal_strict = BaselineConfig {
            max_mad: Some(60.0),
            ..ang_cfg
        };
        assert!(estimate_baseline("antipodal", &antipodal, 0.0, &antipodal_strict).is_err());

        // P2-06: infinity rejection in linear_quantile, median_f64, and linear estimate_baseline deviations.
        assert!(median_f64(&[0.0, 0.0, f64::INFINITY]).is_err());
        assert!(median_f64(&[f64::NEG_INFINITY, 0.0]).is_err());
        assert!(linear_quantile(&[0.0, f64::INFINITY], 0.5).is_err());
        let lin_inf_dev = [(0.0, Some(-1e308)), (0.25, Some(1e308)), (0.5, Some(1e308))];
        let lin_inf_cfg = BaselineConfig {
            angular: false,
            min_samples: 2,
            min_valid_duration_seconds: 0.25,
            max_mad: Some(0.0),
            ..BaselineConfig::default()
        };
        assert!(estimate_baseline("lin_inf_dev", &lin_inf_dev, 0.0, &lin_inf_cfg).is_err());
    }
}
