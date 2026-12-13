//! Session-scoped timestamp-driven exponential smoothing and hysteresis primitives (`MC-RUST-001` Stage R5).
//!
//! Pure Rust implementation with zero Python/PyO3/NumPy/ML/GUI/network/fs dependencies.
//! Compiled identically for desktop, WebAssembly (`wasm32-unknown-unknown`), and mobile targets.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::CoreError;
use crate::geometry::wrapped;

/// Temporal deviation lifecycle state matching Python `TemporalState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TemporalState {
    Unknown,
    WithinReference,
    Pending,
    Deviation,
}

impl TemporalState {
    /// Canonical uppercase string matching `TemporalState` Literal in Python.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "UNKNOWN",
            Self::WithinReference => "WITHIN_REFERENCE",
            Self::Pending => "PENDING",
            Self::Deviation => "DEVIATION",
        }
    }
}

/// Evaluation semantics tag (`"causal"` vs `"batch"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TemporalSemantics {
    Causal,
    Batch,
}

impl TemporalSemantics {
    /// Canonical lowercase string matching `TemporalSemantics` Literal in Python.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Causal => "causal",
            Self::Batch => "batch",
        }
    }
}

fn require_finite(value: f64, name: &str) -> Result<f64, CoreError> {
    if !value.is_finite() {
        return Err(CoreError::ContractValidation(format!(
            "{name} must be finite"
        )));
    }
    Ok(value)
}

/// Entry and hysteresis clear thresholds for scalar/angular metric deviations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TemporalThreshold {
    pub entry: f64,
    pub clear: f64,
}

impl TemporalThreshold {
    /// Validate threshold ordering and finiteness.
    pub fn validate(&self) -> Result<(), CoreError> {
        let entry = require_finite(self.entry, "TemporalThreshold.entry")?;
        let clear = require_finite(self.clear, "TemporalThreshold.clear")?;
        if clear < 0.0 {
            return Err(CoreError::ContractValidation(
                "TemporalThreshold.clear must be >= 0".to_owned(),
            ));
        }
        if entry < clear {
            return Err(CoreError::ContractValidation(
                "TemporalThreshold.entry must be >= clear".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Configuration for timestamp-driven exponential smoothing and event hysteresis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TemporalConfig {
    pub smoothing_seconds: f64,
    pub max_gap_seconds: f64,
    pub entry_duration_seconds: f64,
    pub clear_duration_seconds: f64,
    pub max_events: usize,
}

impl Default for TemporalConfig {
    fn default() -> Self {
        Self {
            smoothing_seconds: 0.25,
            max_gap_seconds: 0.5,
            entry_duration_seconds: 0.7,
            clear_duration_seconds: 0.5,
            max_events: 1000,
        }
    }
}

impl TemporalConfig {
    /// Validate all finite bounds, positivity, and event capacity invariants.
    pub fn validate(&self) -> Result<(), CoreError> {
        let smoothing = require_finite(self.smoothing_seconds, "TemporalConfig.smoothing_seconds")?;
        let max_gap = require_finite(self.max_gap_seconds, "TemporalConfig.max_gap_seconds")?;
        let entry_dur = require_finite(
            self.entry_duration_seconds,
            "TemporalConfig.entry_duration_seconds",
        )?;
        let clear_dur = require_finite(
            self.clear_duration_seconds,
            "TemporalConfig.clear_duration_seconds",
        )?;
        if smoothing <= 0.0 {
            return Err(CoreError::ContractValidation(
                "TemporalConfig.smoothing_seconds must be > 0".to_owned(),
            ));
        }
        if max_gap <= 0.0 {
            return Err(CoreError::ContractValidation(
                "TemporalConfig.max_gap_seconds must be > 0".to_owned(),
            ));
        }
        if entry_dur < 0.0 {
            return Err(CoreError::ContractValidation(
                "TemporalConfig.entry_duration_seconds must be >= 0".to_owned(),
            ));
        }
        if clear_dur < 0.0 {
            return Err(CoreError::ContractValidation(
                "TemporalConfig.clear_duration_seconds must be >= 0".to_owned(),
            ));
        }
        if self.max_events < 1 {
            return Err(CoreError::ContractValidation(
                "TemporalConfig.max_events must be an int >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Recorded sustained deviation interval produced by [`TemporalEvaluator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporalEvent {
    pub metric_id: String,
    pub start_timestamp: f64,
    pub confirmed_timestamp: f64,
    pub peak_deviation: f64,
    pub end_timestamp: Option<f64>,
    pub end_reason: Option<String>,
}

/// Per-frame output produced by causal temporal smoothing and state evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporalSample {
    pub timestamp: f64,
    pub metric_id: String,
    pub raw: Option<f64>,
    pub smoothed: Option<f64>,
    pub delta: Option<f64>,
    pub state: TemporalState,
    pub semantics: TemporalSemantics,
    pub gap_reset: bool,
}

/// Advance an exponential filter by `dt` seconds with optional angle wrapping.
pub fn exponential_smooth_step(
    prev: Option<f64>,
    raw: f64,
    dt: f64,
    smoothing_seconds: f64,
    angular: bool,
) -> Result<f64, CoreError> {
    let fraw = require_finite(raw, "raw")?;
    let fdt = require_finite(dt, "dt")?;
    let fsmooth = require_finite(smoothing_seconds, "smoothing_seconds")?;
    if fdt <= 0.0 {
        return Err(CoreError::ContractValidation("dt must be > 0".to_owned()));
    }
    if fsmooth <= 0.0 {
        return Err(CoreError::ContractValidation(
            "smoothing_seconds must be > 0".to_owned(),
        ));
    }
    let Some(fprev_raw) = prev else {
        return Ok(fraw);
    };
    let fprev = require_finite(fprev_raw, "prev")?;
    let alpha = 1.0 - (-fdt / fsmooth).exp();
    let step = if angular {
        wrapped(fraw - fprev)
    } else {
        fraw - fprev
    };
    Ok(fprev + alpha * step)
}

fn validate_series(
    samples: &[(f64, Option<f64>)],
    smoothing_seconds: f64,
    max_gap_seconds: f64,
) -> Result<(f64, f64), CoreError> {
    let fsmooth = require_finite(smoothing_seconds, "smoothing_seconds")?;
    let fmax_gap = require_finite(max_gap_seconds, "max_gap_seconds")?;
    if fsmooth <= 0.0 {
        return Err(CoreError::ContractValidation(
            "smoothing_seconds must be > 0".to_owned(),
        ));
    }
    if fmax_gap <= 0.0 {
        return Err(CoreError::ContractValidation(
            "max_gap_seconds must be > 0".to_owned(),
        ));
    }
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
    Ok((fsmooth, fmax_gap))
}

fn split_valid_segments(
    samples: &[(f64, Option<f64>)],
    max_gap_seconds: f64,
) -> Vec<Vec<(usize, f64, f64)>> {
    let mut segments: Vec<Vec<(usize, f64, f64)>> = Vec::new();
    let mut current: Vec<(usize, f64, f64)> = Vec::new();
    let mut last_valid_t: Option<f64> = None;
    for (idx, (ts, val)) in samples.iter().enumerate() {
        let fts = *ts;
        let Some(fval) = val.filter(|v| v.is_finite()) else {
            if !current.is_empty() {
                segments.push(std::mem::take(&mut current));
            }
            continue;
        };
        if !current.is_empty() {
            if let Some(lt) = last_valid_t {
                if (fts - lt) > max_gap_seconds {
                    segments.push(std::mem::take(&mut current));
                }
            }
        }
        current.push((idx, fts, fval));
        last_valid_t = Some(fts);
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

/// Smooth `(timestamp, value)` pairs strictly causally, resetting across `None`/non-finite
/// samples or gaps exceeding `max_gap_seconds`.
pub fn smooth_series_causal(
    samples: &[(f64, Option<f64>)],
    smoothing_seconds: f64,
    max_gap_seconds: f64,
    angular: bool,
) -> Result<Vec<Option<f64>>, CoreError> {
    let (fsmooth, fmax_gap) = validate_series(samples, smoothing_seconds, max_gap_seconds)?;
    let mut out = vec![None; samples.len()];
    for segment in split_valid_segments(samples, fmax_gap) {
        let mut smoothed: Option<f64> = None;
        let mut last_t: Option<f64> = None;
        for (idx, ts, val) in segment {
            smoothed = match (smoothed, last_t) {
                (Some(prev), Some(lt)) => Some(exponential_smooth_step(
                    Some(prev),
                    val,
                    ts - lt,
                    fsmooth,
                    angular,
                )?),
                _ => Some(val),
            };
            last_t = Some(ts);
            out[idx] = smoothed;
        }
    }
    Ok(out)
}

/// Bidirectional (forward-then-backward) exponential smoothing per contiguous valid segment.
pub fn smooth_series_batch(
    samples: &[(f64, Option<f64>)],
    smoothing_seconds: f64,
    max_gap_seconds: f64,
    angular: bool,
) -> Result<Vec<Option<f64>>, CoreError> {
    let (fsmooth, fmax_gap) = validate_series(samples, smoothing_seconds, max_gap_seconds)?;
    let mut out = vec![None; samples.len()];
    for segment in split_valid_segments(samples, fmax_gap) {
        let mut fwd: Vec<f64> = Vec::with_capacity(segment.len());
        let mut smoothed: Option<f64> = None;
        let mut last_t: Option<f64> = None;
        for &(_idx, ts, val) in &segment {
            let next_val = match (smoothed, last_t) {
                (Some(prev), Some(lt)) => {
                    exponential_smooth_step(Some(prev), val, ts - lt, fsmooth, angular)?
                }
                _ => val,
            };
            smoothed = Some(next_val);
            last_t = Some(ts);
            fwd.push(next_val);
        }

        let mut bwd = vec![0.0; segment.len()];
        let mut back_val: Option<f64> = None;
        let mut next_t: Option<f64> = None;
        for pos in (0..segment.len()).rev() {
            let (_idx, ts, _raw) = segment[pos];
            let fval = fwd[pos];
            let next_bwd = match (back_val, next_t) {
                (Some(prev), Some(nt)) => {
                    exponential_smooth_step(Some(prev), fval, nt - ts, fsmooth, angular)?
                }
                _ => fval,
            };
            back_val = Some(next_bwd);
            next_t = Some(ts);
            bwd[pos] = next_bwd;
        }

        for (pos, &(orig_idx, _ts, _raw)) in segment.iter().enumerate() {
            out[orig_idx] = Some(bwd[pos]);
        }
    }
    Ok(out)
}

/// Instance-scoped causal smoother and hysteresis state machine for one metric stream.
#[derive(Debug, Clone)]
pub struct TemporalEvaluator {
    metric_id: String,
    baseline: f64,
    config: TemporalConfig,
    threshold: Option<TemporalThreshold>,
    bounds: Option<(f64, f64)>,
    angular: bool,
    signed_positive_only: bool,
    smoothed: Option<f64>,
    last_valid: Option<f64>,
    last_timestamp: Option<f64>,
    pending: Option<f64>,
    clearing: Option<f64>,
    pending_peak: f64,
    active_event: Option<TemporalEvent>,
    events: VecDeque<TemporalEvent>,
}

impl TemporalEvaluator {
    /// Construct a validated session-scoped temporal evaluator.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        metric_id: impl Into<String>,
        baseline: f64,
        config: TemporalConfig,
        threshold: Option<TemporalThreshold>,
        bounds: Option<(f64, f64)>,
        angular: bool,
        signed_positive_only: bool,
    ) -> Result<Self, CoreError> {
        let mid = metric_id.into();
        if mid.trim().is_empty() {
            return Err(CoreError::ContractValidation(
                "metric_id must be a non-empty string".to_owned(),
            ));
        }
        let clean_baseline = require_finite(baseline, "baseline")?;
        config.validate()?;
        if let Some(ref th) = threshold {
            th.validate()?;
        }
        let clean_bounds = match bounds {
            None => None,
            Some((b0, b1)) => {
                let lo = require_finite(b0, "bounds[0]")?;
                let hi = require_finite(b1, "bounds[1]")?;
                if lo > hi {
                    return Err(CoreError::ContractValidation(
                        "Approved range limits must be finite and ordered".to_owned(),
                    ));
                }
                Some((lo, hi))
            }
        };
        Ok(Self {
            metric_id: mid,
            baseline: clean_baseline,
            config,
            threshold,
            bounds: clean_bounds,
            angular,
            signed_positive_only,
            smoothed: None,
            last_valid: None,
            last_timestamp: None,
            pending: None,
            clearing: None,
            pending_peak: 0.0,
            active_event: None,
            events: VecDeque::new(),
        })
    }

    #[must_use]
    pub fn metric_id(&self) -> &str {
        &self.metric_id
    }

    #[must_use]
    pub fn smoothed(&self) -> Option<f64> {
        self.smoothed
    }

    #[must_use]
    pub fn last_timestamp(&self) -> Option<f64> {
        self.last_timestamp
    }

    #[must_use]
    pub fn active_event(&self) -> Option<&TemporalEvent> {
        self.active_event.as_ref()
    }

    #[must_use]
    pub fn events(&self) -> Vec<TemporalEvent> {
        self.events.iter().cloned().collect()
    }

    fn push_event(&mut self, event: TemporalEvent) {
        let cap = self.config.max_events;
        while self.events.len() >= cap {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }

    /// Close any active deviation event and optionally reset the smoothing state.
    pub fn close(&mut self, reason: &str, reset_filter: bool) {
        if let Some(mut active) = self.active_event.take() {
            let closed = TemporalEvent {
                metric_id: active.metric_id.clone(),
                start_timestamp: active.start_timestamp,
                confirmed_timestamp: active.confirmed_timestamp,
                peak_deviation: active.peak_deviation,
                end_timestamp: self.last_valid,
                end_reason: Some(reason.to_owned()),
            };
            if let Some(last) = self.events.back_mut() {
                if *last == active {
                    *last = closed;
                }
            }
            active.end_reason = None;
        }
        self.pending = None;
        self.clearing = None;
        self.pending_peak = 0.0;
        if reset_filter {
            self.smoothed = None;
            self.last_valid = None;
        }
    }

    /// Reset all temporal filter, hysteresis, timestamp, and event state cleanly.
    pub fn reset(&mut self) {
        self.close("reset", true);
        self.last_timestamp = None;
        self.events.clear();
    }

    /// Process one timestamped observation strictly causally.
    pub fn update(
        &mut self,
        timestamp: f64,
        raw: Option<f64>,
    ) -> Result<TemporalSample, CoreError> {
        let ts = require_finite(timestamp, "timestamp")?;
        if let Some(lt) = self.last_timestamp {
            if ts <= lt {
                return Err(CoreError::ContractValidation(
                    "Observation timestamps must be finite and strictly increasing".to_owned(),
                ));
            }
        }
        // Only commit timestamp after monotonic validation passes.
        self.last_timestamp = Some(ts);

        let mut gap_reset = false;
        if let Some(lv) = self.last_valid {
            if ts - lv > self.config.max_gap_seconds {
                self.close("tracking_lost", true);
                gap_reset = true;
            }
        }

        let Some(fraw) = raw.filter(|v| v.is_finite()) else {
            self.close("tracking_lost", false);
            return Ok(TemporalSample {
                timestamp: ts,
                metric_id: self.metric_id.clone(),
                raw: None,
                smoothed: None,
                delta: None,
                state: TemporalState::Unknown,
                semantics: TemporalSemantics::Causal,
                gap_reset,
            });
        };

        let smoothed_val = match (self.smoothed, self.last_valid) {
            (Some(prev), Some(lv)) => exponential_smooth_step(
                Some(prev),
                fraw,
                ts - lv,
                self.config.smoothing_seconds,
                self.angular,
            )?,
            _ => fraw,
        };
        self.smoothed = Some(smoothed_val);
        self.last_valid = Some(ts);

        let delta: f64;
        let magnitude: f64;
        let entry: f64;
        let clearing_cond: bool;
        let hysteresis_enabled: bool;

        if let Some((lower, upper)) = self.bounds {
            if self.angular {
                let span = upper - lower;
                if span >= 360.0 - 1e-12 {
                    delta = 0.0;
                } else {
                    let mid = 0.5 * (lower + upper);
                    let half_span = 0.5 * span;
                    let rel = wrapped(smoothed_val - mid);
                    if rel.abs() <= half_span {
                        delta = 0.0;
                    } else if rel > 0.0 {
                        delta = rel - half_span;
                    } else {
                        delta = rel + half_span;
                    }
                }
            } else {
                delta = smoothed_val - smoothed_val.clamp(lower, upper);
            }
            magnitude = delta.abs();
            entry = 0.0;
            clearing_cond = magnitude == 0.0;
            hysteresis_enabled = true;
        } else if let Some(ref th) = self.threshold {
            let mut d = smoothed_val - self.baseline;
            if self.angular {
                d = wrapped(d);
            }
            delta = d;
            magnitude = if self.signed_positive_only {
                delta
            } else {
                delta.abs()
            };
            entry = th.entry;
            clearing_cond = magnitude < th.clear;
            hysteresis_enabled = true;
        } else {
            let mut d = smoothed_val - self.baseline;
            if self.angular {
                d = wrapped(d);
            }
            delta = d;
            magnitude = 0.0;
            entry = 0.0;
            clearing_cond = true;
            hysteresis_enabled = false;
        }

        if hysteresis_enabled {
            if let Some(ref mut active) = self.active_event {
                let updated = TemporalEvent {
                    metric_id: active.metric_id.clone(),
                    start_timestamp: active.start_timestamp,
                    confirmed_timestamp: active.confirmed_timestamp,
                    peak_deviation: active.peak_deviation.max(magnitude),
                    end_timestamp: active.end_timestamp,
                    end_reason: active.end_reason.clone(),
                };
                if let Some(last) = self.events.back_mut() {
                    if *last == *active {
                        *last = updated.clone();
                    }
                }
                *active = updated;
                if clearing_cond {
                    if self.clearing.is_none() {
                        self.clearing = Some(ts);
                    }
                    if let Some(clr_start) = self.clearing {
                        if ts - clr_start + 1e-9 >= self.config.clear_duration_seconds {
                            self.close("cleared", false);
                        }
                    }
                } else {
                    self.clearing = None;
                }
            } else if magnitude > entry {
                if self.pending.is_none() {
                    self.pending = Some(ts);
                }
                self.pending_peak = self.pending_peak.max(magnitude);
                if let Some(pend_start) = self.pending {
                    if ts - pend_start + 1e-9 >= self.config.entry_duration_seconds {
                        let event = TemporalEvent {
                            metric_id: self.metric_id.clone(),
                            start_timestamp: pend_start,
                            confirmed_timestamp: ts,
                            peak_deviation: self.pending_peak,
                            end_timestamp: None,
                            end_reason: None,
                        };
                        self.active_event = Some(event.clone());
                        self.push_event(event);
                        self.pending = None;
                    }
                }
            } else {
                self.pending = None;
                self.pending_peak = 0.0;
            }
        }

        let state = if self.active_event.is_some() {
            TemporalState::Deviation
        } else if self.pending.is_some() {
            TemporalState::Pending
        } else {
            TemporalState::WithinReference
        };

        Ok(TemporalSample {
            timestamp: ts,
            metric_id: self.metric_id.clone(),
            raw: Some(fraw),
            smoothed: Some(smoothed_val),
            delta: Some(delta),
            state,
            semantics: TemporalSemantics::Causal,
            gap_reset,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_step_wraps_across_180_seam() {
        let stepped = exponential_smooth_step(Some(179.0), -179.0, 0.25, 0.25, true).unwrap();
        let alpha = 1.0 - (-1.0_f64).exp();
        assert!((stepped - (179.0 + alpha * 2.0)).abs() < 1e-12);
    }

    #[test]
    fn causal_vs_batch_and_gap_split_parity() {
        let samples = vec![
            (0.0, Some(0.0)),
            (0.1, Some(0.0)),
            (0.25, Some(10.0)),
            (0.4, Some(10.0)),
            (0.55, Some(10.0)),
            (2.1, Some(20.0)),
            (2.2, None),
            (2.3, Some(30.0)),
        ];
        let causal = smooth_series_causal(&samples, 0.2, 0.5, false).unwrap();
        let batch = smooth_series_batch(&samples, 0.2, 0.5, false).unwrap();
        assert_eq!(causal[0], Some(0.0));
        assert_eq!(causal[1], Some(0.0));
        assert!(batch[1].unwrap() > causal[1].unwrap());
        assert_eq!(causal[5], Some(20.0));
        assert_eq!(batch[5], Some(20.0));
        assert_eq!(causal[6], None);
        assert_eq!(batch[6], None);
        assert_eq!(causal[7], Some(30.0));
        assert_eq!(batch[7], Some(30.0));
    }

    #[test]
    fn evaluator_hysteresis_bounds_eviction_and_atomic_timestamp_rejection() {
        let cfg = TemporalConfig {
            smoothing_seconds: 0.05,
            max_gap_seconds: 0.5,
            entry_duration_seconds: 0.3,
            clear_duration_seconds: 0.2,
            max_events: 2,
        };
        let mut ev = TemporalEvaluator::new(
            "head_forward",
            0.10,
            cfg,
            Some(TemporalThreshold {
                entry: 0.20,
                clear: 0.10,
            }),
            None,
            false,
            true,
        )
        .unwrap();
        assert_eq!(
            ev.update(0.0, Some(0.12)).unwrap().state,
            TemporalState::WithinReference
        );
        assert_eq!(
            ev.update(0.2, Some(0.45)).unwrap().state,
            TemporalState::Pending
        );
        assert_eq!(
            ev.update(0.55, Some(0.48)).unwrap().state,
            TemporalState::Deviation
        );
        assert!(ev.active_event().is_some());

        // Non-increasing timestamp is rejected atomically without mutating state.
        assert!(ev.update(0.55, Some(0.12)).is_err());
        assert_eq!(ev.last_timestamp(), Some(0.55));

        ev.update(0.7, Some(0.11)).unwrap();
        let clr = ev.update(0.95, Some(0.11)).unwrap();
        assert_eq!(clr.state, TemporalState::WithinReference);
        assert_eq!(ev.events()[0].end_reason.as_deref(), Some("cleared"));

        // Circular angular bounds across +/-180 deg seam.
        let seam_cfg = TemporalConfig {
            smoothing_seconds: 0.01,
            entry_duration_seconds: 0.0,
            ..TemporalConfig::default()
        };
        let mut ang_seam = TemporalEvaluator::new(
            "torso_axis_tilt",
            0.0,
            seam_cfg,
            None,
            Some((170.0, 190.0)),
            true,
            false,
        )
        .unwrap();
        assert_eq!(ang_seam.update(0.0, Some(-175.0)).unwrap().delta, Some(0.0));
        let out = ang_seam.update(0.2, Some(-165.0)).unwrap();
        assert!((out.delta.unwrap() - 5.0).abs() < 0.05);
    }
}
