//! Pure Rust session-scoped analysis pipeline uniting tracking, metric DAGs, and temporal evaluators (`MC-RUST-001` Stage R6).
//!
//! Zero Python/PyO3/NumPy/Vision/GUI/network/fs dependencies; compiles on native desktop targets
//! and `wasm32-unknown-unknown`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::CoreError;
use crate::contracts::{
    CoordinateSystem, ExternalTrackIdPolicy, FrameObservation, IdentityRecord, IdentityState,
    Landmark, ObservationEnvelope, PoseOrigin, infer_pose_origin, normalize_pose_origin,
    timestamp_ms_to_seconds,
};
use crate::metrics::{
    BUILTIN_METRIC_IDS, ComputeError, EvalContext, ExecOptions, HostCompute, MetricDefinition,
    MetricError, MetricExecutionPlan, MetricExecutionResult, MetricLandmark, MetricPayload,
    MetricPose, MetricRegistry, MetricValue,
};
use crate::temporal::{
    TemporalConfig, TemporalEvaluator, TemporalEvent, TemporalSample, TemporalThreshold,
};
use crate::tracking::{SessionTracker, TrackAnchor, TrackingConfig, validate_anchors};

const DEFAULT_TEMPORAL_EVENT_CAP: usize = 1000;
const ANCHOR_TIME_TOLERANCE_SECONDS: f64 = 0.15;

/// Typed errors produced by [`AnalysisSession`] lifecycle and frame execution operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum PipelineError {
    /// Wire contract or coordinate invariant failure (`ContractValidationError`).
    #[error("{0}")]
    ContractValidation(String),
    /// Invalid metric registry or DAG execution failure (`MetricRegistryError` / `UnknownMetricError` / `MetricDependencyCycleError`).
    #[error("{0}")]
    Metric(#[from] MetricError),
    /// Session state lifecycle error (`RuntimeError`, e.g. closed session).
    #[error("{0}")]
    SessionState(String),
    /// General value/configuration/monotonicity failure (`ValueError`).
    #[error("{0}")]
    Validation(String),
}

impl PipelineError {
    /// Machine-readable error kind used by bindings to select the host exception class.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ContractValidation(_) => "contract",
            Self::Metric(err) => err.kind(),
            Self::SessionState(_) => "runtime",
            Self::Validation(_) => "value",
        }
    }
}

impl From<CoreError> for PipelineError {
    fn from(err: CoreError) -> Self {
        Self::Validation(err.to_string())
    }
}

/// Host metric callback interface parameterized by the per-frame person/pose index.
pub trait PipelineHostCompute {
    /// Compute one host-registered metric for `pose_index` using immutable context and deps.
    fn compute(
        &mut self,
        pose_index: usize,
        defn: &MetricDefinition,
        ctx: &EvalContext,
        deps: &[MetricValue],
    ) -> Result<MetricValue, ComputeError>;
}

/// No-op host compute handler for sessions using built-in Rust metrics only.
pub struct NoPipelineHost;

impl PipelineHostCompute for NoPipelineHost {
    fn compute(
        &mut self,
        _pose_index: usize,
        defn: &MetricDefinition,
        _ctx: &EvalContext,
        _deps: &[MetricValue],
    ) -> Result<MetricValue, ComputeError> {
        Err(ComputeError::Fatal(format!(
            "host metric callback missing for '{}'",
            defn.metric_id
        )))
    }
}

struct IndexedHost<'a, H: PipelineHostCompute + ?Sized> {
    pose_index: usize,
    inner: &'a mut H,
}

impl<H: PipelineHostCompute + ?Sized> HostCompute for IndexedHost<'_, H> {
    fn compute(
        &mut self,
        defn: &MetricDefinition,
        ctx: &EvalContext,
        deps: &[MetricValue],
    ) -> Result<MetricValue, ComputeError> {
        self.inner.compute(self.pose_index, defn, ctx, deps)
    }
}

/// Metric execution settings matching Python `MetricExecutionConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineMetricConfig {
    pub requested_metrics: Vec<String>,
    pub confidence: f64,
    pub facing: String,
    pub allow_propagated: bool,
    pub include_intermediates: bool,
}

impl Default for PipelineMetricConfig {
    fn default() -> Self {
        Self {
            requested_metrics: BUILTIN_METRIC_IDS.iter().map(|s| (*s).to_owned()).collect(),
            confidence: 0.5,
            facing: "right".to_owned(),
            allow_propagated: false,
            include_intermediates: false,
        }
    }
}

impl PipelineMetricConfig {
    /// Validate confidence, facing direction, and requested metric identifiers.
    pub fn validate(&self) -> Result<(), PipelineError> {
        if self.requested_metrics.is_empty() {
            return Err(PipelineError::Validation(
                "MetricExecutionConfig.requested_metrics must be non-empty".to_owned(),
            ));
        }
        for mid in &self.requested_metrics {
            if mid.trim().is_empty() {
                return Err(PipelineError::Validation(
                    "MetricExecutionConfig.requested_metrics cannot contain empty strings"
                        .to_owned(),
                ));
            }
        }
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err(PipelineError::Validation(
                "MetricExecutionConfig.confidence must be finite and in [0.0, 1.0]".to_owned(),
            ));
        }
        if self.facing != "right" && self.facing != "left" {
            return Err(PipelineError::Validation(
                "MetricExecutionConfig.facing must be 'right' or 'left'".to_owned(),
            ));
        }
        Ok(())
    }
}

fn default_angular_metrics() -> BTreeSet<String> {
    [
        "head_inclination",
        "trunk_inclination",
        "torso_axis_tilt",
        "knee_flexion",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn default_signed_positive_metrics() -> BTreeSet<String> {
    ["head_forward"].into_iter().map(str::to_owned).collect()
}

fn default_session_id() -> String {
    "session".to_owned()
}

fn default_max_history() -> usize {
    256
}

fn default_max_track_evaluators() -> usize {
    32
}

/// Session-scoped pipeline configuration uniting tracking, metrics, and temporal analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineConfig {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    pub metric_config: PipelineMetricConfig,
    pub tracking_config: Option<TrackingConfig>,
    pub tracking_policy: ExternalTrackIdPolicy,
    pub temporal_configs: BTreeMap<String, TemporalConfig>,
    pub temporal_thresholds: BTreeMap<String, TemporalThreshold>,
    pub temporal_bounds: BTreeMap<String, (f64, f64)>,
    pub temporal_baselines: BTreeMap<String, f64>,
    #[serde(default = "default_angular_metrics")]
    pub angular_metrics: BTreeSet<String>,
    #[serde(default = "default_signed_positive_metrics")]
    pub signed_positive_metrics: BTreeSet<String>,
    #[serde(default = "default_max_history")]
    pub max_history: usize,
    #[serde(default = "default_max_track_evaluators")]
    pub max_track_evaluators: usize,
    pub owns_provider: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            session_id: default_session_id(),
            metric_config: PipelineMetricConfig::default(),
            tracking_config: None,
            tracking_policy: ExternalTrackIdPolicy::ValidateAndPreserve,
            temporal_configs: BTreeMap::new(),
            temporal_thresholds: BTreeMap::new(),
            temporal_bounds: BTreeMap::new(),
            temporal_baselines: BTreeMap::new(),
            angular_metrics: default_angular_metrics(),
            signed_positive_metrics: default_signed_positive_metrics(),
            max_history: default_max_history(),
            max_track_evaluators: default_max_track_evaluators(),
            owns_provider: false,
        }
    }
}

impl PipelineConfig {
    /// Validate all session, tracking, metric, and per-metric temporal settings.
    pub fn validate(&self) -> Result<(), PipelineError> {
        if self.session_id.trim().is_empty() {
            return Err(PipelineError::Validation(
                "PipelineConfig.session_id must be a non-empty string".to_owned(),
            ));
        }
        self.metric_config.validate()?;
        if let Some(ref tc) = self.tracking_config {
            tc.validate()?;
        }
        if self.max_history < 1 {
            return Err(PipelineError::Validation(
                "PipelineConfig.max_history must be an int >= 1".to_owned(),
            ));
        }
        if self.max_track_evaluators < 1 {
            return Err(PipelineError::Validation(
                "PipelineConfig.max_track_evaluators must be an int >= 1".to_owned(),
            ));
        }
        for cfg in self.temporal_configs.values() {
            cfg.validate()?;
        }
        for th in self.temporal_thresholds.values() {
            th.validate()?;
        }
        for (mid, &(lo, hi)) in &self.temporal_bounds {
            if !lo.is_finite() {
                return Err(PipelineError::Validation(format!(
                    "temporal_bounds[{mid:?}][0] must be finite"
                )));
            }
            if !hi.is_finite() {
                return Err(PipelineError::Validation(format!(
                    "temporal_bounds[{mid:?}][1] must be finite"
                )));
            }
            if lo > hi {
                return Err(PipelineError::Validation(format!(
                    "temporal_bounds[{mid:?}] must be ordered"
                )));
            }
        }
        for (mid, &val) in &self.temporal_baselines {
            if !val.is_finite() {
                return Err(PipelineError::Validation(format!(
                    "temporal_baselines[{mid:?}] must be finite"
                )));
            }
        }
        Ok(())
    }
}

/// Namespace-isolated evaluator identity key.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EvalKey {
    External { namespace: String, track_id: String },
    Tracker { namespace: String, track_id: String },
    Slot { index: usize },
}

impl EvalKey {
    fn matches_filter(&self, track_id: Option<&str>, track_namespace: Option<&str>) -> bool {
        match self {
            Self::External {
                namespace,
                track_id: tid,
            }
            | Self::Tracker {
                namespace,
                track_id: tid,
            } => {
                if let Some(req_id) = track_id {
                    if tid != req_id {
                        return false;
                    }
                }
                if let Some(req_ns) = track_namespace {
                    if namespace != req_ns {
                        return false;
                    }
                }
                true
            }
            Self::Slot { .. } => track_id.is_none() && track_namespace.is_none(),
        }
    }

    fn track_key(&self) -> Option<(bool, &str, &str)> {
        match self {
            Self::External {
                namespace,
                track_id,
            } => Some((false, namespace.as_str(), track_id.as_str())),
            Self::Tracker {
                namespace,
                track_id,
            } => Some((true, namespace.as_str(), track_id.as_str())),
            Self::Slot { .. } => None,
        }
    }
}

/// Temporal event tagged with its segment index and evaluator key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyedTemporalEvent {
    pub segment_index: usize,
    pub key: EvalKey,
    pub event: TemporalEvent,
}

/// Metric and temporal output for a single person/track within one frame.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackAnalysisResult {
    pub orig_index: Option<usize>,
    pub track_id: Option<String>,
    pub slot: Option<String>,
    pub identity: IdentityRecord,
    pub pose_origin: PoseOrigin,
    pub metrics: MetricExecutionResult,
    pub temporal: BTreeMap<String, TemporalSample>,
    pub display_only: bool,
}

/// Per-frame session output across tracks, lost track IDs, and cancellation status.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameAnalysisResult {
    pub session_id: String,
    pub frame_index: i64,
    pub timestamp: f64,
    pub width: i64,
    pub height: i64,
    pub tracks: Vec<TrackAnalysisResult>,
    pub lost_track_ids: Vec<String>,
    pub cancelled: bool,
    pub error: Option<String>,
}

struct FrameItem {
    orig_index: usize,
    eval_key: EvalKey,
    track_id: Option<String>,
    slot: Option<String>,
    identity: IdentityRecord,
    landmarks: BTreeMap<String, Landmark>,
    pose_origin: PoseOrigin,
    explicit_origin: Option<PoseOrigin>,
}

/// Session-scoped orchestrator uniting tracking, metric DAGs, and temporal evaluators.
pub struct AnalysisSession {
    config: PipelineConfig,
    registry: MetricRegistry,
    plan: MetricExecutionPlan,
    initial_anchors: Vec<TrackAnchor>,
    tracker: Option<SessionTracker>,
    pending_session_anchors: Vec<TrackAnchor>,
    history: VecDeque<FrameAnalysisResult>,
    archived_events: VecDeque<(EvalKey, TemporalEvent)>,
    prior_events: Vec<KeyedTemporalEvent>,
    evaluator_order: Vec<EvalKey>,
    evaluator_maps: BTreeMap<EvalKey, Vec<(String, TemporalEvaluator)>>,
    active_track_keys: BTreeSet<(bool, String, String)>,
    segment_index: usize,
    frame_index: i64,
    last_timestamp: Option<f64>,
    min_next_timestamp: Option<f64>,
    cancelled: bool,
    closed: bool,
}

impl AnalysisSession {
    /// Construct a validated session owning its plan, optional tracker, and bounded state.
    pub fn new(
        config: PipelineConfig,
        registry: MetricRegistry,
        anchors: &[TrackAnchor],
    ) -> Result<Self, PipelineError> {
        config.validate()?;
        let plan = registry.resolve_plan(&config.metric_config.requested_metrics)?;
        let initial_anchors = anchors.to_vec();
        let tracker = if let Some(ref tc) = config.tracking_config {
            validate_anchors(&initial_anchors, tc.max_history_frames)?;
            Some(SessionTracker::new(&config.session_id, tc.clone(), &[])?)
        } else {
            None
        };
        Ok(Self {
            config,
            registry,
            plan,
            pending_session_anchors: initial_anchors.clone(),
            initial_anchors,
            tracker,
            history: VecDeque::new(),
            archived_events: VecDeque::new(),
            prior_events: Vec::new(),
            evaluator_order: Vec::new(),
            evaluator_maps: BTreeMap::new(),
            active_track_keys: BTreeSet::new(),
            segment_index: 0,
            frame_index: 0,
            last_timestamp: None,
            min_next_timestamp: None,
            cancelled: false,
            closed: false,
        })
    }

    #[must_use]
    pub fn config(&self) -> &PipelineConfig {
        &self.config
    }

    #[must_use]
    pub fn plan(&self) -> &MetricExecutionPlan {
        &self.plan
    }

    #[must_use]
    pub fn closed(&self) -> bool {
        self.closed
    }

    #[must_use]
    pub fn cancelled(&self) -> bool {
        self.cancelled
    }

    #[must_use]
    pub fn frame_index(&self) -> i64 {
        self.frame_index
    }

    #[must_use]
    pub fn segment_index(&self) -> usize {
        self.segment_index
    }

    #[must_use]
    pub fn last_timestamp(&self) -> Option<f64> {
        self.last_timestamp
    }

    #[must_use]
    pub fn history(&self) -> Vec<FrameAnalysisResult> {
        self.history.iter().cloned().collect()
    }

    /// Collect bounded completed and active temporal events filtered by track ID/namespace.
    #[must_use]
    pub fn events(
        &self,
        track_id: Option<&str>,
        track_namespace: Option<&str>,
    ) -> Vec<TemporalEvent> {
        self.events_with_metadata(track_id, track_namespace)
            .into_iter()
            .map(|entry| entry.event)
            .collect()
    }

    /// Collect bounded keyed temporal events preserving segment and key metadata.
    #[must_use]
    pub fn events_with_metadata(
        &self,
        track_id: Option<&str>,
        track_namespace: Option<&str>,
    ) -> Vec<KeyedTemporalEvent> {
        let mut combined = self.prior_events.clone();
        self.append_current_keyed_events(&mut combined);
        let bounded = self.bounded_keyed_events(combined);
        bounded
            .into_iter()
            .filter(|entry| entry.key.matches_filter(track_id, track_namespace))
            .collect()
    }

    /// Mark session cancelled so subsequent checkpoints stop before pulling more inputs.
    pub fn cancel(&mut self) {
        self.cancelled = true;
    }

    /// Deterministically clear tracking, history, events, pause segments, and temporal state.
    pub fn reset(&mut self) -> Result<(), PipelineError> {
        if self.closed {
            return Err(PipelineError::SessionState(
                "Cannot reset a closed AnalysisSession".to_owned(),
            ));
        }
        self.history.clear();
        self.archived_events.clear();
        self.prior_events.clear();
        self.evaluator_order.clear();
        self.evaluator_maps.clear();
        self.active_track_keys.clear();
        self.segment_index = 0;
        self.frame_index = 0;
        self.last_timestamp = None;
        self.min_next_timestamp = None;
        self.cancelled = false;
        self.pending_session_anchors = self.initial_anchors.clone();
        if let Some(ref tc) = self.config.tracking_config {
            self.tracker = Some(SessionTracker::new(
                &self.config.session_id,
                tc.clone(),
                &[],
            )?);
        }
        Ok(())
    }

    /// Close active events with `reason`, archive bounded history/events, and start a new segment.
    pub fn pause(&mut self, reason: &str) -> Result<(), PipelineError> {
        if reason.trim().is_empty() {
            return Err(PipelineError::Validation(
                "pause reason must be a non-empty string".to_owned(),
            ));
        }
        if self.closed {
            return Ok(());
        }
        if let Some(lt) = self.last_timestamp {
            let next_min = match self.min_next_timestamp {
                Some(prev) => prev.max(lt),
                None => lt,
            };
            self.min_next_timestamp = Some(next_min);
        }
        for eval_list in self.evaluator_maps.values_mut() {
            for (_, evaluator) in eval_list.iter_mut() {
                evaluator.close(reason, false);
            }
        }
        let mut combined = std::mem::take(&mut self.prior_events);
        self.append_current_keyed_events(&mut combined);
        self.prior_events = self.bounded_keyed_events(combined);
        self.segment_index = self.segment_index.saturating_add(1);
        self.archived_events.clear();
        self.evaluator_order.clear();
        self.evaluator_maps.clear();
        self.active_track_keys.clear();
        self.frame_index = 0;
        self.last_timestamp = None;
        self.cancelled = false;
        self.pending_session_anchors = self.initial_anchors.clone();
        if let Some(ref tc) = self.config.tracking_config {
            self.tracker = Some(SessionTracker::new(
                &self.config.session_id,
                tc.clone(),
                &[],
            )?);
        }
        Ok(())
    }

    /// Idempotently close open temporal events and mark the session closed.
    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        for eval_list in self.evaluator_maps.values_mut() {
            for (_, evaluator) in eval_list.iter_mut() {
                evaluator.close("session_ended", false);
            }
        }
        self.closed = true;
    }

    /// Process one validated Stage 2 `ObservationEnvelope` atomically through tracking, metrics, and temporal evaluators.
    pub fn process_observation_envelope(
        &mut self,
        envelope: &ObservationEnvelope,
        anchors: &[TrackAnchor],
        preferred_side: Option<&str>,
        host: &mut dyn PipelineHostCompute,
    ) -> Result<FrameAnalysisResult, PipelineError> {
        if self.closed {
            return Err(PipelineError::SessionState(
                "AnalysisSession is closed".to_owned(),
            ));
        }
        if envelope.session_id != self.config.session_id {
            return Err(PipelineError::ContractValidation(format!(
                "ObservationEnvelope.session_id {:?} does not match AnalysisSession session_id {:?}",
                envelope.session_id, self.config.session_id
            )));
        }
        if envelope.coordinate_system == CoordinateSystem::WorldPersonLocal {
            return Err(PipelineError::ContractValidation(
                "coordinate_system 'world_person_local' is unsupported in AnalysisSession"
                    .to_owned(),
            ));
        }
        if envelope.source.orientation_degrees != 0 || envelope.source.mirrored {
            return Err(PipelineError::ContractValidation(
                "AnalysisSession requires orientation_degrees=0 and mirrored=False".to_owned(),
            ));
        }
        if (envelope.source.pixel_aspect_ratio - 1.0).abs() > 1e-9 {
            return Err(PipelineError::ContractValidation(
                "AnalysisSession requires pixel_aspect_ratio == 1.0".to_owned(),
            ));
        }
        let timestamp = timestamp_ms_to_seconds(envelope.timestamp_ms)
            .map_err(|e| PipelineError::ContractValidation(e.to_string()))?;
        if self.cancelled {
            return Ok(FrameAnalysisResult {
                session_id: self.config.session_id.clone(),
                frame_index: self.frame_index,
                timestamp,
                width: envelope.source.width,
                height: envelope.source.height,
                tracks: Vec::new(),
                lost_track_ids: Vec::new(),
                cancelled: true,
                error: Some("cancelled".to_owned()),
            });
        }
        if self.last_timestamp.is_some_and(|lt| timestamp <= lt)
            || self.min_next_timestamp.is_some_and(|mt| timestamp <= mt)
        {
            return Err(PipelineError::Validation(
                "Observation timestamps must be finite and strictly increasing".to_owned(),
            ));
        }

        let inferred_indices = extract_inferred_indices(envelope);
        let norm_poses: Vec<BTreeMap<String, Landmark>> = envelope
            .persons
            .iter()
            .map(|p| normalize_pose_map(&p.landmarks, envelope))
            .collect();

        let policy = self.config.tracking_policy;
        let mut items: Vec<FrameItem> = Vec::new();
        let mut unlabelled_indices: Vec<usize> = Vec::new();
        let mut pending_after_frame: Option<Vec<TrackAnchor>> = None;
        let mut tracker_tx_started = false;

        if self.tracker.is_some() {
            let max_hist_frames = self
                .config
                .tracking_config
                .as_ref()
                .and_then(|tc| tc.max_history_frames);
            let mut combined_anchors = self.pending_session_anchors.clone();
            combined_anchors.extend_from_slice(anchors);
            let validated_anchors = validate_anchors(&combined_anchors, max_hist_frames)?;

            if matches!(
                policy,
                ExternalTrackIdPolicy::Ignore | ExternalTrackIdPolicy::Reassociate
            ) {
                unlabelled_indices.extend(0..envelope.persons.len());
            } else {
                for (idx, person) in envelope.persons.iter().enumerate() {
                    if let Some(ref tid) = person.track_id {
                        let orig = normalize_pose_origin(
                            Some(person.pose_origin.as_str()),
                            PoseOrigin::Detected,
                        );
                        let explicit_orig = if inferred_indices.contains(&idx) {
                            None
                        } else {
                            Some(orig)
                        };
                        let ns = person.identity.track_namespace.clone().unwrap_or_default();
                        items.push(FrameItem {
                            orig_index: idx,
                            eval_key: EvalKey::External {
                                namespace: ns,
                                track_id: tid.clone(),
                            },
                            track_id: Some(tid.clone()),
                            slot: None,
                            identity: person.identity.clone(),
                            landmarks: norm_poses[idx].clone(),
                            pose_origin: orig,
                            explicit_origin: explicit_orig,
                        });
                    } else {
                        unlabelled_indices.push(idx);
                    }
                }
            }

            let mut due_anchors: Vec<TrackAnchor> = Vec::new();
            let mut future_anchors: Vec<TrackAnchor> = Vec::new();
            for anc in validated_anchors {
                if let Some(fi) = anc.frame_index {
                    if fi == self.frame_index {
                        due_anchors.push(anc);
                    } else if fi > self.frame_index {
                        future_anchors.push(anc);
                    }
                } else if (anc.timestamp - timestamp).abs() <= ANCHOR_TIME_TOLERANCE_SECONDS {
                    due_anchors.push(anc);
                } else if anc.timestamp >= timestamp - ANCHOR_TIME_TOLERANCE_SECONDS {
                    future_anchors.push(anc);
                }
            }

            let has_tracker_tracks = self
                .active_track_keys
                .iter()
                .any(|(is_tracker, _, _)| *is_tracker);
            if !unlabelled_indices.is_empty() || has_tracker_tracks || items.is_empty() {
                let mapped_due: Vec<TrackAnchor> =
                    if unlabelled_indices.len() != envelope.persons.len() {
                        let idx_map: BTreeMap<i64, i64> = unlabelled_indices
                            .iter()
                            .enumerate()
                            .map(|(sub_i, &orig_i)| (orig_i as i64, sub_i as i64))
                            .collect();
                        due_anchors
                            .iter()
                            .filter_map(|anc| match anc.pose_index {
                                None => Some(anc.clone()),
                                Some(pi) => idx_map.get(&pi).map(|&mapped| TrackAnchor {
                                    pose_index: Some(mapped),
                                    ..anc.clone()
                                }),
                            })
                            .collect()
                    } else {
                        due_anchors.clone()
                    };

                let sub_poses: Vec<BTreeMap<String, Landmark>> = unlabelled_indices
                    .iter()
                    .map(|&i| norm_poses[i].clone())
                    .collect();
                let sub_world: Vec<BTreeMap<String, Landmark>> = unlabelled_indices
                    .iter()
                    .map(|&i| {
                        envelope.persons[i]
                            .world_landmarks
                            .clone()
                            .unwrap_or_default()
                    })
                    .collect();
                let sub_origins: Vec<PoseOrigin> = unlabelled_indices
                    .iter()
                    .map(|&i| envelope.persons[i].pose_origin)
                    .collect();
                let tracker_frame = FrameObservation {
                    timestamp,
                    width: envelope.source.width,
                    height: envelope.source.height,
                    poses: sub_poses,
                    world_poses: if sub_world.iter().any(|w| !w.is_empty()) {
                        sub_world
                    } else {
                        Vec::new()
                    },
                    pose_origins: sub_origins,
                };
                if let Some(ref mut tracker) = self.tracker {
                    tracker.begin_rollback_tx();
                    tracker_tx_started = true;
                    let tracked = match tracker.process_observation(
                        self.frame_index,
                        &tracker_frame,
                        None,
                        &mapped_due,
                    ) {
                        Ok(frame) => frame,
                        Err(err) => {
                            tracker.rollback_tx();
                            return Err(PipelineError::from(err));
                        }
                    };
                    let manual_slots: BTreeSet<String> = tracked
                        .tracks
                        .iter()
                        .filter_map(|tr| {
                            if tr.identity.method == "manual_anchor" {
                                tr.slot.clone()
                            } else {
                                None
                            }
                        })
                        .collect();
                    for anc in &due_anchors {
                        if anc.frame_index.is_none()
                            && !manual_slots.contains(&anc.slot)
                            && anc.timestamp >= timestamp - ANCHOR_TIME_TOLERANCE_SECONDS
                        {
                            future_anchors.push(anc.clone());
                        }
                    }
                    for t_obs in tracked.tracks {
                        let sub_idx = usize::try_from(t_obs.detection_index).unwrap_or(0);
                        let orig_idx = unlabelled_indices[sub_idx];
                        let explicit_orig = if inferred_indices.contains(&orig_idx) {
                            None
                        } else {
                            Some(t_obs.candidate.pose_origin)
                        };
                        items.push(FrameItem {
                            orig_index: orig_idx,
                            eval_key: EvalKey::Tracker {
                                namespace: self.config.session_id.clone(),
                                track_id: t_obs.track_id.clone(),
                            },
                            track_id: Some(t_obs.track_id),
                            slot: t_obs.slot,
                            identity: t_obs.identity,
                            landmarks: t_obs.candidate.landmarks,
                            pose_origin: t_obs.candidate.pose_origin,
                            explicit_origin: explicit_orig,
                        });
                    }
                }
            } else {
                for anc in due_anchors {
                    if anc.frame_index.is_none()
                        && anc.timestamp >= timestamp - ANCHOR_TIME_TOLERANCE_SECONDS
                    {
                        future_anchors.push(anc);
                    }
                }
            }
            pending_after_frame = Some(future_anchors);
        } else {
            for (idx, person) in envelope.persons.iter().enumerate() {
                let orig =
                    normalize_pose_origin(Some(person.pose_origin.as_str()), PoseOrigin::Detected);
                let explicit_orig = if inferred_indices.contains(&idx) {
                    None
                } else {
                    Some(orig)
                };
                if policy != ExternalTrackIdPolicy::Ignore {
                    if let Some(ref tid) = person.track_id {
                        let ns = person.identity.track_namespace.clone().unwrap_or_default();
                        items.push(FrameItem {
                            orig_index: idx,
                            eval_key: EvalKey::External {
                                namespace: ns,
                                track_id: tid.clone(),
                            },
                            track_id: Some(tid.clone()),
                            slot: None,
                            identity: person.identity.clone(),
                            landmarks: norm_poses[idx].clone(),
                            pose_origin: orig,
                            explicit_origin: explicit_orig,
                        });
                        continue;
                    }
                }
                let stripped_id =
                    if policy == ExternalTrackIdPolicy::Ignore && person.track_id.is_some() {
                        IdentityRecord {
                            status: IdentityState::LegacyUnknown,
                            method: "legacy_unverified".to_owned(),
                            ..IdentityRecord::default()
                        }
                    } else {
                        person.identity.clone()
                    };
                items.push(FrameItem {
                    orig_index: idx,
                    eval_key: EvalKey::Slot { index: idx },
                    track_id: None,
                    slot: None,
                    identity: stripped_id,
                    landmarks: norm_poses[idx].clone(),
                    pose_origin: orig,
                    explicit_origin: explicit_orig,
                });
            }
        }

        items.sort_by_key(|item| item.orig_index);

        // Execute metrics for all items BEFORE mutating temporal evaluators or session history.
        let mut executed: Vec<MetricExecutionResult> = Vec::with_capacity(items.len());
        for item in &items {
            let metric_pose = landmarks_to_metric_pose(&item.landmarks);
            let opts = ExecOptions {
                facing: self.config.metric_config.facing.clone(),
                confidence: self.config.metric_config.confidence,
                pose_origin: item.explicit_origin.map(|o| o.as_str().to_owned()),
                coordinate_system: "image_normalized".to_owned(),
                allow_propagated: self.config.metric_config.allow_propagated,
                include_intermediates: self.config.metric_config.include_intermediates,
                preferred_side: preferred_side.map(str::to_owned),
            };
            let mut indexed_host = IndexedHost {
                pose_index: item.orig_index,
                inner: host,
            };
            match self.registry.execute(
                &self.plan,
                &metric_pose,
                envelope.source.width,
                envelope.source.height,
                &opts,
                &mut indexed_host,
            ) {
                Ok(res) => executed.push(res),
                Err(err) => {
                    if tracker_tx_started {
                        if let Some(ref mut tracker) = self.tracker {
                            tracker.rollback_tx();
                        }
                    }
                    return Err(PipelineError::Metric(err));
                }
            }
        }

        let observed_keys: BTreeSet<EvalKey> = items.iter().map(|it| it.eval_key.clone()).collect();
        let observed_track_keys: BTreeSet<(bool, String, String)> = items
            .iter()
            .filter_map(|it| {
                it.eval_key
                    .track_key()
                    .map(|(is_t, ns, tid)| (is_t, ns.to_owned(), tid.to_owned()))
            })
            .collect();
        let mut lost_real_ids: Vec<String> = self
            .active_track_keys
            .difference(&observed_track_keys)
            .map(|(_, _, tid)| tid.clone())
            .collect();
        lost_real_ids.sort();

        // Process loss BEFORE ensure_evaluators so active events close as "tracking_lost" prior to LRU eviction.
        for key in self.evaluator_order.clone() {
            if !observed_keys.contains(&key) {
                if let Some(eval_list) = self.evaluator_maps.get_mut(&key) {
                    for (_, evaluator) in eval_list.iter_mut() {
                        if let Err(err) = evaluator.update(timestamp, None) {
                            if tracker_tx_started {
                                if let Some(ref mut tracker) = self.tracker {
                                    tracker.rollback_tx();
                                }
                            }
                            return Err(PipelineError::from(err));
                        }
                    }
                }
            }
        }

        let mut track_results: Vec<TrackAnalysisResult> = Vec::with_capacity(items.len());
        for (item, metric_res) in items.into_iter().zip(executed) {
            let display_only = item.pose_origin == PoseOrigin::DisplayInterpolated;
            let eval_list = self.ensure_evaluators(&item.eval_key)?;
            let mut temporal_out: BTreeMap<String, TemporalSample> = BTreeMap::new();
            for (mid, evaluator) in eval_list.iter_mut() {
                let raw_val = extract_temporal_input(&metric_res, mid, display_only);
                let sample = match evaluator.update(timestamp, raw_val) {
                    Ok(s) => s,
                    Err(err) => {
                        if tracker_tx_started {
                            if let Some(ref mut tracker) = self.tracker {
                                tracker.rollback_tx();
                            }
                        }
                        return Err(PipelineError::from(err));
                    }
                };
                temporal_out.insert(mid.clone(), sample);
            }
            track_results.push(TrackAnalysisResult {
                orig_index: Some(item.orig_index),
                track_id: item.track_id,
                slot: item.slot,
                identity: item.identity,
                pose_origin: item.pose_origin,
                metrics: metric_res,
                temporal: temporal_out,
                display_only,
            });
        }

        if tracker_tx_started {
            if let Some(ref mut tracker) = self.tracker {
                tracker.commit_rollback_tx();
            }
        }

        if let Some(next_pending) = pending_after_frame {
            self.pending_session_anchors = next_pending;
        }
        self.active_track_keys = observed_track_keys;
        self.last_timestamp = Some(timestamp);
        let frame_result = FrameAnalysisResult {
            session_id: self.config.session_id.clone(),
            frame_index: self.frame_index,
            timestamp,
            width: envelope.source.width,
            height: envelope.source.height,
            tracks: track_results,
            lost_track_ids: lost_real_ids,
            cancelled: false,
            error: None,
        };
        self.frame_index = self.frame_index.saturating_add(1);
        self.push_history(frame_result.clone());
        Ok(frame_result)
    }

    /// Process one continuous-f64 timestamped pose list without millisecond quantization.
    pub fn process_continuous_observation(
        &mut self,
        timestamp: f64,
        width: i64,
        height: i64,
        poses: &[BTreeMap<String, Landmark>],
        preferred_side: Option<&str>,
        host: &mut dyn PipelineHostCompute,
    ) -> Result<FrameAnalysisResult, PipelineError> {
        if self.closed {
            return Err(PipelineError::SessionState(
                "AnalysisSession is closed".to_owned(),
            ));
        }
        if !timestamp.is_finite() {
            return Err(PipelineError::Validation(
                "Observation timestamps must be finite and strictly increasing".to_owned(),
            ));
        }
        if width < 1 {
            return Err(PipelineError::Validation(
                "width must be an int >= 1".to_owned(),
            ));
        }
        if height < 1 {
            return Err(PipelineError::Validation(
                "height must be an int >= 1".to_owned(),
            ));
        }
        if self.cancelled {
            return Ok(FrameAnalysisResult {
                session_id: self.config.session_id.clone(),
                frame_index: self.frame_index,
                timestamp,
                width,
                height,
                tracks: Vec::new(),
                lost_track_ids: Vec::new(),
                cancelled: true,
                error: Some("cancelled".to_owned()),
            });
        }
        if self.last_timestamp.is_some_and(|lt| timestamp <= lt)
            || self.min_next_timestamp.is_some_and(|mt| timestamp <= mt)
        {
            return Err(PipelineError::Validation(
                "Observation timestamps must be finite and strictly increasing".to_owned(),
            ));
        }

        let mut executed: Vec<(usize, PoseOrigin, MetricExecutionResult)> =
            Vec::with_capacity(poses.len());
        for (idx, pose) in poses.iter().enumerate() {
            let origins: Vec<Option<&str>> =
                pose.values().map(|lm| Some(lm.origin.as_str())).collect();
            let pose_origin = infer_pose_origin(&origins, PoseOrigin::Detected);
            let metric_pose = landmarks_to_metric_pose(pose);
            let opts = ExecOptions {
                facing: self.config.metric_config.facing.clone(),
                confidence: self.config.metric_config.confidence,
                pose_origin: None,
                coordinate_system: "image_normalized".to_owned(),
                allow_propagated: self.config.metric_config.allow_propagated,
                include_intermediates: self.config.metric_config.include_intermediates,
                preferred_side: preferred_side.map(str::to_owned),
            };
            let mut indexed_host = IndexedHost {
                pose_index: idx,
                inner: host,
            };
            let metric_res = self.registry.execute(
                &self.plan,
                &metric_pose,
                width,
                height,
                &opts,
                &mut indexed_host,
            )?;
            executed.push((idx, pose_origin, metric_res));
        }

        let mut lost_real_ids: Vec<String> = self
            .active_track_keys
            .iter()
            .map(|(_, _, tid)| tid.clone())
            .collect();
        lost_real_ids.sort();

        let observed_keys: BTreeSet<EvalKey> = (0..poses.len())
            .map(|index| EvalKey::Slot { index })
            .collect();
        for key in self.evaluator_order.clone() {
            if !observed_keys.contains(&key) {
                if let Some(eval_list) = self.evaluator_maps.get_mut(&key) {
                    for (_, evaluator) in eval_list.iter_mut() {
                        evaluator.update(timestamp, None)?;
                    }
                }
            }
        }

        let mut track_results: Vec<TrackAnalysisResult> = Vec::with_capacity(executed.len());
        for (idx, pose_origin, metric_res) in executed {
            let display_only = pose_origin == PoseOrigin::DisplayInterpolated;
            let key = EvalKey::Slot { index: idx };
            let eval_list = self.ensure_evaluators(&key)?;
            let mut temporal_out: BTreeMap<String, TemporalSample> = BTreeMap::new();
            for (mid, evaluator) in eval_list.iter_mut() {
                let raw_val = extract_temporal_input(&metric_res, mid, display_only);
                let sample = evaluator.update(timestamp, raw_val)?;
                temporal_out.insert(mid.clone(), sample);
            }
            track_results.push(TrackAnalysisResult {
                orig_index: Some(idx),
                track_id: None,
                slot: None,
                identity: IdentityRecord {
                    status: IdentityState::LegacyUnknown,
                    method: "legacy_unverified".to_owned(),
                    ..IdentityRecord::default()
                },
                pose_origin,
                metrics: metric_res,
                temporal: temporal_out,
                display_only,
            });
        }

        self.active_track_keys.clear();
        self.last_timestamp = Some(timestamp);
        let frame_result = FrameAnalysisResult {
            session_id: self.config.session_id.clone(),
            frame_index: self.frame_index,
            timestamp,
            width,
            height,
            tracks: track_results,
            lost_track_ids: lost_real_ids,
            cancelled: false,
            error: None,
        };
        self.frame_index = self.frame_index.saturating_add(1);
        self.push_history(frame_result.clone());
        Ok(frame_result)
    }

    fn push_history(&mut self, item: FrameAnalysisResult) {
        let cap = self.config.max_history;
        while self.history.len() >= cap {
            self.history.pop_front();
        }
        self.history.push_back(item);
    }

    fn ensure_evaluators(
        &mut self,
        key: &EvalKey,
    ) -> Result<&mut Vec<(String, TemporalEvaluator)>, PipelineError> {
        if self.evaluator_maps.contains_key(key) {
            if let Some(pos) = self.evaluator_order.iter().position(|k| k == key) {
                let existing = self.evaluator_order.remove(pos);
                self.evaluator_order.push(existing);
            }
            return Ok(self
                .evaluator_maps
                .get_mut(key)
                .expect("checked contains_key"));
        }

        let mut eval_list: Vec<(String, TemporalEvaluator)> =
            Vec::with_capacity(self.config.metric_config.requested_metrics.len());
        for mid in &self.config.metric_config.requested_metrics {
            let t_cfg = self
                .config
                .temporal_configs
                .get(mid)
                .cloned()
                .unwrap_or_default();
            let baseline = self
                .config
                .temporal_baselines
                .get(mid)
                .copied()
                .unwrap_or(0.0);
            let threshold = self.config.temporal_thresholds.get(mid).copied();
            let bounds = self.config.temporal_bounds.get(mid).copied();
            let angular = self.config.angular_metrics.contains(mid);
            let signed_positive_only = self.config.signed_positive_metrics.contains(mid);
            let evaluator = TemporalEvaluator::new(
                mid,
                baseline,
                t_cfg,
                threshold,
                bounds,
                angular,
                signed_positive_only,
            )?;
            eval_list.push((mid.clone(), evaluator));
        }

        self.evaluator_order.push(key.clone());
        self.evaluator_maps.insert(key.clone(), eval_list);
        while self.evaluator_order.len() > self.config.max_track_evaluators {
            let ev_key = self.evaluator_order.remove(0);
            if let Some(mut evicted) = self.evaluator_maps.remove(&ev_key) {
                let archive_cap = self
                    .config
                    .max_history
                    .saturating_mul(4)
                    .max(DEFAULT_TEMPORAL_EVENT_CAP);
                for (_, ev) in &mut evicted {
                    ev.close("evicted", true);
                    for recorded in ev.events() {
                        while self.archived_events.len() >= archive_cap {
                            self.archived_events.pop_front();
                        }
                        self.archived_events.push_back((ev_key.clone(), recorded));
                    }
                }
            }
        }
        Ok(self
            .evaluator_maps
            .get_mut(key)
            .expect("inserted just above"))
    }

    fn append_current_keyed_events(&self, out: &mut Vec<KeyedTemporalEvent>) {
        for (eval_key, ev) in &self.archived_events {
            out.push(KeyedTemporalEvent {
                segment_index: self.segment_index,
                key: eval_key.clone(),
                event: ev.clone(),
            });
        }
        for eval_key in &self.evaluator_order {
            if let Some(eval_list) = self.evaluator_maps.get(eval_key) {
                for (_, evaluator) in eval_list {
                    for ev in evaluator.events() {
                        out.push(KeyedTemporalEvent {
                            segment_index: self.segment_index,
                            key: eval_key.clone(),
                            event: ev,
                        });
                    }
                }
            }
        }
    }

    fn bounded_keyed_events(&self, items: Vec<KeyedTemporalEvent>) -> Vec<KeyedTemporalEvent> {
        let max_configured = self
            .config
            .temporal_configs
            .values()
            .map(|c| c.max_events)
            .max()
            .unwrap_or(DEFAULT_TEMPORAL_EVENT_CAP);
        let total_cap = self
            .config
            .max_history
            .saturating_mul(4)
            .max(DEFAULT_TEMPORAL_EVENT_CAP)
            .max(max_configured);
        let mut counts: BTreeMap<(Option<usize>, EvalKey, String), usize> = BTreeMap::new();
        let mut kept_rev: Vec<KeyedTemporalEvent> = Vec::new();
        for entry in items.into_iter().rev() {
            let cap = self
                .config
                .temporal_configs
                .get(&entry.event.metric_id)
                .map_or(DEFAULT_TEMPORAL_EVENT_CAP, |c| c.max_events);
            let bucket_seg = match entry.key {
                EvalKey::Tracker { .. } => Some(entry.segment_index),
                EvalKey::External { .. } | EvalKey::Slot { .. } => None,
            };
            let bucket = (bucket_seg, entry.key.clone(), entry.event.metric_id.clone());
            let seen = counts.get(&bucket).copied().unwrap_or(0);
            if seen < cap {
                counts.insert(bucket, seen + 1);
                kept_rev.push(entry);
                if kept_rev.len() >= total_cap {
                    break;
                }
            }
        }
        kept_rev.reverse();
        kept_rev
    }
}

fn landmarks_to_metric_pose(pose: &BTreeMap<String, Landmark>) -> MetricPose {
    pose.iter()
        .map(|(name, lm)| {
            (
                name.clone(),
                MetricLandmark {
                    landmark: lm.clone(),
                    raw_origin: Some(lm.origin.as_str().to_owned()),
                },
            )
        })
        .collect()
}

fn normalize_pose_map(
    landmarks: &BTreeMap<String, Landmark>,
    envelope: &ObservationEnvelope,
) -> BTreeMap<String, Landmark> {
    if envelope.coordinate_system == CoordinateSystem::ImagePixels {
        let w = envelope.source.width as f64;
        let h = envelope.source.height as f64;
        landmarks
            .iter()
            .map(|(name, lm)| {
                (
                    name.clone(),
                    Landmark {
                        x: lm.x / w,
                        y: lm.y / h,
                        z: lm.z,
                        visibility: lm.visibility,
                        presence: lm.presence,
                        origin: lm.origin,
                    },
                )
            })
            .collect()
    } else {
        landmarks.clone()
    }
}

fn extract_inferred_indices(envelope: &ObservationEnvelope) -> BTreeSet<usize> {
    let Some(raw) = envelope.metadata.get("inferred_pose_origin_indices") else {
        return BTreeSet::new();
    };
    let Some(arr) = raw.as_array() else {
        return BTreeSet::new();
    };
    arr.iter()
        .filter_map(|v| v.as_u64().and_then(|u| usize::try_from(u).ok()))
        .collect()
}

fn extract_temporal_input(
    metric_res: &MetricExecutionResult,
    metric_id: &str,
    display_only: bool,
) -> Option<f64> {
    if display_only {
        return None;
    }
    let mv = metric_res
        .results
        .iter()
        .find(|r| r.metric_id == metric_id)?;
    if !mv.quality.valid {
        return None;
    }
    match mv.value {
        Some(MetricPayload::Float(f)) if f.is_finite() => Some(f),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Map;

    use crate::contracts::{ObservationSource, PersonObservation, QualityResult};

    use super::*;

    fn sample_pose(cx: f64, head_offset: f64) -> BTreeMap<String, Landmark> {
        let lm = |x: f64, y: f64| Landmark {
            x,
            y,
            z: None,
            visibility: Some(0.98),
            presence: Some(0.98),
            origin: PoseOrigin::Detected,
        };
        [
            ("nose", lm(cx, 0.16)),
            ("left_ear", lm(cx + head_offset, 0.18)),
            ("right_ear", lm(cx + head_offset + 0.04, 0.18)),
            ("left_shoulder", lm(cx - 0.04, 0.34)),
            ("right_shoulder", lm(cx + 0.04, 0.34)),
            ("left_hip", lm(cx - 0.03, 0.62)),
            ("right_hip", lm(cx + 0.03, 0.62)),
            ("left_knee", lm(cx - 0.03, 0.80)),
            ("right_knee", lm(cx + 0.03, 0.80)),
            ("left_ankle", lm(cx - 0.03, 0.96)),
            ("right_ankle", lm(cx + 0.03, 0.96)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect()
    }

    fn make_envelope(
        session_id: &str,
        timestamp_ms: i64,
        persons: Vec<PersonObservation>,
    ) -> ObservationEnvelope {
        ObservationEnvelope {
            schema_version: "1.0".to_owned(),
            session_id: session_id.to_owned(),
            timestamp_ms,
            source: ObservationSource {
                provider: "test".to_owned(),
                model_version: "1.0".to_owned(),
                landmark_schema: "compat_19".to_owned(),
                width: 640,
                height: 480,
                model_hash: None,
                orientation_degrees: 0,
                mirrored: false,
                pixel_aspect_ratio: 1.0,
            },
            coordinate_system: CoordinateSystem::ImageNormalized,
            persons,
            unassigned_detections: Vec::new(),
            calibration_ref: None,
            metadata: Map::new(),
        }
    }

    #[test]
    fn continuous_pause_resume_and_tracker_isolation() {
        let mut cfg = PipelineConfig {
            session_id: "r6".to_owned(),
            tracking_config: Some(TrackingConfig::default()),
            ..PipelineConfig::default()
        };
        cfg.metric_config.requested_metrics = vec!["head_forward".to_owned()];
        cfg.temporal_configs.insert(
            "head_forward".to_owned(),
            TemporalConfig {
                entry_duration_seconds: 0.0,
                clear_duration_seconds: 0.0,
                ..TemporalConfig::default()
            },
        );
        cfg.temporal_thresholds.insert(
            "head_forward".to_owned(),
            TemporalThreshold {
                entry: 0.10,
                clear: 0.05,
            },
        );
        cfg.temporal_baselines
            .insert("head_forward".to_owned(), 0.0);

        let reg = MetricRegistry::with_builtins();
        let mut sess = AnalysisSession::new(cfg, reg, &[]).unwrap();

        let p0 = vec![PersonObservation {
            track_id: None,
            detection_id: None,
            identity: IdentityRecord::default(),
            pose_origin: PoseOrigin::Detected,
            landmarks: sample_pose(0.3, 0.15),
            world_landmarks: None,
        }];
        let r0 = sess
            .process_observation_envelope(
                &make_envelope("r6", 0, p0.clone()),
                &[],
                None,
                &mut NoPipelineHost,
            )
            .unwrap();
        assert_eq!(r0.tracks[0].track_id.as_deref(), Some("t001"));
        assert_eq!(sess.events(Some("t001"), None).len(), 1);

        sess.pause("paused").unwrap();
        assert_eq!(sess.segment_index(), 1);
        assert_eq!(sess.frame_index(), 0);
        assert_eq!(sess.last_timestamp(), None);
        assert_eq!(
            sess.events(Some("t001"), None)[0].end_reason.as_deref(),
            Some("paused")
        );

        let err = sess
            .process_observation_envelope(
                &make_envelope("r6", 0, p0.clone()),
                &[],
                None,
                &mut NoPipelineHost,
            )
            .unwrap_err();
        assert!(err.to_string().contains("strictly increasing"));

        sess.process_observation_envelope(
            &make_envelope("r6", 500, p0),
            &[],
            None,
            &mut NoPipelineHost,
        )
        .unwrap();
        assert_eq!(sess.events(Some("t001"), None).len(), 2);

        let cont = sess
            .process_continuous_observation(
                0.50025,
                640,
                480,
                &[sample_pose(0.5, 0.15)],
                None,
                &mut NoPipelineHost,
            )
            .unwrap();
        assert!((cont.timestamp - 0.50025).abs() < 1e-12);
        assert_eq!(cont.tracks.len(), 1);
    }

    struct FailSecondHost {
        calls: usize,
    }

    impl PipelineHostCompute for FailSecondHost {
        fn compute(
            &mut self,
            pose_index: usize,
            defn: &MetricDefinition,
            _ctx: &EvalContext,
            _deps: &[MetricValue],
        ) -> Result<MetricValue, ComputeError> {
            self.calls += 1;
            if pose_index == 1 {
                return Err(ComputeError::Fatal("boom".to_owned()));
            }
            Ok(MetricValue {
                metric_id: defn.metric_id.clone(),
                version: defn.version.clone(),
                unit: defn.unit.clone(),
                value: Some(MetricPayload::Float(0.25)),
                quality: QualityResult {
                    valid: true,
                    reason: String::new(),
                    view_width: None,
                },
                landmark_set_used: None,
                pose_origin: PoseOrigin::Detected,
                host_handle: Some(1),
            })
        }
    }

    #[test]
    fn mid_frame_host_error_rolls_back_tracker_and_session_atomically() {
        let mut reg = MetricRegistry::with_builtins();
        reg.register_host(
            MetricDefinition {
                metric_id: "host_m".to_owned(),
                version: "1.0".to_owned(),
                unit: "u".to_owned(),
                coordinate_system: "image_normalized".to_owned(),
                required_landmark_sets: vec![vec!["nose".to_owned()]],
                dependencies: Vec::new(),
                intermediate: false,
                description: "host".to_owned(),
                validity_policy: crate::metrics::MetricValidityPolicy::default(),
            },
            false,
        )
        .unwrap();

        let mut cfg = PipelineConfig {
            session_id: "atomic".to_owned(),
            tracking_config: Some(TrackingConfig::default()),
            ..PipelineConfig::default()
        };
        cfg.metric_config.requested_metrics = vec!["host_m".to_owned()];

        let mut sess = AnalysisSession::new(cfg, reg, &[]).unwrap();
        let p0 = vec![PersonObservation {
            track_id: None,
            detection_id: None,
            identity: IdentityRecord::default(),
            pose_origin: PoseOrigin::Detected,
            landmarks: sample_pose(0.3, 0.0),
            world_landmarks: None,
        }];
        sess.process_observation_envelope(
            &make_envelope("atomic", 0, p0),
            &[],
            None,
            &mut FailSecondHost { calls: 0 },
        )
        .unwrap();

        let p_two = vec![
            PersonObservation {
                track_id: None,
                detection_id: None,
                identity: IdentityRecord::default(),
                pose_origin: PoseOrigin::Detected,
                landmarks: sample_pose(0.3, 0.0),
                world_landmarks: None,
            },
            PersonObservation {
                track_id: None,
                detection_id: None,
                identity: IdentityRecord::default(),
                pose_origin: PoseOrigin::Detected,
                landmarks: sample_pose(0.7, 0.0),
                world_landmarks: None,
            },
        ];
        let err = sess
            .process_observation_envelope(
                &make_envelope("atomic", 200, p_two),
                &[],
                None,
                &mut FailSecondHost { calls: 0 },
            )
            .unwrap_err();
        assert!(err.to_string().contains("boom"));
        assert_eq!(sess.frame_index(), 1);
        assert_eq!(sess.last_timestamp(), Some(0.0));
        assert_eq!(sess.history().len(), 1);
        let recovered = sess
            .process_observation_envelope(
                &make_envelope(
                    "atomic",
                    200,
                    vec![PersonObservation {
                        track_id: None,
                        detection_id: None,
                        identity: IdentityRecord::default(),
                        pose_origin: PoseOrigin::Detected,
                        landmarks: sample_pose(0.31, 0.0),
                        world_landmarks: None,
                    }],
                ),
                &[],
                None,
                &mut FailSecondHost { calls: 0 },
            )
            .unwrap();
        assert_eq!(recovered.tracks[0].track_id.as_deref(), Some("t001"));
        assert_eq!(recovered.frame_index, 1);
    }

    #[test]
    fn mismatched_envelope_session_id_is_rejected_before_host_callbacks_or_mutation() {
        let mut reg = MetricRegistry::with_builtins();
        reg.register_host(
            MetricDefinition {
                metric_id: "host_m".to_owned(),
                version: "1.0".to_owned(),
                unit: "u".to_owned(),
                coordinate_system: "image_normalized".to_owned(),
                required_landmark_sets: vec![vec!["nose".to_owned()]],
                dependencies: Vec::new(),
                intermediate: false,
                description: "host".to_owned(),
                validity_policy: crate::metrics::MetricValidityPolicy::default(),
            },
            false,
        )
        .unwrap();

        let mut cfg = PipelineConfig {
            session_id: "sess-A".to_owned(),
            tracking_config: Some(TrackingConfig::default()),
            ..PipelineConfig::default()
        };
        cfg.metric_config.requested_metrics = vec!["host_m".to_owned()];

        let mut sess = AnalysisSession::new(cfg, reg, &[]).unwrap();
        let mut host = FailSecondHost { calls: 0 };
        let wrong_env = make_envelope(
            "sess-B",
            0,
            vec![PersonObservation {
                track_id: None,
                detection_id: None,
                identity: IdentityRecord::default(),
                pose_origin: PoseOrigin::Detected,
                landmarks: sample_pose(0.3, 0.0),
                world_landmarks: None,
            }],
        );
        let err = sess
            .process_observation_envelope(&wrong_env, &[], None, &mut host)
            .unwrap_err();
        assert!(matches!(err, PipelineError::ContractValidation(_)));
        assert_eq!(host.calls, 0);
        assert_eq!(sess.frame_index(), 0);
        assert_eq!(sess.last_timestamp(), None);
        assert!(sess.history().is_empty());

        let right_env = make_envelope(
            "sess-A",
            0,
            vec![PersonObservation {
                track_id: None,
                detection_id: None,
                identity: IdentityRecord::default(),
                pose_origin: PoseOrigin::Detected,
                landmarks: sample_pose(0.3, 0.0),
                world_landmarks: None,
            }],
        );
        let ok = sess
            .process_observation_envelope(&right_env, &[], None, &mut host)
            .unwrap();
        assert_eq!(host.calls, 1);
        assert_eq!(ok.tracks[0].track_id.as_deref(), Some("t001"));
        assert_eq!(sess.history().len(), 1);
    }

    #[test]
    fn mixed_canonical_and_continuous_paths_report_track_loss_immediately() {
        let mut cfg = PipelineConfig {
            session_id: "mixed-loss".to_owned(),
            tracking_config: Some(TrackingConfig::default()),
            ..PipelineConfig::default()
        };
        cfg.metric_config.requested_metrics = vec!["head_forward".to_owned()];

        let mut sess = AnalysisSession::new(cfg, MetricRegistry::with_builtins(), &[]).unwrap();
        let mut noop = NoPipelineHost;
        let f0 = make_envelope(
            "mixed-loss",
            0,
            vec![PersonObservation {
                track_id: None,
                detection_id: None,
                identity: IdentityRecord::default(),
                pose_origin: PoseOrigin::Detected,
                landmarks: sample_pose(0.3, 0.15),
                world_landmarks: None,
            }],
        );
        let r0 = sess
            .process_observation_envelope(&f0, &[], None, &mut noop)
            .unwrap();
        assert_eq!(r0.tracks[0].track_id.as_deref(), Some("t001"));
        assert!(r0.lost_track_ids.is_empty());

        let r1 = sess
            .process_continuous_observation(0.2, 640, 480, &[], None, &mut noop)
            .unwrap();
        assert_eq!(r1.lost_track_ids, vec!["t001".to_owned()]);

        let f2 = make_envelope("mixed-loss", 400, Vec::new());
        let r2 = sess
            .process_observation_envelope(&f2, &[], None, &mut noop)
            .unwrap();
        assert!(r2.lost_track_ids.is_empty());
    }
}
