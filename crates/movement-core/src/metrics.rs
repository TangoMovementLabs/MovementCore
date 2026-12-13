//! Instance-scoped metric registry, deterministic dependency planner, executor, and built-in
//! generic movement metrics (`MC-RUST-001` Stage R4).
//!
//! The executor is deterministic and single-threaded per call. Domain/plugin metrics are executed
//! through the [`HostCompute`] trait, which a binding layer implements as a trusted callback.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::CoreError;
use crate::contracts::{
    Landmark, PoseOrigin, QualityResult, infer_pose_origin, normalize_pose_origin,
};
use crate::geometry::{SagittalAngles, calculate, pixel, torso_axis_alignment};
use crate::quality::reliable;

/// Wire-valid coordinate-system names accepted by metric definitions.
pub const VALID_COORDINATE_SYSTEMS: &[&str] =
    &["image_normalized", "image_pixels", "world_person_local"];

/// Identifier of the shared sagittal intermediate registered by [`MetricRegistry::with_builtins`].
pub const SAGITTAL_BUNDLE_ID: &str = "sagittal_posture_bundle";

/// Built-in generic metric IDs (public, non-intermediate), in sorted order.
pub const BUILTIN_METRIC_IDS: &[&str] = &[
    "head_forward",
    "head_inclination",
    "knee_flexion",
    "torso_axis_tilt",
    "trunk_inclination",
];

/// Typed metric registry / execution failure.
#[derive(Debug, Clone, PartialEq)]
pub enum MetricError {
    /// Generic registry or plan failure (`MetricRegistryError`).
    Registry(String),
    /// Unknown metric or dependency (`UnknownMetricError`).
    Unknown(String),
    /// Dependency cycle (`MetricDependencyCycleError`).
    Cycle(String),
    /// Invalid scalar argument (`ValueError`).
    Value(String),
    /// Internal or host failure that must propagate unchanged.
    Fatal(String),
}

impl MetricError {
    /// Stable machine-readable tag used by bindings to select the host exception class.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Registry(_) => "registry",
            Self::Unknown(_) => "unknown",
            Self::Cycle(_) => "cycle",
            Self::Value(_) => "value",
            Self::Fatal(_) => "fatal",
        }
    }

    /// Human-readable message without the kind tag.
    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::Registry(m)
            | Self::Unknown(m)
            | Self::Cycle(m)
            | Self::Value(m)
            | Self::Fatal(m) => m,
        }
    }
}

impl std::fmt::Display for MetricError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for MetricError {}

impl From<CoreError> for MetricError {
    fn from(err: CoreError) -> Self {
        Self::Value(err.to_string())
    }
}

/// Python-style list repr of the valid coordinate systems (`['a', 'b', 'c']`).
fn coordinate_systems_repr() -> String {
    let items: Vec<String> = VALID_COORDINATE_SYSTEMS
        .iter()
        .map(|s| py_repr(s))
        .collect();
    format!("[{}]", items.join(", "))
}

/// Python-style `repr()` of a string for error-message parity.
fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || (0x7f..=0xa0).contains(&(c as u32)) || c == '\u{ad}' => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn require_nonempty(value: &str, field: &str) -> Result<(), MetricError> {
    if value.trim().is_empty() {
        return Err(MetricError::Value(format!(
            "{field} must be a non-empty string"
        )));
    }
    Ok(())
}

/// Per-metric quality gating policy for landmark reliability and epistemic origin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MetricValidityPolicy {
    pub confidence: f64,
    pub allow_propagated: bool,
    pub min_torso_pixels: f64,
}

impl Default for MetricValidityPolicy {
    fn default() -> Self {
        Self {
            confidence: 0.5,
            allow_propagated: false,
            min_torso_pixels: 0.0,
        }
    }
}

/// Declarative metadata and dependency specification for one registered metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricDefinition {
    pub metric_id: String,
    pub version: String,
    pub unit: String,
    #[serde(default = "default_coordinate_system")]
    pub coordinate_system: String,
    #[serde(default)]
    pub required_landmark_sets: Vec<Vec<String>>,
    #[serde(default)]
    pub dependencies: Vec<String>,
    #[serde(default)]
    pub intermediate: bool,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub validity_policy: MetricValidityPolicy,
}

fn default_coordinate_system() -> String {
    "image_normalized".to_owned()
}

impl MetricDefinition {
    /// Validate all declarative invariants.
    pub fn validate(&self) -> Result<(), MetricError> {
        require_nonempty(&self.metric_id, "MetricDefinition.metric_id")?;
        require_nonempty(&self.version, "MetricDefinition.version")?;
        require_nonempty(&self.unit, "MetricDefinition.unit")?;
        if !VALID_COORDINATE_SYSTEMS.contains(&self.coordinate_system.as_str()) {
            return Err(MetricError::Value(format!(
                "MetricDefinition.coordinate_system must be one of {}",
                coordinate_systems_repr()
            )));
        }
        for (idx, lset) in self.required_landmark_sets.iter().enumerate() {
            if lset.is_empty() {
                return Err(MetricError::Value(format!(
                    "MetricDefinition.required_landmark_sets[{idx}] must be a non-empty tuple"
                )));
            }
            for name in lset {
                require_nonempty(name, "MetricDefinition landmark name")?;
            }
        }
        for dep in &self.dependencies {
            require_nonempty(dep, "MetricDefinition dependency")?;
        }
        if self.dependencies.contains(&self.metric_id) {
            return Err(MetricError::Cycle(format!(
                "Metric dependency cycle detected: {0} -> {0}",
                self.metric_id
            )));
        }
        let pol = &self.validity_policy;
        if !pol.confidence.is_finite() || !(0.0..=1.0).contains(&pol.confidence) {
            return Err(MetricError::Value(
                "MetricValidityPolicy.confidence must be finite and within [0.0, 1.0]".to_owned(),
            ));
        }
        if !pol.min_torso_pixels.is_finite() || pol.min_torso_pixels < 0.0 {
            return Err(MetricError::Value(
                "MetricValidityPolicy.min_torso_pixels must be finite and >= 0.0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Built-in compute kernel implemented natively in Rust.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinKind {
    SagittalBundle,
    HeadForward,
    HeadInclination,
    TrunkInclination,
    TorsoAxisTilt,
    KneeFlexion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetricImpl {
    Builtin(BuiltinKind),
    Host,
}

/// Natively computed metric payload. Host-computed values travel via `host_handle` instead.
#[derive(Debug, Clone, PartialEq)]
pub enum MetricPayload {
    Float(f64),
    Bundle(SagittalAngles),
}

/// Calculated metric output or explicit unavailability record.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricValue {
    pub metric_id: String,
    pub version: String,
    pub unit: String,
    pub value: Option<MetricPayload>,
    pub quality: QualityResult,
    pub landmark_set_used: Option<Vec<String>>,
    pub pose_origin: PoseOrigin,
    /// Opaque host handle when this value was produced by a [`HostCompute`] callback.
    pub host_handle: Option<u64>,
}

impl MetricValue {
    /// Serialize into the stable JSON wire form consumed by bindings.
    #[must_use]
    pub fn to_wire(&self) -> Value {
        let value = match &self.value {
            None => Value::Null,
            Some(MetricPayload::Float(f)) => json!({ "float": f }),
            Some(MetricPayload::Bundle(b)) => json!({
                "bundle": {
                    "head_forward": b.head_forward,
                    "head_inclination": b.head_inclination,
                    "trunk_inclination": b.trunk_inclination,
                }
            }),
        };
        json!({
            "metric_id": self.metric_id,
            "version": self.version,
            "unit": self.unit,
            "value": value,
            "quality": {
                "valid": self.quality.valid,
                "reason": self.quality.reason,
                "view_width": self.quality.view_width,
            },
            "landmark_set_used": self.landmark_set_used,
            "pose_origin": self.pose_origin.as_str(),
            "host_handle": self.host_handle,
        })
    }

    fn unavailable(
        defn: &MetricDefinition,
        reason: impl Into<String>,
        landmark_set_used: Option<Vec<String>>,
        pose_origin: PoseOrigin,
    ) -> Self {
        Self {
            metric_id: defn.metric_id.clone(),
            version: defn.version.clone(),
            unit: defn.unit.clone(),
            value: None,
            quality: QualityResult {
                valid: false,
                reason: reason.into(),
                view_width: None,
            },
            landmark_set_used,
            pose_origin,
            host_handle: None,
        }
    }

    fn ok(
        defn: &MetricDefinition,
        value: MetricPayload,
        landmark_set_used: Option<Vec<String>>,
        pose_origin: PoseOrigin,
    ) -> Self {
        Self {
            metric_id: defn.metric_id.clone(),
            version: defn.version.clone(),
            unit: defn.unit.clone(),
            value: Some(value),
            quality: QualityResult {
                valid: true,
                reason: String::new(),
                view_width: None,
            },
            landmark_set_used,
            pose_origin,
            host_handle: None,
        }
    }
}

/// Resolved topological execution plan restricted to requested metrics and dependencies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricExecutionPlan {
    pub requested_metrics: Vec<String>,
    pub execution_order: Vec<String>,
    pub required_intermediates: Vec<String>,
}

/// Deterministic outputs and per-node execution counts for an evaluation run.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricExecutionResult {
    pub plan: MetricExecutionPlan,
    /// IDs of emitted results, parallel to `results` (execution order).
    pub result_ids: Vec<String>,
    /// Results in execution order.
    pub results: Vec<MetricValue>,
    pub execution_counts: BTreeMap<String, u32>,
}

/// One landmark as supplied by a host, preserving the raw (possibly invalid) origin string.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricLandmark {
    pub landmark: Landmark,
    pub raw_origin: Option<String>,
}

/// Pose map keyed by landmark name.
pub type MetricPose = BTreeMap<String, MetricLandmark>;

fn landmark_origin(lm: &MetricLandmark, default: PoseOrigin) -> PoseOrigin {
    normalize_pose_origin(lm.raw_origin.as_deref(), default)
}

/// Immutable per-execution inputs passed to metric compute kernels.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalContext {
    pub width: i64,
    pub height: i64,
    pub facing: String,
    pub confidence: f64,
    pub pose_origin: PoseOrigin,
    pub coordinate_system: String,
    pub selected_landmark_set: Option<Vec<String>>,
}

/// Failure reported by a compute kernel.
#[derive(Debug, Clone, PartialEq)]
pub enum ComputeError {
    /// Maps to `quality.reason = "degenerate_geometry:{msg}"` and continues execution.
    Value(String),
    /// Aborts execution and propagates to the caller.
    Fatal(String),
}

/// Trusted host callback executing domain/plugin metrics.
pub trait HostCompute {
    fn compute(
        &mut self,
        defn: &MetricDefinition,
        ctx: &EvalContext,
        deps: &[MetricValue],
    ) -> Result<MetricValue, ComputeError>;
}

/// Execution options resolved by the host facade.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ExecOptions {
    pub facing: String,
    pub confidence: f64,
    /// Explicit pose-level origin string, or `None` to infer from landmarks.
    pub pose_origin: Option<String>,
    pub coordinate_system: String,
    pub allow_propagated: bool,
    pub include_intermediates: bool,
    /// Preferred anatomical side (`"left"` / `"right"`) or `None`.
    pub preferred_side: Option<String>,
}

/// Instance-scoped registry and deterministic DAG executor for metrics.
#[derive(Debug, Clone, Default)]
pub struct MetricRegistry {
    entries: BTreeMap<String, (MetricDefinition, MetricImpl)>,
}

fn sagittal_def() -> MetricDefinition {
    MetricDefinition {
        metric_id: SAGITTAL_BUNDLE_ID.to_owned(),
        version: "1.0".to_owned(),
        unit: "bundle".to_owned(),
        coordinate_system: default_coordinate_system(),
        required_landmark_sets: vec![
            vec!["left_ear".into(), "left_shoulder".into(), "left_hip".into()],
            vec![
                "right_ear".into(),
                "right_shoulder".into(),
                "right_hip".into(),
            ],
        ],
        dependencies: Vec::new(),
        intermediate: true,
        description: "Shared 2D sagittal ear-shoulder-hip posture vector bundle.".to_owned(),
        validity_policy: MetricValidityPolicy::default(),
    }
}

fn sagittal_scalar_def(id: &str, unit: &str, description: &str) -> MetricDefinition {
    MetricDefinition {
        metric_id: id.to_owned(),
        version: "1.0".to_owned(),
        unit: unit.to_owned(),
        coordinate_system: default_coordinate_system(),
        required_landmark_sets: Vec::new(),
        dependencies: vec![SAGITTAL_BUNDLE_ID.to_owned()],
        intermediate: false,
        description: description.to_owned(),
        validity_policy: MetricValidityPolicy::default(),
    }
}

impl MetricRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a fresh registry populated with built-in Core metrics.
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut reg = Self::new();
        reg.register_builtins();
        reg
    }

    /// Register the five built-in public metrics and the shared sagittal intermediate.
    pub fn register_builtins(&mut self) {
        let mut put = |defn: MetricDefinition, kind: BuiltinKind| {
            self.entries
                .insert(defn.metric_id.clone(), (defn, MetricImpl::Builtin(kind)));
        };
        put(sagittal_def(), BuiltinKind::SagittalBundle);
        put(
            sagittal_scalar_def(
                "head_forward",
                "torso_lengths",
                "Projected anterior head displacement normalized by torso length.",
            ),
            BuiltinKind::HeadForward,
        );
        put(
            sagittal_scalar_def(
                "head_inclination",
                "degrees",
                "Head-to-torso sagittal inclination angle in degrees.",
            ),
            BuiltinKind::HeadInclination,
        );
        put(
            sagittal_scalar_def(
                "trunk_inclination",
                "degrees",
                "Shoulder-hip trunk inclination from vertical in degrees.",
            ),
            BuiltinKind::TrunkInclination,
        );
        put(
            MetricDefinition {
                metric_id: "torso_axis_tilt".to_owned(),
                version: "1.0".to_owned(),
                unit: "degrees".to_owned(),
                coordinate_system: default_coordinate_system(),
                required_landmark_sets: vec![vec![
                    "left_shoulder".into(),
                    "right_shoulder".into(),
                    "left_hip".into(),
                    "right_hip".into(),
                ]],
                dependencies: Vec::new(),
                intermediate: false,
                description:
                    "Projected coronal/frontal torso tilt relative to image-up in degrees."
                        .to_owned(),
                validity_policy: MetricValidityPolicy::default(),
            },
            BuiltinKind::TorsoAxisTilt,
        );
        put(
            MetricDefinition {
                metric_id: "knee_flexion".to_owned(),
                version: "1.0".to_owned(),
                unit: "degrees".to_owned(),
                coordinate_system: default_coordinate_system(),
                required_landmark_sets: vec![
                    vec!["left_hip".into(), "left_knee".into(), "left_ankle".into()],
                    vec![
                        "right_hip".into(),
                        "right_knee".into(),
                        "right_ankle".into(),
                    ],
                ],
                dependencies: Vec::new(),
                intermediate: false,
                description:
                    "Generic 2D planar knee flexion angle (0 deg straight leg, positive flexed)."
                        .to_owned(),
                validity_policy: MetricValidityPolicy::default(),
            },
            BuiltinKind::KneeFlexion,
        );
    }

    /// Register a host-computed metric definition.
    pub fn register_host(
        &mut self,
        definition: MetricDefinition,
        overwrite: bool,
    ) -> Result<(), MetricError> {
        definition.validate()?;
        if !overwrite && self.entries.contains_key(&definition.metric_id) {
            return Err(MetricError::Registry(format!(
                "Metric {} is already registered",
                py_repr(&definition.metric_id)
            )));
        }
        self.entries
            .insert(definition.metric_id.clone(), (definition, MetricImpl::Host));
        Ok(())
    }

    /// Return registered metadata for `metric_id`.
    pub fn get_definition(&self, metric_id: &str) -> Result<&MetricDefinition, MetricError> {
        self.entries
            .get(metric_id)
            .map(|(d, _)| d)
            .ok_or_else(|| MetricError::Unknown(format!("Unknown metric: {}", py_repr(metric_id))))
    }

    /// List registered metric IDs in sorted order.
    #[must_use]
    pub fn list_metrics(&self, include_intermediates: bool) -> Vec<String> {
        self.entries
            .iter()
            .filter(|(_, (d, _))| include_intermediates || !d.intermediate)
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Resolve a deterministic dependency-first execution plan.
    pub fn resolve_plan(
        &self,
        requested_metrics: &[String],
    ) -> Result<MetricExecutionPlan, MetricError> {
        if requested_metrics.is_empty() {
            return Err(MetricError::Registry(
                "requested_metrics must be a non-empty sequence of IDs".to_owned(),
            ));
        }
        let mut dedup_requested: Vec<String> = Vec::new();
        let mut seen_req: BTreeSet<&str> = BTreeSet::new();
        for raw in requested_metrics {
            if raw.trim().is_empty() {
                return Err(MetricError::Registry(
                    "Metric IDs must be non-empty strings".to_owned(),
                ));
            }
            if seen_req.insert(raw.as_str()) {
                dedup_requested.push(raw.clone());
            }
        }

        let mut visiting: Vec<String> = Vec::new();
        let mut visited: BTreeSet<String> = BTreeSet::new();
        let mut order: Vec<String> = Vec::new();

        // Iterative post-order DFS (no native recursion) preserving dependency order and the
        // exact cycle path reporting of the recursive baseline.
        for req in &dedup_requested {
            let mut stack: Vec<(String, usize)> = Vec::new();
            let mut pending: Option<String> = Some(req.clone());
            loop {
                if let Some(mid) = pending.take() {
                    if !visited.contains(&mid) {
                        if let Some(idx) = visiting.iter().position(|v| *v == mid) {
                            let mut cycle: Vec<&str> =
                                visiting[idx..].iter().map(String::as_str).collect();
                            cycle.push(mid.as_str());
                            return Err(MetricError::Cycle(format!(
                                "Metric dependency cycle detected: {}",
                                cycle.join(" -> ")
                            )));
                        }
                        if !self.entries.contains_key(&mid) {
                            return Err(MetricError::Unknown(format!(
                                "Unknown metric or dependency: {}",
                                py_repr(&mid)
                            )));
                        }
                        visiting.push(mid.clone());
                        stack.push((mid, 0));
                    }
                }
                let Some((mid, idx)) = stack.last().cloned() else {
                    break;
                };
                let deps = &self.entries[&mid].0.dependencies;
                if idx < deps.len() {
                    if let Some(top) = stack.last_mut() {
                        top.1 += 1;
                    }
                    pending = Some(deps[idx].clone());
                } else {
                    stack.pop();
                    visiting.pop();
                    visited.insert(mid.clone());
                    order.push(mid);
                }
            }
        }

        let intermediates: Vec<String> = order
            .iter()
            .filter(|mid| {
                self.entries[mid.as_str()].0.intermediate && !seen_req.contains(mid.as_str())
            })
            .cloned()
            .collect();
        Ok(MetricExecutionPlan {
            requested_metrics: dedup_requested,
            execution_order: order,
            required_intermediates: intermediates,
        })
    }

    fn validate_supplied_plan(&self, plan: &MetricExecutionPlan) -> Result<(), MetricError> {
        let expected = self.resolve_plan(&plan.requested_metrics)?;
        if plan.requested_metrics != expected.requested_metrics {
            return Err(MetricError::Registry(
                "Supplied MetricExecutionPlan contains duplicate requested_metrics".to_owned(),
            ));
        }
        let unique: BTreeSet<&String> = plan.execution_order.iter().collect();
        if plan.execution_order.len() != unique.len() {
            return Err(MetricError::Registry(
                "Supplied MetricExecutionPlan contains duplicate nodes".to_owned(),
            ));
        }
        let expected_set: BTreeSet<&String> = expected.execution_order.iter().collect();
        if unique != expected_set {
            return Err(MetricError::Registry(
                "Supplied MetricExecutionPlan does not match requested dependency closure"
                    .to_owned(),
            ));
        }
        let req_set: BTreeSet<&str> = expected
            .requested_metrics
            .iter()
            .map(String::as_str)
            .collect();
        let expected_intermediates: Vec<String> = plan
            .execution_order
            .iter()
            .filter(|mid| {
                self.entries[mid.as_str()].0.intermediate && !req_set.contains(mid.as_str())
            })
            .cloned()
            .collect();
        if plan.required_intermediates != expected_intermediates {
            return Err(MetricError::Registry(
                "Supplied MetricExecutionPlan has mismatched required_intermediates".to_owned(),
            ));
        }
        let order_pos: BTreeMap<&str, usize> = plan
            .execution_order
            .iter()
            .enumerate()
            .map(|(pos, mid)| (mid.as_str(), pos))
            .collect();
        for mid in &plan.execution_order {
            let (defn, _) = &self.entries[mid.as_str()];
            for dep in &defn.dependencies {
                if order_pos[dep.as_str()] >= order_pos[mid.as_str()] {
                    return Err(MetricError::Registry(format!(
                        "Supplied MetricExecutionPlan violates dependency order: {} before {}",
                        py_repr(dep),
                        py_repr(mid)
                    )));
                }
            }
        }
        Ok(())
    }

    /// Execute `plan` deterministically with shared intermediate reuse.
    pub fn execute(
        &self,
        plan: &MetricExecutionPlan,
        pose: &MetricPose,
        width: i64,
        height: i64,
        opts: &ExecOptions,
        host: &mut dyn HostCompute,
    ) -> Result<MetricExecutionResult, MetricError> {
        if width < 1 {
            return Err(MetricError::Value("width must be an int >= 1".to_owned()));
        }
        if height < 1 {
            return Err(MetricError::Value("height must be an int >= 1".to_owned()));
        }
        if opts.facing != "right" && opts.facing != "left" {
            return Err(MetricError::Value(
                "facing must be 'right' or 'left'".to_owned(),
            ));
        }
        if !VALID_COORDINATE_SYSTEMS.contains(&opts.coordinate_system.as_str()) {
            return Err(MetricError::Value(format!(
                "coordinate_system must be one of {}",
                coordinate_systems_repr()
            )));
        }

        let explicit_pose_origin = opts.pose_origin.is_some();
        let eff_origin: PoseOrigin = match opts.pose_origin.as_deref() {
            Some(raw) => normalize_pose_origin(Some(raw), PoseOrigin::Detected),
            None => {
                let origins: Vec<Option<&str>> =
                    pose.values().map(|lm| lm.raw_origin.as_deref()).collect();
                infer_pose_origin(&origins, PoseOrigin::Detected)
            }
        };
        let lm_default_origin = if explicit_pose_origin {
            eff_origin
        } else {
            PoseOrigin::Detected
        };
        let has_observed_origin = pose.values().any(|lm| {
            matches!(
                landmark_origin(lm, lm_default_origin),
                PoseOrigin::Detected | PoseOrigin::CropDetected
            )
        });

        self.validate_supplied_plan(plan)?;
        let req_set: BTreeSet<&str> = plan.requested_metrics.iter().map(String::as_str).collect();

        let mut computed: BTreeMap<String, MetricValue> = BTreeMap::new();
        let mut exec_counts: BTreeMap<String, u32> = plan
            .execution_order
            .iter()
            .map(|mid| (mid.clone(), 0))
            .collect();

        for mid in &plan.execution_order {
            let (defn, imp) = &self.entries[mid.as_str()];
            let metric_conf = opts.confidence.max(defn.validity_policy.confidence);
            let metric_allow_prop = opts.allow_propagated || defn.validity_policy.allow_propagated;

            if defn.coordinate_system != opts.coordinate_system {
                computed.insert(
                    mid.clone(),
                    MetricValue::unavailable(
                        defn,
                        format!(
                            "coordinate_system_mismatch:expected_{}",
                            defn.coordinate_system
                        ),
                        None,
                        eff_origin,
                    ),
                );
                continue;
            }

            if eff_origin == PoseOrigin::DisplayInterpolated {
                computed.insert(
                    mid.clone(),
                    MetricValue::unavailable(
                        defn,
                        "display_only_pose_not_measurable",
                        None,
                        eff_origin,
                    ),
                );
                continue;
            }

            let can_filter_mixed_inferred = !explicit_pose_origin
                && has_observed_origin
                && (!defn.required_landmark_sets.is_empty() || !defn.dependencies.is_empty());
            if eff_origin == PoseOrigin::Propagated
                && !metric_allow_prop
                && !can_filter_mixed_inferred
            {
                computed.insert(
                    mid.clone(),
                    MetricValue::unavailable(
                        defn,
                        "propagated_pose_excluded_by_policy",
                        None,
                        eff_origin,
                    ),
                );
                continue;
            }

            let mut failed_dep: Option<&MetricValue> = None;
            let mut dep_vals: Vec<MetricValue> = Vec::with_capacity(defn.dependencies.len());
            for dep_id in &defn.dependencies {
                let dep_val = &computed[dep_id.as_str()];
                if !dep_val.quality.valid && failed_dep.is_none() {
                    failed_dep = Some(dep_val);
                }
                dep_vals.push(dep_val.clone());
            }
            if let Some(fd) = failed_dep {
                let reason = format!(
                    "dependency_unavailable:{}:{}",
                    fd.metric_id, fd.quality.reason
                );
                computed.insert(
                    mid.clone(),
                    MetricValue::unavailable(defn, reason, None, eff_origin),
                );
                continue;
            }

            let mut selected_set: Option<Vec<String>> = None;
            let mut node_origin = eff_origin;
            if !defn.required_landmark_sets.is_empty() {
                let (sel, lm_reason) = select_reliable_landmark_set(
                    pose,
                    &defn.required_landmark_sets,
                    metric_conf,
                    opts.preferred_side.as_deref(),
                    lm_default_origin,
                    metric_allow_prop,
                );
                let Some(sel) = sel else {
                    computed.insert(
                        mid.clone(),
                        MetricValue::unavailable(defn, lm_reason, None, eff_origin),
                    );
                    continue;
                };
                if !explicit_pose_origin {
                    let origins: Vec<Option<&str>> = sel
                        .iter()
                        .filter_map(|name| pose.get(name))
                        .map(|lm| lm.raw_origin.as_deref())
                        .collect();
                    node_origin = infer_pose_origin(&origins, lm_default_origin);
                }
                selected_set = Some(sel);
            } else if !explicit_pose_origin && !dep_vals.is_empty() {
                let dep_origins: Vec<PoseOrigin> = dep_vals.iter().map(|d| d.pose_origin).collect();
                if dep_origins
                    .iter()
                    .all(|o| matches!(o, PoseOrigin::Detected | PoseOrigin::CropDetected))
                {
                    node_origin = if dep_origins.contains(&PoseOrigin::CropDetected) {
                        PoseOrigin::CropDetected
                    } else {
                        PoseOrigin::Detected
                    };
                }
            }

            if defn.validity_policy.min_torso_pixels > 0.0 {
                let torso_px = measure_torso_pixels(
                    pose,
                    width,
                    height,
                    metric_conf,
                    lm_default_origin,
                    metric_allow_prop,
                );
                if torso_px.is_none_or(|v| v < defn.validity_policy.min_torso_pixels) {
                    computed.insert(
                        mid.clone(),
                        MetricValue::unavailable(defn, "torso_below_min_pixels", None, node_origin),
                    );
                    continue;
                }
            }

            let ctx = EvalContext {
                width,
                height,
                facing: opts.facing.clone(),
                confidence: metric_conf,
                pose_origin: node_origin,
                coordinate_system: opts.coordinate_system.clone(),
                selected_landmark_set: selected_set.clone(),
            };
            exec_counts.insert(mid.clone(), 1);
            let outcome = match imp {
                MetricImpl::Builtin(kind) => compute_builtin(*kind, defn, &ctx, pose, &dep_vals),
                MetricImpl::Host => host.compute(defn, &ctx, &dep_vals),
            };
            let val = match outcome {
                Ok(v) => v,
                Err(ComputeError::Value(msg)) => MetricValue::unavailable(
                    defn,
                    format!("degenerate_geometry:{msg}"),
                    selected_set,
                    node_origin,
                ),
                Err(ComputeError::Fatal(msg)) => return Err(MetricError::Fatal(msg)),
            };
            computed.insert(mid.clone(), val);
        }

        let result_ids: Vec<String> = plan
            .execution_order
            .iter()
            .filter(|mid| req_set.contains(mid.as_str()) || opts.include_intermediates)
            .cloned()
            .collect();
        let results: Vec<MetricValue> = result_ids
            .iter()
            .map(|mid| computed[mid.as_str()].clone())
            .collect();
        Ok(MetricExecutionResult {
            plan: plan.clone(),
            result_ids,
            results,
            execution_counts: exec_counts,
        })
    }
}

fn order_landmark_alternatives<'a>(
    alternatives: &'a [Vec<String>],
    preferred_side: Option<&str>,
) -> Vec<&'a Vec<String>> {
    let Some(side) =
        preferred_side.filter(|s| (*s == "left" || *s == "right") && alternatives.len() > 1)
    else {
        return alternatives.iter().collect();
    };
    let prefix = format!("{side}_");
    let matching: Vec<&Vec<String>> = alternatives
        .iter()
        .filter(|alt| alt.iter().any(|n| n.starts_with(&prefix)))
        .collect();
    let others: Vec<&Vec<String>> = alternatives
        .iter()
        .filter(|alt| !matching.contains(alt))
        .collect();
    matching.into_iter().chain(others).collect()
}

fn select_reliable_landmark_set(
    pose: &MetricPose,
    alternatives: &[Vec<String>],
    confidence: f64,
    preferred_side: Option<&str>,
    pose_origin: PoseOrigin,
    allow_propagated: bool,
) -> (Option<Vec<String>>, String) {
    let ordered = order_landmark_alternatives(alternatives, preferred_side);
    let mut saw_display = false;
    let mut saw_propagated = false;
    for lset in ordered {
        let lms: Vec<Option<&MetricLandmark>> = lset.iter().map(|n| pose.get(n)).collect();
        if !lms
            .iter()
            .all(|lm| reliable(lm.map(|m| &m.landmark), confidence))
        {
            continue;
        }
        let origins: Vec<PoseOrigin> = lms
            .iter()
            .flatten()
            .map(|lm| landmark_origin(lm, pose_origin))
            .collect();
        if origins.contains(&PoseOrigin::DisplayInterpolated) {
            saw_display = true;
            continue;
        }
        if origins.contains(&PoseOrigin::Propagated) && !allow_propagated {
            saw_propagated = true;
            continue;
        }
        return (Some(lset.clone()), String::new());
    }
    if saw_display {
        return (None, "display_only_pose_not_measurable".to_owned());
    }
    if saw_propagated {
        return (None, "propagated_pose_excluded_by_policy".to_owned());
    }
    (None, "missing_or_unreliable_landmarks".to_owned())
}

fn measure_torso_pixels(
    pose: &MetricPose,
    width: i64,
    height: i64,
    confidence: f64,
    pose_origin: PoseOrigin,
    allow_propagated: bool,
) -> Option<f64> {
    let usable = |name: &str| -> Option<&Landmark> {
        let lm = pose.get(name)?;
        if !reliable(Some(&lm.landmark), confidence) {
            return None;
        }
        let orig = landmark_origin(lm, pose_origin);
        if orig == PoseOrigin::DisplayInterpolated
            || (orig == PoseOrigin::Propagated && !allow_propagated)
        {
            return None;
        }
        Some(&lm.landmark)
    };
    let (w, h) = (width as f64, height as f64);
    let ls = usable("left_shoulder");
    let rs = usable("right_shoulder");
    let lh = usable("left_hip");
    let rh = usable("right_hip");
    if let (Some(ls), Some(rs), Some(lh), Some(rh)) = (ls, rs, lh, rh) {
        let (a, b) = (pixel(ls, w, h), pixel(rs, w, h));
        let (c, d) = (pixel(lh, w, h), pixel(rh, w, h));
        let s_mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
        let h_mid = [0.5 * (c[0] + d[0]), 0.5 * (c[1] + d[1])];
        let dist = (s_mid[0] - h_mid[0]).hypot(s_mid[1] - h_mid[1]);
        return dist.is_finite().then_some(dist);
    }
    for (s_lm, h_lm) in [(ls, lh), (rs, rh)] {
        if let (Some(s), Some(hh)) = (s_lm, h_lm) {
            let (sp, hp) = (pixel(s, w, h), pixel(hh, w, h));
            let dist = (sp[0] - hp[0]).hypot(sp[1] - hp[1]);
            return dist.is_finite().then_some(dist);
        }
    }
    None
}

fn compute_builtin(
    kind: BuiltinKind,
    defn: &MetricDefinition,
    ctx: &EvalContext,
    pose: &MetricPose,
    deps: &[MetricValue],
) -> Result<MetricValue, ComputeError> {
    let (w, h) = (ctx.width as f64, ctx.height as f64);
    let landmark = |name: &str| -> Result<&Landmark, ComputeError> {
        pose.get(name)
            .map(|m| &m.landmark)
            .ok_or_else(|| ComputeError::Fatal(format!("selected landmark {name:?} missing")))
    };
    match kind {
        BuiltinKind::SagittalBundle => {
            let set = ctx
                .selected_landmark_set
                .as_ref()
                .filter(|s| s.len() == 3)
                .ok_or_else(|| {
                    ComputeError::Fatal("sagittal bundle requires a landmark set".to_owned())
                })?;
            let angles = calculate(
                pixel(landmark(&set[0])?, w, h),
                pixel(landmark(&set[1])?, w, h),
                pixel(landmark(&set[2])?, w, h),
                &ctx.facing,
            )
            .map_err(|e| ComputeError::Value(e.to_string()))?;
            Ok(MetricValue::ok(
                defn,
                MetricPayload::Bundle(angles),
                ctx.selected_landmark_set.clone(),
                ctx.pose_origin,
            ))
        }
        BuiltinKind::HeadForward | BuiltinKind::HeadInclination | BuiltinKind::TrunkInclination => {
            let bundle = deps
                .iter()
                .find(|d| d.metric_id == SAGITTAL_BUNDLE_ID)
                .or_else(|| deps.first())
                .ok_or_else(|| {
                    ComputeError::Fatal("missing sagittal bundle dependency".to_owned())
                })?;
            let Some(MetricPayload::Bundle(b)) = &bundle.value else {
                return Err(ComputeError::Fatal(
                    "sagittal bundle dependency did not produce a native bundle".to_owned(),
                ));
            };
            let v = match kind {
                BuiltinKind::HeadForward => b.head_forward,
                BuiltinKind::HeadInclination => b.head_inclination,
                _ => b.trunk_inclination,
            };
            Ok(MetricValue::ok(
                defn,
                MetricPayload::Float(v),
                bundle.landmark_set_used.clone(),
                ctx.pose_origin,
            ))
        }
        BuiltinKind::TorsoAxisTilt => {
            let lm = |n: &str| pose.get(n).map(|m| &m.landmark);
            match torso_axis_alignment(
                lm("left_shoulder"),
                lm("right_shoulder"),
                lm("left_hip"),
                lm("right_hip"),
                w,
                h,
                ctx.confidence,
            ) {
                None => Ok(MetricValue::unavailable(
                    defn,
                    "degenerate_or_unreliable_torso",
                    ctx.selected_landmark_set.clone(),
                    ctx.pose_origin,
                )),
                Some(aligned) => Ok(MetricValue::ok(
                    defn,
                    MetricPayload::Float(aligned.tilt_degrees),
                    ctx.selected_landmark_set.clone(),
                    ctx.pose_origin,
                )),
            }
        }
        BuiltinKind::KneeFlexion => {
            let set = ctx
                .selected_landmark_set
                .as_ref()
                .filter(|s| s.len() == 3)
                .ok_or_else(|| {
                    ComputeError::Fatal("knee flexion requires a landmark set".to_owned())
                })?;
            let hp = pixel(landmark(&set[0])?, w, h);
            let kp = pixel(landmark(&set[1])?, w, h);
            let ap = pixel(landmark(&set[2])?, w, h);
            let u = [hp[0] - kp[0], hp[1] - kp[1]];
            let v = [ap[0] - kp[0], ap[1] - kp[1]];
            let nu = (u[0] * u[0] + u[1] * u[1]).sqrt();
            let nv = (v[0] * v[0] + v[1] * v[1]).sqrt();
            let finite = u.iter().chain(v.iter()).all(|c| c.is_finite());
            if !finite || nu < 1e-6 || nv < 1e-6 {
                return Ok(MetricValue::unavailable(
                    defn,
                    "degenerate_knee_segment",
                    ctx.selected_landmark_set.clone(),
                    ctx.pose_origin,
                ));
            }
            let cosine = ((u[0] * v[0] + u[1] * v[1]) / (nu * nv)).clamp(-1.0, 1.0);
            let flexion = (180.0 - cosine.acos().to_degrees()).clamp(0.0, 180.0);
            Ok(MetricValue::ok(
                defn,
                MetricPayload::Float(flexion),
                ctx.selected_landmark_set.clone(),
                ctx.pose_origin,
            ))
        }
    }
}

#[derive(Deserialize)]
struct HostQualityWire {
    valid: bool,
    #[serde(default)]
    reason: String,
    #[serde(default)]
    view_width: Option<f64>,
}

#[derive(Deserialize)]
struct HostValueWire {
    metric_id: String,
    version: String,
    unit: String,
    quality: HostQualityWire,
    #[serde(default)]
    landmark_set_used: Option<Vec<String>>,
    pose_origin: String,
    handle: u64,
    #[serde(default)]
    bundle: Option<HostBundleWire>,
    #[serde(default)]
    float: Option<f64>,
}

#[derive(Deserialize)]
struct HostBundleWire {
    head_forward: f64,
    head_inclination: f64,
    trunk_inclination: f64,
}

/// Parse the host callback result wire (`metric_id`, `quality`, `handle`, ...) into a
/// [`MetricValue`] carrying an opaque `host_handle`. A `bundle` payload is preserved so host
/// overrides of the sagittal intermediate keep feeding native dependent metrics.
pub fn parse_host_metric_value_json(payload: &str) -> Result<MetricValue, String> {
    if payload.len() > crate::contracts::MAX_JSON_BYTES {
        return Err(format!(
            "host metric value JSON exceeds maximum size ({} bytes)",
            crate::contracts::MAX_JSON_BYTES
        ));
    }
    let wire: HostValueWire =
        serde_json::from_str(payload).map_err(|e| format!("invalid host metric value: {e}"))?;
    let pose_origin = PoseOrigin::parse(&wire.pose_origin)
        .ok_or_else(|| "invalid host metric pose_origin".to_owned())?;
    let value = wire
        .bundle
        .map(|b| {
            MetricPayload::Bundle(SagittalAngles {
                head_forward: b.head_forward,
                head_inclination: b.head_inclination,
                trunk_inclination: b.trunk_inclination,
            })
        })
        .or_else(|| {
            wire.float
                .filter(|f| f.is_finite())
                .map(MetricPayload::Float)
        });
    Ok(MetricValue {
        metric_id: wire.metric_id,
        version: wire.version,
        unit: wire.unit,
        value,
        quality: QualityResult {
            valid: wire.quality.valid,
            reason: wire.quality.reason,
            view_width: wire.quality.view_width,
        },
        landmark_set_used: wire.landmark_set_used,
        pose_origin,
        host_handle: Some(wire.handle),
    })
}

/// Decode a host pose wire map (`name -> {x, y, z, visibility, presence, origin}`) preserving
/// non-finite floats encoded as `"NaN"` / `"Infinity"` / `"-Infinity"` strings.
pub fn parse_metric_pose_json(payload: &str) -> Result<MetricPose, CoreError> {
    let raw: BTreeMap<String, Value> = serde_json::from_str(payload)
        .map_err(|e| CoreError::ContractValidation(format!("Invalid pose JSON: {e}")))?;
    let mut out = BTreeMap::new();
    for (name, v) in raw {
        let obj = v.as_object().ok_or_else(|| {
            CoreError::ContractValidation(format!("pose landmark {name:?} must be an object"))
        })?;
        let get = |key: &str| -> Result<f64, CoreError> {
            crate::tracking::parse_nonfinite_f64(obj.get(key).ok_or_else(|| {
                CoreError::ContractValidation(format!("pose landmark {name:?}.{key} required"))
            })?)
            .map_err(CoreError::ContractValidation)
        };
        let opt = |key: &str| -> Result<Option<f64>, CoreError> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(val) => crate::tracking::parse_nonfinite_f64(val)
                    .map(Some)
                    .map_err(CoreError::ContractValidation),
            }
        };
        let raw_origin = obj.get("origin").and_then(Value::as_str).map(str::to_owned);
        let landmark = Landmark::new(
            get("x")?,
            get("y")?,
            opt("visibility")?,
            opt("presence")?,
            opt("z")?,
            PoseOrigin::Detected,
        );
        out.insert(
            name.clone(),
            MetricLandmark {
                landmark,
                raw_origin,
            },
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoHost;
    impl HostCompute for NoHost {
        fn compute(
            &mut self,
            _defn: &MetricDefinition,
            _ctx: &EvalContext,
            _deps: &[MetricValue],
        ) -> Result<MetricValue, ComputeError> {
            Err(ComputeError::Fatal("host not expected".to_owned()))
        }
    }

    fn lm(x: f64, y: f64) -> MetricLandmark {
        MetricLandmark {
            landmark: Landmark::new(x, y, Some(0.98), Some(0.98), None, PoseOrigin::Detected),
            raw_origin: Some("detected".to_owned()),
        }
    }

    fn sample_pose() -> MetricPose {
        let mut p = MetricPose::new();
        for (n, x, y) in [
            ("nose", 0.50, 0.16),
            ("left_ear", 0.48, 0.18),
            ("right_ear", 0.54, 0.18),
            ("left_shoulder", 0.45, 0.34),
            ("right_shoulder", 0.55, 0.34),
            ("left_hip", 0.46, 0.60),
            ("right_hip", 0.54, 0.60),
            ("left_knee", 0.46, 0.78),
            ("right_knee", 0.54, 0.78),
            ("left_ankle", 0.46, 0.96),
            ("right_ankle", 0.54, 0.96),
        ] {
            p.insert(n.to_owned(), lm(x, y));
        }
        p
    }

    fn opts() -> ExecOptions {
        ExecOptions {
            facing: "right".to_owned(),
            confidence: 0.5,
            pose_origin: None,
            coordinate_system: "image_normalized".to_owned(),
            allow_propagated: false,
            include_intermediates: false,
            preferred_side: None,
        }
    }

    #[test]
    fn builtin_dag_shares_bundle_and_lists_public_metrics() {
        let reg = MetricRegistry::with_builtins();
        assert_eq!(reg.list_metrics(false), BUILTIN_METRIC_IDS);
        let plan = reg
            .resolve_plan(&["head_forward".to_owned(), "trunk_inclination".to_owned()])
            .expect("plan");
        assert_eq!(
            plan.execution_order,
            vec![
                "sagittal_posture_bundle",
                "head_forward",
                "trunk_inclination"
            ]
        );
        assert_eq!(plan.required_intermediates, vec!["sagittal_posture_bundle"]);
        let res = reg
            .execute(&plan, &sample_pose(), 640, 480, &opts(), &mut NoHost)
            .expect("execute");
        assert_eq!(res.results.len(), 2);
        assert_eq!(res.execution_counts["sagittal_posture_bundle"], 1);
        assert!(res.results.iter().all(|r| r.quality.valid));
    }

    #[test]
    fn cycle_unknown_and_duplicate_errors_match_python_messages() {
        let mut reg = MetricRegistry::new();
        let mk = |id: &str, dep: &str| MetricDefinition {
            metric_id: id.to_owned(),
            version: "1.0".to_owned(),
            unit: "u".to_owned(),
            coordinate_system: default_coordinate_system(),
            required_landmark_sets: Vec::new(),
            dependencies: vec![dep.to_owned()],
            intermediate: false,
            description: String::new(),
            validity_policy: MetricValidityPolicy::default(),
        };
        reg.register_host(mk("a", "b"), false).unwrap();
        reg.register_host(mk("b", "c"), false).unwrap();
        reg.register_host(mk("c", "a"), false).unwrap();
        let err = reg.resolve_plan(&["a".to_owned()]).unwrap_err();
        assert_eq!(
            err.message(),
            "Metric dependency cycle detected: a -> b -> c -> a"
        );
        assert_eq!(
            reg.resolve_plan(&["zz".to_owned()]).unwrap_err().message(),
            "Unknown metric or dependency: 'zz'"
        );
        assert!(
            reg.register_host(mk("a", "b"), false)
                .unwrap_err()
                .message()
                .contains("already registered")
        );
    }

    #[test]
    fn propagated_pose_is_excluded_by_explicit_policy() {
        let reg = MetricRegistry::with_builtins();
        let plan = reg.resolve_plan(&["head_forward".to_owned()]).unwrap();
        let mut o = opts();
        o.pose_origin = Some("propagated".to_owned());
        let res = reg
            .execute(&plan, &sample_pose(), 640, 480, &o, &mut NoHost)
            .unwrap();
        assert_eq!(
            res.results[0].quality.reason,
            "propagated_pose_excluded_by_policy"
        );
        assert_eq!(res.execution_counts["head_forward"], 0);
    }

    #[test]
    fn host_metric_value_json_enforces_exact_max_json_bytes_boundary() {
        let prefix =
            r#"{"metric_id":"m","version":"1.0","unit":"u","quality":{"valid":false,"reason":""#;
        let suffix =
            r#"","view_width":null},"landmark_set_used":null,"pose_origin":"detected","handle":0}"#;
        let exact_pad = crate::contracts::MAX_JSON_BYTES - prefix.len() - suffix.len();
        let at_limit = format!("{prefix}{}{suffix}", "a".repeat(exact_pad));
        assert_eq!(at_limit.len(), crate::contracts::MAX_JSON_BYTES);
        assert!(parse_host_metric_value_json(&at_limit).is_ok());

        let over_limit = format!("{prefix}{}{suffix}", "a".repeat(exact_pad + 1));
        assert_eq!(over_limit.len(), crate::contracts::MAX_JSON_BYTES + 1);
        let err = parse_host_metric_value_json(&over_limit).unwrap_err();
        assert!(err.contains("exceeds maximum size"));

        let float_payload = r#"{"metric_id":"custom","version":"1.0","unit":"deg","quality":{"valid":true,"reason":"","view_width":null},"landmark_set_used":null,"pose_origin":"detected","handle":7,"float":12.5}"#;
        let mv = parse_host_metric_value_json(float_payload).unwrap();
        assert_eq!(mv.host_handle, Some(7));
        assert_eq!(mv.value, Some(MetricPayload::Float(12.5)));

        let nan_float_payload = r#"{"metric_id":"custom","version":"1.0","unit":"deg","quality":{"valid":true,"reason":"","view_width":null},"landmark_set_used":null,"pose_origin":"detected","handle":8,"float":null}"#;
        let mv_none = parse_host_metric_value_json(nan_float_payload).unwrap();
        assert_eq!(mv_none.host_handle, Some(8));
        assert_eq!(mv_none.value, None);
    }
}
