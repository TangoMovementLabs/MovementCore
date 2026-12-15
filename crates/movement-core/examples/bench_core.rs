#![forbid(unsafe_code)]

//! Pure Rust reproducible workload benchmark for `MC-RUST-001` Section 10.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use movement_core::metrics::MetricRegistry;
use movement_core::{
    CONTRACT_VERSION, CoordinateSystem, ENGINE_BACKEND, ENVELOPE_SCHEMA_VERSION,
    ExternalTrackIdPolicy, IdentityRecord, Landmark, NativePipelineSession, NoPipelineHost,
    ObservationEnvelope, ObservationSource, PersonObservation, PipelineConfig,
    PipelineMetricConfig, PoseOrigin, TemporalConfig, TemporalThreshold, TrackingConfig, VERSION,
};
use serde_json::{Map, json};

fn make_pose(cx: f64, phase: f64) -> BTreeMap<String, Landmark> {
    let head_shift = 0.045 * phase.sin();
    let leg_shift = 0.02 * phase.cos();
    BTreeMap::from([
        (
            "nose".to_owned(),
            Landmark::new(
                cx + head_shift,
                0.16,
                Some(0.98),
                Some(0.98),
                None,
                PoseOrigin::Detected,
            ),
        ),
        (
            "left_ear".to_owned(),
            Landmark::new(
                cx - 0.015 + head_shift,
                0.17,
                Some(0.97),
                Some(0.97),
                None,
                PoseOrigin::Detected,
            ),
        ),
        (
            "right_ear".to_owned(),
            Landmark::new(
                cx + 0.015 + head_shift,
                0.17,
                Some(0.97),
                Some(0.97),
                None,
                PoseOrigin::Detected,
            ),
        ),
        (
            "left_shoulder".to_owned(),
            Landmark::new(
                cx - 0.04,
                0.34,
                Some(0.98),
                Some(0.98),
                None,
                PoseOrigin::Detected,
            ),
        ),
        (
            "right_shoulder".to_owned(),
            Landmark::new(
                cx + 0.04,
                0.34,
                Some(0.98),
                Some(0.98),
                None,
                PoseOrigin::Detected,
            ),
        ),
        (
            "left_hip".to_owned(),
            Landmark::new(
                cx - 0.03,
                0.60,
                Some(0.98),
                Some(0.98),
                None,
                PoseOrigin::Detected,
            ),
        ),
        (
            "right_hip".to_owned(),
            Landmark::new(
                cx + 0.03,
                0.60,
                Some(0.98),
                Some(0.98),
                None,
                PoseOrigin::Detected,
            ),
        ),
        (
            "left_knee".to_owned(),
            Landmark::new(
                cx - 0.03 + leg_shift,
                0.78,
                Some(0.97),
                Some(0.97),
                None,
                PoseOrigin::Detected,
            ),
        ),
        (
            "right_knee".to_owned(),
            Landmark::new(
                cx + 0.03 + leg_shift,
                0.78,
                Some(0.97),
                Some(0.97),
                None,
                PoseOrigin::Detected,
            ),
        ),
        (
            "left_ankle".to_owned(),
            Landmark::new(
                cx - 0.03,
                0.93,
                Some(0.96),
                Some(0.96),
                None,
                PoseOrigin::Detected,
            ),
        ),
        (
            "right_ankle".to_owned(),
            Landmark::new(
                cx + 0.03,
                0.93,
                Some(0.96),
                Some(0.96),
                None,
                PoseOrigin::Detected,
            ),
        ),
    ])
}

fn make_config(session_id: &str) -> PipelineConfig {
    let mut temporal_configs = BTreeMap::new();
    temporal_configs.insert(
        "head_forward".to_owned(),
        TemporalConfig {
            smoothing_seconds: 0.25,
            max_gap_seconds: 0.5,
            entry_duration_seconds: 0.1,
            clear_duration_seconds: 0.1,
            max_events: 100,
        },
    );
    let mut temporal_thresholds = BTreeMap::new();
    temporal_thresholds.insert(
        "head_forward".to_owned(),
        TemporalThreshold {
            entry: 0.03,
            clear: 0.015,
        },
    );
    let mut temporal_baselines = BTreeMap::new();
    temporal_baselines.insert("head_forward".to_owned(), 0.0);

    PipelineConfig {
        session_id: session_id.to_owned(),
        metric_config: PipelineMetricConfig {
            requested_metrics: vec![
                "head_forward".to_owned(),
                "head_inclination".to_owned(),
                "trunk_inclination".to_owned(),
                "torso_axis_tilt".to_owned(),
                "knee_flexion".to_owned(),
            ],
            confidence: 0.5,
            facing: "right".to_owned(),
            allow_propagated: false,
            include_intermediates: false,
        },
        tracking_config: Some(TrackingConfig {
            max_history_frames: Some(512),
            ..TrackingConfig::default()
        }),
        tracking_policy: ExternalTrackIdPolicy::ValidateAndPreserve,
        temporal_configs,
        temporal_thresholds,
        temporal_bounds: BTreeMap::new(),
        temporal_baselines,
        angular_metrics: BTreeSet::from([
            "head_inclination".to_owned(),
            "trunk_inclination".to_owned(),
            "torso_axis_tilt".to_owned(),
            "knee_flexion".to_owned(),
        ]),
        signed_positive_metrics: BTreeSet::from(["head_forward".to_owned()]),
        max_history: 256,
        max_track_evaluators: 16,
        owns_provider: false,
    }
}

fn build_frames(
    session_id: &str,
    fps: f64,
    count: usize,
    two_persons: bool,
    with_cuts: bool,
) -> Vec<ObservationEnvelope> {
    let source = ObservationSource {
        provider: "synthetic_bench".to_owned(),
        model_version: "1.0".to_owned(),
        landmark_schema: "compat_19".to_owned(),
        width: 1280,
        height: 720,
        model_hash: None,
        orientation_degrees: 0,
        mirrored: false,
        pixel_aspect_ratio: 1.0,
    };
    let mut extra_ms: i64 = 0;
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        if with_cuts && idx == 120 {
            extra_ms += 800;
        }
        let ts_ms = ((idx as f64) * 1000.0 / fps).round() as i64 + extra_ms;
        let phase = (idx as f64) * 0.15;
        let x1 = 0.35 + 0.05 * (phase * 0.3).sin();
        let x2 = 0.65 - 0.05 * (phase * 0.3).sin();
        let mut persons = Vec::new();
        persons.push(PersonObservation {
            track_id: None,
            detection_id: None,
            identity: IdentityRecord::default(),
            pose_origin: PoseOrigin::Detected,
            landmarks: make_pose(x1, phase),
            world_landmarks: None,
        });
        if two_persons && !(with_cuts && (160..165).contains(&idx)) {
            persons.push(PersonObservation {
                track_id: None,
                detection_id: None,
                identity: IdentityRecord::default(),
                pose_origin: PoseOrigin::Detected,
                landmarks: make_pose(x2, phase + 1.0),
                world_landmarks: None,
            });
        }
        out.push(ObservationEnvelope {
            schema_version: ENVELOPE_SCHEMA_VERSION.to_owned(),
            session_id: session_id.to_owned(),
            timestamp_ms: ts_ms,
            source: source.clone(),
            coordinate_system: CoordinateSystem::ImageNormalized,
            persons,
            unassigned_detections: Vec::new(),
            calibration_ref: None,
            metadata: Map::new(),
        });
    }
    out
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_workload(
    name: &str,
    fps: f64,
    frames_per_pass: usize,
    passes: usize,
    two_persons: bool,
    with_cuts: bool,
) -> serde_json::Value {
    let frames = build_frames(name, fps, frames_per_pass, two_persons, with_cuts);
    let mut host = NoPipelineHost;

    // Warmup pass
    {
        let mut sess =
            NativePipelineSession::new(make_config(name), MetricRegistry::with_builtins(), &[])
                .expect("valid session");
        for env in &frames {
            let _ = sess
                .process_observation_envelope(env, &[], None, &mut host)
                .expect("warmup frame ok");
        }
        sess.close();
    }

    let mut per_frame_ms = Vec::with_capacity(frames_per_pass * passes);
    let mut total_events = 0usize;
    let t_total_start = Instant::now();
    for _ in 0..passes {
        let mut sess =
            NativePipelineSession::new(make_config(name), MetricRegistry::with_builtins(), &[])
                .expect("valid session");
        for env in &frames {
            let t0 = Instant::now();
            let _ = sess
                .process_observation_envelope(env, &[], None, &mut host)
                .expect("measured frame ok");
            per_frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        total_events = sess.events(None, None).len();
        sess.close();
    }
    let elapsed_s = t_total_start.elapsed().as_secs_f64();

    per_frame_ms.sort_by(f64::total_cmp);
    let total_frames = per_frame_ms.len();
    let mean_ms = per_frame_ms.iter().sum::<f64>() / (total_frames as f64);

    json!({
        "frames": frames_per_pass,
        "passes": passes,
        "total_frames": total_frames,
        "p50_ms": percentile_sorted(&per_frame_ms, 0.50),
        "p95_ms": percentile_sorted(&per_frame_ms, 0.95),
        "p99_ms": percentile_sorted(&per_frame_ms, 0.99),
        "mean_ms": mean_ms,
        "throughput_fps": (total_frames as f64) / elapsed_s,
        "total_events": total_events,
    })
}

fn main() {
    let workloads = json!({
        "solo_15fps_300": run_workload("solo_15fps_300", 15.0, 300, 3, false, false),
        "solo_30fps_300": run_workload("solo_30fps_300", 30.0, 300, 3, false, false),
        "solo_60fps_300": run_workload("solo_60fps_300", 60.0, 300, 3, false, false),
        "couple_30fps_cuts_300": run_workload("couple_30fps_cuts_300", 30.0, 300, 3, true, true),
        "long_30fps_1500": run_workload("long_30fps_1500", 30.0, 1500, 1, false, false),
    });

    let report = json!({
        "label": "rust-direct",
        "backend": ENGINE_BACKEND,
        "version": VERSION,
        "contract_version": CONTRACT_VERSION,
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "workloads": workloads,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("serialize benchmark JSON")
    );
}
