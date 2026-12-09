"""Offline Stage 9A demonstration: calibration baseline + isolated AnalysisSession."""

from __future__ import annotations

from movement_core import (
    AnalysisSession,
    BaselineConfig,
    FrameObservation,
    Landmark,
    MetricExecutionConfig,
    PipelineConfig,
    TemporalConfig,
    TemporalThreshold,
    TrackingConfig,
    estimate_baseline,
)


def _pose(cx: float, head_shift: float) -> dict[str, Landmark]:
    return {
        "left_ear": Landmark(cx + head_shift, 0.18, 0.98, 0.98),
        "right_ear": Landmark(cx + 0.04, 0.18, 0.98, 0.98),
        "left_shoulder": Landmark(cx - 0.04, 0.34, 0.98, 0.98),
        "right_shoulder": Landmark(cx + 0.04, 0.34, 0.98, 0.98),
        "left_hip": Landmark(cx - 0.03, 0.62, 0.98, 0.98),
        "right_hip": Landmark(cx + 0.03, 0.62, 0.98, 0.98),
    }


def main() -> None:
    neutral_samples = [(i * 0.25, 0.0) for i in range(13)]
    baseline = estimate_baseline(
        "head_forward",
        neutral_samples,
        start_timestamp=0.0,
        config=BaselineConfig(window_duration_seconds=3.0, max_mad=0.05),
    )

    cfg = PipelineConfig(
        session_id="demo-session",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",)),
        tracking_config=TrackingConfig(),
        temporal_configs={"head_forward": TemporalConfig(smoothing_seconds=0.05, entry_duration_seconds=0.2)},
        temporal_thresholds={"head_forward": TemporalThreshold(entry=0.20, clear=0.10)},
        temporal_baselines={"head_forward": baseline.baseline},
    )

    frames = [
        FrameObservation(i * 0.2, 640, 480, [_pose(0.45, 0.15 if i >= 2 else -0.04)])
        for i in range(5)
    ]

    with AnalysisSession(cfg) as session:
        for res in session.process_sequence(frames):
            tr = res.tracks[0]
            samp = tr.temporal["head_forward"]
            print(
                f"frame={res.frame_index} track={tr.track_id} "
                f"state={samp.state} smoothed={samp.smoothed:.4f}"
            )
    print(f"recorded_events={len(session.events())}")


if __name__ == "__main__":
    main()
