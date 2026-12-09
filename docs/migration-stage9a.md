# Stage 9A Migration Notes

This note documents the extraction of generic temporal, calibration, and session pipeline primitives into `MovementCore` prior to Community cutover (**Stage 9B**).

## New Package Mapping

| Community Pre-Cutover Module | MovementCore Stage 9A Equivalent | Notes |
| --- | --- | --- |
| `tango_posture.temporal.Evaluator` | `movement_core.temporal.TemporalEvaluator` (`TemporalConfig`, `TemporalThreshold`, `TemporalEvent`, `TemporalSample`) | Causal exponential smoothing + hysteresis, angle-wrapping support via `wrapped()`, bounded event deque, explicit `reset()` / `close()`. |
| Ad-hoc offline smoothing | `movement_core.temporal.smooth_series_batch` vs `smooth_series_causal` | Separates offline bidirectional (forward-then-backward) filtering from strictly causal live filtering per contiguous valid segment (acausal within segments, subject to finite-segment endpoint and irregular-sampling asymmetry rather than exact time-reversible zero-phase). |
| `tango_posture.calibration.baseline.calibrate` | `movement_core.calibration.estimate_baseline` (`BaselineConfig`, `BaselineEstimate`) | Median + MAD estimation with anchor-unwrapped circular stats for angular metrics; explicit rejection on insufficient coverage or excessive MAD. |
| `tango_posture.calibration.statistics` (`summarize_examples`, `repeat_check`) | `movement_core.calibration.summarize_intervals`, `check_repeatability` | Interval quantiles, continuous reliable duration checks, and four-hold repeatability verification. |
| Inline frame loop / per-session glue | `movement_core.pipelines.AnalysisSession` (`PipelineConfig`, `FrameAnalysisResult`, `TrackAnalysisResult`) | Unifies `PoseProvider` (`process_frame`), external landmarks (`process_observation`), streaming sequences (`process_sequence`), persistent `SessionTracker`, `MetricRegistry`, and per-track `TemporalEvaluator`s without shared mutable globals. |

## Domain Boundary Preserved

- Tango-specific role labels, `.tpc` archive formats, SQLite storage, desktop Qt configuration, and instructional thresholds remain in `TangoPostureOpenCommunity`.
- `display_interpolated` poses are marked `display_only=True` in `AnalysisSession` and feed `raw=None` (`"UNKNOWN"`) to temporal evaluators so display smoothing never contaminates measured deviations.
