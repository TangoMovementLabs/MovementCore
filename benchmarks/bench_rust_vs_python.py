"""Reproducible Rust-vs-Python benchmark & Section 10 gate runner for MovementCore."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import gc
import hashlib
import json
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from typing import Any


def _get_rss_bytes() -> int | None:
    if sys.platform == "win32":
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
        return None
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        factor = 1 if sys.platform == "darwin" else 1024
        return int(usage.ru_maxrss * factor)
    except (ImportError, OSError):
        return None


def _percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, round((len(sorted_values) - 1) * p)))
    return float(sorted_values[idx])


def _make_pose(cx: float, phase: float) -> dict[str, Any]:
    from movement_core import Landmark

    head_shift = 0.045 * math.sin(phase)
    leg_shift = 0.02 * math.cos(phase)
    return {
        "nose": Landmark(cx + head_shift, 0.16, 0.98, 0.98, origin="detected"),
        "left_ear": Landmark(cx - 0.015 + head_shift, 0.17, 0.97, 0.97, origin="detected"),
        "right_ear": Landmark(cx + 0.015 + head_shift, 0.17, 0.97, 0.97, origin="detected"),
        "left_shoulder": Landmark(cx - 0.04, 0.34, 0.98, 0.98, origin="detected"),
        "right_shoulder": Landmark(cx + 0.04, 0.34, 0.98, 0.98, origin="detected"),
        "left_hip": Landmark(cx - 0.03, 0.60, 0.98, 0.98, origin="detected"),
        "right_hip": Landmark(cx + 0.03, 0.60, 0.98, 0.98, origin="detected"),
        "left_knee": Landmark(cx - 0.03 + leg_shift, 0.78, 0.97, 0.97, origin="detected"),
        "right_knee": Landmark(cx + 0.03 + leg_shift, 0.78, 0.97, 0.97, origin="detected"),
        "left_ankle": Landmark(cx - 0.03, 0.93, 0.96, 0.96, origin="detected"),
        "right_ankle": Landmark(cx + 0.03, 0.93, 0.96, 0.96, origin="detected"),
    }


def _make_config(session_id: str, extra_metric: str | None = None) -> Any:
    from movement_core import (
        MetricExecutionConfig,
        PipelineConfig,
        TemporalConfig,
        TemporalThreshold,
        TrackingConfig,
    )

    metrics = [
        "head_forward",
        "head_inclination",
        "trunk_inclination",
        "torso_axis_tilt",
        "knee_flexion",
    ]
    if extra_metric is not None:
        metrics.append(extra_metric)
    return PipelineConfig(
        session_id=session_id,
        metric_config=MetricExecutionConfig(
            requested_metrics=tuple(metrics),
            confidence=0.5,
            facing="right",
        ),
        tracking_config=TrackingConfig(max_history_frames=512),
        temporal_configs={
            "head_forward": TemporalConfig(
                smoothing_seconds=0.25,
                max_gap_seconds=0.5,
                entry_duration_seconds=0.1,
                clear_duration_seconds=0.1,
                max_events=100,
            )
        },
        temporal_thresholds={"head_forward": TemporalThreshold(entry=0.03, clear=0.015)},
        temporal_baselines={"head_forward": 0.0},
        max_history=256,
        max_track_evaluators=16,
    )


def _build_frames(
    session_id: str,
    fps: float,
    count: int,
    *,
    two_persons: bool,
    with_cuts: bool,
) -> list[Any]:
    from movement_core import ObservationEnvelope, ObservationSource, PersonObservation

    source = ObservationSource(
        provider="synthetic_bench",
        model_version="1.0",
        landmark_schema="compat_19",
        width=1280,
        height=720,
    )
    extra_ms = 0
    frames: list[Any] = []
    for idx in range(count):
        if with_cuts and idx == 120:
            extra_ms += 800
        ts_ms = round(idx * 1000.0 / fps) + extra_ms
        phase = idx * 0.15
        x1 = 0.35 + 0.05 * math.sin(phase * 0.3)
        x2 = 0.65 - 0.05 * math.sin(phase * 0.3)
        persons = [PersonObservation(landmarks=_make_pose(x1, phase))]
        if two_persons and not (with_cuts and 160 <= idx < 165):
            persons.append(PersonObservation(landmarks=_make_pose(x2, phase + 1.0)))
        frames.append(
            ObservationEnvelope(
                session_id=session_id,
                timestamp_ms=ts_ms,
                source=source,
                coordinate_system="image_normalized",
                persons=tuple(persons),
            )
        )
    return frames


def _build_plugin_registry() -> Any:
    from movement_core import (
        MetricDefinition,
        MetricValue,
        QualityResult,
        create_default_registry,
    )

    registry = create_default_registry()

    def _reserve_compute(ctx: Any, deps: Any) -> MetricValue:
        trunk = deps["trunk_inclination"]
        if not trunk.quality.valid or trunk.value is None:
            return MetricValue(
                metric_id="upright_reserve",
                version="1.0",
                unit="degrees",
                value=None,
                quality=QualityResult(False, trunk.quality.reason),
                landmark_set_used=None,
                pose_origin=ctx.pose_origin,
            )
        return MetricValue(
            metric_id="upright_reserve",
            version="1.0",
            unit="degrees",
            value=18.0 - float(trunk.value),
            quality=QualityResult(True),
            landmark_set_used=trunk.landmark_set_used,
            pose_origin=ctx.pose_origin,
        )

    registry.register(
        MetricDefinition(
            metric_id="upright_reserve",
            version="1.0",
            unit="degrees",
            coordinate_system="image_normalized",
            dependencies=("trunk_inclination",),
        ),
        _reserve_compute,
    )
    return registry


def _measure_cold_import_ms(samples: int = 5) -> dict[str, float]:
    timings_ms: list[float] = []
    for _ in range(samples):
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, "-c", "import movement_core"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    ordered = sorted(timings_ms)
    return {
        "samples": float(samples),
        "p50_ms": _percentile(ordered, 0.50),
        "p95_ms": _percentile(ordered, 0.95),
        "mean_ms": statistics.fmean(ordered),
    }


def _run_workload(
    name: str,
    fps: float,
    frames_per_pass: int,
    passes: int,
    *,
    two_persons: bool,
    with_cuts: bool,
    with_plugin: bool = False,
    warmup_passes: int = 2,
    trials: int = 5,
) -> dict[str, Any]:
    from movement_core import AnalysisSession, create_default_registry

    frames = _build_frames(name, fps, frames_per_pass, two_persons=two_persons, with_cuts=with_cuts)
    extra_metric = "upright_reserve" if with_plugin else None

    def _new_session() -> Any:
        reg = _build_plugin_registry() if with_plugin else create_default_registry()
        return AnalysisSession(config=_make_config(name, extra_metric=extra_metric), registry=reg)

    for _ in range(warmup_passes):
        warm = _new_session()
        try:
            for env in frames:
                warm.process_observation(env)
        finally:
            warm.close()

    trial_results: list[dict[str, Any]] = []
    for _ in range(trials):
        per_frame_ms: list[float] = []
        total_events = 0
        gc.collect()
        rss_before = _get_rss_bytes()
        t_total_start = time.perf_counter()
        for _ in range(passes):
            sess = _new_session()
            try:
                for env in frames:
                    t0 = time.perf_counter()
                    sess.process_observation(env)
                    per_frame_ms.append((time.perf_counter() - t0) * 1000.0)
                total_events = len(sess.events())
            finally:
                sess.close()
        elapsed_s = time.perf_counter() - t_total_start
        rss_after = _get_rss_bytes()

        ordered = sorted(per_frame_ms)
        total_frames = len(ordered)
        trial_results.append(
            {
                "frames": frames_per_pass,
                "passes": passes,
                "total_frames": total_frames,
                "p50_ms": _percentile(ordered, 0.50),
                "p95_ms": _percentile(ordered, 0.95),
                "p99_ms": _percentile(ordered, 0.99),
                "mean_ms": statistics.fmean(ordered),
                "throughput_fps": total_frames / elapsed_s,
                "total_events": total_events,
                "rss_before_bytes": rss_before,
                "rss_after_bytes": rss_after,
            }
        )

    trial_p95_ms = [float(t["p95_ms"]) for t in trial_results]
    chosen = sorted(trial_results, key=lambda t: float(t["p95_ms"]))[len(trial_results) // 2]

    tracemalloc.start()
    mem_sess = _new_session()
    try:
        for env in frames:
            mem_sess.process_observation(env)
    finally:
        mem_sess.close()
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        **chosen,
        "trials": trials,
        "trial_p95_ms": trial_p95_ms,
        "peak_python_heap_kib": peak_traced_bytes / 1024.0,
    }


def _run_concurrency_suite() -> dict[str, Any]:
    from movement_core import AnalysisSession

    stream_count = 4
    frames_per_stream = 100

    def _run_one(idx: int) -> list[tuple[int, float | None, str | None]]:
        sid = f"conc-{idx}"
        frames = _build_frames(sid, 30.0, frames_per_stream, two_persons=False, with_cuts=False)
        sess = AnalysisSession(config=_make_config(sid))
        trace: list[tuple[int, float | None, str | None]] = []
        try:
            for env in frames:
                res = sess.process_observation(env)
                hf = res.tracks[0].metrics.results["head_forward"].value
                tid = res.tracks[0].track_id
                trace.append((res.frame_index, None if hf is None else round(hf, 12), tid))
        finally:
            sess.close()
        return trace

    t_serial = time.perf_counter()
    serial_outputs = [_run_one(i) for i in range(stream_count)]
    serial_s = time.perf_counter() - t_serial

    worker_results: dict[str, Any] = {}
    for workers in (1, 2, 4):
        rss_before = _get_rss_bytes()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            par_outputs = list(pool.map(_run_one, range(stream_count)))
        dt = time.perf_counter() - t0
        rss_after = _get_rss_bytes()
        exact_match = par_outputs == serial_outputs
        if not exact_match:
            raise AssertionError(f"Parallel output mismatch at workers={workers}")
        worker_results[str(workers)] = {
            "exact_serial_match": exact_match,
            "wall_ms": dt * 1000.0,
            "total_frames": stream_count * frames_per_stream,
            "throughput_fps": (stream_count * frames_per_stream) / dt,
            "rss_before_bytes": rss_before,
            "rss_after_bytes": rss_after,
        }

    return {
        "streams": stream_count,
        "frames_per_stream": frames_per_stream,
        "serial_wall_ms": serial_s * 1000.0,
        "workers": worker_results,
    }


def _run_cancel_boundary_check() -> dict[str, Any]:
    from movement_core import AnalysisSession

    sid = "cancel-bench"
    frames = _build_frames(sid, 30.0, 200, two_persons=False, with_cuts=False)
    sess = AnalysisSession(config=_make_config(sid))
    processed = 0
    cancelled_seen = False
    try:
        for idx, res in enumerate(sess.process_sequence(frames)):
            processed += 1
            if idx == 49:
                sess.cancel()
            if res.cancelled:
                cancelled_seen = True
                break
    finally:
        sess.close()
    if processed != 51 or not cancelled_seen:
        raise AssertionError(f"Unexpected cancel behavior: processed={processed}, flag={cancelled_seen}")
    return {"processed_frames": processed, "cancelled_at_boundary": cancelled_seen}


def run_benchmark(
    *,
    label: str,
    wheel_path: pathlib.Path | None,
    sdist_path: pathlib.Path | None,
) -> dict[str, Any]:
    import numpy as np

    import movement_core

    cold_import = _measure_cold_import_ms()

    from movement_core import AnalysisSession

    t0 = time.perf_counter()
    for _ in range(25):
        s = AnalysisSession(config=_make_config("warm-create"))
        s.close()
    warm_create_ms = ((time.perf_counter() - t0) * 1000.0) / 25.0

    workloads = {
        "solo_15fps_300": _run_workload(
            "solo_15fps_300", 15.0, 300, 6, two_persons=False, with_cuts=False
        ),
        "solo_30fps_300": _run_workload(
            "solo_30fps_300", 30.0, 300, 6, two_persons=False, with_cuts=False
        ),
        "solo_60fps_300": _run_workload(
            "solo_60fps_300", 60.0, 300, 6, two_persons=False, with_cuts=False
        ),
        "couple_30fps_cuts_300": _run_workload(
            "couple_30fps_cuts_300", 30.0, 300, 6, two_persons=True, with_cuts=True
        ),
        "long_30fps_1500": _run_workload(
            "long_30fps_1500", 30.0, 1500, 2, two_persons=False, with_cuts=False
        ),
        "plugin_overhead_30fps_300": _run_workload(
            "plugin_overhead_30fps_300",
            30.0,
            300,
            6,
            two_persons=False,
            with_cuts=False,
            with_plugin=True,
        ),
    }

    artifacts: dict[str, Any] = {}
    if wheel_path is not None and wheel_path.is_file():
        artifacts["wheel_name"] = wheel_path.name
        artifacts["wheel_bytes"] = wheel_path.stat().st_size
        artifacts["wheel_sha256"] = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    if sdist_path is not None and sdist_path.is_file():
        artifacts["sdist_name"] = sdist_path.name
        artifacts["sdist_bytes"] = sdist_path.stat().st_size
        artifacts["sdist_sha256"] = hashlib.sha256(sdist_path.read_bytes()).hexdigest()

    return {
        "label": label,
        "backend": getattr(movement_core, "engine_backend", "python"),
        "version": movement_core.__version__,
        "contract_version": movement_core.CONTRACT_VERSION,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "artifacts": artifacts,
        "startup": {
            "cold_import": cold_import,
            "warm_session_create_ms": warm_create_ms,
        },
        "workloads": workloads,
        "concurrency": _run_concurrency_suite(),
        "cancel_boundary": _run_cancel_boundary_check(),
    }


def compare_reports(ref_path: pathlib.Path, cand_path: pathlib.Path, max_p95_ratio: float) -> int:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))

    print(
        f"Comparing reference ({ref['label']}, backend={ref['backend']}, v={ref['version']}) "
        f"vs candidate ({cand['label']}, backend={cand['backend']}, v={cand['version']})"
    )
    print(
        f"{'Workload':<26} {'Ref p50':>9} {'Cand p50':>9} {'Ref p95':>9} {'Cand p95':>9} "
        f"{'p95Ratio':>9} {'Speedup':>8} {'Gate':>6}"
    )
    failures = 0
    for name, ref_stats in ref["workloads"].items():
        cand_stats = cand["workloads"][name]
        ref_p50 = float(ref_stats["p50_ms"])
        cand_p50 = float(cand_stats["p50_ms"])
        ref_p95 = float(ref_stats["p95_ms"])
        cand_p95 = float(cand_stats["p95_ms"])
        ratio = cand_p95 / ref_p95 if ref_p95 > 0.0 else float("inf")
        speedup = ref_p95 / cand_p95 if cand_p95 > 0.0 else float("inf")
        passed = ratio <= max_p95_ratio
        if not passed:
            failures += 1
        status = "PASS" if passed else "FAIL"
        print(
            f"{name:<26} {ref_p50:>9.4f} {cand_p50:>9.4f} {ref_p95:>9.4f} {cand_p95:>9.4f} "
            f"{ratio:>8.3f}x {speedup:>7.2f}x {status:>6}"
        )
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark MovementCore Python vs Rust.")
    parser.add_argument("--label", default="rust-bound", help="Run label for JSON output.")
    parser.add_argument("--json-out", type=pathlib.Path, default=None, help="Write JSON report.")
    parser.add_argument("--wheel", type=pathlib.Path, default=None, help="Optional wheel path.")
    parser.add_argument("--sdist", type=pathlib.Path, default=None, help="Optional sdist path.")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("REF_JSON", "CAND_JSON"),
        default=None,
        help="Compare reference vs candidate JSON reports against Section 10 p95 gate.",
    )
    parser.add_argument(
        "--max-p95-ratio",
        type=float,
        default=1.10,
        help="Maximum allowed candidate/reference p95 ratio (default 1.10 = <=10% regression).",
    )
    args = parser.parse_args(argv)

    if args.compare is not None:
        return compare_reports(
            pathlib.Path(args.compare[0]),
            pathlib.Path(args.compare[1]),
            float(args.max_p95_ratio),
        )

    report = run_benchmark(
        label=args.label,
        wheel_path=args.wheel,
        sdist_path=args.sdist,
    )
    payload = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
        print(f"Wrote benchmark report to {args.json_out}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
