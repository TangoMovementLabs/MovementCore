"""Unit and contract tests for Stage 4 optional pose provider and vision interfaces."""

from __future__ import annotations

import ast
import hashlib
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import movement_core
from movement_core import (
    LANDMARK_PROFILE_COMPAT_19,
    LANDMARK_PROFILE_MEDIAPIPE_33,
    MEDIAPIPE_COMPAT_19_INDICES,
    MEDIAPIPE_FULL_33_INDICES,
    MEDIAPIPE_MODEL_MANIFEST,
    AppearanceDescriptor,
    BoundingBox,
    ContractValidationError,
    FrameObservation,
    MediaPipePoseProvider,
    MissingOptionalDependencyError,
    PersonDetection,
    PersonMask,
    PoseProvider,
    PoseProviderConfig,
    create_pose_provider,
    list_pose_providers,
    observation_from_json,
    observation_to_json,
    validate_observation_envelope,
    verify_model_file,
)


def _fake_landmarks(
    offset: float = 0.0, *, count: int = 33, z_value: float | None = None
) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            x=min(0.95, 0.1 + 0.01 * i + offset),
            y=min(0.95, 0.15 + 0.015 * i),
            z=(None if z_value is None and i == 0 else (-0.05 + 0.002 * i if z_value is None else z_value)),
            visibility=0.95,
            presence=0.92,
        )
        for i in range(count)
    ]


def _make_fake_mp(recorder: dict[str, Any]) -> Any:
    class _FakeDelegate:
        CPU = "CPU_ENUM"
        GPU = "GPU_ENUM"

    class _FakeRunningMode:
        VIDEO = "VIDEO_ENUM"
        IMAGE = "IMAGE_ENUM"

    class _FakeImageFormat:
        SRGB = "SRGB_ENUM"

    class _FakeBaseOptions:
        Delegate = _FakeDelegate

        def __init__(self, *, model_asset_path: str, delegate: object) -> None:
            self.model_asset_path = model_asset_path
            self.delegate = delegate

    class _FakeOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeDetector:
        def __init__(self, options: _FakeOptions) -> None:
            self.options = options
            self.calls: list[tuple[str, int | None, np.ndarray[Any, Any]]] = []
            self.closed_count = 0

        def detect_for_video(self, image: Any, ms: int) -> Any:
            self.calls.append(("VIDEO", ms, np.array(image.data, copy=True)))
            return SimpleNamespace(
                pose_landmarks=[_fake_landmarks(0.0), _fake_landmarks(0.25)],
                pose_world_landmarks=[_fake_landmarks(0.05), _fake_landmarks(0.30)],
            )

        def detect(self, image: Any) -> Any:
            self.calls.append(("IMAGE", None, np.array(image.data, copy=True)))
            return SimpleNamespace(
                pose_landmarks=[_fake_landmarks(0.02)],
                pose_world_landmarks=[],
            )

        def close(self) -> None:
            self.closed_count += 1

    class _FakeLandmarkerFactory:
        @staticmethod
        def create_from_options(options: _FakeOptions) -> _FakeDetector:
            det = _FakeDetector(options)
            recorder.setdefault("detectors", []).append(det)
            return det

    class _FakeImage:
        def __init__(self, *, image_format: object, data: np.ndarray[Any, Any]) -> None:
            self.image_format = image_format
            self.data = data

    return SimpleNamespace(
        ImageFormat=_FakeImageFormat,
        Image=_FakeImage,
        tasks=SimpleNamespace(
            BaseOptions=_FakeBaseOptions,
            vision=SimpleNamespace(
                RunningMode=_FakeRunningMode,
                PoseLandmarkerOptions=_FakeOptions,
                PoseLandmarker=_FakeLandmarkerFactory,
            ),
        ),
    )


def test_base_install_isolation_and_ast_no_top_level_vision_imports() -> None:
    forbidden = {"PySide6", "cv2", "mediapipe", "tango_posture", "torch", "pydantic"}
    assert forbidden.isdisjoint(sys.modules.keys())

    src_root = Path(movement_core.__file__).resolve().parent
    for py_path in src_root.rglob("*.py"):
        tree = ast.parse(py_path.read_text("utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, (py_path, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
                assert node.module.split(".")[0] not in forbidden, (py_path, node.module)


def test_missing_mediapipe_extra_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file = tmp_path / "dummy.task"
    payload = b"test model bytes"
    model_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    real_import = movement_core.pose.mediapipe.importlib.import_module

    def _fail_mediapipe(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "mediapipe":
            raise ImportError("No module named 'mediapipe'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(movement_core.pose.mediapipe.importlib, "import_module", _fail_mediapipe)
    cfg = PoseProviderConfig(model_path=model_file, expected_sha256=digest)
    with pytest.raises(MissingOptionalDependencyError, match=r"movement-core\[mediapipe\]"):
        create_pose_provider(cfg)


def test_model_manifest_and_verify_model_file(tmp_path: Path) -> None:
    assert set(MEDIAPIPE_MODEL_MANIFEST) == {"lite", "full", "heavy"}
    assert set(MEDIAPIPE_COMPAT_19_INDICES) == set(LANDMARK_PROFILE_COMPAT_19)
    assert list(MEDIAPIPE_FULL_33_INDICES) == list(LANDMARK_PROFILE_MEDIAPIPE_33)
    assert list_pose_providers() == ("mediapipe",)

    good = tmp_path / "model.task"
    data = b"offline model payload"
    good.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()

    assert verify_model_file(good, expected_sha256=expected.upper()) == expected
    with pytest.raises(ValueError, match="not found"):
        verify_model_file(tmp_path / "missing.task", variant="lite")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_model_file(good, variant="lite")
    with pytest.raises(ValueError, match="64-character hexadecimal"):
        verify_model_file(good, expected_sha256="not-a-sha")
    with pytest.raises(ValueError, match="Either expected_sha256 or variant"):
        verify_model_file(good)


def test_config_validation_and_factory_errors() -> None:
    with pytest.raises(ValueError, match="provider"):
        PoseProviderConfig(provider="   ")
    with pytest.raises(TypeError, match="verify_checksum"):
        PoseProviderConfig(verify_checksum="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_poses"):
        PoseProviderConfig(num_poses=0)
    with pytest.raises(ValueError, match="running_mode"):
        PoseProviderConfig(running_mode="LIVE")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_pose_detection_confidence"):
        PoseProviderConfig(min_pose_detection_confidence=1.5)
    with pytest.raises(ValueError, match="Unsupported pose provider"):
        create_pose_provider(PoseProviderConfig(provider="unknown"))


def test_mediapipe_provider_inference_bgr_timestamps_envelopes_and_lifecycle(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "pose_landmarker_lite.task"
    payload = b"mock-lite-weights"
    model_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    rec: dict[str, Any] = {}
    fake_mp = _make_fake_mp(rec)
    cfg = PoseProviderConfig(
        model_path=model_file,
        variant="lite",
        expected_sha256=digest,
        min_pose_detection_confidence=0.6,
    )
    provider = MediaPipePoseProvider(cfg, _mp_module=fake_mp)
    assert isinstance(provider, PoseProvider)
    assert provider.model_hash == digest
    assert provider.capabilities.provider == "mediapipe"
    assert provider.capabilities.landmark_schema == "compat_19"
    assert provider.capabilities.coordinate_systems == ("image_normalized",)
    assert provider.capabilities.supports_world_landmarks is True
    assert provider.capabilities.supports_multi_person is True

    det = rec["detectors"][0]
    assert det.options.kwargs["base_options"].delegate == "CPU_ENUM"
    assert det.options.kwargs["running_mode"] == "VIDEO_ENUM"
    assert det.options.kwargs["num_poses"] == 2
    assert det.options.kwargs["min_pose_detection_confidence"] == 0.6

    # BGR input [10, 20, 30] -> converted via pure NumPy to RGB [30, 20, 10]
    bgr = np.zeros((48, 64, 3), dtype=np.uint8)
    bgr[:, :] = [10, 20, 30]

    with provider:
        obs0 = provider.estimate(bgr, 0.0)
        assert isinstance(obs0, FrameObservation)
        assert obs0.width == 64 and obs0.height == 48
        assert len(obs0.poses) == 2
        assert len(obs0.world_poses) == 2
        assert obs0.world_poses[0]["nose"].z is None
        assert set(obs0.poses[0]) == set(LANDMARK_PROFILE_COMPAT_19)
        assert obs0.pose_origin_at(0) == "detected"
        assert det.calls[0][1] == 0
        assert tuple(det.calls[0][2][0, 0]) == (30, 20, 10)

        # Duplicate timestamp bumps monotonically to +1 ms
        provider.estimate(bgr, 0.0)
        assert det.calls[1][1] == 1

        # Envelope output validates cleanly, preserves source/model_hash & null world depth
        env = provider.estimate_envelope(bgr, 0.05, session_id="stage4-sess")
        validate_observation_envelope(env)
        assert env.source.model_hash == digest
        assert env.source.landmark_schema == "compat_19"
        assert len(env.persons) == 2
        assert env.persons[0].world_landmarks is not None
        assert env.persons[0].world_landmarks["nose"].z is None
        assert all(p.track_id is None and p.identity.visually_verified is False for p in env.persons)
        assert observation_from_json(observation_to_json(env)) == env

        # Unsupported coordinate_system fails before detector invocation or timestamp mutation
        calls_before = len(det.calls)
        last_ms_before = provider.last_ms
        with pytest.raises(ContractValidationError, match="image_normalized"):
            provider.estimate_envelope(
                bgr, 0.10, session_id="stage4-sess", coordinate_system="world_person_local"
            )
        assert len(det.calls) == calls_before
        assert provider.last_ms == last_ms_before

        # Input guards
        with pytest.raises(ValueError, match="timestamp"):
            provider.estimate(bgr, -0.1)
        with pytest.raises(ValueError, match="timestamp"):
            provider.estimate(bgr, math.nan)
        with pytest.raises(ValueError, match="uint8"):
            provider.estimate(bgr.astype(np.float32), 0.1)
        with pytest.raises(ValueError, match="HxWx3"):
            provider.estimate(np.zeros((32, 32), dtype=np.uint8), 0.1)

    assert provider.closed is True
    assert det.closed_count == 1
    provider.close()  # idempotent
    assert det.closed_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        provider.estimate(bgr, 0.2)


def test_mediapipe_provider_33pt_rgb_image_mode_and_concurrent_sessions(tmp_path: Path) -> None:
    model_file = tmp_path / "full.task"
    model_file.write_bytes(b"weights")

    rec: dict[str, Any] = {}
    cfg = PoseProviderConfig(
        model_path=model_file,
        variant="full",
        verify_checksum=False,
        running_mode="IMAGE",
        delegate="GPU",
        landmark_profile="mediapipe_33",
        color_format="rgb",
        num_poses=1,
    )

    def _run(session_idx: int) -> tuple[str | None, int, tuple[int, int, int]]:
        fake_mp = _make_fake_mp(rec)
        rgb = np.zeros((32, 40, 3), dtype=np.uint8)
        rgb[:, :] = [11 + session_idx, 22, 33]
        with MediaPipePoseProvider(cfg, _mp_module=fake_mp) as prov:
            assert prov.capabilities.supports_multi_person is False
            obs = prov.estimate(rgb, 0.5)
            assert set(obs.poses[0]) == set(LANDMARK_PROFILE_MEDIAPIPE_33)
            return prov.model_hash, len(obs.poses), tuple(int(v) for v in rgb[0, 0])

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_run, [0, 1]))
    assert results == [(None, 1, (11, 22, 33)), (None, 1, (12, 22, 33))]


def test_vision_contracts_and_validation() -> None:
    box = BoundingBox(0.1, 0.2, 0.6, 0.9)
    with pytest.raises(FrozenInstanceError):
        box.x_min = 0.2  # type: ignore[misc]
    with pytest.raises(ValueError, match="x_min <= x_max"):
        BoundingBox(0.8, 0.2, 0.6, 0.9)
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        BoundingBox(-0.1, 0.2, 0.6, 0.9)

    det = PersonDetection("det-0", box, 0.91)
    mask = PersonMask("det-0", np.ones((8, 8), dtype=np.uint8), 0.88)
    desc = AppearanceDescriptor("det-0", np.array([0.2, 0.8], dtype=np.float32), 0.85, "torso_hist")
    assert det.label == "person"
    assert mask.mask.shape == (8, 8)
    assert desc.method == "torso_hist"

    with pytest.raises(ValueError, match="2D"):
        PersonMask("det-0", np.ones((8,), dtype=np.uint8), 0.8)
    with pytest.raises(ValueError, match="finite"):
        AppearanceDescriptor("det-0", np.array([math.nan, 0.1]), 0.8, "torso_hist")
