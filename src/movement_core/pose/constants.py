"""MediaPipe landmark topology mappings and pinned Apache-2.0 model checksums."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal

from movement_core.contracts import LANDMARK_PROFILE_MEDIAPIPE_33

ModelVariant = Literal["lite", "full", "heavy"]

VALID_MODEL_VARIANTS: frozenset[str] = frozenset({"lite", "full", "heavy"})

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

MEDIAPIPE_COMPAT_19_INDICES: dict[str, int] = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

MEDIAPIPE_FULL_33_INDICES: dict[str, int] = {
    name: idx for idx, name in enumerate(LANDMARK_PROFILE_MEDIAPIPE_33)
}

COMPAT_19_SKELETON_CONNECTIONS: tuple[tuple[str, str], ...] = tuple(
    (f"{side}_{a}", b if b == "nose" else f"{side}_{b}")
    for side in ("left", "right")
    for a, b in (
        ("ear", "nose"),
        ("ear", "shoulder"),
        ("shoulder", "hip"),
        ("shoulder", "elbow"),
        ("elbow", "wrist"),
        ("hip", "knee"),
        ("knee", "ankle"),
    )
)

MEDIAPIPE_MODEL_MANIFEST: dict[ModelVariant, dict[str, str]] = {
    "lite": {
        "filename": "pose_landmarker_lite.task",
        "version": "pose_landmarker_lite/float16/1",
        "sha256": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
        "weights_license": "Apache-2.0",
    },
    "full": {
        "filename": "pose_landmarker_full.task",
        "version": "pose_landmarker_full/float16/1",
        "sha256": "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
        "weights_license": "Apache-2.0",
    },
    "heavy": {
        "filename": "pose_landmarker_heavy.task",
        "version": "pose_landmarker_heavy/float16/1",
        "sha256": "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
        "weights_license": "Apache-2.0",
    },
}


def verify_model_file(
    model_path: str | Path,
    *,
    expected_sha256: str | None = None,
    variant: ModelVariant | None = None,
) -> str:
    """Verify a local model artifact offline against its expected SHA-256 digest."""
    path = Path(model_path)
    if not path.is_file():
        raise ValueError(f"Model file not found: {path}")

    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not _SHA256_RE.fullmatch(expected_sha256):
            raise ValueError("expected_sha256 must be a 64-character hexadecimal SHA-256 string")
        expected = expected_sha256.lower()
    elif variant is not None:
        if variant not in MEDIAPIPE_MODEL_MANIFEST:
            raise ValueError(f"Unsupported model variant: {variant!r}")
        expected = MEDIAPIPE_MODEL_MANIFEST[variant]["sha256"].lower()
    else:
        raise ValueError("Either expected_sha256 or variant must be supplied to verify_model_file")

    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest().lower()
    if digest != expected:
        raise ValueError(
            f"Model checksum mismatch for {path.name}: expected {expected}, got {digest}"
        )
    return digest
