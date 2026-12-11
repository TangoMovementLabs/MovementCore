"""Stage R1 Rust native extension smoke and no-fallback boundary tests."""

from __future__ import annotations

import builtins
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import movement_core
from movement_core import Landmark, NativeLandmark, engine_backend, native_version, pixel, wrapped
from movement_core._backend import load_native


def test_native_extension_loaded_and_reports_rust_backend() -> None:
    native = load_native()
    assert engine_backend == "rust"
    assert native.ENGINE_BACKEND == "rust"
    assert native_version == movement_core.__version__
    assert native.CONTRACT_VERSION == movement_core.CONTRACT_VERSION
    assert native.backend_info() == ("rust", movement_core.__version__, "1.0")

    native_file = Path(str(native.__file__)).resolve()
    assert native_file.suffix.lower() in {".pyd", ".so", ".dylib"}


def test_native_landmark_and_geometry_smoke_match_facade() -> None:
    nlm = NativeLandmark(0.25, 0.75, visibility=0.95, presence=0.92, z=-0.05, origin="crop_detected")
    assert nlm.x == 0.25
    assert nlm.y == 0.75
    assert nlm.origin == "crop_detected"
    assert nlm.pixel_xy(640, 480) == (160.0, -360.0)

    lm = Landmark(0.25, 0.75, 0.95, 0.92, -0.05, origin="crop_detected")
    px = pixel(lm, 640, 480)
    assert tuple(px.tolist()) == nlm.pixel_xy(640, 480)
    assert wrapped(359.0) == -1.0
    assert wrapped(-180.0) == -180.0
    assert wrapped(180.0) == -180.0

    # Exact parity with Python `(a + 180) % 360 - 180` at IEEE-754 rounding boundary.
    below_neg_180 = math.nextafter(-180.0, -math.inf)
    assert wrapped(below_neg_180) == (below_neg_180 + 180) % 360 - 180

    # Exact integer modulo parity beyond 2^53 and i64::MAX (built-in int and NumPy integer scalars).
    for int_angle in (
        2**53 + 1,
        2**100 + 7,
        -(2**100) - 7,
        np.int64(2**53 + 1),
        np.uint64(2**63 + 1),
    ):
        actual = wrapped(int_angle)  # type: ignore[arg-type]
        expected = (int(int_angle) + 180) % 360 - 180
        assert actual == expected
        assert isinstance(actual, int)

    # Exact parity with Python int-to-float scaling for dimensions beyond i64::MAX.
    large_px = pixel(Landmark(0.25, 0.75), 2**63, 480)
    assert large_px.tolist() == [0.25 * (2**63), -0.75 * 480]


def test_missing_native_extension_raises_actionable_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _fail_native_import(
        name: str,
        globals_: dict[str, Any] | None = None,
        locals_: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name == "movement_core" and "_native" in fromlist:
            raise ImportError("simulated missing _native binary")
        if name == "movement_core._native":
            raise ImportError("simulated missing _native binary")
        return real_import(name, globals_, locals_, fromlist, level)

    monkeypatch.delitem(sys.modules, "movement_core._native", raising=False)
    monkeypatch.setattr(builtins, "__import__", _fail_native_import)

    with pytest.raises(ImportError, match="movement_core._native"):
        load_native()
