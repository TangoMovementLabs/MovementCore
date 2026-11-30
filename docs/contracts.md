# MovementCore Data Contracts & Semantics (`v0.1.0`)

`CONTRACT_VERSION = "1.0"`

## 1. Versioning & Compatibility Policy

- Package version follows Semantic Versioning (`0.1.0`).
- `CONTRACT_VERSION` identifies the structural contract revision (`"1.0"`). Additive optional fields preserve minor compatibility; breaking field or coordinate-semantic changes require a major contract bump.

## 2. Coordinate Systems & Units

`MovementCore` Slice 1 preserves two explicit pixel-space conventions matching downstream consumers:

1. **Normalized image coordinates (`Landmark.x`, `Landmark.y`):**
   - Image-space normalized coordinates in `[0.0, 1.0]` with top-left origin (`+x` camera-right, `+y` camera-down).
   - Values outside `[0.0, 1.0]` or non-finite values fail `reliable()`.
   - `Landmark.z` is optional depth (`float | None = None`), preserved as `None` when absent.
2. **`pixel(p, width, height)`:**
   - Maps normalized `(p.x, p.y)` into y-up pixel coordinates `np.array([p.x * width, -p.y * height], dtype=float)` (`+x` right, `+y` up).
3. **`calculate(ear, shoulder, hip, facing)`:**
   - Operates on 2D vectors `(x, y)` in y-up pixel space.
   - `facing` must be `"right"` (`+1` along `+x`) or any other value treated as `"left"` (`-1`, preserving exact legacy semantics; callers should pass `"left"` or `"right"`).
   - Returns:
     - `head_forward`: dimensionless ratio (`torso_lengths`), projection of `(ear - shoulder)` onto the facing normal divided by torso length `||shoulder - hip||`.
     - `head_inclination`: `degrees`, `atan2(h · n, h · t)` where `t` is the unit hip-to-shoulder vector and `n` is the facing normal.
     - `trunk_inclination`: `degrees`, `atan2(f * t[0], t[1])`.
   - Raises `ValueError("Nonfinite or degenerate geometry")` if inputs are non-finite or `||shoulder - hip|| <= 0`, and `ValueError("Degenerate shoulder-to-ear segment")` if `||ear - shoulder|| <= 0`.
4. **`torso_axis_alignment(pose, width, height, confidence=0.5)`:**
   - Scales normalized midpoints of `(left_shoulder, right_shoulder)` and `(left_hip, right_hip)` by `(width - 1, height - 1)` to match screen-space overlay rendering.
   - Returns `(tilt_degrees, shoulder_midpoint, hip_midpoint)` where `tilt_degrees` is measured from image-up, positive toward camera-right, or `None` if `width <= 1`, `height <= 1`, any of the four torso landmarks fails `reliable(lm, confidence)`, or projected torso length `< 1.0` pixel.
5. **`wrapped(angle)`:**
   - Normalizes `angle` (degrees) into the half-open interval `[-180.0, 180.0)` via `(angle + 180) % 360 - 180`.

## 3. Timebase, Multi-Person & Provenance

- **Timebase:** `FrameObservation.timestamp` is a caller-supplied monotonic timestamp in seconds (`float`), alongside integer frame `width` and `height`.
- **Multi-person frames:** `FrameObservation.poses` is a `list[dict[str, Landmark]]` ordered per frame; `world_poses` and `pose_origins` are parallel optional lists defaulting to empty.
- **Landmark IDs:** Named landmark strings in pose mappings (e.g., `"nose"`, `"left_shoulder"`, `"right_shoulder"`, `"left_hip"`, `"right_hip"`).
- **Confidence & visibility:** `reliable(p, confidence)` requires `p is not None`, finite `x, y, visibility, presence`, `0 <= x <= 1`, `0 <= y <= 1`, `confidence <= visibility <= 1`, and `confidence <= presence <= 1`.
- **Epistemic provenance (`PoseOrigin`):**
  - Observed: `"detected"`, `"crop_detected"`
  - Estimated: `"propagated"`, `"display_interpolated"`
  - `infer_pose_origin()` resolves pose-level provenance with priority `propagated > crop_detected > detected > display_interpolated` (falling back to `"detected"` when empty/absent).

## 4. Non-Claims

Outputs from `MovementCore` are experimental/informational geometric signals only and do not constitute clinical, medical, diagnostic, or artistic quality claims.
