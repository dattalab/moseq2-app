"""The smoothed trajectory: heading and centroid, one warp of each frame's crop to it, and the scalars from it.

Much of the raw frame-to-frame motion of the centroid and the axis is measurement jitter, so both
tracks smooth the trajectory before anything is written, with no setting.

``smooth_heading``: a circular Gaussian (sigma ``HEADING_SIGMA_FRAMES``, 1.2 frames) over the HMM's
heading within each run of consecutive found frames, each frame weighted ``HEADING_WEIGHT_FLOOR +
A`` (0.15 plus the anisotropy ``(1 - e^2) / (1 + e^2)``), so a round frame, whose heading is least
certain, is smoothed about seven times harder than an elongated one; under 0.65 degrees of lag on an
elongated turn. A run of one frame keeps its heading.

``smooth_centroid``: a constant-velocity Kalman filter (process noise ``CENTROID_PROCESS_NOISE``, 5
mm², measurement noise ``CENTROID_MEASUREMENT_NOISE``, 10 mm²) with a Rauch-Tung-Striebel backward
pass, on the centroid in mm; a frame without the animal is a prediction step; under 0.25 mm of lag.
Frames before the first found one take its state.

``warp_crops``: one masked bicubic warp per frame takes the crop, cut around the raw centroid at
angle ``crop_angle`` (0 for an unrotated crop), to the smoothed centroid and heading, so the head
points along ``+x``. The mask is warped bilinearly and re-thresholded at 0.5; heights outside it are
0 and inside it are clipped to ``[0, max_height_mm]``. A frame whose smoothed pose is within 1e-4
radians and 1e-3 pixels of its crop's is copied unchanged. Bicubic interpolation can overshoot by
1-2 mm at a sharp edge inside the body.

``warp_outlines``: the same warp for the soft outline (``crop.outline_weight``): the outline heights,
with no mask, bicubically and clipped to ``[0, max_height_mm]``, the weight bilinearly and clipped to
``[0, 1]``, and the mask as above, each returned on its own: the frame written is heights times weight,
and a frame's mean height is measured on the unweighted heights inside the mask (``crop_area_height``),
where the weight would pull the edge's pixels down. ``quantize`` turns either result into the uint8
frames written out.

``trajectory_scalars``: the 17 per-frame scalars every downstream step reads, from the smoothed
trajectory, in the conventions moseq2 has always written: centroids in camera pixels relative to the
arena's bounding box and in mm from the optical axis; ``angle`` the smoothed heading counterclockwise
with ``y`` up, unwrapped over found frames; per-frame velocities with the first frame's 0.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from moseq2_extract.depth.types import Intrinsics

__all__ = ["CENTROID_MEASUREMENT_NOISE", "CENTROID_PROCESS_NOISE", "HEADING_SIGMA_FRAMES", "HEADING_WEIGHT_FLOOR",
           "SCALAR_NAMES", "crop_area_height", "quantize", "smooth_centroid", "smooth_heading", "trajectory_scalars",
           "warp_crop", "warp_crops", "warp_outline", "warp_outlines"]

HEADING_SIGMA_FRAMES = 1.2
HEADING_WEIGHT_FLOOR = 0.15
#: The Kalman filter's process and measurement noise variances, in mm².
CENTROID_PROCESS_NOISE = 5.0
CENTROID_MEASUREMENT_NOISE = 10.0
#: The Kalman filter's initial state variance, in mm² and (mm per frame)².
_INITIAL_VARIANCE = 100.0
#: Below these the warp is the identity and the crop is copied.
_IDENTITY_RAD = 1e-4
_IDENTITY_PX = 1e-3
#: A depth used for the pixel scalars where the animal's own is missing or implausible, in mm.
_FALLBACK_DEPTH_MM = 650.0

#: The 17 scalars, in the order moseq2 writes them.
SCALAR_NAMES = ("centroid_x_px", "centroid_y_px", "velocity_2d_px", "velocity_3d_px", "width_px", "length_px",
                "area_px", "centroid_x_mm", "centroid_y_mm", "velocity_2d_mm", "velocity_3d_mm", "width_mm",
                "length_mm", "area_mm", "height_ave_mm", "angle", "velocity_theta")


def _wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def smooth_heading(heading_rad: np.ndarray, elongation: np.ndarray, found: np.ndarray) -> np.ndarray:
    """float64 smoothed heading in radians; see the module docstring.

    ``heading_rad``: the HMM's heading, with the crop angle filled in where the HMM gave none.
    ``elongation``: ``width / length``. ``found``: bool, frames with the animal. Frames that are not
    found, or whose heading is NaN, keep their value.
    """
    out = np.array(heading_rad, dtype=np.float64, copy=True)
    if out.size == 0:
        return out
    ok = np.asarray(found, dtype=bool) & np.isfinite(heading_rad)
    frames = np.nonzero(ok)[0]
    if frames.size == 0:
        return out
    e = np.where(np.isfinite(elongation), np.clip(elongation, 0.0, 1.0), 1.0)
    weight = HEADING_WEIGHT_FLOOR + np.clip((1.0 - e * e) / (1.0 + e * e), 0.0, 1.0)
    for run in np.split(frames, np.where(np.diff(frames) > 1)[0] + 1):
        if len(run) < 2:
            continue
        w = weight[run]
        c = gaussian_filter1d(w * np.cos(heading_rad[run]), sigma=HEADING_SIGMA_FRAMES, mode="nearest")
        s = gaussian_filter1d(w * np.sin(heading_rad[run]), sigma=HEADING_SIGMA_FRAMES, mode="nearest")
        out[run] = np.arctan2(s, c)
    return out


def smooth_centroid(x_mm: np.ndarray, y_mm: np.ndarray, found: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float64 ``(x, y)``: the centroid smoothed by the Kalman filter and RTS pass; see the module docstring.

    A frame is observed when it is found and both coordinates are finite. With no observed frame,
    both are all NaN.
    """
    xs = np.asarray(x_mm, dtype=np.float64)
    ys = np.asarray(y_mm, dtype=np.float64)
    n = len(xs)
    observed = np.asarray(found, dtype=bool) & np.isfinite(xs) & np.isfinite(ys)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    if not np.any(observed):
        return np.full(n, np.nan), np.full(n, np.nan)
    q, r = CENTROID_PROCESS_NOISE, CENTROID_MEASUREMENT_NOISE
    obs_ok = observed.tolist()
    ox, oy = xs.tolist(), ys.tolist()

    # Filtered and predicted states (position, velocity) per coordinate, and the covariances they share.
    fx0, fx1, fy0, fy1 = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    px0, px1, py0, py1 = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    f00, f01, f10, f11 = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    p00, p01, p10, p11 = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n

    first = obs_ok.index(True)
    for t in range(first + 1):
        fx0[t], fy0[t] = ox[first], oy[first]
        f00[t], f11[t] = _INITIAL_VARIANCE, _INITIAL_VARIANCE
        if t < first:
            px0[t], py0[t] = ox[first], oy[first]
            p00[t], p11[t] = _INITIAL_VARIANCE, _INITIAL_VARIANCE

    for t in range(max(first, 1), n):
        a, b, c, d = f00[t - 1], f01[t - 1], f10[t - 1], f11[t - 1]
        u, v = a + c, b + d
        pp00, pp01, pp10, pp11 = u + v + q, v, c + d, d + q
        xp0, xp1 = fx0[t - 1] + fx1[t - 1], fx1[t - 1]
        yp0, yp1 = fy0[t - 1] + fy1[t - 1], fy1[t - 1]
        px0[t], px1[t], py0[t], py1[t] = xp0, xp1, yp0, yp1
        p00[t], p01[t], p10[t], p11[t] = pp00, pp01, pp10, pp11
        if obs_ok[t]:
            inv_s = 1.0 / (pp00 + r)
            k0, k1 = pp00 * inv_s, pp10 * inv_s
            ex, ey = ox[t] - xp0, oy[t] - yp0
            fx0[t], fx1[t] = xp0 + k0 * ex, xp1 + k1 * ex
            fy0[t], fy1[t] = yp0 + k0 * ey, yp1 + k1 * ey
            g = 1.0 - k0
            f00[t], f01[t] = g * pp00, g * pp01
            f10[t], f11[t] = pp10 - k1 * pp00, pp11 - k1 * pp01
        else:
            fx0[t], fx1[t], fy0[t], fy1[t] = xp0, xp1, yp0, yp1
            f00[t], f01[t], f10[t], f11[t] = pp00, pp01, pp10, pp11

    sx0, sx1, sy0, sy1 = fx0[:], fx1[:], fy0[:], fy1[:]
    for t in range(n - 2, -1, -1):
        a, b, c, d = p00[t + 1], p01[t + 1], p10[t + 1], p11[t + 1]
        det = a * d - b * c
        i00, i01, i10, i11 = d / det, -b / det, -c / det, a / det
        m00, m01 = f00[t] + f01[t], f01[t]
        m10, m11 = f10[t] + f11[t], f11[t]
        c00, c01 = m00 * i00 + m01 * i10, m00 * i01 + m01 * i11
        c10, c11 = m10 * i00 + m11 * i10, m10 * i01 + m11 * i11
        dx0, dx1 = sx0[t + 1] - px0[t + 1], sx1[t + 1] - px1[t + 1]
        dy0, dy1 = sy0[t + 1] - py0[t + 1], sy1[t + 1] - py1[t + 1]
        sx0[t], sx1[t] = fx0[t] + c00 * dx0 + c01 * dx1, fx1[t] + c10 * dx0 + c11 * dx1
        sy0[t], sy1[t] = fy0[t] + c00 * dy0 + c01 * dy1, fy1[t] + c10 * dy0 + c11 * dy1
    return np.array(sx0, dtype=np.float64), np.array(sy0, dtype=np.float64)


def _to_crop(width: int, crop_angle_rad: float, heading_rad: float, dx_px: float, dy_px: float) -> np.ndarray | None:
    """The inverse map from the smoothed pose to the crop, or None where the warp is the identity or undefined."""
    turn = float(_wrap(heading_rad - crop_angle_rad))
    if not (math.isfinite(turn) and math.isfinite(dx_px) and math.isfinite(dy_px)):
        return None
    if abs(turn) < _IDENTITY_RAD and abs(dx_px) < _IDENTITY_PX and abs(dy_px) < _IDENTITY_PX:
        return None
    center = (width - 1) * 0.5
    ca, sa = math.cos(turn), math.sin(turn)
    cr, sr = math.cos(float(crop_angle_rad)), math.sin(float(crop_angle_rad))
    tx = cr * dx_px + sr * dy_px
    ty = -sr * dx_px + cr * dy_px
    return np.array([[ca, -sa, center + tx - (ca * center - sa * center)],
                     [sa, ca, center + ty - (sa * center + ca * center)]], dtype=np.float32)


def _warp(image: np.ndarray, to_crop: np.ndarray, interpolation: int) -> np.ndarray:
    height, width = image.shape
    return cv2.warpAffine(np.asarray(image, dtype=np.float32), to_crop, (width, height),
                          flags=interpolation | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


def warp_crop(frame: np.ndarray, mask: np.ndarray, crop_angle_rad: float, heading_rad: float, dx_px: float,
              dy_px: float, max_height_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """One frame's crop, float32, and its mask, bool, at the smoothed pose; see the module docstring.

    ``crop_angle_rad``: the angle the crop was cut at. ``heading_rad``: the smoothed heading.
    ``dx_px``, ``dy_px``: the smoothed centroid minus the one the crop was cut around, in crop pixels
    along the image's ``x`` and ``y``.
    """
    to_crop = _to_crop(frame.shape[1], crop_angle_rad, heading_rad, dx_px, dy_px)
    if to_crop is None:
        return np.asarray(frame, dtype=np.float32), np.asarray(mask, dtype=bool)
    heights = _warp(frame, to_crop, cv2.INTER_CUBIC)
    warped_mask = _warp(mask, to_crop, cv2.INTER_LINEAR) >= 0.5
    return np.where(warped_mask, np.clip(heights, 0.0, max_height_mm), 0.0).astype(np.float32), warped_mask


def warp_outline(heights: np.ndarray, mask: np.ndarray, weight: np.ndarray, crop_angle_rad: float, heading_rad: float,
                 dx_px: float, dy_px: float, max_height_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(heights, weight, mask)`` at the smoothed pose for the soft outline: float32, float32 and bool (module
    docstring); the arguments as ``warp_crop``'s, with the outline ``heights`` and the soft outline's ``weight``."""
    to_crop = _to_crop(heights.shape[1], crop_angle_rad, heading_rad, dx_px, dy_px)
    if to_crop is None:
        warped, warped_weight, warped_mask = heights, weight, np.asarray(mask, dtype=bool)
    else:
        warped = _warp(heights, to_crop, cv2.INTER_CUBIC)
        warped_weight = _warp(weight, to_crop, cv2.INTER_LINEAR)
        warped_mask = _warp(mask, to_crop, cv2.INTER_LINEAR) >= 0.5
    return (np.clip(np.asarray(warped, dtype=np.float32), 0.0, max_height_mm),
            np.clip(np.asarray(warped_weight, dtype=np.float32), 0.0, 1.0), warped_mask)


def warp_crops(frames: np.ndarray, masks: np.ndarray, found: np.ndarray, crop_angle_rad: np.ndarray,
               heading_rad: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray, x_smoothed_mm: np.ndarray,
               y_smoothed_mm: np.ndarray, pixel_size_mm: float, max_height_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """``warp_crop`` over a slab of frames: float32 ``(n, C, C)`` crops and bool masks, zero where not found.

    ``x_mm``, ``y_mm``: the centroids the crops were cut around; ``x_smoothed_mm``, ``y_smoothed_mm``:
    the smoothed ones; ``pixel_size_mm``: the crop's pixel.
    """
    out_frames = np.zeros(frames.shape, dtype=np.float32)
    out_masks = np.zeros(masks.shape, dtype=bool)
    pixel = float(pixel_size_mm)
    for i in range(len(frames)):
        if not found[i]:
            continue
        dx = float(x_smoothed_mm[i] - x_mm[i]) / pixel
        dy = float(y_smoothed_mm[i] - y_mm[i]) / pixel
        out_frames[i], out_masks[i] = warp_crop(frames[i], masks[i], float(crop_angle_rad[i]), float(heading_rad[i]),
                                                dx, dy, max_height_mm)
    return out_frames, out_masks


def warp_outlines(heights: np.ndarray, masks: np.ndarray, weights: np.ndarray, found: np.ndarray,
                  crop_angle_rad: np.ndarray, heading_rad: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray,
                  x_smoothed_mm: np.ndarray, y_smoothed_mm: np.ndarray, pixel_size_mm: float,
                  max_height_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``warp_outline`` over a slab of frames: float32 heights, float32 weights and bool masks, zero where not found;
    the arguments as ``warp_crops``'s, with the soft outline's ``weights``."""
    out_heights = np.zeros(heights.shape, dtype=np.float32)
    out_weights = np.zeros(heights.shape, dtype=np.float32)
    out_masks = np.zeros(masks.shape, dtype=bool)
    pixel = float(pixel_size_mm)
    for i in range(len(heights)):
        if not found[i]:
            continue
        dx = float(x_smoothed_mm[i] - x_mm[i]) / pixel
        dy = float(y_smoothed_mm[i] - y_mm[i]) / pixel
        out_heights[i], out_weights[i], out_masks[i] = warp_outline(
            heights[i], masks[i], weights[i], float(crop_angle_rad[i]), float(heading_rad[i]), dx, dy, max_height_mm)
    return out_heights, out_weights, out_masks


def quantize(frames: np.ndarray, masks: np.ndarray | None = None) -> np.ndarray:
    """uint8 frames: heights rounded to whole mm, inside the mask (0 outside), or everywhere with no mask."""
    rounded = np.rint(np.clip(frames, 0.0, 255.0))
    return (rounded if masks is None else np.where(masks, rounded, 0.0)).astype(np.uint8)


def crop_area_height(frame: np.ndarray, mask: np.ndarray, pixel_size_mm: float) -> tuple[float, float]:
    """``(area_mm2, mean_height_mm)`` of a warped crop's mask; ``(0, nan)`` for an empty mask."""
    n = int(np.count_nonzero(mask))
    if n == 0:
        return 0.0, float("nan")
    return float(n) * pixel_size_mm ** 2, float(frame[mask].mean())


def _unwrap_found(angle: np.ndarray, found: np.ndarray) -> np.ndarray:
    out = np.full(len(angle), np.nan, dtype=np.float64)
    idx = np.nonzero(found & np.isfinite(angle))[0]
    if idx.size:
        out[idx] = np.unwrap(angle[idx].astype(np.float64))
    return out.astype(np.float32)


def trajectory_scalars(found: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray, z_mouse_mm: np.ndarray,
                       heading_rad: np.ndarray, length_mm: np.ndarray, width_mm: np.ndarray, area_mm2: np.ndarray,
                       height_mm: np.ndarray, arena_mask: np.ndarray, intrinsics: Intrinsics) -> dict[str, np.ndarray]:
    """The 17 scalars (``SCALAR_NAMES``), each float32 per frame; see the module docstring.

    ``x_mm``, ``y_mm``: the smoothed centroid, mm from the optical axis at the animal's depth
    ``z_mouse_mm`` (650 mm where missing or under 100). ``heading_rad``: the smoothed heading.
    ``length_mm``, ``width_mm``: the body's; ``area_mm2``, ``height_mm``: the warped crop's mask area and
    mean height (``crop_area_height``). ``arena_mask``: the arena, whose bounding box's corner is the
    pixel centroids' origin. Lost frames are NaN, except areas and heights, which are 0.
    """
    fd = np.asarray(found, dtype=bool)
    n = len(fd)
    z = np.where(np.isfinite(z_mouse_mm) & (z_mouse_mm > 100.0), z_mouse_mm, _FALLBACK_DEPTH_MM).astype(np.float64)
    col_full = intrinsics.cx + (x_mm * intrinsics.fx) / z
    row_full = intrinsics.cy + (y_mm * intrinsics.fy) / z
    rows, cols = np.nonzero(arena_mask > 0)
    left = float(cols.min()) if cols.size else 0.0
    top = float(rows.min()) if rows.size else 0.0

    cx_px = np.where(fd, col_full - left, np.nan).astype(np.float32)
    cy_px = np.where(fd, row_full - top, np.nan).astype(np.float32)
    cx_mm = np.where(fd, x_mm, np.nan).astype(np.float32)
    cy_mm = np.where(fd, y_mm, np.nan).astype(np.float32)
    sx = z / intrinsics.fx
    sy = z / intrinsics.fy
    s_mean = np.sqrt(sx * sy)
    out = {
        "centroid_x_px": cx_px,
        "centroid_y_px": cy_px,
        "width_px": np.where(fd, width_mm / np.maximum(s_mean, 1e-4), np.nan).astype(np.float32),
        "length_px": np.where(fd, length_mm / np.maximum(s_mean, 1e-4), np.nan).astype(np.float32),
        "area_px": np.where(fd, area_mm2 / np.maximum(sx * sy, 1e-4), 0.0).astype(np.float32),
        "centroid_x_mm": cx_mm,
        "centroid_y_mm": cy_mm,
        "width_mm": np.where(fd, width_mm, np.nan).astype(np.float32),
        "length_mm": np.where(fd, length_mm, np.nan).astype(np.float32),
        "area_mm": np.where(fd, area_mm2, 0.0).astype(np.float32),
        "height_ave_mm": np.where(fd, np.nan_to_num(height_mm, nan=0.0), 0.0).astype(np.float32),
        "angle": _unwrap_found(-np.asarray(heading_rad, dtype=np.float64), fd),
    }
    if n:
        def step(a):
            return np.diff(np.concatenate((a[:1], a))).astype(np.float32)

        vx_px, vy_px, vz = step(cx_px), step(cy_px), step(out["height_ave_mm"])
        vx_mm, vy_mm = step(cx_mm), step(cy_mm)
        out["velocity_2d_px"] = np.hypot(vx_px, vy_px).astype(np.float32)
        out["velocity_3d_px"] = np.sqrt(np.square(vx_px) + np.square(vy_px) + np.square(vz)).astype(np.float32)
        out["velocity_2d_mm"] = np.hypot(vx_mm, vy_mm).astype(np.float32)
        out["velocity_3d_mm"] = np.sqrt(np.square(vx_mm) + np.square(vy_mm) + np.square(vz)).astype(np.float32)
        out["velocity_theta"] = np.arctan2(vy_mm, vx_mm).astype(np.float32)
    else:
        for name in ("velocity_2d_px", "velocity_3d_px", "velocity_2d_mm", "velocity_3d_mm", "velocity_theta"):
            out[name] = np.zeros(0, dtype=np.float32)
    return {name: out[name] for name in SCALAR_NAMES}
