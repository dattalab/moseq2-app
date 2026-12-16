"""The body's long axis, from the segmented pixels, modulo 180 degrees.

``body_axis`` fits an ellipse to the animal's pixels by weighted second moments, in millimeters at
the animal's depth: the weighted centroid, the length and width (four times the square root of each
eigenvalue of the covariance, the full axes of a uniform ellipse) and the angle of the long axis,
``0.5 * atan2(2 c_xy, c_xx - c_yy)``, in ``(-pi/2, pi/2]``. Angles are in image coordinates: ``x``
along a row, ``y`` down the image, so a positive angle turns from ``+x`` towards ``+y``.

The weights decide what pulls the axis. ``untethered_weights`` gives the untethered track's: the
segmenter's probability times the pixel's height clipped to 5-40 mm, so a leap or a depth spike
cannot torque the axis and the segmentation's soft edge counts less than its core; a pixel without a
usable height takes the blob's mean height, clipped the same way. The cabled track weights every
body pixel the same (``weights=None``), so a cable lying along the back cannot pull the axis either.

``AxisContinuity`` keeps the axis continuous: each frame's axis is taken as whichever of ``a`` and
``a + pi`` lies closer to the previous frame's, and when the animal is nearly round (length under
1.15 times its width) the change from the previous frame is scaled down, to nothing for a circle,
since a round blob's axis is noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["ROUND_ELONGATION", "WEIGHT_HEIGHT_RANGE_MM", "Axis", "AxisContinuity", "body_axis",
           "untethered_weights"]

#: The height range, in mm, a pixel's height is clipped to before it weights the moments.
WEIGHT_HEIGHT_RANGE_MM = (5.0, 40.0)
#: Below this ratio of length to width the animal counts as round and its axis moves less.
ROUND_ELONGATION = 1.15
#: ``ROUND_ELONGATION - 1``, written out: the subtraction is not exactly 0.15 in floating point.
_ROUND_SPAN = 0.15
_MIN_WEIGHT = 1e-3
_MIN_EIGENVALUE = 1e-6


@dataclass(frozen=True)
class Axis:
    """An ellipse fitted to the animal: centroid in the pixels' own coordinates, size in mm, angle in radians."""

    x: float
    y: float
    length_mm: float
    width_mm: float
    angle_rad: float


def untethered_weights(heights_mm: np.ndarray, valid: np.ndarray, probability: np.ndarray,
                       mean_height_mm: float) -> np.ndarray:
    """float32 moment weights for the untethered track, one per pixel of the animal.

    ``heights_mm``: each pixel's usable height (0 where it has none); ``valid``: where it holds one;
    ``probability``: the segmenter's probability; ``mean_height_mm``: the blob's mean height, which a
    pixel without a height takes instead.
    """
    lo, hi = WEIGHT_HEIGHT_RANGE_MM
    filler = min(max(float(mean_height_mm), lo), hi)
    clipped = np.where(valid, np.clip(heights_mm, lo, hi), filler)
    return clipped * probability


def body_axis(ys: np.ndarray, xs: np.ndarray, weights: np.ndarray | None, mm_per_px_x: float,
              mm_per_px_y: float) -> Axis:
    """The ellipse of the pixels at ``(ys, xs)``; see the module docstring.

    ``weights`` is one weight per pixel, floored at 0.001, or None for equal weights. ``mm_per_px_x``
    and ``mm_per_px_y`` are one pixel's size at the animal's depth.
    """
    if weights is None:
        w = np.ones(np.shape(xs), dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights).astype(np.float64), _MIN_WEIGHT)
    total = float(w.sum())
    cx = float((xs * w).sum() / total)
    cy = float((ys * w).sum() / total)
    dx = (xs.astype(np.float64) - cx) * mm_per_px_x
    dy = (ys.astype(np.float64) - cy) * mm_per_px_y
    cxx = float((w * dx * dx).sum() / total)
    cyy = float((w * dy * dy).sum() / total)
    cxy = float((w * dx * dy).sum() / total)
    trace = cxx + cyy
    diff = cxx - cyy
    spread = math.hypot(diff, 2.0 * cxy)
    major = max(0.5 * (trace + spread), _MIN_EIGENVALUE)
    minor = max(0.5 * (trace - spread), _MIN_EIGENVALUE)
    return Axis(x=cx, y=cy, length_mm=4.0 * math.sqrt(major), width_mm=4.0 * math.sqrt(minor),
                angle_rad=0.5 * math.atan2(2.0 * cxy, diff))


def _wrap(angle: float) -> float:
    """``angle`` wrapped into ``[-pi, pi)``."""
    return ((angle + math.pi) % (2.0 * math.pi)) - math.pi


class AxisContinuity:
    """Keeps one recording's axis continuous from frame to frame; see the module docstring."""

    def __init__(self) -> None:
        self.previous: float | None = None

    def reset(self) -> None:
        """Forget the previous frame's axis."""
        self.previous = None

    def step(self, angle_rad: float, length_mm: float, width_mm: float) -> float:
        """This frame's axis, in ``[-pi, pi)``, from the fitted ``angle_rad`` and the body's length and width."""
        a = ((angle_rad + math.pi / 2.0) % math.pi) - math.pi / 2.0
        if self.previous is None:
            self.previous = a
            return a
        best, best_diff = a, abs(_wrap(a - self.previous))
        for shift in (math.pi, -math.pi):
            candidate = _wrap(a + shift)
            d = abs(_wrap(candidate - self.previous))
            if d < best_diff:
                best, best_diff = candidate, d
        elongation = length_mm / max(width_mm, 1e-3)
        if elongation < ROUND_ELONGATION:
            blend = max(0.0, (elongation - 1.0) / _ROUND_SPAN)
            best = _wrap(self.previous + blend * _wrap(best - self.previous))
        self.previous = best
        return best
