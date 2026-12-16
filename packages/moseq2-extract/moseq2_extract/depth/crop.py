"""The animal's crops: a square of ``size`` pixels of ``pixel_size_mm`` around its centroid, at its own depth.

``crop_matrix`` maps a crop pixel to the image: the crop's centre ``((size - 1) / 2, (size - 1) / 2)``
lands on the centroid, and one crop pixel spans ``pixel_size_mm`` at the animal's depth
``z_mouse_mm`` (at least 100 mm), so the image pixel's size there sets the scale. With
``angle_rad`` 0 the crop is not rotated: its columns run along the image's ``x`` and its rows along
``y``. The maps are used as OpenCV inverse maps (``WARP_INVERSE_MAP``).

``crop_heights`` cuts the animal's patch (``holes.animal_patch``): heights masked to the animal and
resampled bilinearly, the mask and the filled pixels resampled to the nearest pixel, and the heights
zeroed outside the resampled mask. ``crop_probability`` cuts the segmenter's logits over the same
window bilinearly, a logit of -30 (a probability under 1e-12) where the pass did not reach, and turns
them into probabilities.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from moseq2_extract.depth.holes import Patch
from moseq2_extract.depth.types import Candidate, Intrinsics

__all__ = ["crop_heights", "crop_matrix", "crop_probability"]

_LINEAR = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
_NEAREST = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP


def crop_matrix(x_px: float, y_px: float, angle_rad: float, z_mouse_mm: float, intrinsics: Intrinsics, size: int,
                pixel_size_mm: float) -> np.ndarray:
    """The float32 ``(2, 3)`` map from a crop pixel to the image; see the module docstring."""
    sx, sy = intrinsics.mm_per_px(max(z_mouse_mm, 100.0))
    half = (size - 1) / 2.0
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    m00 = (ca * pixel_size_mm) / sx
    m01 = (-sa * pixel_size_mm) / sx
    m10 = (sa * pixel_size_mm) / sy
    m11 = (ca * pixel_size_mm) / sy
    tx = x_px - (m00 * half + m01 * half)
    ty = y_px - (m10 * half + m11 * half)
    return np.array([[m00, m01, tx], [m10, m11, ty]], dtype=np.float32)


def crop_heights(patch: Patch, candidate: Candidate, intrinsics: Intrinsics, size: int, pixel_size_mm: float,
                 angle_rad: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(heights, mask, filled)``: float32, bool and bool ``(size, size)``; see the module docstring."""
    matrix = crop_matrix(candidate.x_px - patch.x0, candidate.y_px - patch.y0, angle_rad, candidate.z_mouse_mm,
                         intrinsics, size, pixel_size_mm)
    masked = np.where(patch.mask, patch.heights, 0.0).astype(np.float32)
    heights = cv2.warpAffine(masked, matrix, (size, size), flags=_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=0.0)
    mask = cv2.warpAffine(patch.mask.astype(np.uint8), matrix, (size, size), flags=_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if patch.filled is not None and np.any(patch.filled & patch.mask):
        filled = cv2.warpAffine((patch.filled & patch.mask).astype(np.uint8), matrix, (size, size), flags=_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    else:
        filled = np.zeros((size, size), dtype=bool)
    return np.where(mask, heights, 0.0).astype(np.float32), mask, filled


def crop_probability(logits: np.ndarray, raw_to_logits: tuple[float, float, float, float], candidate: Candidate,
                     intrinsics: Intrinsics, size: int, pixel_size_mm: float, angle_rad: float = 0.0) -> np.ndarray:
    """The segmenter's probability over the crop's window, float32 ``(size, size)``; see the module docstring.

    ``logits`` is the pass's output and ``raw_to_logits`` its ``(ax, tx, ay, ty)`` map from the image.
    """
    m = crop_matrix(candidate.x_px, candidate.y_px, angle_rad, candidate.z_mouse_mm, intrinsics, size,
                    pixel_size_mm).astype(np.float64)
    ax, tx, ay, ty = raw_to_logits
    to_logits = np.array([[ax * m[0, 0], ax * m[0, 1], ax * m[0, 2] + tx],
                          [ay * m[1, 0], ay * m[1, 1], ay * m[1, 2] + ty]], dtype=np.float32)
    cut = cv2.warpAffine(logits, to_logits, (size, size), flags=_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=-30.0)
    return (1.0 / (1.0 + np.exp(-np.clip(cut, -30.0, 30.0)))).astype(np.float32)
