"""The animal's crops: a square of ``size`` pixels of ``pixel_size_mm`` around its centroid, at its own depth.

``crop_matrix`` maps a crop pixel to the image: the crop's centre ``((size - 1) / 2, (size - 1) / 2)``
lands on the centroid, and one crop pixel spans ``pixel_size_mm`` at the animal's depth
``z_mouse_mm`` (at least 100 mm), so the image pixel's size there sets the scale. With
``angle_rad`` 0 the crop is not rotated: its columns run along the image's ``x`` and its rows along
``y``. The maps are used as OpenCV inverse maps (``WARP_INVERSE_MAP``).

``crop_heights`` cuts the animal's patch (``holes.animal_patch``): heights masked to the animal and
resampled bilinearly, the mask and the filled pixels resampled to the nearest pixel, and the heights
zeroed outside the resampled mask. ``crop_outline`` cuts the same window's heights with no mask
(``holes.Patch.outline``), so the pixels just outside the animal's outline keep their measured height.
``crop_logits`` cuts the segmenter's logits over the same window bilinearly, -30 (a probability under
1e-12) where the pass did not reach, and ``crop_probability`` turns them into probabilities.

**The soft outline** (``outline_weight``). A hard mask drops a pixel's height from about 20 mm to 0 within
one pixel at the body's edge, and most of what PCA leaves unexplained sits there. The written frame is
the outline heights times a weight from the segmenter's own logit: 1 inside the mask eroded by 3x3;
``sigmoid(logit / OUTLINE_TEMPERATURE)`` in the band from there to the mask dilated by a 7x7 ellipse (3
pixels each way, so another blob's logit beyond it gets nothing); 0 elsewhere, and 0 outside the mask
wherever the caller excludes (the cable, on the cabled track). The temperature widens the network's
nearly binary edge to about two pixels; inside the eroded mask the heights are kept exactly.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from moseq2_extract.depth.holes import Patch
from moseq2_extract.depth.types import Candidate, Intrinsics

__all__ = ["OUTLINE_TEMPERATURE", "crop_heights", "crop_logits", "crop_matrix", "crop_outline", "crop_probability",
           "outline_weight"]

#: The soft outline's temperature: the segmenter's logit is divided by it before the sigmoid.
OUTLINE_TEMPERATURE = 2.5
#: Logits are clipped to this, and -it is the logit where nothing was measured.
_LOGIT_LIMIT = 30.0
_HALO = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_CORE = np.ones((3, 3), np.uint8)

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


def crop_outline(patch: Patch, candidate: Candidate, intrinsics: Intrinsics, size: int, pixel_size_mm: float,
                 angle_rad: float = 0.0) -> np.ndarray:
    """The patch's outline heights (``Patch.outline``) over the crop, float32 ``(size, size)``, resampled
    bilinearly with no mask; see the module docstring."""
    matrix = crop_matrix(candidate.x_px - patch.x0, candidate.y_px - patch.y0, angle_rad, candidate.z_mouse_mm,
                         intrinsics, size, pixel_size_mm)
    return cv2.warpAffine(patch.outline, matrix, (size, size), flags=_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0.0)


def crop_logits(logits: np.ndarray, raw_to_logits: tuple[float, float, float, float], candidate: Candidate,
                intrinsics: Intrinsics, size: int, pixel_size_mm: float, angle_rad: float = 0.0) -> np.ndarray:
    """The segmenter's logits over the crop's window, float32 ``(size, size)`` within ``[-30, 30]``; see the module
    docstring.

    ``logits`` is the pass's output and ``raw_to_logits`` its ``(ax, tx, ay, ty)`` map from the image.
    """
    m = crop_matrix(candidate.x_px, candidate.y_px, angle_rad, candidate.z_mouse_mm, intrinsics, size,
                    pixel_size_mm).astype(np.float64)
    ax, tx, ay, ty = raw_to_logits
    to_logits = np.array([[ax * m[0, 0], ax * m[0, 1], ax * m[0, 2] + tx],
                          [ay * m[1, 0], ay * m[1, 1], ay * m[1, 2] + ty]], dtype=np.float32)
    cut = cv2.warpAffine(logits, to_logits, (size, size), flags=_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=-_LOGIT_LIMIT)
    return np.clip(cut, -_LOGIT_LIMIT, _LOGIT_LIMIT).astype(np.float32)


def crop_probability(logits: np.ndarray, raw_to_logits: tuple[float, float, float, float], candidate: Candidate,
                     intrinsics: Intrinsics, size: int, pixel_size_mm: float, angle_rad: float = 0.0) -> np.ndarray:
    """The segmenter's probability over the crop's window, float32 ``(size, size)``; see the module docstring."""
    cut = crop_logits(logits, raw_to_logits, candidate, intrinsics, size, pixel_size_mm, angle_rad)
    return (1.0 / (1.0 + np.exp(-cut))).astype(np.float32)


def outline_weight(logits: np.ndarray, mask: np.ndarray, exclude: np.ndarray | None = None) -> np.ndarray:
    """The soft outline's weight, float32 within ``[0, 1]``, for crop ``logits`` and the hard ``mask``; ``exclude``
    (bool) marks pixels outside the mask that get no weight. See the module docstring."""
    m8 = np.asarray(mask, dtype=np.uint8)
    halo = cv2.dilate(m8, _HALO) > 0
    core = cv2.erode(m8, _CORE) > 0
    band = 1.0 / (1.0 + np.exp(-np.clip(logits, -_LOGIT_LIMIT, _LOGIT_LIMIT) / OUTLINE_TEMPERATURE))
    weight = np.where(core, 1.0, np.where(halo, band, 0.0)).astype(np.float32)
    if exclude is not None:
        weight[np.asarray(exclude, dtype=bool) & ~np.asarray(mask, dtype=bool)] = 0.0
    return weight
