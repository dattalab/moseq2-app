"""The striation and stub cleaner: what the cable left on the body after the repair, blended away.

It runs on the final crops, after the repair and the smoothing warp, frame by frame against the
frames around it:

1. ``med5``: each pixel's median over the frame and the two before and after it (the first and last
   frames repeated past the recording's ends; ``temporal_median5``).
2. The *shared body* is the frame's body that is also body in ``med5`` (``med5 > 0.5`` mm). The
   residual ``frame - med5`` is taken on the shared body only, so a moving edge never reads as a ridge.
3. A ridge or trench is where the larger of the residual's white and black top-hat (an elliptical
   kernel of ``tophat`` pixels) is at least ``THRESHOLD_MM`` (5 mm), inside the shared body eroded by
   ``erode`` pixels.
4. Those pixels, dilated by ``dilate`` pixels and kept on the shared body eroded by ``dilate`` pixels,
   are blurred (a Gaussian of ``blur`` pixels and ``sigma``) into a blend weight ``alpha = min(1.5 *
   blur, 1)``, 0 off the shared body; the frame becomes ``(1 - alpha) * frame + alpha * med5`` on its
   body, and 0 off it.
5. *Stubs*: body pixels that a morphological opening with a ``stub`` ellipse removes, more than
   ``dilate`` pixels from what the opening keeps, and that are not body in ``med5``: a thin finger of
   cable that appears in this frame alone. They are set to 0.

Every kernel is a length in mm over the crop's pixel ``px`` (``kernels``), with ``odd(n) = n | 1``:
``erode = max(3, odd(round(10 / px)))``, ``tophat = max(5, odd(round(14 / px)))``,
``dilate = max(3, odd(round(6 / px)))``, ``blur = max(3, odd(round(10 / px)))`` with
``sigma = 2 / px``, and ``stub = clamp(odd(round(0.5 * W_med / px)), 5, 11)`` from the animal's median
width. At 2.0 mm per pixel they are 5, 7, 3, 5 (sigma 1) and 7 for an adult mouse.

``clean_striation_slab`` cleans the frames of one slab from the slab and up to ``HALO`` (2) frames on
each side, which gives exactly what cleaning the whole recording at once gives.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

__all__ = ["HALO", "THRESHOLD_MM", "Kernels", "clean_striation", "clean_striation_slab", "kernels",
           "temporal_median5"]

#: Frames each side a frame's temporal median reads.
HALO = 2
#: The smallest ridge or trench, in mm, that is cleaned.
THRESHOLD_MM = 5.0
_BLEND_GAIN = 1.5
_MEDIAN_CHUNK = 256


def _odd(n: int) -> int:
    return int(n) | 1


@dataclass(frozen=True)
class Kernels:
    """The cleaner's kernel sizes in pixels and the blur's sigma (module docstring)."""

    erode: int
    tophat: int
    dilate: int
    blur: int
    sigma: float
    stub: int


def kernels(pixel_mm: float, width_mm: float) -> Kernels:
    """The kernels for a crop of ``pixel_mm`` mm pixels and an animal of median width ``width_mm``."""
    px = float(pixel_mm)
    return Kernels(erode=max(3, _odd(round(10.0 / px))), tophat=max(5, _odd(round(14.0 / px))),
                   dilate=max(3, _odd(round(6.0 / px))), blur=max(3, _odd(round(10.0 / px))), sigma=2.0 / px,
                   stub=min(max(_odd(round(0.5 * float(width_mm) / px)), 5), 11))


def temporal_median5(frames: np.ndarray) -> np.ndarray:
    """float32: each pixel's median over five frames, the ends repeated (module docstring, step 1)."""
    t_frames = frames.shape[0]
    padded = np.pad(frames, ((2, 2), (0, 0), (0, 0)), mode="edge")
    out = np.empty(frames.shape, dtype=np.float32)
    for t0 in range(0, t_frames, _MEDIAN_CHUNK):
        t1 = min(t_frames, t0 + _MEDIAN_CHUNK)
        stack = np.stack([padded[t0 + k:t1 + k] for k in range(5)], axis=0)
        out[t0:t1] = np.partition(stack, 2, axis=0)[2]
    return out


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _clean(frames: np.ndarray, masks: np.ndarray, median: np.ndarray, k: Kernels, threshold_mm: float,
           trim_stubs: bool, frames_to_clean: range) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    erode_k, tophat_k, dilate_k, stub_k = _ellipse(k.erode), _ellipse(k.tophat), _ellipse(k.dilate), _ellipse(k.stub)
    n = len(frames_to_clean)
    shape = frames.shape[1:]
    out = np.empty((n, *shape), dtype=np.float32)
    detected = np.zeros((n, *shape), dtype=bool)
    stubs = np.zeros((n, *shape), dtype=bool)
    for j, i in enumerate(frames_to_clean):
        frame = frames[i].astype(np.float32, copy=False)
        out[j] = frame
        mask = masks[i]
        if not np.any(mask):
            continue
        shared = mask & (median[i] > 0.5)
        shared_u8 = shared.astype(np.uint8)
        inner = cv2.erode(shared_u8, erode_k) > 0
        if np.any(inner):
            residual = np.where(shared, frame - median[i], 0.0).astype(np.float32)
            score = np.maximum(cv2.morphologyEx(residual, cv2.MORPH_TOPHAT, tophat_k),
                               cv2.morphologyEx(residual, cv2.MORPH_BLACKHAT, tophat_k))
            found = (score >= threshold_mm) & inner
            if np.any(found):
                detected[j] = found
                domain = cv2.erode(shared_u8, dilate_k) > 0
                spread = (cv2.dilate(found.astype(np.uint8), dilate_k) > 0) & domain
                alpha = np.clip(cv2.GaussianBlur(spread.astype(np.float32), (k.blur, k.blur), k.sigma) * _BLEND_GAIN,
                                0.0, 1.0)
                alpha = np.where(shared, alpha, 0.0)
                out[j] = np.where(mask, (1.0 - alpha) * frame + alpha * median[i], 0.0).astype(np.float32)
        if trim_stubs:
            mask_u8 = mask.astype(np.uint8)
            opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, stub_k) > 0
            core = (cv2.dilate(opened.astype(np.uint8), dilate_k) > 0) & mask
            stub = mask & ~core & (median[i] < 0.5)
            if np.any(stub):
                out[j][stub] = 0.0
                stubs[j] = stub
                detected[j] |= stub
    return out, detected, stubs


def clean_striation(frames: np.ndarray, masks: np.ndarray, k: Kernels, *, threshold_mm: float = THRESHOLD_MM,
                    trim_stubs: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(cleaned, detected, stubs)`` for float32 ``(T, C, C)`` ``frames`` and their bool ``masks``: the
    cleaned float32 frames, the pixels cleaned and the stub pixels set to 0 (module docstring)."""
    median = temporal_median5(frames)
    return _clean(frames, masks, median, k, threshold_mm, trim_stubs, range(frames.shape[0]))


def clean_striation_slab(frames: np.ndarray, masks: np.ndarray, lo: int, hi: int, k: Kernels, *,
                         threshold_mm: float = THRESHOLD_MM,
                         trim_stubs: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``clean_striation`` of the frames ``[lo, hi)`` of ``frames``, which holds them and up to ``HALO``
    frames on each side (all there are at the recording's ends)."""
    median = temporal_median5(frames)
    return _clean(frames, masks, median, k, threshold_mm, trim_stubs, range(lo, hi))
