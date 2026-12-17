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

**Where the work is done.** Every step reads a pixel's neighbourhood no wider than the kernels, and the
residual, the shared body and the stubs are 0 off the body, so the cleaner gives every pixel the value
it would give it over the whole crop while computing only:

- ``med5`` inside the box around every pixel that is nonzero in some frame it reads (the median is 0
  elsewhere), as the median of five values by minima and maxima (``_median_of_five``), which picks the
  same value as sorting them;
- each frame's steps 2 to 5 inside the box around its body widened by ``Kernels.reach`` pixels, the
  farthest any step reaches from a body pixel through the kernels' supports (two top-hat radii; two stub
  radii and a dilation radius), so that no pixel a body pixel's result reads meets the box's edge; off
  the box the frame is 0 wherever step 4 rewrites it. Step 4's blur alone runs over the whole crop, on
  the frames where something was found, since OpenCV's blur rounds a pixel's sum differently with its
  place along the row;
- the top-hats only when the residual's range in the box reaches the threshold (both top-hats of an
  image are at most its largest value less its smallest), and the stub opening only when some body
  pixel is not body in ``med5``.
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
#: How far below the threshold the residual's range may be rounded and the top-hats still be skipped.
_RANGE_SLACK_MM = 1e-5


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

    @property
    def reach(self) -> int:
        """The farthest, in pixels, any step's result at a body pixel reads (module docstring, where the work is
        done): the top-hat's opening and closing, the erosions, the blur's half-width, and the stub opening
        followed by its dilation."""
        return max(2 * (self.tophat // 2), self.erode // 2, self.dilate // 2, self.blur // 2,
                   2 * (self.stub // 2) + self.dilate // 2)


def kernels(pixel_mm: float, width_mm: float) -> Kernels:
    """The kernels for a crop of ``pixel_mm`` mm pixels and an animal of median width ``width_mm``."""
    px = float(pixel_mm)
    return Kernels(erode=max(3, _odd(round(10.0 / px))), tophat=max(5, _odd(round(14.0 / px))),
                   dilate=max(3, _odd(round(6.0 / px))), blur=max(3, _odd(round(10.0 / px))), sigma=2.0 / px,
                   stub=min(max(_odd(round(0.5 * float(width_mm) / px)), 5), 11))


def _median_of_five(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, e: np.ndarray) -> np.ndarray:
    """The elementwise median of five arrays: ``max(min(a, b), min(c, d))`` and ``min(max(a, b), max(c, d))``
    are the middle two of the first four, and the median of the five is the median of those two and ``e``."""
    low = np.maximum(np.minimum(a, b), np.minimum(c, d))
    high = np.minimum(np.maximum(a, b), np.maximum(c, d))
    return np.minimum(np.maximum(np.minimum(low, high), e), np.maximum(low, high))


def _nonzero_box(frames: np.ndarray) -> tuple[int, int, int, int] | None:
    """``(y0, y1, x0, x1)`` around every pixel that is nonzero in some frame, or None when none is."""
    anywhere = np.any(frames != 0, axis=0)
    rows = np.flatnonzero(np.any(anywhere, axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(np.any(anywhere, axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _median5(frames: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """float32 ``(hi - lo, H, W)``: ``med5`` of the frames ``[lo, hi)`` of ``frames``, its first and last frames
    repeated past its ends (module docstring, step 1)."""
    t_frames, height, width = frames.shape
    out = np.zeros((hi - lo, height, width), dtype=np.float32)
    if hi <= lo:
        return out
    first, last = max(lo - 2, 0), min(hi + 2, t_frames)
    box = _nonzero_box(frames[first:last])
    if box is None:
        return out
    y0, y1, x0, x1 = box
    order = np.clip(np.arange(lo - 2, hi + 2), 0, t_frames - 1) - first
    padded = frames[first:last, y0:y1, x0:x1].astype(np.float32, copy=False)[order]
    for t0 in range(0, hi - lo, _MEDIAN_CHUNK):
        t1 = min(hi - lo, t0 + _MEDIAN_CHUNK)
        out[t0:t1, y0:y1, x0:x1] = _median_of_five(*(padded[t0 + k:t1 + k] for k in range(5)))
    return out


def temporal_median5(frames: np.ndarray) -> np.ndarray:
    """float32: each pixel's median over five frames, the ends repeated (module docstring, step 1)."""
    return _median5(frames, 0, frames.shape[0])


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _clean(frames: np.ndarray, masks: np.ndarray, median: np.ndarray, k: Kernels, threshold_mm: float,
           trim_stubs: bool, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps 2 to 5 for the frames ``[lo, hi)`` of ``frames``, whose ``med5`` is ``median`` (one per frame cleaned),
    each inside its body's box widened by ``k.reach`` (module docstring, where the work is done)."""
    erode_k, tophat_k, dilate_k, stub_k = _ellipse(k.erode), _ellipse(k.tophat), _ellipse(k.dilate), _ellipse(k.stub)
    reach = k.reach
    n = hi - lo
    height, width = frames.shape[1:]
    out = np.array(frames[lo:hi], dtype=np.float32, copy=True)
    detected = np.zeros((n, height, width), dtype=bool)
    stubs = np.zeros((n, height, width), dtype=bool)
    floor = float(threshold_mm) - _RANGE_SLACK_MM
    for j in range(n):
        whole_mask = masks[lo + j]
        rows = np.flatnonzero(np.any(whole_mask, axis=1))
        if rows.size == 0:
            continue
        cols = np.flatnonzero(np.any(whole_mask, axis=0))
        y0, y1 = max(0, int(rows[0]) - reach), min(height, int(rows[-1]) + 1 + reach)
        x0, x1 = max(0, int(cols[0]) - reach), min(width, int(cols[-1]) + 1 + reach)
        mask = whole_mask[y0:y1, x0:x1]
        frame = out[j, y0:y1, x0:x1].copy()
        med = median[j, y0:y1, x0:x1]
        shared = mask & (med > 0.5)
        shared_u8 = shared.astype(np.uint8)
        inner = cv2.erode(shared_u8, erode_k) > 0
        if np.any(inner):
            residual = np.where(shared, frame - med, 0.0).astype(np.float32)
            if float(residual.max()) - float(residual.min()) >= floor:
                score = np.maximum(cv2.morphologyEx(residual, cv2.MORPH_TOPHAT, tophat_k),
                                   cv2.morphologyEx(residual, cv2.MORPH_BLACKHAT, tophat_k))
                found = (score >= threshold_mm) & inner
                if np.any(found):
                    detected[j, y0:y1, x0:x1] = found
                    domain = cv2.erode(shared_u8, dilate_k) > 0
                    spread = np.zeros((height, width), dtype=np.float32)
                    spread[y0:y1, x0:x1] = (cv2.dilate(found.astype(np.uint8), dilate_k) > 0) & domain
                    blurred = cv2.GaussianBlur(spread, (k.blur, k.blur), k.sigma)[y0:y1, x0:x1]
                    alpha = np.where(shared, np.clip(blurred * _BLEND_GAIN, 0.0, 1.0), 0.0)
                    out[j] = 0.0
                    out[j, y0:y1, x0:x1] = np.where(mask, (1.0 - alpha) * frame + alpha * med, 0.0).astype(np.float32)
        if trim_stubs:
            loose = mask & (med < 0.5)
            if np.any(loose):
                opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, stub_k) > 0
                core = (cv2.dilate(opened.astype(np.uint8), dilate_k) > 0) & mask
                stub = loose & ~core
                if np.any(stub):
                    out[j, y0:y1, x0:x1][stub] = 0.0
                    stubs[j, y0:y1, x0:x1] = stub
                    detected[j, y0:y1, x0:x1] |= stub
    return out, detected, stubs


def clean_striation(frames: np.ndarray, masks: np.ndarray, k: Kernels, *, threshold_mm: float = THRESHOLD_MM,
                    trim_stubs: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(cleaned, detected, stubs)`` for float32 ``(T, C, C)`` ``frames`` and their bool ``masks``: the
    cleaned float32 frames, the pixels cleaned and the stub pixels set to 0 (module docstring)."""
    return clean_striation_slab(frames, masks, 0, frames.shape[0], k, threshold_mm=threshold_mm,
                                trim_stubs=trim_stubs)


def clean_striation_slab(frames: np.ndarray, masks: np.ndarray, lo: int, hi: int, k: Kernels, *,
                         threshold_mm: float = THRESHOLD_MM,
                         trim_stubs: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``clean_striation`` of the frames ``[lo, hi)`` of ``frames``, which holds them and up to ``HALO``
    frames on each side (all there are at the recording's ends)."""
    masks = np.asarray(masks, dtype=bool)
    median = _median5(frames, lo, hi)
    return _clean(frames, masks, median, k, threshold_mm, trim_stubs, lo, hi)
