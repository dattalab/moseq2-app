"""Hole filling, local to the animal: heights for the pixels around it that held no depth.

Only pixels that held no depth are ever filled; a measured height is never painted over. The work
happens on a patch around the animal: its image box plus ``max(12, close radius + 10)`` pixels.

**The patch** (``animal_patch``). The animal's segmenter mask is warped onto the patch (bilinear on
0/255, kept from 128). Heights are measured from the crop background (``Stage1.crop_background_mm``),
with the wall's curved foot added back in front of it (``heights.restore_fillet``). Outside the 2D
arena, pixels the 3D test accepted and the mask covers are measured from the floor plane and join the
region; mask pixels outside the arena the 3D test did not accept are dropped from the mask. Heights
are ``heights.working_heights`` with the probe's clip and ceiling.

**Filling** (``fill_holes``), on the pixels of the segmentation region that held no depth where the
background did:

1. *temporal*: from the previous and next frames, when both are given (each within 1.75 nominal
   frame intervals) and both held a depth there: their heights measured as the frame's are, with the
   wall's curved foot added back in front of it, and their mean, when both are at or under the
   ceiling and within 18 mm of each other, clipped to the height clip and kept when at least 10 mm;
2. *spatial*: over the animal's pixels (10 mm and higher, not rejected above the ceiling; specks
   under 4 pixels dropped when there is more than one blob, and only when there are at least 8),
   the holes they enclose, and the trenches a closing with an 8 mm disk bridges over the pixels at
   or under ``max(95, 0.70 * height clip)``, are filled by normalized Gaussian interpolation of the
   heights around them (sigma 6 mm, then 2.5 times wider where that reaches nothing, then the
   median), clipped to the height clip. Trenches interpolate only from pixels under that cap when
   at least 8 are.

**Dips** (``repair_dips``): pixels inside the animal's mask whose height is under 10 mm, a specular
dip, take the Gaussian-weighted mean (sigma 1.5 pixels) of the mask's pixels at 10 mm and higher
when at least 8 are. Unlike filling, this replaces measured heights.

``animal_patch`` fills only when some pixel of the mask held no depth. Filling supplies only pixels
that held no depth, and only the mask's heights, its filled pixels and its share of them leave the
patch, with the heights off the mask that held a depth (``Patch.outline``; the dip repair reads only
the mask too), so a fill that could reach no mask pixel would change nothing that is extracted; such
a patch's ``filled`` is None.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from moseq2_extract.depth.geometry import disk
from moseq2_extract.depth.heights import FILLET_RAMP_MIN_MM, restore_fillet, ring_kernel, working_heights
from moseq2_extract.depth.types import Candidate, Stage1

__all__ = ["CLOSE_RADIUS_MM", "DIP_MM", "MIN_HEIGHT_MM", "SIGMA_MM", "TEMPORAL_MAX_DIFF_MM", "HoleKernels",
           "Patch", "animal_patch", "fill_holes", "hole_kernels", "repair_dips", "trench_cap"]

MIN_HEIGHT_MM = 10.0
TEMPORAL_MAX_DIFF_MM = 18.0
CLOSE_RADIUS_MM = 8.0
SIGMA_MM = 6.0
DIP_MM = 10.0
_DIP_SIGMA_PX = 1.5
_MIN_SOURCE = 8
_MIN_SPECK = 4


def trench_cap(clip_mm: float) -> float:
    """The highest a pixel may stand and still be bridged over by the trench closing, in mm."""
    return max(95.0, 0.70 * clip_mm)


@dataclass(frozen=True)
class HoleKernels:
    """What the hole fill needs per recording, from the floor's pixel size ``mm_per_px``."""

    mm_per_px: float
    close: np.ndarray | None
    ring: np.ndarray
    sigma1: float
    sigma2: float
    pad: int


def hole_kernels(mm_per_px: float) -> HoleKernels:
    """The kernels and widths at the floor's pixel size ``mm_per_px`` (``Arena.mm_per_px``)."""
    px = max(float(mm_per_px), 0.25)
    close_r = int(round(CLOSE_RADIUS_MM / px))
    sigma1 = max(1.0, SIGMA_MM / px)
    return HoleKernels(mm_per_px=float(mm_per_px), close=disk(close_r) if close_r >= 1 else None,
                       ring=ring_kernel(mm_per_px), sigma1=sigma1, sigma2=max(sigma1 * 2.5, 4.0),
                       pad=max(12, close_r + 10))


@dataclass
class Patch:
    """The animal's patch of the image, from ``(y0, x0)``.

    ``heights``: float32 working heights, filled and dip-repaired; ``mask``: the animal's pixels;
    ``valid``: pixels that held a depth; ``filled``: pixels the hole fill supplied (None when no pixel
    was missing). ``filled_fraction`` and ``valid_fraction`` are over ``mask`` (0 and 1 when it is empty).
    ``outline``: float32, the heights the soft outline reads (``crop.outline_weight``): ``heights`` on the mask,
    and off it where a depth was held inside the arena or the 3D test accepted the pixel; 0 elsewhere, so a
    wall next to the animal that the 3D test did not accept never reaches the frame.
    """

    y0: int
    x0: int
    heights: np.ndarray
    mask: np.ndarray
    valid: np.ndarray
    filled: np.ndarray | None
    filled_fraction: float
    valid_fraction: float
    outline: np.ndarray


def fill_holes(heights: np.ndarray, valid: np.ndarray, rejected: np.ndarray, region: np.ndarray,
               background_valid: np.ndarray, background_mm: np.ndarray, drift_mm: float,
               previous: np.ndarray | None, following: np.ndarray | None, *, clip_mm: float, ceiling_mm: float,
               kernels: HoleKernels, fillet_mm: np.ndarray | None = None,
               fillet_ramp_start_mm: float = FILLET_RAMP_MIN_MM) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """``(heights, valid, filled)`` with the missing pixels filled; see the module docstring.

    Every array is the patch. ``heights``, ``valid`` and ``rejected`` are ``working_heights``'s, and
    ``background_mm``, ``drift_mm``, ``fillet_mm`` and ``fillet_ramp_start_mm`` what it measured them with;
    ``previous`` and ``following`` are the neighbouring frames' raw depths over the patch, or None.
    ``clip_mm`` is the height clip already applied (``min(clip, ceiling)``). The inputs are not
    modified; ``filled`` is None when no pixel was missing.
    """
    missing = region & ~valid & background_valid
    if not np.any(missing):
        return heights, valid, None
    valid = valid.copy()
    filled = np.zeros(heights.shape, dtype=bool)
    if previous is not None and following is not None:
        my, mx = np.nonzero(missing)
        before, after = previous[my, mx], following[my, mx]
        both = (before > 0) & (after > 0)
        if np.any(both):
            by, bx = my[both], mx[both]
            base = background_mm[by, bx] + np.float32(drift_mm)
            hp = base - before[both].astype(np.float32)
            hn = base - after[both].astype(np.float32)
            if fillet_mm is not None:
                curve = fillet_mm[by, bx]
                if np.any(curve):
                    restore_fillet(hp, curve, fillet_ramp_start_mm)
                    restore_fillet(hn, curve, fillet_ramp_start_mm)
            agree = (hp <= ceiling_mm) & (hn <= ceiling_mm) & (np.abs(hp - hn) <= TEMPORAL_MAX_DIFF_MM)
            if np.any(agree):
                cy, cx = by[agree], bx[agree]
                mean = np.clip(0.5 * (hp[agree] + hn[agree]), 0.0, clip_mm)
                body = mean >= MIN_HEIGHT_MM
                if np.any(body):
                    fy, fx = cy[body], cx[body]
                    heights = heights.copy()
                    heights[fy, fx] = mean[body]
                    valid[fy, fx] = True
                    filled[fy, fx] = True

    still = region & ~valid
    if not np.any(still):
        return heights, valid, filled
    animal = region & valid & ~rejected & (heights >= MIN_HEIGHT_MM)
    if int(np.count_nonzero(animal)) < _MIN_SOURCE:
        return heights, valid, filled
    n, labels, stats, _ = cv2.connectedComponentsWithStats(animal.astype(np.uint8))
    if n > 2:
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= _MIN_SPECK
        animal = keep[labels]
    if not np.any(animal):
        return heights, valid, filled
    cap = trench_cap(clip_mm)
    enclosed = ndimage.binary_fill_holes(animal) & still
    holes = enclosed
    if kernels.close is not None:
        low = animal & (heights <= cap)
        if np.any(low):
            closed = cv2.morphologyEx(low.astype(np.uint8), cv2.MORPH_CLOSE, kernels.close) > 0
            holes = enclosed | (closed & still)
    if not np.any(holes):
        return heights, valid, filled
    trenches = holes & ~enclosed
    out = heights.copy()

    def interpolate(where: np.ndarray, source: np.ndarray) -> None:
        if not np.any(where) or int(np.count_nonzero(source)) < 4:
            return
        weight = source.astype(np.float32)
        values = np.where(source, heights, 0.0).astype(np.float32)
        num = cv2.GaussianBlur(values, (0, 0), sigmaX=kernels.sigma1, sigmaY=kernels.sigma1,
                               borderType=cv2.BORDER_REPLICATE)
        den = cv2.GaussianBlur(weight, (0, 0), sigmaX=kernels.sigma1, sigmaY=kernels.sigma1,
                               borderType=cv2.BORDER_REPLICATE)
        result = np.zeros_like(heights)
        near = where & (den >= 1e-3)
        result[near] = num[near] / den[near]
        rest = where & ~near
        if np.any(rest):
            num2 = cv2.GaussianBlur(values, (0, 0), sigmaX=kernels.sigma2, sigmaY=kernels.sigma2,
                                    borderType=cv2.BORDER_REPLICATE)
            den2 = cv2.GaussianBlur(weight, (0, 0), sigmaX=kernels.sigma2, sigmaY=kernels.sigma2,
                                    borderType=cv2.BORDER_REPLICATE)
            wider = rest & (den2 >= 1e-4)
            result[wider] = num2[wider] / den2[wider]
            last = rest & ~wider
            if np.any(last):
                result[last] = float(np.median(heights[source]))
        out[where] = np.clip(result[where], 0.0, clip_mm)

    if np.any(enclosed):
        interpolate(enclosed, animal)
    if np.any(trenches):
        low = animal & (heights <= cap)
        interpolate(trenches, low if int(np.count_nonzero(low)) >= _MIN_SOURCE else animal)
    valid |= holes
    filled |= holes
    return out, valid, filled


def repair_dips(heights: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``heights`` with the specular dips inside ``mask`` repaired; see the module docstring. Returns
    ``heights`` itself when nothing changed, else a copy."""
    dips = mask & (heights < DIP_MM)
    if not np.any(dips):
        return heights
    good = mask & (heights >= DIP_MM)
    if int(np.count_nonzero(good)) < _MIN_SOURCE:
        return heights
    num = cv2.GaussianBlur(np.where(good, heights, 0.0), (0, 0), _DIP_SIGMA_PX, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(good.astype(np.float32), (0, 0), _DIP_SIGMA_PX, borderType=cv2.BORDER_REPLICATE)
    reach = dips & (den > 1e-3)
    if not np.any(reach):
        return heights
    heights = heights.copy()
    heights[reach] = num[reach] / den[reach]
    return heights


def animal_patch(raw: np.ndarray, previous: np.ndarray | None, following: np.ndarray | None, stage1: Stage1,
                 drift_mm: float, candidate: Candidate, exterior: tuple[np.ndarray, np.ndarray], *, clip_mm: float,
                 ceiling_mm: float, kernels: HoleKernels) -> Patch:
    """The animal's patch, its heights filled; see the module docstring.

    ``raw``, ``previous`` and ``following`` are whole uint16 frames (the neighbours None beyond a gap);
    ``exterior`` is the 3D test's accepted pixels ``(ys, xs)`` from the pass that found ``candidate``.
    The holes are filled only when a pixel of the mask held no depth (module docstring).
    """
    arena = stage1.arena
    height, width = raw.shape
    bx0, by0, bx1, by1 = candidate.bbox_px
    px0, py0 = max(0, bx0 - kernels.pad), max(0, by0 - kernels.pad)
    px1, py1 = min(width, bx1 + kernels.pad), min(height, by1 + kernels.pad)
    ph, pw = py1 - py0, px1 - px0
    ax, tx, ay, ty = candidate.grid_to_raw
    u0, v0 = candidate.box[0], candidate.box[1]
    to_patch = np.array([[ax, 0.0, ax * u0 + tx - px0], [0.0, ay, ay * v0 + ty - py0]], dtype=np.float32)
    mask = cv2.warpAffine(candidate.mask.astype(np.uint8) * 255, to_patch, (pw, ph), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0) >= 128

    raw_p = raw[py0:py1, px0:px1]
    background = stage1.crop_background_mm[py0:py1, px0:px1]
    background_valid = stage1.height_background_valid[py0:py1, px0:px1]
    fillet = stage1.fillet_mm[py0:py1, px0:px1]
    if not np.any(fillet):
        fillet = None
    region = arena.segmentation_mask[py0:py1, px0:px1]
    inside = arena.mask[py0:py1, px0:px1]
    accepted = np.zeros((ph, pw), dtype=bool)
    ys, xs = exterior
    if xs.size:
        here = (ys >= py0) & (ys < py1) & (xs >= px0) & (xs < px1)
        if np.any(here):
            accepted[ys[here] - py0, xs[here] - px0] = True
    rearing = mask & ~inside & accepted
    if np.any(rearing):
        background = np.where(rearing, arena.floor_plane_mm[py0:py1, px0:px1], background)
        background_valid = background_valid | rearing
        region = region | rearing
    outside = ~inside & ~accepted
    if np.any(mask & outside):
        mask = mask & ~outside

    work, valid, rejected = working_heights(
        raw_p, background, background_valid, region, arena.dist_to_wall_mm[py0:py1, px0:px1], drift_mm,
        clip_mm=clip_mm, ceiling_mm=ceiling_mm, mm_per_px=arena.mm_per_px, exterior=accepted, kernel=kernels.ring,
        fillet_mm=fillet, fillet_ramp_start_mm=stage1.fillet_ramp_start_mm)
    effective_clip = min(float(clip_mm), float(ceiling_mm))
    filled = None
    if np.any(mask & region & ~valid):
        work, _, filled = fill_holes(
            work, valid, rejected, region, background_valid, background, drift_mm,
            None if previous is None else previous[py0:py1, px0:px1],
            None if following is None else following[py0:py1, px0:px1],
            clip_mm=effective_clip, ceiling_mm=ceiling_mm, kernels=kernels, fillet_mm=fillet,
            fillet_ramp_start_mm=stage1.fillet_ramp_start_mm)
    n_mask = int(np.count_nonzero(mask))
    if n_mask:
        work = repair_dips(work, mask)
        filled_fraction = float(np.count_nonzero(filled & mask)) / n_mask if filled is not None else 0.0
        valid_fraction = float(np.count_nonzero(valid & mask)) / n_mask
    else:
        filled_fraction, valid_fraction = 0.0, 1.0
    outline = np.where(mask | (valid & (inside | accepted)), work, 0.0).astype(np.float32)
    return Patch(y0=py0, x0=px0, heights=work, mask=mask, valid=valid, filled=filled,
                 filled_fraction=filled_fraction, valid_fraction=valid_fraction, outline=outline)
