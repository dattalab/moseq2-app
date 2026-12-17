"""Signed heights: how far each pixel of a frame stands above the empty arena, in float32 mm.

Heights stay float32 and signed from the depth frame to the crop, so a pixel below the background
(noise, a depth artefact) is negative rather than wrapping round to a large positive value.

``height_background`` builds, once per recording, what heights are measured against:
the effective background, with the floor plane filled into pixels inside the arena where the
background held no depth (a seam along a transparent or dark wall), and where it is usable.

``segmenter_heights`` gives one frame's heights over a window, as the segmenter sees them:
``(background - depth) + drift`` where the pixel holds a depth, the background is usable and the
pixel is in the arena; pixels outside the arena that the 3D test accepts (``roi3d.exterior_pixels``)
are measured from the floor plane instead, ``(floor + drift) - depth``, since the background there
is the wall. The segmenter clips these to its own range (``model_contract``).

**The wall's curved foot.** The arena is the floor plane's pixels within ``geometry.FLOOR_INLIER_MM``
(25 mm) of it, so where a wall curves into the floor, its lowest part, up to about 25 mm above the
plane, is inside the arena. Measured from the background there, an animal standing in front of the
curve loses the curve's height, since the camera sees the animal and not the wall behind it; just
outside the arena the 3D test measures the same animal from the floor plane, so a rearing animal
showed a step the height of the curve where it crossed the arena's outline. ``wall_fillet`` builds,
once per recording, what the animal's crop is measured against instead, and the curve's height. Both
keep to the arena's rim, its pixels within ``FILLET_RIM_MM`` (35 mm) of the wall (``Arena.dist_to_wall_mm``):

- ``crop_background``: the height background, with the floor plane in place of the background on
  the rim's transparent-wall pixels: where the 3D test's ``static_wall`` is False (a depth in under
  35% of the sampled frames) and the floor plane is usable. No surface stands there, so the
  background holds whatever passed in front of the camera in the few frames that returned a depth;
  on a clear-walled arena that can be an animal rearing against the wall, tall enough to be taken
  for a static object, so static objects are not left out here.
- ``fillet``: ``floor plane - height background``, the curve's height, on the arena's pixels outside
  static objects where ``static_wall`` holds and it is over ``FILLET_MIN_MM`` (0.5 mm) and at most
  ``max(FLOOR_INLIER_MM + 5, 30)`` mm (a block standing against the wall rises higher); times
  ``clip((FILLET_RIM_MM - distance to the wall) / FILLET_FADE_MM, 0, 1)``, which is 1 up to 25 mm
  from the wall and falls to 0 at 35 mm, so the open floor's slight bow away from the fitted plane
  (a few mm) and the skirt of an object standing on it are left alone; 0 elsewhere.
- ``ramp_start``: ``max(FILLET_RAMP_MIN_MM, 2 * noise_sd)``, 6 mm unless the floor is noisier.

``restore_fillet`` adds the curve back where something stands in front of it: a height ``h``
measured from the crop background becomes ``h + w * fillet``, with ``w = clip((h - ramp_start) /
FILLET_RAMP_MM, 0, 1)`` and ``FILLET_RAMP_MM`` 10 mm. Flat floor (``fillet`` 0) keeps its height to
the bit; an empty curve (``h`` at most ``ramp_start``, the floor's noise) stays at its own height, so
a mask that spills onto the bare curve gains nothing; anything 10 mm past the ramp's start is
measured from the floor plane, as the 3D test's pixels outside the arena are.

``measured_heights`` gives one frame's heights over a patch for the animal's crop: ``(background +
drift) - depth``, with ``restore_fillet`` applied where the patch has a fillet, and 0 where the
depth or the background is missing.

``working_heights`` gives the heights the crop is cut from, with the height clip and the ceiling
the probe derived from the animal's size. Over a patch around the animal: ``measured_heights``;
pixels above the ceiling are dropped (a cable or a reflection, not animal) unless their blob is a
rearing animal's head: under 2,200 mm², and either accepted by the 3D test or at least 10 mm from the
wall, with at least 70% of the ring around it (4 mm wide) at animal heights (50 mm up to the
ceiling). What is left is clipped to ``[0, min(clip, ceiling)]``.

The segmenter's, the cable model's and the head and tail network's inputs are measured from the
height background, never the crop background, and with no fillet restored: the networks were trained
on those inputs, and the masks, centroids, cable and headings they give do not move.
"""

from __future__ import annotations

import cv2
import numpy as np

from moseq2_extract.depth.geometry import FLOOR_INLIER_MM, disk
from moseq2_extract.depth.roi3d import exterior_pixels
from moseq2_extract.depth.types import Heights, Stage1

__all__ = ["FILLET_FADE_MM", "FILLET_MIN_MM", "FILLET_RAMP_MIN_MM", "FILLET_RAMP_MM", "FILLET_RIM_MM",
           "fillet_max_mm", "height_background",
           "measured_heights", "restore_fillet", "ring_kernel", "segmenter_heights", "wall_fillet",
           "working_heights"]

#: A blob above the ceiling larger than this is never a head, in mm².
_HEAD_MAX_AREA_MM2 = 2200.0
_HEAD_MIN_WALL_DIST_MM = 10.0
_HEAD_RING_MM = 4.0
_HEAD_RING_MIN_HEIGHT_MM = 50.0
_HEAD_RING_FRACTION = 0.70
#: The background must stand more than this above the floor plane to be the wall's curved foot, in mm.
FILLET_MIN_MM = 0.5
#: The lowest a height measured in front of the curve can start being treated as occluding it, in mm.
FILLET_RAMP_MIN_MM = 6.0
#: How many of the floor's noise standard deviations the ramp starts at, when that is higher.
FILLET_RAMP_NOISE_SDS = 2.0
#: Over how many mm past its start the ramp adds the whole curve back.
FILLET_RAMP_MM = 10.0
#: How far from the wall the curve and the transparent wall are looked for, in mm.
FILLET_RIM_MM = 35.0
#: Over how many mm inside ``FILLET_RIM_MM`` the curve fades in from nothing to its whole height.
FILLET_FADE_MM = 10.0
_FLOOR_OK_MM = 100.0


def fillet_max_mm() -> float:
    """The highest the wall's curved foot can stand inside the arena, in mm: ``max(FLOOR_INLIER_MM + 5, 30)``."""
    return max(FLOOR_INLIER_MM + 5.0, 30.0)


def height_background(effective_mm: np.ndarray, arena_mask: np.ndarray,
                      floor_plane_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(background, usable)``: float32 and bool ``(H, W)``; see the module docstring."""
    usable = (effective_mm > 100.0) & np.isfinite(effective_mm)
    floor_ok = np.isfinite(floor_plane_mm) & (floor_plane_mm > 100.0)
    seam = np.asarray(arena_mask, dtype=bool) & ~usable & floor_ok
    background = np.ascontiguousarray(np.where(seam, floor_plane_mm, effective_mm), dtype=np.float32)
    return background, np.ascontiguousarray(usable | seam)


def wall_fillet(height_background_mm: np.ndarray, floor_plane_mm: np.ndarray, arena_mask: np.ndarray,
                dist_to_wall_mm: np.ndarray, static_object_mask: np.ndarray, static_wall: np.ndarray,
                noise_sd_mm: float) -> tuple[np.ndarray, np.ndarray, float]:
    """``(crop_background, fillet, ramp_start)``: float32 ``(H, W)``, float32 ``(H, W)`` and mm; see the module
    docstring.

    ``height_background_mm`` is ``height_background``'s; ``dist_to_wall_mm`` is ``Arena.dist_to_wall_mm``;
    ``static_wall`` is ``Roi3D.static_wall``; ``noise_sd_mm`` is ``Background.noise_sd_mm``. Every pixel the
    crop background moves to the floor plane is already usable in the height background (it is in the arena
    and the floor plane is usable there), so the two share ``height_background``'s ``usable``.
    """
    floor = np.asarray(floor_plane_mm, dtype=np.float32)
    background = np.asarray(height_background_mm, dtype=np.float32)
    arena = np.asarray(arena_mask, dtype=bool)
    distance = np.asarray(dist_to_wall_mm, dtype=np.float32)
    wall = np.asarray(static_wall, dtype=bool)
    floor_ok = np.isfinite(floor) & (floor > np.float32(_FLOOR_OK_MM))
    transparent = arena & ~wall & (distance <= np.float32(FILLET_RIM_MM)) & floor_ok
    crop_background = np.ascontiguousarray(np.where(transparent, floor, background), dtype=np.float32)
    curve = np.maximum(np.float32(0.0), floor - background)
    on_curve = (arena & ~np.asarray(static_object_mask, dtype=bool) & wall & (curve > np.float32(FILLET_MIN_MM))
                & (curve <= np.float32(fillet_max_mm())))
    fade = np.clip((np.float32(FILLET_RIM_MM) - distance) * np.float32(1.0 / FILLET_FADE_MM), np.float32(0.0),
                   np.float32(1.0))
    fillet = np.ascontiguousarray(np.where(on_curve, curve * fade, np.float32(0.0)), dtype=np.float32)
    ramp_start = max(FILLET_RAMP_MIN_MM, FILLET_RAMP_NOISE_SDS * float(noise_sd_mm))
    return crop_background, fillet, float(ramp_start)


def restore_fillet(heights: np.ndarray, fillet_mm: np.ndarray, ramp_start_mm: float) -> np.ndarray:
    """``heights``, float32 and measured from the crop background, with the wall's curved foot added back where
    something stands in front of it (module docstring), in place; ``fillet_mm`` is the curve's height at the same
    pixels. Returns ``heights``."""
    weight = (heights - np.float32(ramp_start_mm)) * np.float32(1.0 / FILLET_RAMP_MM)
    np.clip(weight, np.float32(0.0), np.float32(1.0), out=weight)
    weight *= fillet_mm
    heights += weight
    return heights


def measured_heights(raw: np.ndarray, background_mm: np.ndarray, background_valid: np.ndarray, drift_mm: float,
                     fillet_mm: np.ndarray | None = None,
                     ramp_start_mm: float = FILLET_RAMP_MIN_MM) -> tuple[np.ndarray, np.ndarray]:
    """``(heights, valid)``: float32 and bool over a patch, for the animal's crop; see the module docstring.

    Every array is the patch: the raw uint16 depths, the crop background and where it is usable, and the
    wall's curved foot (``Stage1.fillet_mm``; None or all 0 where the patch has none). ``ramp_start_mm`` is
    ``Stage1.fillet_ramp_start_mm``.
    """
    valid = (raw > 0) & background_valid
    heights = (background_mm + np.float32(drift_mm)) - raw.astype(np.float32)
    if fillet_mm is not None and np.any(fillet_mm):
        restore_fillet(heights, fillet_mm, ramp_start_mm)
    heights[~valid] = 0.0
    return heights, valid


def segmenter_heights(raw: np.ndarray, stage1: Stage1, drift_mm: float, y0: int = 0, x0: int = 0,
                      y1: int | None = None, x1: int | None = None, out: tuple[np.ndarray, np.ndarray] | None = None,
                      exterior: tuple[np.ndarray, np.ndarray] | None = None) -> Heights:
    """One frame's heights over the window ``[y0:y1, x0:x1]`` of the raw uint16 frame; see the module docstring.

    ``out`` is a preallocated ``(float32, uint8)`` pair of the window's shape to write into.
    ``exterior`` is the 3D test's ``(ys, xs)`` when the caller has already run it on this window.
    """
    height, width = raw.shape
    y1 = height if y1 is None else min(height, int(y1))
    x1 = width if x1 is None else min(width, int(x1))
    y0, x0 = max(0, int(y0)), max(0, int(x0))
    window = raw[y0:y1, x0:x1]
    if out is None:
        mm = np.empty(window.shape, dtype=np.float32)
        valid = np.empty(window.shape, dtype=np.uint8)
    else:
        mm, valid = out
    np.greater(window, 0, out=valid)
    valid &= stage1.height_background_valid[y0:y1, x0:x1]
    valid &= stage1.arena.mask[y0:y1, x0:x1]
    np.copyto(mm, window, casting="unsafe")
    np.subtract(stage1.height_background_mm[y0:y1, x0:x1], mm, out=mm)
    drift = np.float32(drift_mm)
    if drift_mm != 0.0:
        mm += drift
    mm *= valid
    ys, xs = exterior if exterior is not None else exterior_pixels(raw, drift_mm, stage1.roi3d, y0, x0, y1, x1)
    if xs.size:
        ly, lx = ys - y0, xs - x0
        mm[ly, lx] = (stage1.arena.floor_plane_mm[ys, xs] + drift) - raw[ys, xs].astype(np.float32)
        valid[ly, lx] = 1
    return Heights(mm=mm, valid=valid, y0=y0, x0=x0, exterior_y=ys, exterior_x=xs, drift_mm=float(drift_mm))


def ring_kernel(mm_per_px: float) -> np.ndarray:
    """The structuring element of the ring around a blob above the ceiling, about 4 mm wide."""
    return disk(max(1, int(round(_HEAD_RING_MM / max(mm_per_px, 0.25)))))


def working_heights(raw: np.ndarray, background_mm: np.ndarray, background_valid: np.ndarray, region: np.ndarray,
                    dist_to_wall_mm: np.ndarray, drift_mm: float, *, clip_mm: float, ceiling_mm: float,
                    mm_per_px: float, exterior: np.ndarray | None = None, kernel: np.ndarray | None = None,
                    fillet_mm: np.ndarray | None = None,
                    fillet_ramp_start_mm: float = FILLET_RAMP_MIN_MM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(heights, valid, rejected)`` over a patch; see the module docstring.

    Every array argument is the patch: the raw uint16 depths, the crop background and where it is usable,
    the region the animal may occupy (the segmentation mask, with any accepted exterior pixels), the
    distance to the wall, ``exterior``, the pixels the 3D test accepted (None when it was not run), and
    ``fillet_mm``, the wall's curved foot (None where the patch has none). ``mm_per_px`` is
    ``Arena.mm_per_px``; ``kernel`` is ``ring_kernel(mm_per_px)`` when precomputed;
    ``fillet_ramp_start_mm`` is ``Stage1.fillet_ramp_start_mm``. ``rejected`` marks the pixels dropped for
    standing above the ceiling.
    """
    heights, valid = measured_heights(raw, background_mm, background_valid, drift_mm, fillet_mm, fillet_ramp_start_mm)
    rejected = region & valid & (heights > ceiling_mm)
    if np.any(rejected):
        rejected = rejected.copy()
        kernel = ring_kernel(mm_per_px) if kernel is None else kernel
        n, labels, stats, _ = cv2.connectedComponentsWithStats(rejected.astype(np.uint8))
        px_area = mm_per_px * mm_per_px
        for label in range(1, n):
            if float(stats[label, cv2.CC_STAT_AREA]) * px_area > _HEAD_MAX_AREA_MM2:
                continue
            blob = labels == label
            rearing_outside = exterior is not None and bool(np.any(blob & exterior))
            if not rearing_outside and float(np.min(dist_to_wall_mm[blob])) < _HEAD_MIN_WALL_DIST_MM:
                continue
            ring = (cv2.dilate(blob.astype(np.uint8), kernel) > 0) & ~blob & region
            n_ring = int(np.count_nonzero(ring))
            if n_ring:
                body = ring & valid & (heights >= _HEAD_RING_MIN_HEIGHT_MM) & (heights <= ceiling_mm)
                if float(np.count_nonzero(body)) / n_ring >= _HEAD_RING_FRACTION:
                    rejected[blob] = False
    working = np.clip(heights, 0.0, min(float(clip_mm), float(ceiling_mm)))
    working[rejected] = 0.0
    return working, valid, rejected
