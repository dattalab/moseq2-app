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

``working_heights`` gives the heights the crop is cut from, with the height clip and the ceiling
the probe derived from the animal's size. Over a patch around the animal: ``(background + drift) -
depth`` where both hold a depth, 0 elsewhere; pixels above the ceiling are dropped (a cable or a
reflection, not animal) unless their blob is a rearing animal's head: under 2,200 mm², and either
accepted by the 3D test or at least 10 mm from the wall, with at least 70% of the ring around it (4
mm wide) at animal heights (50 mm up to the ceiling). What is left is clipped to
``[0, min(clip, ceiling)]``.
"""

from __future__ import annotations

import cv2
import numpy as np

from moseq2_extract.depth.geometry import disk
from moseq2_extract.depth.roi3d import exterior_pixels
from moseq2_extract.depth.types import Heights, Stage1

__all__ = ["height_background", "ring_kernel", "segmenter_heights", "working_heights"]

#: A blob above the ceiling larger than this is never a head, in mm².
_HEAD_MAX_AREA_MM2 = 2200.0
_HEAD_MIN_WALL_DIST_MM = 10.0
_HEAD_RING_MM = 4.0
_HEAD_RING_MIN_HEIGHT_MM = 50.0
_HEAD_RING_FRACTION = 0.70


def height_background(effective_mm: np.ndarray, arena_mask: np.ndarray,
                      floor_plane_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(background, usable)``: float32 and bool ``(H, W)``; see the module docstring."""
    usable = (effective_mm > 100.0) & np.isfinite(effective_mm)
    floor_ok = np.isfinite(floor_plane_mm) & (floor_plane_mm > 100.0)
    seam = np.asarray(arena_mask, dtype=bool) & ~usable & floor_ok
    background = np.ascontiguousarray(np.where(seam, floor_plane_mm, effective_mm), dtype=np.float32)
    return background, np.ascontiguousarray(usable | seam)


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
                    mm_per_px: float, exterior: np.ndarray | None = None,
                    kernel: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(heights, valid, rejected)`` over a patch; see the module docstring.

    Every array argument is the patch: the raw uint16 depths, the background and where it is usable,
    the region the animal may occupy (the segmentation mask, with any accepted exterior pixels), the
    distance to the wall, and ``exterior``, the pixels the 3D test accepted (None when it was not run).
    ``mm_per_px`` is ``Arena.mm_per_px``; ``kernel`` is ``ring_kernel(mm_per_px)`` when precomputed.
    ``rejected`` marks the pixels dropped for standing above the ceiling.
    """
    valid = (raw > 0) & background_valid
    heights = (background_mm + np.float32(drift_mm)) - raw.astype(np.float32)
    heights[~valid] = 0.0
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
