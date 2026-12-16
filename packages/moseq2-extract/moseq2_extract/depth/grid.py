"""The segmenter's grid: a fixed square of pixels centred on the arena, at a fixed size in mm.

Every camera and mount height maps onto the same grid, so the segmenter always sees the floor at the
pixel size it was trained on. ``build_arena_grid`` centres the grid on the arena's bounding box and
scales the image by the pixel size at the floor's depth: grid ``u = half + (x - cx) * sx / e`` and
``v = half + (y - cy) * sy / e``, with ``half = (size - 1) / 2``, ``(sx, sy)`` the image pixel's size at
the floor and ``e = mm_per_px / scale`` the floor distance one grid pixel spans. The grid scale is 1.0
for mice and 0.45 for rats, whose arenas are larger.

The wall channel is the signed distance from each grid pixel to the arena's edge (positive inside),
in grid pixels times the nominal ``mm_per_px`` (whatever the scale, as in training), over 40 mm,
clipped to ``[-0.5, 1.0]``.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from moseq2_extract.depth import model_contract
from moseq2_extract.depth.types import Arena, ArenaGrid, Intrinsics

__all__ = ["build_arena_grid"]

#: The arena fits on the grid when its bounding box exceeds the grid by no more than this, in mm.
_FIT_SLACK_MM = 4.0


def build_arena_grid(arena: Arena, intrinsics: Intrinsics, scale: float = model_contract.GRID_SCALE_MOUSE,
                     size: int = model_contract.GRID_SIZE,
                     mm_per_px: float = model_contract.GRID_MM_PER_PX) -> ArenaGrid:
    """The grid over ``arena`` at grid scale ``scale``; see the module docstring."""
    mask = np.asarray(arena.mask, dtype=bool)
    height, width = mask.shape
    sx, sy = intrinsics.mm_per_px(arena.floor_depth_mm)
    effective = float(mm_per_px) / max(float(scale), 0.1)
    ys, xs = np.nonzero(mask)
    if xs.size:
        cx = 0.5 * (float(xs.min()) + float(xs.max()))
        cy = 0.5 * (float(ys.min()) + float(ys.max()))
        arena_size = ((float(xs.max() - xs.min()) + 1.0) * sx, (float(ys.max() - ys.min()) + 1.0) * sy)
    else:
        cx, cy = width / 2.0, height / 2.0
        arena_size = (0.0, 0.0)
    fov = float(size) * effective
    fits = arena_size[0] <= fov + _FIT_SLACK_MM and arena_size[1] <= fov + _FIT_SLACK_MM

    half = (size - 1) / 2.0
    ax, ay = sx / effective, sy / effective
    raw_to_grid = np.array([[ax, 0.0, half - cx * ax], [0.0, ay, half - cy * ay]], dtype=np.float32)
    grid_to_raw = cv2.invertAffineTransform(raw_to_grid).astype(np.float32)

    inside = cv2.warpAffine(mask.astype(np.uint8), raw_to_grid, (size, size), flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    d_in = ndimage.distance_transform_edt(inside).astype(np.float32)
    d_out = ndimage.distance_transform_edt(~inside).astype(np.float32)
    signed_mm = (d_in - d_out) * float(mm_per_px)
    wall = np.clip(signed_mm / model_contract.WALL_CHANNEL_DIVISOR_MM, *model_contract.WALL_CHANNEL_RANGE)
    return ArenaGrid(size=size, mm_per_px=float(mm_per_px), scale=float(scale), effective_mm_per_px=effective,
                     raw_to_grid=raw_to_grid, grid_to_raw=grid_to_raw, raw_shape=(height, width),
                     wall_channel=wall.astype(np.float32), arena_size_mm=arena_size, fits=bool(fits))
