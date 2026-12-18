"""One frame of the cabled track: the animal's crop, with the cable model's masks carried into it.

``cabled_frame`` takes the cable model's output for a frame (``refiner.Refined``) and the blob chosen
as the animal (``select.Selection``). A frame whose blob has fewer than ``MIN_BODY_PX`` (25) grid
pixels has no animal (``CabledFrame.found`` False). Otherwise:

1. **Where.** The blob's uniform silhouette (``select.silhouette_moments``) gives its centroid and
   axis on the grid; the grid's affine (``ArenaGrid.grid_to_raw``) takes the centroid to the image.
   The floor under it is ``floor_plane + drift``.
2. **How high.** The body's height is the median, over blob pixels that are valid and not cable, of
   the frame's height channel clipped to ``[0, HEIGHT_CAP_MM]``; with fewer than 10 such pixels, the
   median of the height prior over the blob. The animal's depth is
   ``max(floor - min(height, HEIGHT_CAP_MM), 200)`` mm, which sets the image pixel's size there.
   Length and width are the silhouette's, in grid pixels times ``ArenaGrid.effective_mm_per_px`` times
   ``depth / floor depth``.
3. **The patch.** The square of the image from ``floor(x) - r`` to ``ceil(x) + r`` around the
   centroid ``(x, y)``, with ``r = ceil(0.72 * crop side in mm / pixel) + 4`` and the pixel the
   smaller of its two sides at the animal's depth (at least 0.25 mm): the crop's corners lie
   ``0.71`` crop sides from its centre, so the patch holds every pixel the crop reads. The body mask
   (bilinear, at least half covered) and the cable mask (nearest) are brought from the window to the
   patch. Pixels outside the arena the 3D arena test accepted (``roi3d.exterior_pixels``, as the
   frame's packing ran it, or over the patch) are measured from the floor plane; the body loses the
   ones it rejects.
4. **Heights over the patch.** ``h = (background + drift) - depth`` where the depth and the
   background are both valid, measured from the crop background (``Stage1.crop_background_mm``) with
   the wall's curved foot added back in front of it (``heights.measured_heights``), clipped to
   ``[0, HEIGHT_CAP_MM]``, and 0 elsewhere. A body pixel is *covered* when it is cable or has no valid
   depth. The crop's two height images: ``heights``, the
   body's ``h``; and ``prior_heights``, the body's ``h`` with covered pixels taking the height prior,
   brought from the window to the patch (bilinear) whenever any body pixel is covered, whether by the
   cable or by a hole in the depth.
5. **The crop.** ``crop_size_px`` pixels of ``pixel_size_mm`` at the animal's depth, centred on the
   centroid and rotated to the axis (``heading.flip.crop_matrix``): the two height images and the
   body mask in one bilinear warp (the mask at least half covered), the masks below in one
   nearest-neighbour warp of their flag bits, and the heights zeroed off the body.
   ``flags`` packs the crop's masks: ``FLAG_BODY``, ``FLAG_CABLE`` (covered, on the body), ``FLAG_SEED``
   (the cable model's cable, on the body), ``FLAG_EXTERIOR`` (the cable model's cable anywhere).
   For the soft outline (``crop.outline_weight``): ``outline_mm``, the heights off the body where a depth
   was held and the pixel is neither cable nor outside the arena unaccepted, warped bilinearly with the
   others; and ``outline_weight``, from the cable model's body logits brought onto the crop the same
   way (-30 beyond the window), 0 off the body on the cable model's cable.
6. **What the repair's fit reads.** ``body_px`` and ``cable_px``, the crop's body and covered pixels;
   ``cable_fraction``, their ratio; ``max_height_mm`` and ``height_p90_mm`` over the body's
   ``heights``; ``exterior_touch``, whether a cable blob of at least 6 crop pixels outside the body
   comes within 2 pixels of it; ``area_mm2``, the body's pixels times the crop pixel's area.

``CabledFrame.window_arrays`` brings the body mask, the cable mask and the height prior onto any image
window, as step 3 does, for the head and tail network's crop: on ``FlipCropper.window``, they are
``FlipCropper.raw_channels``' ``mask``, ``cable_mask`` and ``cable_height_mm``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from moseq2_extract.depth.cable.refiner import Refined
from moseq2_extract.depth.cable.select import Selection, silhouette_moments
from moseq2_extract.depth.crop import outline_weight
from moseq2_extract.depth.heading.flip import crop_matrix, grid_mask_to_window
from moseq2_extract.depth.heights import measured_heights
from moseq2_extract.depth.roi3d import exterior_pixels
from moseq2_extract.depth.types import ArenaGrid, Probe, Stage1

__all__ = ["FLAG_BODY", "FLAG_CABLE", "FLAG_EXTERIOR", "FLAG_SEED", "HEIGHT_CAP_MM", "MIN_BODY_PX", "CabledFrame",
           "cabled_frame", "decode_flags", "exterior_touch", "keep_components"]

#: The cabled track's height cap: a mouse's heights are clipped to this, in mm.
HEIGHT_CAP_MM = 155.0
#: The smallest blob, in grid pixels, that is an animal.
MIN_BODY_PX = 25
FLAG_BODY = np.uint8(1)
FLAG_CABLE = np.uint8(2)
FLAG_SEED = np.uint8(4)
FLAG_EXTERIOR = np.uint8(8)
#: Cable blobs smaller than this, in crop pixels, are noise.
MIN_CABLE_BLOB_PX = 6
_MIN_DEPTH_MM = 200.0
_FLOOR_FALLBACK_MM = 200.0
#: The patch reaches this many crop sides from the centroid, plus ``_PATCH_PAD_PX`` pixels.
_PATCH_REACH = 0.72
_PATCH_PAD_PX = 4
_MIN_PIXEL_MM = 0.25
_MIN_CLEAN_PX = 10
_LINEAR = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
_NEAREST = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
_TOUCH_KERNEL = np.ones((5, 5), dtype=np.uint8)


@dataclass
class CabledFrame:
    """One frame of the cabled track (module docstring). Scalars are NaN, and images absent, when
    ``found`` is False.

    ``centroid_px`` ``(x, y)`` in the image; ``centroid_mm`` from the optical axis at the animal's depth;
    ``z_mouse_mm``; ``axis_rad``, the silhouette's axis in the image (the crop's rotation);
    ``length_mm``, ``width_mm``, ``elongation``; ``area_mm2``; the fit's scalars; and the crop's float32
    ``heights``, ``prior_heights``, ``outline_mm`` and ``outline_weight`` and uint8 ``flags``. ``origin``, ``grid_mask``, ``cable_mask`` and
    ``height_prior_mm`` are the window's, for ``window_arrays``.
    """

    index: int
    found: bool
    centroid_px: tuple[float, float] = (math.nan, math.nan)
    centroid_mm: tuple[float, float] = (math.nan, math.nan)
    z_mouse_mm: float = math.nan
    axis_rad: float = math.nan
    length_mm: float = math.nan
    width_mm: float = math.nan
    elongation: float = math.nan
    area_mm2: float = math.nan
    body_px: float = 0.0
    cable_px: float = 0.0
    cable_fraction: float = 0.0
    max_height_mm: float = 0.0
    height_p90_mm: float = math.nan
    exterior_touch: bool = False
    heights: np.ndarray | None = None
    prior_heights: np.ndarray | None = None
    flags: np.ndarray | None = None
    outline_mm: np.ndarray | None = None
    outline_weight: np.ndarray | None = None
    origin: tuple[int, int] = (0, 0)
    grid_mask: np.ndarray | None = None
    cable_mask: np.ndarray | None = None
    height_prior_mm: np.ndarray | None = None

    def window_arrays(self, grid: ArenaGrid, window: tuple[int, int, int, int]) -> tuple[np.ndarray, ...]:
        """``(body, cable, height_prior_mm)`` on the image window ``(y0, x0, y1, x1)``: bool, bool and float32."""
        y0, x0, y1, x1 = window
        to_window = _window_to_image(grid, self.origin, x0, y0)
        size = (x1 - x0, y1 - y0)
        body = grid_mask_to_window(self.grid_mask, self.origin, grid, window)
        cable = cv2.warpAffine(self.cable_mask.astype(np.uint8) * 255, to_window, size,
                               flags=cv2.INTER_NEAREST) >= 128
        prior = cv2.warpAffine(self.height_prior_mm.astype(np.float32), to_window, size, flags=cv2.INTER_LINEAR)
        return body, cable, prior


def _window_to_image(grid: ArenaGrid, origin: tuple[int, int], x0: int, y0: int) -> np.ndarray:
    """The affine from window pixels at ``origin`` on the grid to image pixels offset by ``(x0, y0)``."""
    ax, tx = float(grid.grid_to_raw[0, 0]), float(grid.grid_to_raw[0, 2])
    ay, ty = float(grid.grid_to_raw[1, 1]), float(grid.grid_to_raw[1, 2])
    u0, v0 = origin
    return np.array([[ax, 0.0, ax * u0 + tx - x0], [0.0, ay, ay * v0 + ty - y0]], dtype=np.float32)


def keep_components(mask: np.ndarray, min_area: int = MIN_CABLE_BLOB_PX) -> np.ndarray:
    """``mask`` with only its 8-connected components of at least ``min_area`` pixels."""
    if not np.any(mask):
        return np.zeros(mask.shape, dtype=bool)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n_labels, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= int(min_area)
    return keep[labels]


def exterior_touch(cable: np.ndarray, body: np.ndarray) -> np.ndarray:
    """The body pixels within 2 pixels of a cable blob of at least ``MIN_CABLE_BLOB_PX`` pixels; empty when
    there is none."""
    blobs = keep_components(cable)
    if not np.any(blobs):
        return blobs
    return (cv2.dilate(blobs.astype(np.uint8), _TOUCH_KERNEL) > 0) & body


def decode_flags(flags: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(body, cable, seed, exterior)`` bool masks from crop ``flags``."""
    return (flags & FLAG_BODY) > 0, (flags & FLAG_CABLE) > 0, (flags & FLAG_SEED) > 0, (flags & FLAG_EXTERIOR) > 0


def cabled_frame(refined: Refined, selection: Selection, raw: np.ndarray, drift_mm: float, stage1: Stage1,
                 grid: ArenaGrid, probe: Probe, exterior: tuple[np.ndarray, np.ndarray] | None = None) -> CabledFrame:
    """One frame's ``CabledFrame`` (module docstring).

    ``raw``: the uint16 depth frame. ``drift_mm``: the floor drift. ``probe``: the recording's probe, for
    the output crop's size and pixel. ``exterior``: ``(ys, xs)``, the image pixels the 3D arena test
    accepted when the frame was packed, or None to run the test over the patch.
    """
    mask = selection.mask
    if int(np.count_nonzero(mask)) < MIN_BODY_PX:
        return CabledFrame(index=refined.index, found=False)
    intrinsics = stage1.intrinsics
    arena = stage1.arena
    u0, v0 = refined.origin
    gx, gy, length_px, width_px, axis, elongation = silhouette_moments(mask)
    ax, tx = float(grid.grid_to_raw[0, 0]), float(grid.grid_to_raw[0, 2])
    ay, ty = float(grid.grid_to_raw[1, 1]), float(grid.grid_to_raw[1, 2])
    cx = float(ax * (gx + u0) + tx)
    cy = float(ay * (gy + v0) + ty)
    height, width = raw.shape
    icx = int(np.clip(round(cx), 0, width - 1))
    icy = int(np.clip(round(cy), 0, height - 1))
    floor_mm = float(arena.floor_plane_mm[icy, icx]) + float(drift_mm)

    cable = refined.cable
    prior = refined.height_prior_mm
    clean = mask & refined.valid & ~cable
    if int(clean.sum()) >= _MIN_CLEAN_PX:
        body_height = float(np.median(np.clip(refined.height_mm, 0.0, HEIGHT_CAP_MM)[clean]))
    else:
        body_height = float(np.median(prior[mask]))
    z_mouse = max(floor_mm - min(body_height, HEIGHT_CAP_MM), _MIN_DEPTH_MM)
    sx, sy = intrinsics.mm_per_px(z_mouse)
    depth_scale = z_mouse / max(float(arena.floor_depth_mm), _FLOOR_FALLBACK_MM)
    x_mm, y_mm = intrinsics.px_to_mm(cx, cy, z_mouse)

    size = int(probe.crop_size_px)
    pixel_mm = float(probe.pixel_size_mm)
    reach = int(math.ceil(_PATCH_REACH * size * pixel_mm / max(min(sx, sy), _MIN_PIXEL_MM))) + _PATCH_PAD_PX
    px0, px1 = max(0, math.floor(cx) - reach), min(width, math.ceil(cx) + reach)
    py0, py1 = max(0, math.floor(cy) - reach), min(height, math.ceil(cy) + reach)
    patch = (px1 - px0, py1 - py0)

    to_patch = _window_to_image(grid, refined.origin, px0, py0)
    body_p = grid_mask_to_window(mask, refined.origin, grid, (py0, px0, py1, px1))
    if np.any(cable):
        cable_p = cv2.warpAffine(cable.astype(np.uint8) * 255, to_patch, patch, flags=cv2.INTER_NEAREST) >= 128
    else:
        cable_p = np.zeros((patch[1], patch[0]), dtype=bool)

    depth = raw[py0:py1, px0:px1]
    background = stage1.crop_background_mm[py0:py1, px0:px1]
    usable = stage1.height_background_valid[py0:py1, px0:px1]
    outside = ~arena.mask[py0:py1, px0:px1]
    ey, ex = exterior if exterior is not None else exterior_pixels(raw, drift_mm, stage1.roi3d, py0, px0, py1, px1)
    accepted = np.zeros(depth.shape, dtype=bool)
    if ex.size > 0:
        inside = (ey >= py0) & (ey < py1) & (ex >= px0) & (ex < px1)
        if np.any(inside):
            accepted[ey[inside] - py0, ex[inside] - px0] = True
    rearing = body_p & outside & accepted
    if np.any(rearing):
        background = np.where(rearing, arena.floor_plane_mm[py0:py1, px0:px1], background)
        usable = usable | rearing
    rejected = outside & ~accepted
    if np.any(body_p & rejected):
        body_p = body_p & ~rejected

    h, valid = measured_heights(depth, background, usable, drift_mm, stage1.fillet_mm[py0:py1, px0:px1],
                                stage1.fillet_ramp_start_mm)
    np.clip(h, 0.0, HEIGHT_CAP_MM, out=h)
    covered = (cable_p | ~valid) & body_p
    seed = cable_p & body_p
    measured = np.where(body_p, h, 0.0).astype(np.float32)
    if np.any(covered):
        prior_p = cv2.warpAffine(prior.astype(np.float32), to_patch, patch, flags=cv2.INTER_LINEAR)
        with_prior = np.where(body_p, np.where(covered, prior_p, h), 0.0).astype(np.float32)
    else:
        with_prior = measured

    off_body = np.where(valid & ~rejected & ~cable_p, h, 0.0).astype(np.float32)
    to_crop = crop_matrix(cx - px0, cy - py0, axis, z_mouse, intrinsics, size, pixel_mm)
    out = (size, size)
    linear = cv2.warpAffine(np.dstack((measured, with_prior, body_p.astype(np.float32), off_body)), to_crop, out,
                            flags=_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    logits_p = cv2.warpAffine(refined.body_logits.astype(np.float32), to_patch, patch, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=-30.0)
    c_logits = cv2.warpAffine(logits_p, to_crop, out, flags=_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=-30.0)
    bits = (covered.astype(np.uint8) * FLAG_CABLE) | (seed.astype(np.uint8) * FLAG_SEED) \
        | (cable_p.astype(np.uint8) * FLAG_EXTERIOR)
    nearest = cv2.warpAffine(bits, to_crop, out, flags=_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    c_heights, c_prior = linear[:, :, 0], linear[:, :, 1]
    c_body = linear[:, :, 2] >= 0.5
    c_cable = ((nearest & FLAG_CABLE) > 0) & c_body
    c_seed = ((nearest & FLAG_SEED) > 0) & c_body
    c_exterior = (nearest & FLAG_EXTERIOR) > 0
    c_outline = np.where(c_body, 0.0, linear[:, :, 3]).astype(np.float32)
    c_weight = outline_weight(c_logits, c_body, exclude=c_exterior)
    c_heights = np.where(c_body, c_heights, 0.0).astype(np.float32)
    c_prior = np.where(c_body, c_prior, 0.0).astype(np.float32)
    flags = ((c_body.astype(np.uint8) * FLAG_BODY) | (c_cable.astype(np.uint8) * FLAG_CABLE)
             | (c_seed.astype(np.uint8) * FLAG_SEED) | (c_exterior.astype(np.uint8) * FLAG_EXTERIOR))

    body_px = float(np.count_nonzero(c_body))
    cable_px = float(np.count_nonzero(c_cable))
    on_body = c_heights[c_body]
    touch = bool(np.any(c_exterior) and np.any(c_body) and np.any(exterior_touch(c_exterior, c_body)))
    grid_mm = float(grid.effective_mm_per_px)
    return CabledFrame(
        index=refined.index, found=True, centroid_px=(cx, cy), centroid_mm=(float(x_mm), float(y_mm)),
        z_mouse_mm=float(z_mouse), axis_rad=float(axis), length_mm=float(length_px * grid_mm * depth_scale),
        width_mm=float(width_px * grid_mm * depth_scale), elongation=float(elongation),
        area_mm2=body_px * pixel_mm ** 2,
        body_px=body_px, cable_px=cable_px, cable_fraction=cable_px / max(body_px, 1.0),
        max_height_mm=float(on_body.max()) if on_body.size else 0.0,
        height_p90_mm=float(np.percentile(on_body, 90)) if on_body.size else math.nan,
        exterior_touch=touch, heights=c_heights, prior_heights=c_prior, flags=flags, outline_mm=c_outline,
        outline_weight=c_weight, origin=refined.origin,
        grid_mask=mask, cable_mask=cable, height_prior_mm=prior)
