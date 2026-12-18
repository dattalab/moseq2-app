"""The 3D arena membership test: which pixels outside the 2D arena mask belong to an animal rearing at the wall.

Seen from above, an animal standing ``h`` mm tall near the wall of an arena of radius ``R`` projects
about ``R h / (Z - h)`` beyond the floor's outline in the image, 40-85 mm for a rearing rat, so the 2D
arena mask cuts off its head. ``build_roi3d`` prepares, once per recording, what ``exterior_pixels``
needs to put those pixels back without letting in wall reflections:

- the floor plane in camera coordinates, from the fitted floor (``n · P = d``, by SVD on up to
  about 4,000 floor points);
- the band outside the arena (within 120 mm of its edge) where a rearing animal can project, and per
  band pixel the depth range an animal's pixel can have there: between 20 and 300 mm above the floor,
  and at least 20 mm in front of an opaque wall;
- which band pixels are opaque wall (a background depth above 100 mm in at least 35% of the sampled
  frames; a transparent or black wall returns none) and, for each, where the wall itself meets the
  floor plane.

``exterior_pixels`` then, for one frame and window:

1. Keeps band pixels whose depth, corrected for drift, is in their range (a first pass on the raw
   integers with bounds widened by 45 mm avoids converting the window, when the drift is within
   44 mm). A window without a band pixel, the usual case while the animal is away from the wall,
   is recognised from the band's integral image without reading the frame; a window more than 1.5
   times larger than the whole band (the full-arena pass) runs the first pass over the list of band
   pixels instead of every pixel of the window. Both find the same pixels in the same order.
2. Drops each kept pixel's 3D point straight onto the floor plane and keeps it when that foot lands
   inside the arena, and in front of an opaque wall, at least 8 mm further inside than the wall's
   own foot.
3. Keeps only pixels connected to the animal inside the arena. Seeds are pixels inside the arena at
   least 18 mm above the floor (and, over an opaque surface, 12 mm in front of the background),
   grouped into components of at least ``Roi3D.min_seed_area_mm2`` with 70 mm² at least 16 mm in from
   the wall. From each seed, candidates join one step at a time (up to 55) when a neighbour within 2
   pixels already joined and their depths differ by at most 30 mm. In front of an opaque wall a
   candidate must also be no taller than the whole seed component's 95th-percentile height plus
   ``max(25, min(100, 0.50 (h95 - 25)))``, so a glossy wall's reflection of a walking animal stays
   out. The 70 mm² part 16 mm in only says an animal is there: an animal rearing steeply against the
   wall has its chest and head within 16 mm of it and only its haunches further in, so the height is
   taken over the whole component.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from scipy import ndimage

from moseq2_extract.depth.types import Arena, Intrinsics, Roi3D

__all__ = ["build_roi3d", "exterior_pixels", "with_min_seed_area"]

#: A band pixel is opaque wall when the background held a depth in at least this fraction of the samples.
STATIC_WALL_FRACTION = 0.35
#: How far outside the arena a rearing animal can project, in mm.
OUTER_BAND_MM = 120.0
#: The ``Roi3D`` thresholds, each described in ``types``.
WALL_FOREGROUND_MM = 20.0
WALL_FOOT_MARGIN_MM = 8.0
MIN_REAR_HEIGHT_MM = 20.0
MAX_REAR_HEIGHT_MM = 300.0
MAX_STEP_MM = 30.0
MIN_SEED_AREA_MM2 = 150.0
#: The widening of the integer first-pass bounds, in mm, and the largest drift it covers.
_U16_MARGIN_MM = 45.0
_U16_MAX_DRIFT_MM = 44.0
_SEED_HEIGHT_MM = 18.0
_SEED_FOREGROUND_MM = 12.0
_CORE_DIST_MM = 16.0
_CORE_AREA_MM2 = 70.0
_BRIDGE_PX = 2
_MAX_STEPS = 55
_EMPTY = np.empty((0,), dtype=np.int32)
#: A window larger than this many times the band's pixel count takes the band's pixel list for step 1.
_SPARSE_WINDOW_RATIO = 1.5


def _floor_normal(floor_plane_mm, mask, intrinsics):
    """``(nx, ny, nz, d)``: the floor plane ``n · P = d`` in camera coordinates, ``nz > 0``."""
    ys, xs = np.nonzero(mask)
    if xs.size < 20:
        return 0.0, 0.0, 1.0, float(np.nanmedian(floor_plane_mm))
    step = max(1, xs.size // 4000)
    x = xs[::step].astype(np.float64)
    y = ys[::step].astype(np.float64)
    z = floor_plane_mm[ys[::step], xs[::step]].astype(np.float64)
    ok = np.isfinite(z) & (z > 100.0)
    x, y, z = x[ok], y[ok], z[ok]
    points = np.stack([(x - intrinsics.cx) * (z / intrinsics.fx), (y - intrinsics.cy) * (z / intrinsics.fy), z], axis=1)
    mean = points.mean(axis=0)
    normal = np.linalg.svd(points - mean, full_matrices=False)[2][-1]
    if normal[2] < 0:
        normal = -normal
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    return float(normal[0]), float(normal[1]), float(normal[2]), float(np.dot(normal, mean))


def _foot(rx, ry, z, normal, d, intrinsics, height, width, clip):
    """Image pixel ``(u, v)`` where each 3D point drops onto the plane ``n · P = d``."""
    nx, ny, nz = (np.float32(v) for v in normal)
    px, py, pz = rx * z, ry * z, z
    h_perp = np.float32(d) - (nx * px + ny * py + nz * pz)
    fx_, fy_ = px + h_perp * nx, py + h_perp * ny
    fz_ = np.maximum(pz + h_perp * nz, np.float32(100.0))
    u = np.rint(np.float32(intrinsics[2]) + np.float32(intrinsics[0]) * (fx_ / fz_)).astype(np.int32)
    v = np.rint(np.float32(intrinsics[3]) + np.float32(intrinsics[1]) * (fy_ / fz_)).astype(np.int32)
    if clip:
        return np.clip(u, 0, width - 1), np.clip(v, 0, height - 1)
    return u, v


def build_roi3d(background_mm: np.ndarray, arena: Arena, intrinsics: Intrinsics,
                valid_fraction: np.ndarray | None = None) -> Roi3D:
    """The tables ``exterior_pixels`` reads; see the module docstring. ``background_mm`` is the quantile
    background (``Background.depth_mm``), walls included."""
    mask = np.asarray(arena.mask, dtype=bool)
    height, width = mask.shape
    mm_px = max(intrinsics.mean_mm_per_px(arena.floor_depth_mm), 0.2)
    d_in = ndimage.distance_transform_edt(mask).astype(np.float32)
    d_out = ndimage.distance_transform_edt(~mask).astype(np.float32)
    signed = (d_in - d_out) * np.float32(mm_px)
    band = ~mask & (signed >= -OUTER_BAND_MM)

    nx, ny, nz, d = _floor_normal(arena.floor_plane_mm, mask, intrinsics)
    cols = ((np.arange(width, dtype=np.float32) - np.float32(intrinsics.cx)) / np.float32(intrinsics.fx))
    rows = ((np.arange(height, dtype=np.float32) - np.float32(intrinsics.cy)) / np.float32(intrinsics.fy))
    rays_x = np.broadcast_to(cols[None, :], (height, width)).copy()
    rays_y = np.broadcast_to(rows[:, None], (height, width)).copy()

    bg = np.asarray(background_mm).astype(np.float32, copy=False)
    bg_valid = np.isfinite(bg) & (bg > 100.0)
    if valid_fraction is not None:
        static_wall = bg_valid & (np.asarray(valid_fraction, dtype=np.float32) >= STATIC_WALL_FRACTION)
    else:
        static_wall = bg_valid.copy()

    wall_foot = np.full((height, width), -999.0, dtype=np.float32)
    wy, wx = np.nonzero(band & static_wall)
    if wx.size:
        uf, vf = _foot(rays_x[wy, wx], rays_y[wy, wx], bg[wy, wx], (nx, ny, nz), d,
                       (intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy), height, width, clip=True)
        wall_foot[wy, wx] = signed[vf, uf]

    floor = np.asarray(arena.floor_plane_mm).astype(np.float32, copy=False)
    z_lo = np.full((height, width), np.float32(1e9), dtype=np.float32)
    z_hi = np.full((height, width), np.float32(-1e9), dtype=np.float32)
    z_lo_u16 = np.full((height, width), 65535, dtype=np.uint16)
    z_hi_u16 = np.zeros((height, width), dtype=np.uint16)
    if np.any(band):
        lo = np.maximum(np.float32(1.0), floor[band] - np.float32(MAX_REAR_HEIGHT_MM))
        hi_floor = floor[band] - np.float32(MIN_REAR_HEIGHT_MM)
        hi = np.where(static_wall[band], np.minimum(hi_floor, bg[band] - np.float32(WALL_FOREGROUND_MM)), hi_floor)
        z_lo[band] = lo
        z_hi[band] = hi
        z_lo_u16[band] = np.clip(np.floor(lo - _U16_MARGIN_MM), 1.0, 65534.0).astype(np.uint16)
        z_hi_u16[band] = np.clip(np.ceil(hi + _U16_MARGIN_MM), 0.0, 65534.0).astype(np.uint16)
    band_ys, band_xs = np.nonzero(band)

    return Roi3D(shape=(height, width), fx=float(intrinsics.fx), fy=float(intrinsics.fy), cx=float(intrinsics.cx),
                 cy=float(intrinsics.cy), normal=(nx, ny, nz), plane_offset=d, mm_per_px=float(mm_px), rays_x=rays_x,
                 rays_y=rays_y, floor_plane_mm=floor, background_mm=bg, background_valid=bg_valid,
                 static_wall=static_wall, wall_foot_dist_mm=wall_foot, arena_mask=mask, outer_band=band,
                 signed_dist_mm=signed, z_lo_mm=z_lo, z_hi_mm=z_hi, z_lo_u16=z_lo_u16, z_hi_u16=z_hi_u16,
                 band_count=cv2.integral(band.astype(np.uint8)), band_ys=band_ys, band_xs=band_xs,
                 band_lo_u16=z_lo_u16[band_ys, band_xs], band_hi_u16=z_hi_u16[band_ys, band_xs],
                 wall_foreground_mm=WALL_FOREGROUND_MM, wall_foot_margin_mm=WALL_FOOT_MARGIN_MM,
                 min_rear_height_mm=MIN_REAR_HEIGHT_MM, max_rear_height_mm=MAX_REAR_HEIGHT_MM,
                 max_step_mm=MAX_STEP_MM, min_seed_area_mm2=MIN_SEED_AREA_MM2)


def with_min_seed_area(roi3d: Roi3D, min_seed_area_mm2: float) -> Roi3D:
    """``roi3d`` with the smallest seed the probe derived from the animal's size."""
    return replace(roi3d, min_seed_area_mm2=float(min_seed_area_mm2))


def _has_band(roi3d, y0, x0, y1, x1) -> bool:
    """Whether the window holds any band pixel."""
    count = roi3d.band_count
    if count is None:
        return bool(np.any(roi3d.outer_band[y0:y1, x0:x1]))
    return int(count[y1, x1]) - int(count[y0, x1]) - int(count[y1, x0]) + int(count[y0, x0]) > 0


def _rough_band(raw, roi3d, y0, x0, y1, x1):
    """``(gy, gx, z)``: the band pixels of the window inside their widened bounds, in row-major order, from the
    band's pixel list; None when the window is not large enough for the list to be the faster way."""
    ys, xs = roi3d.band_ys, roi3d.band_xs
    if ys is None or ys.size == 0 or (y1 - y0) * (x1 - x0) <= _SPARSE_WINDOW_RATIO * ys.size:
        return None
    values = raw[ys, xs]
    rough = (values <= roi3d.band_hi_u16) & (values >= roi3d.band_lo_u16)
    height, width = roi3d.shape
    if y0 > 0 or x0 > 0 or y1 < height or x1 < width:
        rough &= (ys >= y0) & (ys < y1) & (xs >= x0) & (xs < x1)
    index = np.nonzero(rough)[0]
    return ys[index], xs[index], values[index]


def _in_range(raw, drift, roi3d, y0, x0, y1, x1):
    """Image coordinates and depths of band pixels in the window whose depth fits their range (step 1)."""
    window = raw[y0:y1, x0:x1]
    d = np.float32(drift)
    if abs(drift) <= _U16_MAX_DRIFT_MM:
        listed = _rough_band(raw, roi3d, y0, x0, y1, x1)
        if listed is None:
            rough = (window <= roi3d.z_hi_u16[y0:y1, x0:x1]) & (window >= roi3d.z_lo_u16[y0:y1, x0:x1])
            ly, lx = np.nonzero(rough)
            gy, gx = ly + y0, lx + x0
            z = window[ly, lx]
        else:
            gy, gx, z = listed
        if gx.size == 0:
            return None
        z = z.astype(np.float32)
        exact = (z <= (roi3d.z_hi_mm[gy, gx] + d)) & (z >= (roi3d.z_lo_mm[gy, gx] + d))
        if not np.any(exact):
            return None
        return gy[exact], gx[exact], z[exact]
    depth = window.astype(np.float32)
    fits = (window > 0) & (depth <= (roi3d.z_hi_mm[y0:y1, x0:x1] + d)) & (depth >= (roi3d.z_lo_mm[y0:y1, x0:x1] + d))
    ly, lx = np.nonzero(fits)
    if lx.size == 0:
        return None
    return ly + y0, lx + x0, window[ly, lx].astype(np.float32)


def _seeds(raw_f, raw_ok, roi3d, d, box):
    """``(components, heights)``: each seed component with its height cap over opaque walls, and every
    pixel's height above the drifted floor plane, in the sub-box ``box`` (step 3)."""
    sy0, sy1, sx0, sx1 = box
    inside = roi3d.arena_mask[sy0:sy1, sx0:sx1]
    floor = roi3d.floor_plane_mm[sy0:sy1, sx0:sx1] + d
    bg = roi3d.background_mm[sy0:sy1, sx0:sx1] + d
    wall = roi3d.static_wall[sy0:sy1, sx0:sx1]
    moving = (~wall) | ((bg - raw_f) >= np.float32(_SEED_FOREGROUND_MM))
    heights = floor - raw_f
    foreground = inside & raw_ok & moving & (heights >= np.float32(_SEED_HEIGHT_MM))
    if not np.any(foreground):
        return [], heights
    core = foreground & (roi3d.signed_dist_mm[sy0:sy1, sx0:sx1] >= np.float32(_CORE_DIST_MM))
    if not np.any(core):
        return [], heights
    px_area = max(roi3d.mm_per_px * roi3d.mm_per_px, 0.25)
    min_seed_px = max(12, int(round(roi3d.min_seed_area_mm2 / px_area)))
    min_core_px = max(10, int(round(_CORE_AREA_MM2 / px_area)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), connectivity=8)
    seeds = []
    for label in range(1, n):
        if int(stats[label, cv2.CC_STAT_AREA]) < min_seed_px:
            continue
        component = labels == label
        component_core = component & core
        if int(np.count_nonzero(component_core)) >= min_core_px:
            h95 = float(np.percentile(heights[component], 95))
            cap = np.float32(h95 + max(25.0, min(100.0, 0.50 * max(0.0, h95 - 25.0))))
            seeds.append((component, cap))
    return seeds, heights


def _grow(seed, candidates, touch, depth, kernel, offsets, step_mm, r):
    """Candidates reached from ``seed`` through depth steps of at most ``step_mm`` (step 3), in a tight box."""
    ty, tx = np.nonzero(candidates)
    h, w = candidates.shape
    by0, by1 = max(0, int(ty.min()) - r), min(h, int(ty.max()) + r + 1)
    bx0, bx1 = max(0, int(tx.min()) - r), min(w, int(tx.max()) + r + 1)
    bh, bw = by1 - by0, bx1 - bx0
    cand = candidates[by0:by1, bx0:bx1]
    z = depth[by0:by1, bx0:bx1]
    start = seed[by0:by1, bx0:bx1] & (cv2.dilate(touch[by0:by1, bx0:bx1].astype(np.uint8), kernel) > 0)
    z_pad = np.pad(z, r, mode="constant", constant_values=np.float32(-1e6))
    front_pad = np.zeros((bh + 2 * r, bw + 2 * r), dtype=bool)
    joined = start.copy()
    frontier = start.copy()
    for _ in range(_MAX_STEPS):
        if not np.any(frontier):
            break
        left = cand & ~joined
        if not np.any(left):
            break
        front_pad.fill(False)
        front_pad[r:r + bh, r:r + bw] = frontier
        reached = np.zeros((bh, bw), dtype=bool)
        for dy, dx in offsets:
            shifted = front_pad[r + dy:r + dy + bh, r + dx:r + dx + bw]
            if not np.any(shifted & left):
                continue
            neighbour = z_pad[r + dy:r + dy + bh, r + dx:r + dx + bw]
            reached |= left & shifted & (np.abs(z - neighbour) <= step_mm)
        if not np.any(reached):
            break
        joined |= reached
        frontier = reached
    return (by0, by1, bx0, bx1), joined & cand


def exterior_pixels(raw: np.ndarray, drift_mm: float, roi3d: Roi3D, y0: int = 0, x0: int = 0,
                    y1: int | None = None, x1: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(ys, xs)``: int32 image coordinates of the pixels outside the arena, in the window
    ``[y0:y1, x0:x1]`` of the raw uint16 frame, that belong to the animal; see the module docstring."""
    height, width = roi3d.shape
    y1 = height if y1 is None else min(height, int(y1))
    x1 = width if x1 is None else min(width, int(x1))
    y0, x0 = max(0, int(y0)), max(0, int(x0))
    if y1 <= y0 or x1 <= x0 or not _has_band(roi3d, y0, x0, y1, x1):
        return _EMPTY, _EMPTY
    found = _in_range(raw, drift_mm, roi3d, y0, x0, y1, x1)
    if found is None:
        return _EMPTY, _EMPTY
    gy, gx, z = found
    wall = roi3d.static_wall[gy, gx]

    d = np.float32(drift_mm)
    u, v = _foot(roi3d.rays_x[gy, gx], roi3d.rays_y[gy, gx], z, roi3d.normal,
                 np.float32(roi3d.plane_offset + drift_mm * roi3d.normal[2]),
                 (roi3d.fx, roi3d.fy, roi3d.cx, roi3d.cy), height, width, clip=False)
    in_image = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not np.any(in_image):
        return _EMPTY, _EMPTY
    u, v, gy, gx, wall = u[in_image], v[in_image], gy[in_image], gx[in_image], wall[in_image]
    foot_dist = roi3d.signed_dist_mm[v, u]
    required = np.where(wall, np.maximum(np.float32(0.0), roi3d.wall_foot_dist_mm[gy, gx]
                                         + np.float32(roi3d.wall_foot_margin_mm)), np.float32(0.0))
    inside = foot_dist >= required
    if not np.any(inside):
        return _EMPTY, _EMPTY
    py = gy[inside].astype(np.int32)
    px = gx[inside].astype(np.int32)

    pad = max(14, int(round(32.0 / max(roi3d.mm_per_px, 0.3))))
    sy0, sy1 = max(0, int(py.min()) - pad), min(height, int(py.max()) + pad + 1)
    sx0, sx1 = max(0, int(px.min()) - pad), min(width, int(px.max()) + pad + 1)
    raw_s = raw[sy0:sy1, sx0:sx1]
    raw_f = raw_s.astype(np.float32)
    seeds, heights = _seeds(raw_f, raw_s > 0, roi3d, d, (sy0, sy1, sx0, sx1))
    if not seeds:
        return _EMPTY, _EMPTY

    cy, cx = py - sy0, px - sx0
    c_wall = roi3d.static_wall[sy0:sy1, sx0:sx1][cy, cx]
    c_height = heights[cy, cx]
    step_mm = np.float32(roi3d.max_step_mm)
    r = _BRIDGE_PX
    kernel = np.ones((2 * r + 1, 2 * r + 1), dtype=np.uint8)
    offsets = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy or dx]
    accepted = np.zeros(raw_s.shape, dtype=bool)
    for seed, cap in seeds:
        plausible = (~c_wall) | (c_height <= cap)
        if not np.any(plausible):
            continue
        candidates = np.zeros(raw_s.shape, dtype=bool)
        candidates[cy[plausible], cx[plausible]] = True
        touch = candidates & (cv2.dilate(seed.astype(np.uint8), kernel) > 0)
        if not np.any(touch):
            continue
        bridged = cv2.dilate(candidates.astype(np.uint8), kernel)
        n_bridged, bridge_labels = cv2.connectedComponents(bridged, connectivity=8)
        touching = np.unique(bridge_labels[touch])
        touching = touching[touching > 0]
        if touching.size == 0:
            continue
        if n_bridged > 2:
            keep = np.zeros(n_bridged, dtype=bool)
            keep[touching] = True
            candidates &= keep[bridge_labels]
        (by0, by1, bx0, bx1), joined = _grow(seed, candidates, touch, raw_f, kernel, offsets, step_mm, r)
        accepted[by0:by1, bx0:bx1] |= joined
    keep = accepted[cy, cx]
    if not np.any(keep):
        return _EMPTY, _EMPTY
    return py[keep], px[keep]
