"""The straightforward forms of the cabled track's per-frame steps whose package versions are written for speed.

Each function here computes over whole arrays what the package computes over the pixels that can affect its
output, in the order the formulas read. ``test_cable_select`` and ``test_cable_frame`` check that the package's
versions return the same values as these, to the bit, on synthetic input.

- ``select_on_probability(probability, ...)``: ``select.select_component`` reading the body probability over the
  whole window, every blob measured through a mask of the whole window.
- ``cabled_frame_wide(...)``: ``frame.cabled_frame`` with the height prior and the cable brought to the patch on
  every frame, the wall's curved foot restored over the whole patch, and each crop channel warped on its own, over the package's patch (``bounds="tight"``) or over a
  patch reaching ``ceil(span / pixel * 0.80) + 12`` pixels from the centroid's pixel, ``span = max(crop side,
  3.2 * max(L_med, 45))`` mm (``bounds="wide"``). The crop's matrix is float32 and its translation is measured
  from the patch's corner, so a patch with another corner rounds it differently: the two patches give the same
  crop up to that rounding.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from moseq2_extract.depth.cable.frame import (FLAG_BODY, FLAG_CABLE, FLAG_EXTERIOR, FLAG_SEED, HEIGHT_CAP_MM,
                                              MIN_BODY_PX, CabledFrame, exterior_touch)
from moseq2_extract.depth.cable.select import GATE_PX, MAX_AREA_PX, MIN_AREA_PX, Selection, silhouette_moments
from moseq2_extract.depth.heading.flip import crop_matrix, grid_mask_to_window
from moseq2_extract.depth.roi3d import exterior_pixels

_DEFAULT_AREA_PX = 420.0
_LINEAR = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
_NEAREST = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """The probability the package reads off a logit, the logit clipped to ``[-20, 20]``."""
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))


# -- selection --------------------------------------------------------------------------------------------------------

def select_on_probability(probability, previous, reference_area, *, allow, height_mm, valid, static,
                          gate_px=GATE_PX, threshold=0.5, min_area=MIN_AREA_PX, max_area=MAX_AREA_PX) -> Selection:
    """``select.select_component`` on the probability over the whole window."""
    body = (probability >= threshold) & allow
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    empty = np.zeros_like(body)
    if n_labels <= 1:
        return Selection(empty, previous, 0.0, 0)
    blobs = []
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        pixels = labels == label
        mean_p = float(probability[pixels].mean())
        x, y = float(centroids[label, 0]), float(centroids[label, 1])
        v_frac = float(valid[pixels].mean())
        s_frac = float(static[pixels].mean())
        valid_pixels = pixels & valid
        h90 = float(np.percentile(height_mm[valid_pixels], 90)) if np.any(valid_pixels) else 0.0
        dead = (v_frac < 0.08 and h90 < 6.0) or (s_frac > 0.45 and v_frac < 0.25)
        if reference_area and reference_area > 20:
            area_term = -1.8 * abs(math.log(max(area, 1.0) / reference_area))
        else:
            area_term = -0.6 * abs(math.log(max(area, 1.0) / _DEFAULT_AREA_PX))
        depth_term = 1.6 * min(v_frac, 0.6) - 2.5 * s_frac + (0.6 if h90 >= 10.0 else -1.5)
        score = area_term + 2.5 * (mean_p - 0.5) + depth_term
        distance = math.hypot(x - previous[0], y - previous[1]) if previous is not None else 0.0
        blobs.append(dict(label=label, x=x, y=y, score=score, distance=distance, probability=mean_p, dead=dead,
                          valid_fraction=v_frac, height_p90=h90))
    n_blobs = len(blobs)
    if not blobs:
        return Selection(empty, previous, 0.0, n_blobs)
    real = [b for b in blobs if not b["dead"]]
    if previous is None:
        settled = [b for b in real if b["valid_fraction"] >= 0.20 and b["height_p90"] >= 8.0]
        pool = settled if settled else real
        if not pool:
            return Selection(empty, None, 0.0, n_blobs)
        pool.sort(key=lambda b: b["score"], reverse=True)
        best = pool[0]
    else:
        pool = real if real else blobs
        gated = [b for b in pool if b["distance"] <= gate_px]
        if gated:
            gated.sort(key=lambda b: (b["distance"] / max(gate_px, 1.0)) * 2.5 - b["score"])
            best = gated[0]
        else:
            if not real:
                return Selection(empty, previous, 0.0, n_blobs)
            real.sort(key=lambda b: b["score"], reverse=True)
            best = real[0]
    mask = labels == best["label"]
    return Selection(mask, (best["x"], best["y"]), best["probability"], n_blobs,
                     float(probability[mask].max()))


# -- the crop ---------------------------------------------------------------------------------------------------------

def _window_to_image(grid, origin, x0, y0):
    ax, tx = float(grid.grid_to_raw[0, 0]), float(grid.grid_to_raw[0, 2])
    ay, ty = float(grid.grid_to_raw[1, 1]), float(grid.grid_to_raw[1, 2])
    u0, v0 = origin
    return np.array([[ax, 0.0, ax * u0 + tx - x0], [0.0, ay, ay * v0 + ty - y0]], dtype=np.float32)


def cabled_frame_wide(refined, selection, raw, drift_mm, stage1, grid, probe, exterior=None,
                      bounds="wide") -> CabledFrame:
    """``frame.cabled_frame`` with every channel brought to the patch and warped on its own (module docstring)."""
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
    if int(clean.sum()) >= 10:
        body_height = float(np.median(np.clip(refined.height_mm, 0.0, HEIGHT_CAP_MM)[clean]))
    else:
        body_height = float(np.median(prior[mask]))
    z_mouse = max(floor_mm - min(body_height, HEIGHT_CAP_MM), 200.0)
    sx, sy = intrinsics.mm_per_px(z_mouse)
    depth_scale = z_mouse / max(float(arena.floor_depth_mm), 200.0)
    x_mm, y_mm = intrinsics.px_to_mm(cx, cy, z_mouse)

    size = int(probe.crop_size_px)
    pixel_mm = float(probe.pixel_size_mm)
    if bounds == "wide":
        span = max(size * pixel_mm, 3.2 * max(float(probe.length_mm), 45.0))
        reach = int(math.ceil(span / max(min(sx, sy), 0.4) * 0.80)) + 12
        px0, px1 = max(0, icx - reach), min(width, icx + reach + 1)
        py0, py1 = max(0, icy - reach), min(height, icy + reach + 1)
    else:
        reach = int(math.ceil(0.72 * size * pixel_mm / max(min(sx, sy), 0.25))) + 4
        px0, px1 = max(0, math.floor(cx) - reach), min(width, math.ceil(cx) + reach)
        py0, py1 = max(0, math.floor(cy) - reach), min(height, math.ceil(cy) + reach)
    patch = (px1 - px0, py1 - py0)

    to_patch = _window_to_image(grid, refined.origin, px0, py0)
    body_p = grid_mask_to_window(mask, refined.origin, grid, (py0, px0, py1, px1))
    cable_p = cv2.warpAffine(cable.astype(np.uint8) * 255, to_patch, patch, flags=cv2.INTER_NEAREST) >= 128
    prior_p = cv2.warpAffine(prior.astype(np.float32), to_patch, patch, flags=cv2.INTER_LINEAR)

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

    valid = (depth > 0) & usable
    dyn = (background + np.float32(drift_mm)) - depth.astype(np.float32)
    weight = np.clip((dyn - np.float32(stage1.fillet_ramp_start_mm)) * np.float32(0.1), np.float32(0.0),
                     np.float32(1.0))
    h = np.where(valid, dyn + weight * stage1.fillet_mm[py0:py1, px0:px1], 0.0)
    np.clip(h, 0.0, HEIGHT_CAP_MM, out=h)
    covered = (cable_p | ~valid) & body_p
    seed = cable_p & body_p
    measured = np.where(body_p, h, 0.0).astype(np.float32)
    with_prior = np.where(body_p, np.where(covered, prior_p, h), 0.0).astype(np.float32)

    to_crop = crop_matrix(cx - px0, cy - py0, axis, z_mouse, intrinsics, size, pixel_mm)
    out = (size, size)

    def warp(image, flags):
        return cv2.warpAffine(image, to_crop, out, flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    c_heights = warp(measured, _LINEAR)
    c_prior = warp(with_prior, _LINEAR)
    c_body = warp(body_p.astype(np.float32), _LINEAR) >= 0.5
    c_cable = (warp(covered.astype(np.float32), _NEAREST) >= 0.5) & c_body
    c_seed = (warp(seed.astype(np.float32), _NEAREST) >= 0.5) & c_body
    c_exterior = warp(cable_p.astype(np.float32), _NEAREST) >= 0.5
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
        exterior_touch=touch, heights=c_heights, prior_heights=c_prior, flags=flags, origin=refined.origin,
        grid_mask=mask, cable_mask=cable, height_prior_mm=prior)
