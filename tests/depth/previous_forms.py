"""The straightforward forms of the depth extraction's per-frame steps whose package versions are written for speed.

Each function here computes over whole arrays what the package computes over the pixels or rows that can
affect its output, in the order the formulas read. ``test_depth_speed`` checks that the package's versions
return the same values as these, to the bit, on synthetic input.

- ``raw_channels(cropper, ...)``: ``heading.flip.FlipCropper.raw_channels`` over the whole window, with
  every channel built at every pixel and the dip fill run on the whole window.
- ``animal_patch(...)``: ``holes.animal_patch`` with the hole fill run, and the wall's curved foot handed on, on
  every patch.
- ``slab(emissions, s0)`` and ``forward_backward(...)``: ``heading.hmm._Emissions.slab`` and
  ``heading.hmm._forward_backward`` with a temporary array per step and every per-frame scalar a numpy one.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from moseq2_extract.depth import model_contract as contract
from moseq2_extract.depth.crop import crop_matrix
from moseq2_extract.depth.heading import hmm
from moseq2_extract.depth.heights import working_heights
from moseq2_extract.depth.holes import Patch, fill_holes, repair_dips
from moseq2_extract.depth.roi3d import exterior_pixels

_DIP_MM = 10.0
_DIP_MIN_SUPPORT = 8
_DIP_SIGMA_PX = 1.5
_FLOOR_HEIGHT_MIN_MM = -20.0
_FLOOR_HEIGHT_CLIP_GAIN = 1.5


# -- the head and tail network's crop ---------------------------------------------------------------------------------

def raw_channels(cropper, raw, centroid_px, angle_rad, z_mouse_mm, drift_mm, mask, *, exterior=None, previous=None,
                 following=None, cable_mask=None, cable_height_mm=None):
    """``FlipCropper.raw_channels`` with every channel computed over the whole window."""
    y0, x0, y1, x1 = cropper.window(centroid_px)
    depth = raw[y0:y1, x0:x1]
    background = cropper._background[y0:y1, x0:x1]
    floor = cropper._floor[y0:y1, x0:x1]
    usable = cropper._usable[y0:y1, x0:x1]
    drift = np.float32(drift_mm)
    mask = np.asarray(mask, dtype=bool)

    outside = ~cropper._arena[y0:y1, x0:x1]
    if exterior is None:
        exterior = exterior_pixels(raw, drift_mm, cropper.stage1.roi3d, y0, x0, y1, x1)
    accepted = np.zeros(depth.shape, dtype=bool)
    ey, ex = exterior
    if ex.size > 0:
        inside = (ey >= y0) & (ey < y1) & (ex >= x0) & (ex < x1)
        if np.any(inside):
            accepted[ey[inside] - y0, ex[inside] - x0] = True
    rearing = mask & outside & accepted
    if np.any(rearing):
        background = np.where(rearing, floor, background)
        usable = usable | rearing
    rejected = outside & ~accepted
    if np.any(mask & rejected):
        mask = mask & ~rejected

    valid = (depth > 0) & usable
    heights = np.where(valid, (background + drift) - depth.astype(np.float32), 0.0)
    np.clip(heights, 0.0, cropper.clip_mm, out=heights)

    if previous is not None and following is not None:
        missing = mask & (depth == 0) & usable
        if np.any(missing):
            my, mx = np.nonzero(missing)
            before = previous[y0 + my, x0 + mx]
            after = following[y0 + my, x0 + mx]
            both = (before > 0) & (after > 0)
            if np.any(both):
                by, bx = my[both], mx[both]
                level = background[by, bx] + drift
                heights[by, bx] = np.clip(0.5 * ((level - before[both]) + (level - after[both])), 0.0,
                                          cropper.clip_mm)
    if np.any(mask):
        heights = _fill_dips(heights, mask)

    if cable_mask is None:
        body = np.where(mask, heights, 0.0).astype(np.float32)
        unmasked = heights
    else:
        covered = np.asarray(cable_mask, dtype=bool) | ~valid
        prior = np.asarray(cable_height_mm, dtype=np.float32)
        body = np.where(mask, np.where(covered & mask, prior, heights), 0.0).astype(np.float32)
        unmasked = np.where(mask, body, np.where(covered, 0.0, heights)).astype(np.float32)
    above_floor = np.where(depth > 0, (floor + drift) - depth.astype(np.float32), 0.0)
    np.clip(above_floor, _FLOOR_HEIGHT_MIN_MM, cropper.clip_mm * _FLOOR_HEIGHT_CLIP_GAIN, out=above_floor)

    size = contract.FLIP_WARP_SIZE
    to_image = crop_matrix(centroid_px[0] - x0, centroid_px[1] - y0, angle_rad, z_mouse_mm,
                           cropper.stage1.intrinsics, size, cropper.pixel_mm)
    stack = np.empty((depth.shape[0], depth.shape[1], 3), dtype=np.float32)
    stack[:, :, 0] = body
    stack[:, :, 1] = unmasked
    stack[:, :, 2] = above_floor
    linear = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    warped = cv2.warpAffine(stack, to_image, (size, size), flags=linear, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0.0)
    wall = cv2.warpAffine(cropper._wall[y0:y1, x0:x1], to_image, (size, size), flags=linear,
                          borderMode=cv2.BORDER_REPLICATE)
    silhouette = cv2.warpAffine(mask.astype(np.uint8), to_image, (size, size),
                                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    out = np.empty((contract.FLIP_IN_CHANNELS, size, size), dtype=np.float32)
    out[0] = np.where(silhouette, warped[:, :, 0], 0.0)
    out[1] = warped[:, :, 1]
    out[2] = silhouette
    out[3] = wall
    out[4] = warped[:, :, 2]
    return out


def _fill_dips(heights, mask):
    dips = mask & (heights < _DIP_MM)
    if not np.any(dips):
        return heights
    support = mask & (heights >= _DIP_MM)
    if int(np.count_nonzero(support)) < _DIP_MIN_SUPPORT:
        return heights
    num = cv2.GaussianBlur(np.where(support, heights, 0.0), (0, 0), _DIP_SIGMA_PX, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(support.astype(np.float32), (0, 0), _DIP_SIGMA_PX, borderType=cv2.BORDER_REPLICATE)
    good = dips & (den > 1e-3)
    if np.any(good):
        heights[good] = num[good] / den[good]
    return heights


# -- the animal's patch ------------------------------------------------------------------------------------------------

def animal_patch(raw, previous, following, stage1, drift_mm, candidate, exterior, *, clip_mm, ceiling_mm, kernels):
    """``holes.animal_patch`` with the hole fill run, and the wall's curved foot handed on, on every patch."""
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


# -- the heading model -------------------------------------------------------------------------------------------------

def slab(emissions, s0):
    """``_Emissions.slab``: ``(L, shift)`` for frames ``s0`` to ``s0 + SLAB``."""
    s1 = min(emissions.n, s0 + hmm.SLAB)
    th = emissions.theta[s0:s1]
    grid = emissions.grid
    lvm = (emissions.kappa_axis[s0:s1, None] * np.cos(2.0 * (grid[None, :] - th[:, None])) - math.log(math.pi)
           - emissions.log_i0[s0:s1, None])
    ll = np.logaddexp(emissions.log_keep[s0:s1, None] + lvm, emissions.log_floor[s0:s1, None])
    ll[~emissions.valid[s0:s1]] = 0.0
    ll += emissions.vote[s0:s1, None] * np.cos(grid[None, :] - th[:, None])
    shift = ll.max(axis=1)
    return np.exp(ll - shift[:, None]).astype(emissions.dtype, copy=False), shift


def forward_backward(emissions, w, narrow, wide, gap_steps, dtype):
    """``_forward_backward``: the posterior over headings and the log marginal likelihood."""
    K = hmm.K
    T = emissions.n
    stacked = np.ascontiguousarray(np.hstack([hmm._circulant(narrow), hmm._circulant(wide)]).astype(dtype))
    broad = hmm._circulant(hmm._von_mises_kernel(hmm.GAP_KAPPA, cap_deg=None)).astype(dtype)
    w_arr = w.astype(dtype, copy=False)
    keep = (1.0 - w).astype(dtype, copy=False)
    mode = np.zeros(T, dtype=np.int8)
    mode[gap_steps > hmm.WIDEN_GAP] = 1
    mode[gap_steps > hmm.RESET_GAP] = 2

    alpha = np.empty((T, K), dtype=dtype)
    scale = np.empty(T, dtype=np.float64)
    shifts = np.empty(T, dtype=np.float64)
    y = np.empty(2 * K, dtype=dtype)
    tmp = np.empty(K, dtype=dtype)
    uniform = dtype(1.0 / K)

    for s0 in emissions.slabs():
        L, shift = slab(emissions, s0)
        shifts[s0:s0 + len(L)] = shift
        for j in range(len(L)):
            t = s0 + j
            if t == 0:
                np.multiply(L[0], uniform, out=tmp)
                s = float(tmp.sum())
                if s <= 0.0:
                    alpha[0] = uniform
                    scale[0] = 1.0
                else:
                    scale[0] = s
                    np.divide(tmp, dtype(s), out=alpha[0])
                continue
            m = mode[t]
            if m == 0:
                np.dot(alpha[t - 1], stacked, out=y)
                np.multiply(y[:K], keep[t], out=tmp)
                tmp += w_arr[t] * y[K:]
            elif m == 1:
                np.dot(alpha[t - 1], broad, out=tmp)
            else:
                tmp.fill(uniform)
            tmp *= L[j]
            s = float(tmp.sum())
            if s <= 1e-30:
                alpha[t] = uniform
                scale[t] = 1e-30
            else:
                scale[t] = s
                np.divide(tmp, dtype(s), out=alpha[t])
    log_likelihood = float(np.log(np.maximum(scale, 1e-300)).sum() + shifts.sum())

    beta = np.ones(K, dtype=dtype)
    beta_prev = np.empty(K, dtype=dtype)
    lb = np.empty(K, dtype=dtype)
    for s0 in emissions.slabs(reverse=True):
        L, _ = slab(emissions, s0)
        for j in range(len(L) - 1, -1, -1):
            t = s0 + j
            if t == 0:
                break
            np.multiply(L[j], beta, out=lb)
            m = mode[t]
            if m == 0:
                np.dot(lb, stacked, out=y)
                np.multiply(y[:K], keep[t], out=beta_prev)
                beta_prev += w_arr[t] * y[K:]
            elif m == 1:
                np.dot(lb, broad, out=beta_prev)
            else:
                beta_prev.fill(dtype(float(lb.sum()) * uniform))
            top = float(beta_prev.max())
            if not math.isfinite(top) or top <= 1e-30:
                beta_prev.fill(1.0)
            else:
                beta_prev /= dtype(top)
            alpha[t - 1] *= beta_prev
            total = float(alpha[t - 1].sum())
            if math.isfinite(total) and total > 0.0:
                alpha[t - 1] /= dtype(total)
            else:
                alpha[t - 1].fill(uniform)
            beta, beta_prev = beta_prev, beta
    return alpha, log_likelihood
