"""The straightforward forms of the cabled track's steps whose package versions are written for speed.

Each function here computes over whole arrays what the package computes over the pixels that can affect its
output, in the order the formulas read. ``test_cable_select``, ``test_cable_frame`` and ``test_cable_striation``
check that the package's versions return the same values as these, to the bit, on synthetic input;
``test_cable_repair`` checks the repair's to rounding, since the package's version adds the same float64 terms
in another order and solves the same systems by other factorizations.

- ``select_on_probability(probability, ...)``: ``select.select_component`` reading the body probability over the
  whole window, every blob measured through a mask of the whole window.
- ``cabled_frame_wide(...)``: ``frame.cabled_frame`` with the height prior and the cable brought to the patch on
  every frame, the wall's curved foot restored over the whole patch, and each crop channel warped on its own, over the package's patch (``bounds="tight"``) or over a
  patch reaching ``ceil(span / pixel * 0.80) + 12`` pixels from the centroid's pixel, ``span = max(crop side,
  3.2 * max(L_med, 45))`` mm (``bounds="wide"``). The crop's matrix is float32 and its translation is measured
  from the patch's corner, so a patch with another corner rounds it differently: the two patches give the same
  crop up to that rounding.
- ``temporal_median5(frames)`` and ``clean_striation_slab(...)``: ``striation.temporal_median5`` and
  ``striation.clean_striation_slab`` with the median taken at every pixel of every frame and each frame's steps
  over the whole crop.
- ``fit_basis``, ``solve_latents``, ``poisson_stitch``, ``fit_repair_model`` and ``repair_slab``: the repair's
  functions over every pixel: each basis fitted on its own frames through the full eigendecomposition, every
  frame projected and reconstructed over the whole crop with its covered pixels' terms formed afresh on each
  solve, each block of the latent system solved by LU, the mixture evaluated over the whole crop, and the stitch
  assembled neighbour by neighbour and solved by the sparse solver.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from moseq2_extract.depth.cable import repair
from moseq2_extract.depth.cable.frame import (FLAG_BODY, FLAG_CABLE, FLAG_EXTERIOR, FLAG_SEED, HEIGHT_CAP_MM,
                                              MIN_BODY_PX, CabledFrame, decode_flags, exterior_touch,
                                              keep_components)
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


# -- the second pass: the striation cleaner ---------------------------------------------------------------------------

def temporal_median5(frames: np.ndarray) -> np.ndarray:
    """``striation.temporal_median5`` as a partition of the five frames at every pixel."""
    padded = np.pad(frames, ((2, 2), (0, 0), (0, 0)), mode="edge")
    stack = np.stack([padded[k:k + frames.shape[0]] for k in range(5)], axis=0)
    return np.partition(stack, 2, axis=0)[2].astype(np.float32)


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def clean_striation_slab(frames, masks, lo, hi, k, *, threshold_mm=5.0, trim_stubs=True):
    """``striation.clean_striation_slab`` with the median of every frame and every step over the whole crop."""
    median = temporal_median5(frames)
    erode_k, tophat_k, dilate_k, stub_k = _ellipse(k.erode), _ellipse(k.tophat), _ellipse(k.dilate), _ellipse(k.stub)
    shape = frames.shape[1:]
    out = np.empty((hi - lo, *shape), dtype=np.float32)
    detected = np.zeros((hi - lo, *shape), dtype=bool)
    stubs = np.zeros((hi - lo, *shape), dtype=bool)
    for j, i in enumerate(range(lo, hi)):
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
                alpha = np.clip(cv2.GaussianBlur(spread.astype(np.float32), (k.blur, k.blur), k.sigma) * 1.5, 0.0, 1.0)
                alpha = np.where(shared, alpha, 0.0)
                out[j] = np.where(mask, (1.0 - alpha) * frame + alpha * median[i], 0.0).astype(np.float32)
        if trim_stubs:
            opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, stub_k) > 0
            core = (cv2.dilate(opened.astype(np.uint8), dilate_k) > 0) & mask
            stub = mask & ~core & (median[i] < 0.5)
            if np.any(stub):
                out[j][stub] = 0.0
                stubs[j] = stub
                detected[j] |= stub
    return out, detected, stubs


# -- the second pass: the cable repair --------------------------------------------------------------------------------

def fit_basis(frames, n_components, min_sigma_mm=2.0):
    """``repair.fit_basis`` over every pixel, through the full eigendecomposition or SVD."""
    n, height, width = frames.shape
    d = height * width
    x = frames.reshape(n, d).astype(np.float64)
    active = int(np.count_nonzero(x.max(axis=0) > 1.0))
    mean = x.mean(axis=0)
    x -= mean[None, :]
    if n <= d:
        values, vectors = np.linalg.eigh((x @ x.T) / max(n - 1, 1))
        order = np.argsort(values)[::-1]
        values = np.maximum(values[order], 0.0)
        vectors = vectors[:, order]
        k = max(1, min(int(n_components), n - 2))
        keep = values[:k] > 1e-6
        if not np.any(keep):
            keep[0] = True
        lam = values[:k][keep]
        vectors = vectors[:, :k][:, keep]
        k = int(lam.size)
        components = (x.T @ vectors) / np.sqrt(np.maximum((n - 1) * lam, 1e-12))[None, :]
    else:
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        values = (s * s) / max(n - 1, 1)
        k = max(1, min(int(n_components), len(values) - 1))
        keep = values[:k] > 1e-6
        if not np.any(keep):
            keep[0] = True
        lam = values[:k][keep]
        components = vt[:k][keep].T
        k = int(lam.size)
    residual = float(values[k:].sum()) / max(active - k, 1)
    return repair.Basis(mean=mean, components=components.astype(np.float64), variances=np.maximum(lam, 1e-3),
                        noise=float(max(residual, float(min_sigma_mm) ** 2)), shape=(height, width))


def solve_latents(frames, body, covered, basis, *, regularization=1.0, alpha=1.5, gap_breaks=None, prior=None,
                  prior_weight=None, cap_mm=HEIGHT_CAP_MM):
    """``repair.solve_latents`` with every frame projected over every pixel and each block solved by LU."""
    t_frames, height, width = frames.shape
    d = height * width
    mean, v, k = basis.mean, basis.components, basis.n_components
    inv_lam = basis.noise / basis.variances
    prior_diag = regularization * inv_lam
    q_diag = alpha * np.minimum(inv_lam, 2.5) if alpha > 0 else np.zeros(k, dtype=np.float64)
    identity_prior = np.eye(k, dtype=np.float64) + np.diag(prior_diag)
    weights = np.zeros(t_frames, dtype=np.float64)
    use_prior = False
    if prior is not None and prior_weight is not None:
        weights = np.clip(np.asarray(prior_weight, dtype=np.float64), 0.0, 0.5)
        use_prior = bool(np.any(weights > 0.0))
    occluded = (covered & body).reshape(t_frames, d)
    x = frames.reshape(t_frames, d).astype(np.float64)
    if use_prior:
        x_prior = prior.reshape(t_frames, d).astype(np.float64)
        x = np.where(occluded, mean[None, :] + weights[:, None] * (x_prior - mean[None, :]), x)
    else:
        x = np.where(occluded, mean[None, :], x)
    x -= mean[None, :]
    rhs = x @ v
    latents = np.empty((t_frames, k), dtype=np.float64)
    if alpha <= 0.0:
        for t in range(t_frames):
            idx = np.nonzero(occluded[t])[0]
            if idx.size == 0:
                latents[t] = rhs[t] / (1.0 + prior_diag)
            else:
                vm = v[idx]
                latents[t] = np.linalg.solve(identity_prior - (1.0 - weights[t]) * (vm.T @ vm), rhs[t])
    else:
        q = np.diag(q_diag)
        c_prime = np.empty((t_frames, k, k), dtype=np.float64)
        d_prime = np.empty((t_frames, k), dtype=np.float64)
        link_prev = np.ones(t_frames, dtype=bool)
        link_prev[0] = False
        if gap_breaks is not None:
            link_prev &= ~gap_breaks
        link_next = np.zeros(t_frames, dtype=bool)
        link_next[:-1] = link_prev[1:]
        for t in range(t_frames):
            idx = np.nonzero(occluded[t])[0]
            if idx.size > 0:
                vm = v[idx]
                a_t = identity_prior - (1.0 - weights[t]) * (vm.T @ vm)
            else:
                a_t = identity_prior.copy()
            lp, ln = bool(link_prev[t]), bool(link_next[t])
            d_t = a_t + (int(lp) + int(ln)) * q
            b_t = rhs[t].copy()
            if lp:
                d_t = d_t + q_diag[:, None] * c_prime[t - 1]
                b_t = b_t + q_diag * d_prime[t - 1]
            if ln:
                solution = np.linalg.solve(d_t, np.column_stack([-q, b_t]))
                c_prime[t] = solution[:, :k]
                d_prime[t] = solution[:, k]
            else:
                d_prime[t] = np.linalg.solve(d_t, b_t)
        latents[t_frames - 1] = d_prime[t_frames - 1]
        for t in range(t_frames - 2, -1, -1):
            latents[t] = d_prime[t] - c_prime[t] @ latents[t + 1] if link_next[t] else d_prime[t]
    surface = np.clip((mean[None, :] + latents @ v.T).reshape(t_frames, height, width), 0.0, float(cap_mm))
    return surface.astype(np.float32), latents


def poisson_stitch(heights, guide, body, covered, *, clip_offset_mm, screening=repair.SCREENING,
                   rim_outlier_mm=repair.RIM_OUTLIER_MM, cap_mm=HEIGHT_CAP_MM):
    """``repair.poisson_stitch`` assembled neighbour by neighbour and solved by the sparse solver."""
    occ = covered & body
    if not np.any(occ):
        return heights
    ys, xs = np.nonzero(occ)
    y0, y1 = max(0, int(ys.min()) - 2), min(heights.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(heights.shape[1], int(xs.max()) + 3)
    oc = occ[y0:y1, x0:x1]
    hi = heights[y0:y1, x0:x1].astype(np.float32)
    hg = guide[y0:y1, x0:x1].astype(np.float32)
    clean = body[y0:y1, x0:x1] & ~oc
    if not np.any(clean):
        out = heights.copy()
        out[occ] = guide[occ]
        return out
    oy, ox = np.nonzero(oc)
    m = oy.size
    h_sub, w_sub = oc.shape
    index = np.full((h_sub, w_sub), -1, dtype=np.int64)
    index[oy, ox] = np.arange(m)
    diagonal = np.full(m, float(screening), dtype=np.float64)
    rhs = np.zeros(m, dtype=np.float64)
    rows, cols = [], []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = oy + dy, ox + dx
        inside = (ny >= 0) & (ny < h_sub) & (nx >= 0) & (nx < w_sub)
        nyc, nxc = np.where(inside, ny, 0), np.where(inside, nx, 0)
        neighbour = inside & oc[nyc, nxc]
        rows.append(np.nonzero(neighbour)[0])
        cols.append(index[nyc[neighbour], nxc[neighbour]])
        diagonal += neighbour
        boundary = inside & ~oc[nyc, nxc] & clean[nyc, nxc]
        offset = (hi[nyc, nxc] - hg[nyc, nxc]).astype(np.float64)
        boundary &= ~(offset > rim_outlier_mm)
        rhs += np.where(boundary, np.clip(offset, -clip_offset_mm, clip_offset_mm), 0.0)
        diagonal += boundary
    rows.append(np.arange(m))
    cols.append(np.arange(m))
    values = np.concatenate([-np.ones(m_k.size) for m_k in rows[:-1]] + [diagonal])
    matrix = csr_matrix((values, (np.concatenate(rows), np.concatenate(cols))), shape=(m, m), dtype=np.float64)
    correction = spsolve(matrix, rhs)
    out = heights.copy()
    out[oy + y0, ox + x0] = np.clip(hg[oy, ox] + correction.astype(np.float32), 0.0, float(cap_mm))
    return out


def fit_repair_model(stats, read, height_mm, n_components=repair.COMPONENTS):
    """``repair.fit_repair_model`` with every basis fitted on its own frames by ``fit_basis``."""
    constants = repair.repair_constants(height_mm)
    found = np.asarray(stats.found) > 0
    has_cable = bool(np.any(np.asarray(stats.cable_px) > 0) or np.any(np.asarray(stats.exterior_touch) > 0))
    if found.size == 0 or int(found.sum()) < 5 or not has_cable:
        return repair.RepairModel(enabled=False, constants=constants, n_clean=int(found.sum()))
    k = int(n_components)
    clean = repair.clean_frames(stats, constants, k)
    used_em = False
    if len(clean) >= max(40, k + 10):
        pick = clean[np.linspace(0, len(clean) - 1, 2500, dtype=np.int64)] if len(clean) > 2500 else clean
        pool = read(pick)[0]
        basis = fit_basis(pool, min(k, max(8, len(pick) // 4)))
    else:
        used_em = True
        body_px = np.asarray(stats.body_px).astype(np.float32)
        median_area = float(np.median(body_px[found]))
        plausible = np.nonzero(found & (body_px >= 0.65 * median_area) & (body_px <= 1.35 * median_area))[0]
        if len(plausible) < 30:
            plausible = np.nonzero(found)[0]
        pick = plausible[np.linspace(0, len(plausible) - 1, min(1500, len(plausible)), dtype=np.int64)]
        heights, flags = read(pick)
        body = (flags & 1) > 0
        covered = ((flags & 2) > 0) & body
        observed = (~covered).astype(np.float32)
        n_observed = observed.sum(axis=0)
        mean0 = np.where(n_observed > 3.0, (heights * observed).sum(axis=0) / np.maximum(n_observed, 1.0), 0.0)
        pool = np.where(covered, mean0[None, :, :], heights)
        k_em = min(k, max(8, len(pick) // 8))
        for _ in range(2):
            basis = fit_basis(pool, k_em)
            surface, _ = solve_latents(heights, body, covered, basis, regularization=1.5, alpha=0.0)
            pool = np.where(covered & body, surface, heights).astype(np.float32)
        basis = fit_basis(pool, k_em)
    model = repair.RepairModel(enabled=True, constants=constants, n_clean=int(len(clean)), used_em_fallback=used_em,
                               basis=basis, family_dims=min(12, basis.n_components))
    if len(pool) < 200:
        return model
    n = len(pool)
    dims = model.family_dims
    x = pool.reshape(n, -1).astype(np.float64)
    x -= basis.mean[None, :]
    coords = x @ basis.components[:, :dims]
    n_families = min(12, max(2, n // 40))
    centres = repair._kmeans(coords, n_families)
    d2 = np.sort(np.sum((coords[:, None, :] - centres[None, :, :]) ** 2, axis=-1), axis=1)
    model.temperature = max(float(np.median(d2[:, min(2, n_families - 1)] - d2[:, 0])) * 0.45, 1.0)
    n_neighbours = min(n, max(140, n // max(n_families // 2, 1)))
    for c in range(n_families):
        dist = np.sum((coords - centres[c][None, :]) ** 2, axis=1)
        nearest = np.argpartition(dist, n_neighbours - 1)[:n_neighbours]
        model.families.append(fit_basis(pool[nearest], min(16, n_neighbours - 4)))
    model.centres = centres
    return model


def _grow_cable(residual, body, current, seed_source, rim, body_px):
    seed = keep_components(seed_source & body)
    if rim is not None:
        seed |= rim & ((residual > 0.55 * 11.0) | (residual < -0.75 * 16.0))
    if not np.any(seed):
        return None
    candidates = body & ((residual > 11.0) | (residual < -16.0))
    grown = repair._grow(seed, seed | candidates) & body
    raised = grown & (residual > 11.0)
    if np.any(raised):
        grown |= repair._dilate3(raised) & body & (residual > 0.45 * 11.0)
    extra = grown & ~current
    if int(extra.sum()) > int(0.35 * body_px):
        strict = body & ((residual > 1.6 * 11.0) | (residual < -1.5 * 16.0))
        seed = keep_components(seed_source & body)
        if rim is not None:
            seed |= rim & (residual > 11.0)
        extra = repair._grow(seed, seed | strict) & body & ~current
    return extra


def _mixture(heights, prior_heights, surface, latents, weights, current, body_px, found, model):
    t_frames, height, width = heights.shape
    d = height * width
    coords = latents[:, :model.family_dims]
    d2 = np.sum((coords[:, None, :] - model.centres[None, :, :]) ** 2, axis=-1)
    resp = np.exp(np.clip(-(d2 - d2.min(axis=1, keepdims=True)) / model.temperature, -30.0, 0.0))
    resp /= np.maximum(resp.sum(axis=1, keepdims=True), 1e-8)
    with_animal = np.nonzero(found)[0]
    if with_animal.size > 0:
        for run in np.split(with_animal, np.where(np.diff(with_animal) > 1)[0] + 1):
            if len(run) >= 3:
                resp[run] = gaussian_filter1d(resp[run], sigma=1.0, axis=0, mode="nearest")
    resp /= np.maximum(resp.sum(axis=1, keepdims=True), 1e-8)
    priors = [family.prior_matrix() for family in model.families]
    guide = surface.copy()
    occluded = current.reshape(t_frames, d)
    for t in range(t_frames):
        idx = np.nonzero(occluded[t])[0]
        if idx.size == 0:
            continue
        fraction = float(idx.size) / max(float(body_px[t]), 1.0)
        w = resp[t]
        active = [int(c) for c in np.argsort(w)[::-1][:3] if w[c] > 0.04] or [int(np.argmax(w))]
        total = sum(float(w[c]) for c in active)
        x_t = heights[t].reshape(d).astype(np.float64)
        if float(weights[t]) > 0.0:
            anchor_weight = float(weights[t])
            anchor = prior_heights[t].reshape(d)[idx].astype(np.float64)
        elif fraction > 0.25:
            anchor_weight = min(0.20, 0.40 * (fraction - 0.25))
            anchor = surface[t].reshape(d)[idx].astype(np.float64)
        else:
            anchor_weight, anchor = 0.0, None
        blend = np.zeros(d, dtype=np.float64)
        for c in active:
            family = model.families[c]
            mean, v = family.mean, family.components
            vm = v[idx]
            x_z = x_t.copy()
            if anchor_weight > 0.0 and anchor is not None:
                x_z[idx] = mean[idx] + anchor_weight * (anchor - mean[idx])
                a_c = priors[c] - (1.0 - anchor_weight) * (vm.T @ vm)
            else:
                x_z[idx] = mean[idx]
                a_c = priors[c] - (vm.T @ vm)
            z = np.linalg.solve(a_c, (x_z - mean) @ v)
            blend += (float(w[c]) / total) * (mean + v @ z)
        local_weight = 0.80 if fraction <= 0.50 else max(0.50, 0.80 - 0.60 * (fraction - 0.50))
        guide[t] = np.clip(local_weight * blend.reshape(height, width) + (1.0 - local_weight) * surface[t], 0.0,
                           HEIGHT_CAP_MM).astype(np.float32)
    return guide


def repair_slab(heights, prior_heights, flags, found, model):
    """``repair.repair_slab`` with the surface reconstructed for every frame and every pixel, the latents solved
    afresh after each growth, the mixture evaluated over the whole crop and the stitch by ``poisson_stitch``."""
    body, cable, seed_source, exterior = decode_flags(flags)
    if not model.enabled:
        return heights.astype(np.float32, copy=True), cable.copy()
    t_frames = heights.shape[0]
    found = np.asarray(found) > 0
    current = cable & body
    body_px = body.sum(axis=(1, 2)).astype(np.float32)
    rims = [None] * t_frames
    for t in range(t_frames):
        if np.any(exterior[t]) and np.any(body[t]):
            rim = exterior_touch(exterior[t], body[t])
            if np.any(rim):
                rims[t] = rim

    def solve():
        weights = repair._prior_weights(current, body_px)
        surface, latents = solve_latents(heights, body, current, model.basis, gap_breaks=~found, prior=prior_heights,
                                         prior_weight=weights)
        return surface, latents, weights

    surface, latents, weights = solve()
    for _ in range(2):
        residual = heights - surface
        changed = False
        for t in range(t_frames):
            if not np.any(current[t]) and rims[t] is None:
                continue
            extra = _grow_cable(residual[t], body[t], current[t], seed_source[t], rims[t], body_px[t])
            if extra is not None and np.any(extra):
                current[t] |= extra
                changed = True
        if not changed:
            break
        surface, latents, weights = solve()
    guide = surface
    if model.used_mixture and np.any(current):
        guide = _mixture(heights, prior_heights, surface, latents, weights, current, body_px, found, model)
    out = heights.astype(np.float32, copy=True)
    for t in range(t_frames):
        if np.any(current[t]):
            out[t] = poisson_stitch(heights[t], guide[t], body[t], current[t],
                                    clip_offset_mm=model.constants.clip_offset_mm)
    return out, current
