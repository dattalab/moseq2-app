"""Segmentation: the segmenter run over the whole arena or over a window around the animal, and the
blobs it finds there.

The segmenter sees heights resampled onto a grid of fixed physical pixel size (``model_contract``).
Every pass packs its three input channels, runs the network, thresholds its logits at 0 (probability
0.5) inside the pixels an animal may occupy, and measures each 8-connected blob as a ``Candidate``.

**Full-arena pass.** One of three canvases, fixed for the recording:

- *the arena grid* (most recordings): ``grid.build_arena_grid`` at the probe's grid scale, 256 pixels
  centred on the arena; the heights come from the image's rows and columns over the arena and the
  3D test's outer band, the wall channel from the grid;
- *the arena grid at a smaller scale*: for a mouse in an arena wider than the 1.0 grid, the grid at
  ``Probe.full_arena_scale``, so the pass still covers the whole floor;
- *the tiled canvas* (pups): a canvas at the zoomed pixel ``2.0 / zoom`` mm, warped from image
  coordinates over the arena and a 40 mm margin, at least 256 pixels a side, run as overlapping
  256-pixel tiles (two a side in an ordinary arena) in one batch. Each canvas pixel takes its logit
  from the tile whose centre is nearest, so no pixel is read near a tile's edge.

**Local window.** 96 by 96 pixels around where tracking predicts the animal:

- on the arena grid when the full pass uses it: the window is cut from the grid's own pixel frame,
  its wall channel copied from the grid's, and where it reaches past the grid's edge filled with the
  contract's off-canvas values;
- otherwise (pups, and the mouse in the wide arena) warped straight from image coordinates at the
  zoomed pixel (``2.0`` mm for the wide arena), with the wall channel the signed distance to the
  arena edge in mm times ``zoom / 40``, which is the trained channel's grid pixels times 2 over 40.

The pixels an animal may occupy are the arena's outline on the grid, dilated by one pixel, and any
pixel the 3D test accepted (validity channel set). A ``Segmenter`` packs every local window on the
arena grid into buffers it allocates once (``LocalScratch``).

**Blobs.** A blob is kept when its area in grid pixels times the grid pixel's area lies between
``max(40, 0.5 * Probe.min_area_mm2)`` and ``1.35 * Probe.max_area_mm2``. Its probability is computed
on its own pixels only. Its centroid is probability-weighted; its heights are the height channel
times 50 over its valid pixels, those above the ceiling dropped and the rest clipped to the height
clip; its depth ``z_mouse_mm`` is the floor's depth under the centroid (plus the drift) less its
mean height, at least 150 mm; its area and moments use the grid pixel scaled to that depth.
Candidates come sorted by area times mean probability, largest first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from moseq2_extract.depth import model_contract as mc
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.heights import segmenter_heights
from moseq2_extract.depth.types import ArenaGrid, Candidate, Probe, Stage1

__all__ = ["CANVAS_MARGIN_MM", "MIN_AREA_FLOOR_MM2", "Pass", "Segmenter", "physical_moments", "segmenter_area_range"]

#: The smallest area a blob may have, whatever the probe says, in mm².
MIN_AREA_FLOOR_MM2 = 40.0
#: How far past the arena's outline the tiled canvas reaches, in mm.
CANVAS_MARGIN_MM = 40.0
_LOGIT_CLIP = 30.0
_NO_LOGIT = -30.0
_EMPTY = np.empty((0,), dtype=np.int32)
_DILATE_3 = np.ones((3, 3), dtype=np.uint8)


def segmenter_area_range(probe: Probe) -> tuple[float, float]:
    """``(min, max)``: the area range of a blob the segmenter keeps, in mm²."""
    return max(MIN_AREA_FLOOR_MM2, 0.5 * float(probe.min_area_mm2)), 1.35 * float(probe.max_area_mm2)


def physical_moments(ys: np.ndarray, xs: np.ndarray, weights: np.ndarray, sx_mm: float,
                     sy_mm: float) -> tuple[float, float, float, float, float]:
    """``(cx, cy, length_mm, width_mm, angle_rad)`` of the weighted pixels ``(ys, xs)``.

    The centroid is in pixels; length and width are ``4 * sqrt`` of the weighted covariance's
    eigenvalues in mm (a uniform ellipse's full axes), the angle that of the long axis in
    ``(-pi/2, pi/2]``. Weights below 0.001 count as 0.001.
    """
    w = np.maximum(weights.astype(np.float64), 1e-3)
    w_sum = float(w.sum())
    cx = float((xs * w).sum() / w_sum)
    cy = float((ys * w).sum() / w_sum)
    dx = (xs.astype(np.float64) - cx) * sx_mm
    dy = (ys.astype(np.float64) - cy) * sy_mm
    cxx = float((w * dx * dx).sum() / w_sum)
    cyy = float((w * dy * dy).sum() / w_sum)
    cxy = float((w * dx * dy).sum() / w_sum)
    trace = cxx + cyy
    diff = cxx - cyy
    rad = math.hypot(diff, 2.0 * cxy)
    lam1 = max(0.5 * (trace + rad), 1e-6)
    lam2 = max(0.5 * (trace - rad), 1e-6)
    return cx, cy, 4.0 * math.sqrt(lam1), 4.0 * math.sqrt(lam2), 0.5 * math.atan2(2.0 * cxy, diff)


@dataclass
class Pass:
    """One run of the segmenter.

    ``candidates`` are the blobs kept, largest first; ``n_blobs`` counts every blob before the area
    range. ``logits`` is the network's output over the pass's window, and ``raw_to_logits``
    ``(ax, tx, ay, ty)`` maps an image point to it (``u = ax * x + tx``). ``exterior_y`` and
    ``exterior_x`` are the pixels outside the arena the 3D test accepted in the pass's window.
    ``window`` is ``(u0, v0)``, the window's corner on its grid (the local window on the arena grid),
    else ``(0, 0)``.
    """

    candidates: list[Candidate]
    n_blobs: int
    full_arena: bool
    logits: np.ndarray
    raw_to_logits: tuple[float, float, float, float]
    exterior_y: np.ndarray
    exterior_x: np.ndarray
    window: tuple[int, int] = (0, 0)


@dataclass
class _Frame:
    """A pixel frame candidates are measured in: its affine to the image and the floor under it."""

    r2g: tuple[float, float, float, float]
    g2r: tuple[float, float, float, float]
    effective_mm_per_px: float
    floor_mm: np.ndarray
    dist_to_wall_mm: np.ndarray


@dataclass
class _Canvas:
    """A full-arena canvas: a ``_Frame`` with its fixed channels, image window and tiles."""

    frame: _Frame
    shape: tuple[int, int]
    matrix: np.ndarray
    wall: np.ndarray
    arena_dilated: np.ndarray
    arena_on_canvas: np.ndarray
    window: tuple[int, int, int, int]
    window_matrix: np.ndarray
    tiles: list[tuple[int, int]]
    pieces: list[tuple[int, int, int, int, int, int, int]]
    heights: np.ndarray
    valid: np.ndarray
    x: np.ndarray


def _affine(matrix: np.ndarray) -> tuple[float, float, float, float]:
    return float(matrix[0, 0]), float(matrix[0, 2]), float(matrix[1, 1]), float(matrix[1, 2])


def _shifted(r2g: tuple[float, float, float, float], x0: int, y0: int, u0: float = 0.0,
             v0: float = 0.0) -> np.ndarray:
    """The float32 affine from the image window starting at ``(x0, y0)`` to a grid offset by ``(u0, v0)``."""
    ax, tx, ay, ty = r2g
    return np.array([[ax, 0.0, tx + ax * x0 - u0], [0.0, ay, ty + ay * y0 - v0]], dtype=np.float32)


def _tile_starts(size: int, tile: int) -> list[int]:
    n = max(1, math.ceil(size / tile))
    if n == 1:
        return [0]
    return [int(round(k * (size - tile) / (n - 1))) for k in range(n)]


def _nearest_tile(size: int, starts: list[int], tile: int) -> np.ndarray:
    centres = np.array([s + (tile - 1) / 2.0 for s in starts])
    return np.argmin(np.abs(np.arange(size)[:, None] - centres[None, :]), axis=1)


def _runs(owner: np.ndarray) -> list[tuple[int, int, int]]:
    """``(index, start, stop)`` for each run of equal values in ``owner``."""
    runs, start = [], 0
    for k in range(1, owner.size + 1):
        if k == owner.size or owner[k] != owner[start]:
            runs.append((int(owner[start]), start, k))
            start = k
    return runs


class Segmenter:
    """The segmenter's passes over one recording, with the bounds its probe derived.

    ``stage1`` should be the probe's (``probe.apply_probe``). ``session`` is the segmenter's
    onnxruntime session (``models.session("segmenter", threads)``). ``probe`` decides the grid scale,
    the zoom for pups, the full-arena pass's scale, the area range, the height clip and the ceiling.
    The buffers each pass writes into are preallocated, so a ``Segmenter`` serves one thread.
    """

    def __init__(self, stage1: Stage1, probe: Probe, session, *, window: int = mc.LOCAL_WINDOW):
        self.stage1 = stage1
        self.probe = probe
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.window = int(window)
        self.min_area_mm2, self.max_area_mm2 = segmenter_area_range(probe)
        self.ceiling_mm = float(probe.ceiling_mm)
        self.clip_mm = min(float(probe.height_clip_mm), self.ceiling_mm)
        arena = stage1.arena
        self.floor_depth_mm = float(arena.floor_depth_mm)
        self.floor_mm_per_px = stage1.intrinsics.mm_per_px(arena.floor_depth_mm)
        self.zoom = float(probe.zoom) if probe.pup else 1.0
        self.local_effective_mm_per_px = mc.GRID_MM_PER_PX / (self.zoom * float(probe.grid_scale))
        self._arena_u8 = np.ascontiguousarray(arena.mask, dtype=np.uint8)
        self._x_local = np.empty((1, mc.SEGMENTER_CHANNELS, self.window, self.window), dtype=np.float32)
        self._scratch = None
        if probe.pup:
            self.canvas = tiled_canvas(stage1, mc.GRID_MM_PER_PX / self.zoom)
            self.local_on_grid = False
        else:
            scale = float(probe.full_arena_scale) if probe.full_arena_scale < probe.grid_scale else float(
                probe.grid_scale)
            self.canvas = grid_canvas(stage1, build_arena_grid(arena, stage1.intrinsics, scale=scale))
            self.local_on_grid = scale == float(probe.grid_scale)
            if self.local_on_grid:
                self._scratch = LocalScratch.for_canvas(self.canvas, self.window)

    # -- running the network ----------------------------------------------------------------------------------------

    def _run(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: x})[0][:, 0]

    def full_pass(self, raw: np.ndarray, drift_mm: float) -> Pass:
        """The full-arena pass on the raw uint16 frame ``raw``."""
        canvas = self.canvas
        ys, xs = pack_canvas(raw, self.stage1, drift_mm, canvas)
        logits = infer_canvas(canvas, self._run)
        x = canvas.x[0]
        allow = canvas.arena_dilated | (x[1] > 0.5)
        candidates, n_blobs = self.measure(logits, x[0], x[1], allow, drift_mm, canvas.frame)
        return Pass(candidates, n_blobs, True, logits, canvas.frame.r2g, ys, xs)

    def local_pass(self, raw: np.ndarray, drift_mm: float, x_px: float, y_px: float) -> Pass:
        """The local window around the image point ``(x_px, y_px)``."""
        if self.local_on_grid:
            frame = self.canvas.frame
            ax, tx, ay, ty = frame.r2g
            u_off, v_off, ys, xs = pack_grid_window(raw, self.stage1, drift_mm, self.canvas, ax * x_px + tx,
                                                    ay * y_px + ty, self._x_local[0], self._scratch)
            logits = self._run(self._x_local)[0]
            x = self._x_local[0]
            allow = grid_window_allow(self.canvas, u_off, v_off, self.window, x[1])
            candidates, n_blobs = self.measure(logits, x[0], x[1], allow, drift_mm, frame, u_off, v_off)
            return Pass(candidates, n_blobs, False, logits, (ax, tx - u_off, ay, ty - v_off), ys, xs,
                        (u_off, v_off))
        frame, ys, xs, allow = pack_raw_window(raw, self.stage1, drift_mm, x_px, y_px, self.window,
                                               self.local_effective_mm_per_px, self._x_local[0], self._arena_u8)
        logits = self._run(self._x_local)[0]
        x = self._x_local[0]
        candidates, n_blobs = self.measure(logits, x[0], x[1], allow, drift_mm, frame)
        return Pass(candidates, n_blobs, False, logits, frame.r2g, ys, xs)

    # -- measuring blobs --------------------------------------------------------------------------------------------

    def measure(self, logits: np.ndarray, ch0: np.ndarray, ch1: np.ndarray, allow: np.ndarray, drift_mm: float,
                frame: _Frame, u_off: int = 0, v_off: int = 0) -> tuple[list[Candidate], int]:
        """The blobs in ``logits`` (a window at ``(u_off, v_off)`` on ``frame``) as candidates; see the
        module docstring. Returns ``(candidates, n_blobs)``."""
        binary = ((logits >= np.float32(0.0)) & allow).astype(np.uint8)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        n_blobs = max(0, int(n_labels) - 1)
        if n_blobs == 0:
            return [], 0
        height, width = self.stage1.arena.mask.shape
        intrinsics = self.stage1.intrinsics
        eff = frame.effective_mm_per_px
        px_area = eff * eff
        g2r_ax, g2r_tx, g2r_ay, g2r_ty = frame.g2r
        gh, gw = frame.floor_mm.shape
        out: list[tuple[float, Candidate]] = []
        for label in range(1, n_labels):
            area_px = int(stats[label, cv2.CC_STAT_AREA])
            approx = area_px * px_area
            if approx < self.min_area_mm2 or approx > self.max_area_mm2:
                continue
            lu0 = int(stats[label, cv2.CC_STAT_LEFT])
            lv0 = int(stats[label, cv2.CC_STAT_TOP])
            lu1 = lu0 + int(stats[label, cv2.CC_STAT_WIDTH])
            lv1 = lv0 + int(stats[label, cv2.CC_STAT_HEIGHT])
            mask = labels[lv0:lv1, lu0:lu1] == label
            vs, us = np.nonzero(mask)
            if us.size < 4:
                continue
            au, av = us + lu0, vs + lv0
            gu, gv = au + u_off, av + v_off
            u0, v0, u1, v1 = lu0 + u_off, lv0 + v_off, lu1 + u_off, lv1 + v_off
            p = 1.0 / (1.0 + np.exp(-np.clip(logits[av, au], -_LOGIT_CLIP, _LOGIT_CLIP)))
            p_sum = float(p.sum())
            cu = float((gu.astype(np.float64) * p).sum() / max(p_sum, 1e-6))
            cv = float((gv.astype(np.float64) * p).sum() / max(p_sum, 1e-6))
            x_px = g2r_ax * cu + g2r_tx
            y_px = g2r_ay * cv + g2r_ty

            valid = ch1[av, au] > 0.5
            h_raw = ch0[av, au] * 50.0
            usable = np.where(valid & (h_raw <= self.ceiling_mm), np.clip(h_raw, 0.0, self.clip_mm), 0.0)
            positive = usable[usable > 0.0]
            if positive.size:
                h_mean = float(positive.mean())
                k90 = min(positive.size - 1, int(0.90 * (positive.size - 1)))
                h_p90 = float(np.partition(positive, k90)[k90])
                h_max = float(positive.max())
            else:
                h_mean, h_p90, h_max = 10.0, 15.0, 20.0

            ui = int(np.clip(round(cu), 0, gw - 1))
            vi = int(np.clip(round(cv), 0, gh - 1))
            z_floor = float(frame.floor_mm[vi, ui]) + float(drift_mm)
            z_mouse = max(150.0, z_floor - h_mean)
            g_mm = eff * (z_mouse / max(self.floor_depth_mm, 100.0))
            area = float(gu.size) * g_mm * g_mm
            h_mom = np.where(valid, np.clip(usable, 5.0, 40.0), min(max(h_mean, 5.0), 40.0))
            _, _, length, width_mm, angle = physical_moments(gv, gu, h_mom * p, g_mm, g_mm)
            x_mm, y_mm = intrinsics.px_to_mm(x_px, y_px, z_mouse)
            mean_p = float(p.mean())
            bx0 = max(0, int(math.floor(g2r_ax * u0 + g2r_tx)) - 1)
            by0 = max(0, int(math.floor(g2r_ay * v0 + g2r_ty)) - 1)
            bx1 = min(width, int(math.ceil(g2r_ax * (u1 - 1) + g2r_tx)) + 2)
            by1 = min(height, int(math.ceil(g2r_ay * (v1 - 1) + g2r_ty)) + 2)
            candidate = Candidate(
                x_px=x_px, y_px=y_px, x_mm=float(x_mm), y_mm=float(y_mm), z_mouse_mm=float(z_mouse), area_mm2=area,
                length_mm=float(length), width_mm=float(width_mm), angle_rad=float(angle), height_mean_mm=h_mean,
                height_p90_mm=h_p90, height_max_mm=h_max, dist_to_wall_mm=float(frame.dist_to_wall_mm[vi, ui]),
                valid_fraction=float(valid.mean()), mean_probability=mean_p, max_probability=float(p.max()),
                bbox_px=(bx0, by0, bx1, by1), box=(u0, v0, u1, v1), mask=mask, grid_to_raw=frame.g2r)
            out.append((area * mean_p, candidate))
        out.sort(key=lambda item: item[0], reverse=True)
        return [c for _, c in out], n_blobs


# -- canvases ------------------------------------------------------------------------------------------------------


def _arena_window(stage1: Stage1) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)``: the image window a full pass reads, the arena and the 3D test's outer band."""
    height, width = stage1.arena.mask.shape
    ys, xs = np.nonzero(stage1.arena.mask | stage1.roi3d.outer_band)
    if not xs.size:
        return 0, 0, width, height
    return (max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2), min(width, int(xs.max()) + 3),
            min(height, int(ys.max()) + 3))


def _make_canvas(stage1: Stage1, matrix: np.ndarray, shape: tuple[int, int], effective: float, wall: np.ndarray,
                 tile: int) -> _Canvas:
    arena = stage1.arena
    gh, gw = shape
    r2g = _affine(matrix)
    inverse = cv2.invertAffineTransform(matrix).astype(np.float32)
    g2r = _affine(inverse)
    on_canvas = cv2.warpAffine(arena.mask.astype(np.uint8), matrix, (gw, gh), flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    dilated = cv2.dilate(on_canvas, _DILATE_3) > 0
    floor = cv2.warpAffine(arena.floor_plane_mm.astype(np.float32, copy=False), matrix, (gw, gh),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dist = cv2.warpAffine(arena.dist_to_wall_mm.astype(np.float32, copy=False), matrix, (gw, gh),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    frame = _Frame(r2g=r2g, g2r=g2r, effective_mm_per_px=float(effective), floor_mm=floor, dist_to_wall_mm=dist)
    x0, y0, x1, y1 = _arena_window(stage1)
    rows, cols = _tile_starts(gh, tile), _tile_starts(gw, tile)
    tiles = [(u, v) for v in rows for u in cols]
    pieces = []
    row_owner, col_owner = _nearest_tile(gh, rows, tile), _nearest_tile(gw, cols, tile)
    for ri, r0, r1 in _runs(row_owner):
        for ci, c0, c1 in _runs(col_owner):
            k = ri * len(cols) + ci
            u, v = tiles[k]
            pieces.append((k, r0, r1, c0, c1, r0 - v, c0 - u))
    x = np.empty((1, mc.SEGMENTER_CHANNELS, gh, gw), dtype=np.float32)
    x[0, 2] = wall
    return _Canvas(frame=frame, shape=(gh, gw), matrix=matrix, wall=wall, arena_dilated=dilated,
                   arena_on_canvas=on_canvas > 0, window=(x0, y0, x1, y1), window_matrix=_shifted(r2g, x0, y0),
                   tiles=tiles, pieces=pieces, heights=np.empty((y1 - y0, x1 - x0), dtype=np.float32),
                   valid=np.empty((y1 - y0, x1 - x0), dtype=np.uint8), x=x)


def grid_canvas(stage1: Stage1, grid: ArenaGrid) -> _Canvas:
    """The full-arena canvas on the arena grid ``grid`` (one tile, the grid itself)."""
    return _make_canvas(stage1, grid.raw_to_grid, (grid.size, grid.size), grid.effective_mm_per_px,
                        grid.wall_channel, grid.size)


def _wall_gain(effective_mm_per_px: float) -> float:
    return mc.GRID_MM_PER_PX / (effective_mm_per_px * mc.WALL_CHANNEL_DIVISOR_MM)


def tiled_canvas(stage1: Stage1, effective_mm_per_px: float, margin_mm: float = CANVAS_MARGIN_MM,
                 tile: int = mc.GRID_SIZE) -> _Canvas:
    """The tiled canvas at ``effective_mm_per_px`` over the arena and ``margin_mm`` past it."""
    arena = stage1.arena
    sx, sy = stage1.intrinsics.mm_per_px(arena.floor_depth_mm)
    ys, xs = np.nonzero(arena.mask)
    ax, ay = sx / effective_mm_per_px, sy / effective_mm_per_px
    cx, cy = 0.5 * (float(xs.min()) + float(xs.max())), 0.5 * (float(ys.min()) + float(ys.max()))
    span_x = (float(xs.max() - xs.min()) + 1.0) * sx + 2.0 * margin_mm
    span_y = (float(ys.max() - ys.min()) + 1.0) * sy + 2.0 * margin_mm
    gw = max(tile, int(math.ceil(span_x / effective_mm_per_px)))
    gh = max(tile, int(math.ceil(span_y / effective_mm_per_px)))
    matrix = np.array([[ax, 0.0, (gw - 1) / 2.0 - cx * ax], [0.0, ay, (gh - 1) / 2.0 - cy * ay]], dtype=np.float32)
    signed = cv2.warpAffine(stage1.roi3d.signed_dist_mm, matrix, (gw, gh), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    wall = np.clip(signed * np.float32(_wall_gain(effective_mm_per_px)), *mc.WALL_CHANNEL_RANGE).astype(np.float32)
    return _make_canvas(stage1, matrix, (gh, gw), effective_mm_per_px, wall, tile)


def _write_channels(heights: np.ndarray, valid: np.ndarray, matrix: np.ndarray, size: tuple[int, int],
                    ch0: np.ndarray) -> np.ndarray:
    """Clip a window's heights to the segmenter's range and warp them onto a grid into ``ch0`` (not yet
    masked); returns the warped validity."""
    gh, gw = size
    np.clip(heights, *mc.SEGMENTER_HEIGHT_RANGE_MM, out=heights)
    h_grid = cv2.warpAffine(heights, matrix, (gw, gh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0.0)
    v_grid = cv2.warpAffine(valid, matrix, (gw, gh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0) > 0
    np.multiply(h_grid, np.float32(mc.HEIGHT_CHANNEL_GAIN), out=ch0)
    return v_grid


def pack_canvas(raw: np.ndarray, stage1: Stage1, drift_mm: float, canvas: _Canvas) -> tuple[np.ndarray, np.ndarray]:
    """Pack the full-arena canvas's height and validity channels from ``raw``; returns the 3D test's accepted
    exterior pixels ``(ys, xs)``."""
    x0, y0, x1, y1 = canvas.window
    heights = segmenter_heights(raw, stage1, drift_mm, y0, x0, y1, x1, out=(canvas.heights, canvas.valid))
    x = canvas.x[0]
    valid = _write_channels(heights.mm, heights.valid, canvas.window_matrix, canvas.shape, x[0])
    x[0][~valid] = 0.0
    np.copyto(x[1], valid, casting="unsafe")
    return heights.exterior_y, heights.exterior_x


def infer_canvas(canvas: _Canvas, run) -> np.ndarray:
    """The canvas's logits: the network on each tile, in one batch, each pixel from its nearest tile."""
    if len(canvas.tiles) == 1:
        return run(canvas.x)[0]
    size = mc.GRID_SIZE
    batch = np.stack([canvas.x[0, :, v:v + size, u:u + size] for u, v in canvas.tiles])
    out = run(np.ascontiguousarray(batch))
    logits = np.empty(canvas.shape, dtype=np.float32)
    for k, r0, r1, c0, c1, tr, tc in canvas.pieces:
        logits[r0:r1, c0:c1] = out[k, tr:tr + (r1 - r0), tc:tc + (c1 - c0)]
    return logits


@dataclass
class LocalScratch:
    """The buffers ``pack_grid_window`` writes into: where the window lies on the canvas, and the heights and
    validity of the largest image window it can read (``for_canvas``), of which each call uses a corner."""

    inside: np.ndarray
    heights: np.ndarray
    valid: np.ndarray

    @classmethod
    def for_canvas(cls, canvas: _Canvas, size: int) -> LocalScratch:
        ax, _, ay, _ = canvas.frame.g2r
        rows = int(math.ceil(abs(ay) * (size - 1))) + 7
        cols = int(math.ceil(abs(ax) * (size - 1))) + 7
        return cls(inside=np.zeros((size, size), dtype=bool), heights=np.empty((rows, cols), dtype=np.float32),
                   valid=np.empty((rows, cols), dtype=np.uint8))


def pack_grid_window(raw: np.ndarray, stage1: Stage1, drift_mm: float, canvas: _Canvas, cu: float, cv: float,
                     out: np.ndarray, scratch: LocalScratch | None = None) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Pack a local window centred near grid point ``(cu, cv)`` on the arena grid ``canvas`` into ``out``
    ``(3, L, L)``; returns ``(u_off, v_off, ys, xs)``: its corner on the grid and the 3D test's pixels.
    ``scratch`` holds buffers to write into instead of allocating them."""
    size = out.shape[-1]
    gh, gw = canvas.shape
    g2r_ax, g2r_tx, g2r_ay, g2r_ty = canvas.frame.g2r
    height, width = raw.shape
    u_off = int(round(cu)) - size // 2
    v_off = int(round(cv)) - size // 2
    wx0 = max(0, int(math.floor(g2r_ax * u_off + g2r_tx)) - 2)
    wy0 = max(0, int(math.floor(g2r_ay * v_off + g2r_ty)) - 2)
    wx1 = min(width, int(math.ceil(g2r_ax * (u_off + size - 1) + g2r_tx)) + 3)
    wy1 = min(height, int(math.ceil(g2r_ay * (v_off + size - 1) + g2r_ty)) + 3)

    out[2].fill(mc.OUTSIDE_CANVAS_WALL)
    su0, sv0, su1, sv1 = max(0, u_off), max(0, v_off), min(gw, u_off + size), min(gh, v_off + size)
    if scratch is None or scratch.inside.shape != (size, size):
        inside = np.zeros((size, size), dtype=bool)
    else:
        inside = scratch.inside
        inside.fill(False)
    if su1 > su0 and sv1 > sv0:
        du0, dv0 = su0 - u_off, sv0 - v_off
        du1, dv1 = du0 + (su1 - su0), dv0 + (sv1 - sv0)
        out[2][dv0:dv1, du0:du1] = canvas.wall[sv0:sv1, su0:su1]
        inside[dv0:dv1, du0:du1] = True
    if wx1 <= wx0 or wy1 <= wy0:
        out[0].fill(0.0)
        out[1].fill(mc.OUTSIDE_CANVAS_VALIDITY)
        return u_off, v_off, _EMPTY, _EMPTY
    buffers = None
    if scratch is not None and wy1 - wy0 <= scratch.heights.shape[0] and wx1 - wx0 <= scratch.heights.shape[1]:
        buffers = (scratch.heights[:wy1 - wy0, :wx1 - wx0], scratch.valid[:wy1 - wy0, :wx1 - wx0])
    heights = segmenter_heights(raw, stage1, drift_mm, wy0, wx0, wy1, wx1, out=buffers)
    matrix = _shifted(canvas.frame.r2g, wx0, wy0, u_off, v_off)
    valid = _write_channels(heights.mm, heights.valid, matrix, (size, size), out[0]) & inside
    out[0][~valid] = 0.0
    np.copyto(out[1], valid | ~inside, casting="unsafe")
    return u_off, v_off, heights.exterior_y, heights.exterior_x


def grid_window_allow(canvas: _Canvas, u_off: int, v_off: int, size: int, ch1: np.ndarray) -> np.ndarray:
    """Where an animal may be in a local window on the arena grid: the dilated arena, or an accepted pixel."""
    gh, gw = canvas.shape
    near = np.zeros((size, size), dtype=bool)
    inside = np.zeros((size, size), dtype=bool)
    su0, sv0, su1, sv1 = max(0, u_off), max(0, v_off), min(gw, u_off + size), min(gh, v_off + size)
    if su1 > su0 and sv1 > sv0:
        du0, dv0 = su0 - u_off, sv0 - v_off
        near[dv0:dv0 + (sv1 - sv0), du0:du0 + (su1 - su0)] = canvas.arena_dilated[sv0:sv1, su0:su1]
        inside[dv0:dv0 + (sv1 - sv0), du0:du0 + (su1 - su0)] = True
    return near | (inside & (ch1 > 0.5))


def raw_window_matrix(stage1: Stage1, x_px: float, y_px: float, size: int,
                      effective_mm_per_px: float) -> np.ndarray:
    """The float32 affine from the image to a ``size`` window at ``effective_mm_per_px`` centred on ``(x_px, y_px)``."""
    sx, sy = stage1.intrinsics.mm_per_px(stage1.arena.floor_depth_mm)
    ax, ay = sx / effective_mm_per_px, sy / effective_mm_per_px
    half = (size - 1) / 2.0
    return np.array([[ax, 0.0, half - ax * x_px], [0.0, ay, half - ay * y_px]], dtype=np.float32)


def pack_raw_window(raw: np.ndarray, stage1: Stage1, drift_mm: float, x_px: float, y_px: float, size: int,
                    effective_mm_per_px: float, out: np.ndarray,
                    arena_u8: np.ndarray | None = None) -> tuple[_Frame, np.ndarray, np.ndarray, np.ndarray]:
    """Pack a ``size`` window at ``effective_mm_per_px`` centred on the image point ``(x_px, y_px)``, warped
    straight from image coordinates, into ``out`` ``(3, size, size)``.

    Returns ``(frame, ys, xs, allow)``: the window's pixel frame, the 3D test's accepted pixels and where
    an animal may be.
    """
    arena = stage1.arena
    height, width = raw.shape
    matrix = raw_window_matrix(stage1, x_px, y_px, size, effective_mm_per_px)
    r2g = _affine(matrix)
    ax, tx, ay, ty = r2g
    arena_u8 = arena.mask.astype(np.uint8) if arena_u8 is None else arena_u8
    on_window = cv2.warpAffine(arena_u8, matrix, (size, size), flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    signed = cv2.warpAffine(stage1.roi3d.signed_dist_mm, matrix, (size, size), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    np.clip(signed * np.float32(_wall_gain(effective_mm_per_px)), *mc.WALL_CHANNEL_RANGE, out=out[2])
    floor = cv2.warpAffine(arena.floor_plane_mm.astype(np.float32, copy=False), matrix, (size, size),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dist = cv2.warpAffine(arena.dist_to_wall_mm.astype(np.float32, copy=False), matrix, (size, size),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    inverse = _affine(cv2.invertAffineTransform(matrix))
    frame = _Frame(r2g=r2g, g2r=inverse, effective_mm_per_px=float(effective_mm_per_px), floor_mm=floor,
                   dist_to_wall_mm=dist)
    wx0 = max(0, int(math.floor((0.0 - tx) / ax)) - 2)
    wy0 = max(0, int(math.floor((0.0 - ty) / ay)) - 2)
    wx1 = min(width, int(math.ceil((size - 1 - tx) / ax)) + 3)
    wy1 = min(height, int(math.ceil((size - 1 - ty) / ay)) + 3)
    if wx1 <= wx0 or wy1 <= wy0:
        out[0].fill(0.0)
        out[1].fill(0.0)
        return frame, _EMPTY, _EMPTY, cv2.dilate(on_window, _DILATE_3) > 0
    heights = segmenter_heights(raw, stage1, drift_mm, wy0, wx0, wy1, wx1)
    valid = _write_channels(heights.mm, heights.valid, _shifted(r2g, wx0, wy0), (size, size), out[0])
    out[0][~valid] = 0.0
    np.copyto(out[1], valid, casting="unsafe")
    allow = (cv2.dilate(on_window, _DILATE_3) > 0) | valid
    return frame, heights.exterior_y, heights.exterior_x, allow


def pack_grid_region(raw: np.ndarray, stage1: Stage1, drift_mm: float, canvas: _Canvas, cu: float, cv: float,
                     pad: int, height_out: np.ndarray, valid_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack the height and validity channels of the arena grid ``canvas`` over the square within ``pad`` grid
    pixels of ``(round(cu), round(cv))`` into ``height_out`` and ``valid_out``, arrays of the grid's shape that
    are 0 and False outside the square. The square reads the image window it covers, 4 pixels wider on each
    side, within the full pass's window; the 3D arena test runs over that window. Returns its accepted pixels
    ``(ys, xs)``.

    Inside the square the channels are the full pass's (``pack_canvas``) wherever the full pass's warp reads
    image pixels the window holds."""
    gh, gw = canvas.shape
    height_out.fill(0)
    valid_out.fill(False)
    iu, iv = int(round(cu)), int(round(cv))
    gu0, gv0, gu1, gv1 = max(0, iu - pad), max(0, iv - pad), min(gw, iu + pad), min(gh, iv + pad)
    g2r_ax, g2r_tx, g2r_ay, g2r_ty = canvas.frame.g2r
    cx0, cy0, cx1, cy1 = canvas.window
    wx0 = max(cx0, int(math.floor(g2r_ax * gu0 + g2r_tx)) - 4)
    wy0 = max(cy0, int(math.floor(g2r_ay * gv0 + g2r_ty)) - 4)
    wx1 = min(cx1, int(math.ceil(g2r_ax * gu1 + g2r_tx)) + 4)
    wy1 = min(cy1, int(math.ceil(g2r_ay * gv1 + g2r_ty)) + 4)
    if gu1 <= gu0 or gv1 <= gv0 or wx1 <= wx0 or wy1 <= wy0:
        return _EMPTY, _EMPTY
    heights = segmenter_heights(raw, stage1, drift_mm, wy0, wx0, wy1, wx1)
    region = np.empty((gv1 - gv0, gu1 - gu0), dtype=np.float32)
    valid = _write_channels(heights.mm, heights.valid, _shifted(canvas.frame.r2g, wx0, wy0, gu0, gv0),
                            region.shape, region)
    region[~valid] = 0.0
    height_out[gv0:gv1, gu0:gu1] = region
    valid_out[gv0:gv1, gu0:gu1] = valid
    return heights.exterior_y, heights.exterior_x
