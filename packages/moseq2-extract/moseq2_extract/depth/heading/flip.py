"""The head and tail network's crop, and the network.

The network sees five channels around the animal, rotated so the body's axis runs along ``+x``,
over ``FLIP_FOV_LENGTHS`` (3.2) times the recording's median body length, and says how likely the
head lies along ``+x`` rather than ``-x``. Every constant below is ``model_contract``'s; the network
was trained on exactly this crop.

``FlipCropper`` is built once per recording, from its ``Stage1`` and the probe's median length and
height (``Probe.length_mm``, ``Probe.height_mm``) and height clip (the smaller of
``Probe.height_clip_mm`` and ``Probe.ceiling_mm``). Per frame it reads a square window of the raw
frame around the centroid (``window``), ``ceil(crop_mm / mm_per_px * 0.78) + 10`` pixels from it,
and builds over that window:

1. The animal's mask, with pixels outside the arena dropped unless the 3D arena test accepted them
   (``roi3d.exterior_pixels``); accepted ones are measured from the floor plane instead of the
   background. ``grid_mask_to_window`` brings the segmenter's mask from its grid to the window.
2. Heights above the effective background, ``(background + drift) - depth``, where the pixel and the
   background both hold a depth, clipped to ``[0, clip]``. A masked pixel with no depth takes the
   mean of the previous and next frames' heights when both hold one; then masked pixels under 10 mm
   with at least 8 masked pixels of 10 mm or more around them are filled by normalized Gaussian
   interpolation (sigma 1.5 pixels) from those.
3. Heights above the floor plane, ``(floor + drift) - depth``, clipped to ``[-20, 1.5 * clip]``,
   and the distance to the arena wall.

The cabled track passes the cable model's cable mask and height prior over the same window. Inside
the mask, a pixel the cable covers or without a valid depth takes the height prior in both height
channels; outside the mask, such a pixel is 0 in the unmasked channel.

These are warped together into a 64-pixel square centred on the centroid at the animal's depth and
rotated by the axis angle (bilinear; the wall distance extends past the window's edge, the heights
are 0 beyond it; the mask nearest-neighbour), then each channel is resized to 48 pixels (bilinear)
and normalized: the masked body height and the unmasked height over ``max(H_med, 12) * 2``, clipped
to ``[0, 2]`` and ``[0, 2.5]``; the mask re-thresholded at 0.5; wall proximity ``1 - d_wall /
(max(L_med, 20) * 1.5)`` clipped to ``[0, 1.5]``; the floor-plane height over the same height
divisor, clipped to ``[-0.25, 2.5]`` and kept only where wall proximity is at most 0.98 or the mask
is set.

**Where the work is done.** A bilinear or nearest-neighbour sample reads only the 2x2 pixels
around it, so the warps read only the box spanned by the square's corner samples, each widened to
the 3x3 block from ``floor(position - 0.05)`` (which also covers a position OpenCV rounds
differently by a fraction of a pixel). Depending on the axis angle, that box is two fifths to four
fifths of the window. The channels are computed over that box and the mask's, written into
buffers that hold zero everywhere else, and warped as before; the warps see the same values at
every pixel they read, so the crop is the same to the bit. The dip fill's Gaussians, the one step
that reads beyond a pixel, run on the mask's bounding box grown by ``_DIP_MARGIN_PX`` (32) pixels,
outside of which their input is zero. Its left edge is a whole number of 32 pixels from the
window's, so OpenCV's vectorized filter splits each row at the same columns as it does over the
whole window (the last columns of a row that do not fill a vector are summed separately, and
differ in the last bit).

``FlipNetwork`` runs the network through ``models.session`` on batches of ``BATCH_SIZE`` crops,
filled in place (``slot``), and ``head_probability`` turns its logits into the probability that the
head lies along the axis. The network is antisymmetric: a crop rotated by 180 degrees gives the
negated logit, so the probability for the opposite direction is one minus this one. The cabled
track softens a frame's logit when the cable covers more than a quarter of the body.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from moseq2_extract.depth import model_contract as contract
from moseq2_extract.depth import models
from moseq2_extract.depth.roi3d import exterior_pixels
from moseq2_extract.depth.types import ArenaGrid, Intrinsics, Probe, Stage1

__all__ = ["BATCH_SIZE", "FlipCropper", "FlipNetwork", "crop_matrix", "grid_mask_to_window", "head_probability",
           "normalize"]

#: Crops per network call.
BATCH_SIZE = 128
#: Masked pixels below this height, in mm, are dips the Gaussian fill repairs.
_DIP_MM = 10.0
#: The fewest masked pixels at or above ``_DIP_MM`` the fill needs.
_DIP_MIN_SUPPORT = 8
_DIP_SIGMA_PX = 1.5
#: How far the dip fill's box reaches past the mask, and the column multiple its left edge sits on, in pixels:
#: at least the Gaussian's radius (6 at sigma 1.5) and at least the widest vector OpenCV's filters use.
_DIP_MARGIN_PX = 32
#: How far before a sample's position the 3x3 block of pixels it may read starts, in pixels.
_READ_SLACK_PX = 0.05
_FLOOR_HEIGHT_MIN_MM = -20.0
_FLOOR_HEIGHT_CLIP_GAIN = 1.5
#: Above this fraction of the body under the cable, the cabled track softens the logit.
_CABLE_FRACTION_SOFTEN = 0.25
_CABLE_SOFTEN_GAIN = 3.0
_LOGIT_CLIP = 30.0


def crop_matrix(cx_px: float, cy_px: float, angle_rad: float, z_mm: float, intrinsics: Intrinsics, size: int,
                pixel_mm: float) -> np.ndarray:
    """float32 ``(2, 3)`` inverse map for ``cv2.warpAffine(..., flags | WARP_INVERSE_MAP)``: from a ``size``
    square of ``pixel_mm`` pixels at depth ``z_mm`` (at least 100 mm), centred on ``(cx_px, cy_px)`` and
    rotated so its ``+x`` runs along ``angle_rad``, back to the image."""
    sx, sy = intrinsics.mm_per_px(max(z_mm, 100.0))
    half = (size - 1) / 2.0
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    m00 = (ca * pixel_mm) / sx
    m01 = (-sa * pixel_mm) / sx
    m10 = (sa * pixel_mm) / sy
    m11 = (ca * pixel_mm) / sy
    tx = cx_px - (m00 * half + m01 * half)
    ty = cy_px - (m10 * half + m11 * half)
    return np.array([[m00, m01, tx], [m10, m11, ty]], dtype=np.float32)


def grid_mask_to_window(mask: np.ndarray, origin: tuple[int, int], grid: ArenaGrid,
                        window: tuple[int, int, int, int]) -> np.ndarray:
    """The segmenter's mask, bool on the grid with its top left corner at grid pixel ``origin`` ``(u0, v0)``,
    resampled onto the image window ``(y0, x0, y1, x1)`` (bilinear, then at least half covered)."""
    y0, x0, y1, x1 = window
    u0, v0 = origin
    ax, tx = float(grid.grid_to_raw[0, 0]), float(grid.grid_to_raw[0, 2])
    ay, ty = float(grid.grid_to_raw[1, 1]), float(grid.grid_to_raw[1, 2])
    to_window = np.array([[ax, 0.0, ax * u0 + tx - x0], [0.0, ay, ay * v0 + ty - y0]], dtype=np.float32)
    return cv2.warpAffine(np.asarray(mask, dtype=np.uint8) * 255, to_window, (x1 - x0, y1 - y0),
                          flags=cv2.INTER_LINEAR) >= 128


def normalize(channels: np.ndarray, length_mm: float, height_mm: float, out: np.ndarray | None = None) -> np.ndarray:
    """The network's float32 ``(5, 48, 48)`` input from the raw ``(5, 64, 64)`` channels; see the module docstring.

    ``length_mm`` and ``height_mm`` are the recording's median body length and height.
    """
    size = contract.FLIP_OUT_SIZE
    height_div = max(float(height_mm), contract.FLIP_HEIGHT_FLOOR_MM) * contract.FLIP_HEIGHT_GAIN
    wall_div = max(float(length_mm), contract.FLIP_LENGTH_FLOOR_MM) * contract.FLIP_LENGTH_GAIN
    if out is None:
        out = np.empty((contract.FLIP_IN_CHANNELS, size, size), dtype=np.float32)
    small = [cv2.resize(np.asarray(channels[c], dtype=np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
             if channels[c].shape != (size, size) else np.asarray(channels[c], dtype=np.float32)
             for c in range(contract.FLIP_IN_CHANNELS)]
    np.clip(small[0] / height_div, *contract.FLIP_BODY_RANGE, out=out[0])
    np.clip(small[1] / height_div, *contract.FLIP_HEIGHT_RANGE, out=out[1])
    out[2] = small[2] >= contract.FLIP_MASK_THRESHOLD
    np.clip(1.0 - small[3] / wall_div, *contract.FLIP_WALL_RANGE, out=out[3])
    floor = np.clip(small[4] / height_div, *contract.FLIP_FLOOR_RANGE)
    keep = (out[3] <= contract.FLIP_FLOOR_MASK_WALL) | (out[2] > 0.5)
    out[4] = np.where(keep, floor, 0.0)
    return out


class FlipCropper:
    """One recording's flip crops; see the module docstring."""

    def __init__(self, stage1: Stage1, length_mm: float, height_mm: float, height_clip_mm: float):
        self.stage1 = stage1
        self.length_mm = float(length_mm)
        self.height_mm = float(height_mm)
        self.clip_mm = float(height_clip_mm)
        self.crop_mm = contract.FLIP_FOV_LENGTHS * max(self.length_mm, contract.FLIP_MIN_LENGTH_MM)
        self.pixel_mm = float(self.crop_mm) / float(contract.FLIP_WARP_SIZE)
        arena = stage1.arena
        self.half_px = int(math.ceil(self.crop_mm / max(arena.mm_per_px, 0.5) * contract.FLIP_HALF_PX_FACTOR)) \
            + contract.FLIP_HALF_PX_PAD
        self._background = np.ascontiguousarray(stage1.effective_background_mm, dtype=np.float32)
        self._usable = np.ascontiguousarray(stage1.height_background_valid, dtype=bool)
        self._floor = np.ascontiguousarray(arena.floor_plane_mm, dtype=np.float32)
        self._arena = np.ascontiguousarray(arena.mask, dtype=bool)
        self._wall = np.ascontiguousarray(arena.dist_to_wall_mm, dtype=np.float32)
        self._shape = self._background.shape
        size = contract.FLIP_WARP_SIZE
        side = 2 * self.half_px + 1
        self._stack = np.zeros((side, side, 3), dtype=np.float32)
        self._silhouette = np.zeros((side, side), dtype=np.uint8)
        corner = np.array([0.0, size - 1.0, 0.0, size - 1.0])
        self._corners = np.stack([corner, np.repeat([0.0, size - 1.0], 2), np.ones(4)])
        self._raw = np.empty((contract.FLIP_IN_CHANNELS, size, size), dtype=np.float32)

    @classmethod
    def from_probe(cls, stage1: Stage1, probe: Probe) -> FlipCropper:
        """The cropper for a recording from its ``Stage1`` and its probe's median size and height clip."""
        return cls(stage1, probe.length_mm, probe.height_mm, min(probe.height_clip_mm, probe.ceiling_mm))

    def window(self, centroid_px: tuple[float, float]) -> tuple[int, int, int, int]:
        """``(y0, x0, y1, x1)``: the window of the image the crop around ``centroid_px`` ``(x, y)`` reads."""
        height, width = self._shape
        icx, icy = int(round(centroid_px[0])), int(round(centroid_px[1]))
        return (max(0, icy - self.half_px), max(0, icx - self.half_px),
                min(height, icy + self.half_px + 1), min(width, icx + self.half_px + 1))

    def raw_channels(self, raw: np.ndarray, centroid_px: tuple[float, float], angle_rad: float, z_mouse_mm: float,
                     drift_mm: float, mask: np.ndarray, *, exterior: tuple[np.ndarray, np.ndarray] | None = None,
                     previous: np.ndarray | None = None, following: np.ndarray | None = None,
                     cable_mask: np.ndarray | None = None, cable_height_mm: np.ndarray | None = None) -> np.ndarray:
        """The five channels, float32 ``(5, 64, 64)``, before resizing and normalization; see the module docstring.

        ``raw``: the uint16 depth frame. ``centroid_px``: the animal's ``(x, y)`` in the image.
        ``angle_rad``: the body axis. ``z_mouse_mm``: the animal's depth. ``drift_mm``: the floor drift.
        ``mask``: bool, the animal over ``window(centroid_px)``. ``exterior``: ``(ys, xs)``, the image pixels
        the 3D arena test accepted this frame, or None to run the test on the window. ``previous`` and
        ``following``: the neighbouring raw frames, or None where a timestamp gap separates them.
        ``cable_mask`` and ``cable_height_mm``: the cabled track's cable and height prior over the window.
        The array returned is reused by the next call.
        """
        y0, x0, y1, x1 = self.window(centroid_px)
        h, w = y1 - y0, x1 - x0
        drift = np.float32(drift_mm)
        mask = np.asarray(mask, dtype=bool)
        if exterior is None:
            exterior = exterior_pixels(raw, drift_mm, self.stage1.roi3d, y0, x0, y1, x1)
        size = contract.FLIP_WARP_SIZE
        to_image = crop_matrix(centroid_px[0] - x0, centroid_px[1] - y0, angle_rad, z_mouse_mm,
                               self.stage1.intrinsics, size, self.pixel_mm)
        linear = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        out = self._raw
        out[3] = cv2.warpAffine(self._wall[y0:y1, x0:x1], to_image, (size, size), flags=linear,
                                borderMode=cv2.BORDER_REPLICATE)
        read = self._read_box(to_image, h, w)
        if read is None:
            out[[0, 1, 2, 4]] = 0.0
            return out
        mask_box = _bounding_box(mask)
        wy0, wx0, wy1, wx1 = read if mask_box is None else (
            min(read[0], mask_box[0]), min(read[1], mask_box[1]), max(read[2], mask_box[2]), max(read[3], mask_box[3]))
        image = (slice(y0 + wy0, y0 + wy1), slice(x0 + wx0, x0 + wx1))
        depth = raw[image]
        floor = self._floor[image]
        accepted = np.zeros(depth.shape, dtype=bool)
        ey, ex = exterior
        if ex.size > 0:
            inside = (ey >= y0 + wy0) & (ey < y0 + wy1) & (ex >= x0 + wx0) & (ex < x0 + wx1)
            if np.any(inside):
                accepted[ey[inside] - (y0 + wy0), ex[inside] - (x0 + wx0)] = True
        neighbours = None
        if previous is not None and following is not None:
            neighbours = lambda at: (previous[image][at], following[image][at])  # noqa: E731
        heights, valid, kept = self._heights(depth, self._background[image], self._usable[image], ~self._arena[image],
                                             floor, mask[wy0:wy1, wx0:wx1], accepted, drift, neighbours)
        if mask_box is not None:
            self._fill_dips(heights, kept, (wy0, wx0), mask_box, h, w)

        ry0, rx0, ry1, rx1 = read
        here = (slice(ry0 - wy0, ry1 - wy0), slice(rx0 - wx0, rx1 - wx0))
        heights, kept, depth = heights[here], kept[here], depth[here]
        if cable_mask is None:
            body = np.where(kept, heights, 0.0).astype(np.float32, copy=False)
            unmasked = heights
        else:
            covered = np.asarray(cable_mask, dtype=bool)[ry0:ry1, rx0:rx1] | ~valid[here]
            prior = np.asarray(cable_height_mm, dtype=np.float32)[ry0:ry1, rx0:rx1]
            body = np.where(kept, np.where(covered & kept, prior, heights), 0.0).astype(np.float32, copy=False)
            unmasked = np.where(kept, body, np.where(covered, 0.0, heights)).astype(np.float32, copy=False)
        above_floor = np.where(depth > 0, (floor[here] + drift) - depth.astype(np.float32), 0.0)
        np.clip(above_floor, _FLOOR_HEIGHT_MIN_MM, self.clip_mm * _FLOOR_HEIGHT_CLIP_GAIN, out=above_floor)

        stack = self._stack[:h, :w]
        silhouette = self._silhouette[:h, :w]
        box = stack[ry0:ry1, rx0:rx1]
        try:
            box[:, :, 0] = body
            box[:, :, 1] = unmasked
            box[:, :, 2] = above_floor
            silhouette[ry0:ry1, rx0:rx1] = kept
            warped = cv2.warpAffine(stack, to_image, (size, size), flags=linear, borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=0.0)
            on_crop = cv2.warpAffine(silhouette, to_image, (size, size),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        finally:
            box.fill(0.0)
            silhouette[ry0:ry1, rx0:rx1] = 0
        out[0] = np.where(on_crop, warped[:, :, 0], 0.0)
        out[1] = warped[:, :, 1]
        out[2] = on_crop
        out[4] = warped[:, :, 2]
        return out

    def crop(self, raw: np.ndarray, centroid_px: tuple[float, float], angle_rad: float, z_mouse_mm: float,
             drift_mm: float, mask: np.ndarray, *, out: np.ndarray | None = None, **neighbours_and_cable) -> np.ndarray:
        """The network's float32 ``(5, 48, 48)`` input for one frame, written into ``out`` when given (a
        ``FlipNetwork.slot``). The arguments are ``raw_channels``'."""
        channels = self.raw_channels(raw, centroid_px, angle_rad, z_mouse_mm, drift_mm, mask, **neighbours_and_cable)
        return normalize(channels, self.length_mm, self.height_mm, out=out)

    def _read_box(self, to_image: np.ndarray, h: int, w: int) -> tuple[int, int, int, int] | None:
        """``(y0, x0, y1, x1)``: the box of the window the warps by ``to_image`` read (module docstring); None when
        they read none of it."""
        x, y = to_image.astype(np.float64) @ self._corners
        bx0, by0 = math.floor(x.min() - _READ_SLACK_PX), math.floor(y.min() - _READ_SLACK_PX)
        bx1, by1 = math.floor(x.max() - _READ_SLACK_PX) + 3, math.floor(y.max() - _READ_SLACK_PX) + 3
        bx0, by0, bx1, by1 = max(0, bx0), max(0, by0), min(w, bx1), min(h, by1)
        if bx1 <= bx0 or by1 <= by0:
            return None
        return by0, bx0, by1, bx1

    def _heights(self, depth, background, usable, outside, floor, mask, accepted, drift, neighbours):
        """``(heights, valid, mask)`` from same-shaped arrays of pixels (module docstring, steps 1 and 2 up to
        the dip fill): rearing pixels outside the arena measured from the floor plane, rejected ones dropped
        from the mask, heights where valid clipped to ``[0, clip]``, and masked pixels without a depth taking
        the neighbouring frames' mean where both hold one. ``neighbours``, given the boolean array of those
        pixels, returns the previous and next frames' depths there; None without neighbours."""
        rearing = mask & outside & accepted
        if np.any(rearing):
            background = np.where(rearing, floor, background)
            usable = usable | rearing
        rejected = outside & ~accepted
        if np.any(mask & rejected):
            mask = mask & ~rejected
        valid = (depth > 0) & usable
        heights = np.where(valid, (background + drift) - depth.astype(np.float32), 0.0)
        np.clip(heights, 0.0, self.clip_mm, out=heights)
        if neighbours is not None:
            missing = mask & (depth == 0) & usable
            if np.any(missing):
                before, after = neighbours(missing)
                both = (before > 0) & (after > 0)
                if np.any(both):
                    level = background[missing][both] + drift
                    heights.flat[np.flatnonzero(missing)[both]] = np.clip(
                        0.5 * ((level - before[both]) + (level - after[both])), 0.0, self.clip_mm)
        return heights, valid, mask

    @staticmethod
    def _fill_dips(heights: np.ndarray, mask: np.ndarray, origin: tuple[int, int], mask_box: tuple[int, int, int, int],
                   h: int, w: int) -> None:
        """Masked pixels under 10 mm, filled in place by normalized Gaussian interpolation from masked pixels above
        it, when there are enough of those. ``heights`` and ``mask`` are the box from ``origin`` ``(y0, x0)`` of
        the ``(h, w)`` window, and ``mask_box`` the box of the window's mask (module docstring)."""
        dips = mask & (heights < _DIP_MM)
        if not np.any(dips):
            return
        support = mask & (heights >= _DIP_MM)
        if int(np.count_nonzero(support)) < _DIP_MIN_SUPPORT:
            return
        my0, mx0, my1, mx1 = mask_box
        margin = _DIP_MARGIN_PX
        sy0, sy1 = max(0, my0 - margin), min(h, my1 + margin)
        sx0, sx1 = max(0, mx0 - margin), min(w, mx1 + margin)
        sx0 -= sx0 % margin
        on_mask = (slice(my0 - origin[0], my1 - origin[0]), slice(mx0 - origin[1], mx1 - origin[1]))
        in_box = (slice(my0 - sy0, my1 - sy0), slice(mx0 - sx0, mx1 - sx0))
        values = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.float32)
        weights = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.float32)
        held = support[on_mask]
        values[in_box] = np.where(held, heights[on_mask], 0.0)
        weights[in_box] = held
        num = cv2.GaussianBlur(values, (0, 0), _DIP_SIGMA_PX, borderType=cv2.BORDER_REPLICATE)[in_box]
        den = cv2.GaussianBlur(weights, (0, 0), _DIP_SIGMA_PX, borderType=cv2.BORDER_REPLICATE)[in_box]
        good = dips[on_mask] & (den > 1e-3)
        if np.any(good):
            heights[on_mask][good] = num[good] / den[good]


def _bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """``(y0, x0, y1, x1)``: the smallest box holding every set pixel of ``mask``; None when none is set."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask[rows[0]:rows[-1] + 1].any(axis=0))
    return int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1


def head_probability(logits: np.ndarray, cable_fraction: np.ndarray | None = None) -> np.ndarray:
    """float32: the probability that the head lies along each crop's ``+x``, from the network's logits.

    ``cable_fraction``: per crop, the fraction of the body the cable covers (cabled track); above 0.25
    the logit is divided by ``1 + 3 * (fraction - 0.25)`` first.
    """
    z = np.asarray(logits, dtype=np.float32)
    if cable_fraction is not None:
        fraction = np.asarray(cable_fraction, dtype=np.float32)
        soften = np.where(fraction > _CABLE_FRACTION_SOFTEN,
                          1.0 + _CABLE_SOFTEN_GAIN * (fraction - _CABLE_FRACTION_SOFTEN), 1.0).astype(np.float32)
        z = z / soften
    return 1.0 / (1.0 + np.exp(-np.clip(z, -_LOGIT_CLIP, _LOGIT_CLIP)))


class FlipNetwork:
    """The head and tail network over batches of crops filled in place.

    ``threads`` is onnxruntime's thread count (``models.session``). Fill ``slot()`` with a crop
    (``FlipCropper.crop(..., out=network.slot())``) once per frame; when ``full`` is True, and at the
    end, ``run()`` returns the logits of the filled slots in order and empties the batch.
    """

    def __init__(self, threads: int, batch_size: int = BATCH_SIZE, session=None):
        self.session = models.session("flip", threads) if session is None else session
        self.input_name = self.session.get_inputs()[0].name
        size = contract.FLIP_OUT_SIZE
        self.batch = np.zeros((int(batch_size), contract.FLIP_IN_CHANNELS, size, size), dtype=np.float32)
        self.filled = 0

    @property
    def full(self) -> bool:
        """Whether every slot of the batch holds a crop."""
        return self.filled >= len(self.batch)

    def slot(self) -> np.ndarray:
        """The next empty slot, a float32 ``(5, 48, 48)`` view to write a crop into."""
        if self.full:
            raise RuntimeError("the flip batch is full: call run() before filling another slot")
        view = self.batch[self.filled]
        self.filled += 1
        return view

    def run(self) -> np.ndarray:
        """float32 logits of the filled slots, in the order they were filled; empties the batch."""
        n, self.filled = self.filled, 0
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        return self.logits(self.batch[:n])

    def logits(self, crops: np.ndarray) -> np.ndarray:
        """float32 logits of ``(n, 5, 48, 48)`` crops, run in batches of the network's batch size."""
        crops = np.ascontiguousarray(crops, dtype=np.float32)
        step = len(self.batch)
        parts = [self.session.run(None, {self.input_name: crops[i:i + step]})[0].reshape(-1)
                 for i in range(0, len(crops), step)]
        return np.concatenate(parts).astype(np.float32, copy=False) if parts else np.zeros(0, dtype=np.float32)
