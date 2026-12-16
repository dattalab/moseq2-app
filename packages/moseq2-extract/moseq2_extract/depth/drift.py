"""The floor's slow depth drift: one number per frame, subtracted from every height.

A time-of-flight camera warming up shifts every depth by the same few millimeters (5-15 mm over the
first ten minutes). ``FloorDrift`` measures that shift on a fixed sparse set of floor pixels: every
``STRIDE``-th pixel each way inside the arena, off static objects, over a background deeper than
200 mm (every such pixel when the grid gives fewer than 100). Per frame, on those pixels that hold a
depth and are outside the box the caller excludes (the animal's last position):

1. ``depth - reference`` for each, where the reference is what heights are measured against
   (``Stage1.effective_background_mm``);
2. keep the differences within ``BAND_MM`` of the current drift (of 0 before the first measurement);
   when fewer than 30 are left, within ``BAND_MM`` of their median instead;
3. the measurement is the upper median of those kept (``np.partition``), and is ignored when more
   than ``GUARD_MM`` from 0;
4. the first measurement sets the drift, and later ones move it by ``ALPHA`` of the way (an
   exponential moving average).

Fewer than 30 usable pixels at any step leaves the drift as it was.
"""

from __future__ import annotations

import numpy as np

from moseq2_extract.depth.types import Stage1

__all__ = ["ALPHA", "BAND_MM", "GUARD_MM", "STRIDE", "FloorDrift"]

STRIDE = 8
ALPHA = 0.10
BAND_MM = 18.0
GUARD_MM = 40.0
_MIN_PIXELS = 30
_MIN_GRID = 100


class FloorDrift:
    """The floor drift tracker; see the module docstring. ``drift_mm`` holds the current drift."""

    def __init__(self, reference_mm: np.ndarray, arena_mask: np.ndarray, static_object_mask: np.ndarray,
                 stride: int = STRIDE, alpha: float = ALPHA, band_mm: float = BAND_MM):
        self.alpha = float(alpha)
        self.band_mm = float(band_mm)
        self.drift_mm = 0.0
        self._started = False
        height, width = reference_mm.shape
        floor = (np.asarray(arena_mask, dtype=bool) & ~np.asarray(static_object_mask, dtype=bool)
                 & (reference_mm > 200.0))
        grid = np.zeros((height, width), dtype=bool)
        grid[::stride, ::stride] = True
        ys, xs = np.nonzero(grid & floor)
        if xs.size < _MIN_GRID:
            ys, xs = np.nonzero(floor)
        self._ys = ys.astype(np.int32)
        self._xs = xs.astype(np.int32)
        self._flat = np.ascontiguousarray(ys * width + xs, dtype=np.intp)
        self._reference = np.ascontiguousarray(reference_mm[ys, xs], dtype=np.float32)

    @classmethod
    def from_stage1(cls, stage1: Stage1, **kwargs) -> FloorDrift:
        """The tracker for a recording's ``Stage1``."""
        return cls(stage1.effective_background_mm, stage1.arena.mask, stage1.arena.static_object_mask, **kwargs)

    @property
    def n_pixels(self) -> int:
        """How many floor pixels it watches."""
        return int(self._flat.size)

    def update(self, raw: np.ndarray, exclude_box: tuple[float, float, float, float] | None = None) -> float:
        """Measure the drift in the raw uint16 frame ``raw`` and return the updated drift in mm.

        ``exclude_box`` is ``(x0, y0, x1, y1)``, inclusive, in image pixels.
        """
        if self._flat.size < _MIN_PIXELS:
            return 0.0
        depth = np.take(raw.ravel(), self._flat).astype(np.float32)
        ok = depth > 0.0
        if exclude_box is not None:
            x0, y0, x1, y1 = exclude_box
            ok &= ~((self._xs >= x0) & (self._xs <= x1) & (self._ys >= y0) & (self._ys <= y1))
        if int(np.count_nonzero(ok)) < _MIN_PIXELS:
            return self.drift_mm
        diff = depth[ok] - self._reference[ok]
        anchor = self.drift_mm if self._started else 0.0
        near = np.abs(diff - anchor) <= self.band_mm
        if int(np.count_nonzero(near)) < _MIN_PIXELS:
            near = np.abs(diff - float(np.median(diff))) <= self.band_mm
            if int(np.count_nonzero(near)) < _MIN_PIXELS:
                return self.drift_mm
        kept = diff[near]
        middle = kept.size // 2
        measured = float(np.partition(kept, middle)[middle])
        if abs(measured) > GUARD_MM:
            return self.drift_mm
        if not self._started:
            self.drift_mm = measured
            self._started = True
        else:
            self.drift_mm = (1.0 - self.alpha) * self.drift_mm + self.alpha * measured
        return self.drift_mm
