"""The floor's depth offset in each frame: one number per frame, subtracted from every height.

A time-of-flight camera shifts every depth by the same amount: slowly while it warms up (5-15 mm over
the first ten minutes), and on some cameras by a frame-wide flicker from one frame to the next (about
0.9 mm SD), which reaches the heights unless each frame is measured against its own floor.
``FloorDrift`` measures the offset on a fixed sparse set of floor pixels: every ``STRIDE``-th pixel each
way inside the arena, off static objects, over a background deeper than 200 mm (every such pixel when
the grid gives fewer than 100). Per frame, on those pixels that hold a depth and are outside the box
the caller excludes (the animal's last position):

1. ``depth - reference`` for each, where the reference is what heights are measured against
   (``Stage1.effective_background_mm``);
2. keep the differences within ``BAND_MM`` of the running average (of 0 before the first
   measurement); when fewer than 30 are left, within ``BAND_MM`` of their median instead;
3. the frame's offset is the upper median of those kept (``np.partition``), and is not a measurement
   when more than ``GUARD_MM`` from 0;
4. the running average (``drift_mm``) starts at the first measurement and moves ``ALPHA`` of the way
   to each later one (an exponential moving average). It anchors step 2 and stands in for a frame
   with no measurement.

``update`` returns the frame's own offset (``offset_mm``), or the running average where the frame
has fewer than 30 usable pixels at any step or its measurement is past the guard. The flicker is white
in time, so the offset is not smoothed across frames: any window long enough to steady it would let
the flicker back through.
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
    """The floor offset tracker; see the module docstring. ``drift_mm`` holds the running average and
    ``offset_mm`` the last frame's offset."""

    def __init__(self, reference_mm: np.ndarray, arena_mask: np.ndarray, static_object_mask: np.ndarray,
                 stride: int = STRIDE, alpha: float = ALPHA, band_mm: float = BAND_MM):
        self.alpha = float(alpha)
        self.band_mm = float(band_mm)
        self.drift_mm = 0.0
        self.offset_mm = 0.0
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
        """Measure the floor offset in the raw uint16 frame ``raw`` and return it in mm: the frame's own, or the
        running average when the frame gives no measurement (module docstring).

        ``exclude_box`` is ``(x0, y0, x1, y1)``, inclusive, in image pixels.
        """
        measured = self._measure(raw, exclude_box)
        if measured is None:
            self.offset_mm = self.drift_mm
        else:
            self.offset_mm = measured
            if not self._started:
                self.drift_mm = measured
                self._started = True
            else:
                self.drift_mm = (1.0 - self.alpha) * self.drift_mm + self.alpha * measured
        return self.offset_mm

    def _measure(self, raw: np.ndarray, exclude_box) -> float | None:
        """The frame's offset (steps 1-3), or None when it gives none."""
        if self._flat.size < _MIN_PIXELS:
            return None
        depth = np.take(raw.ravel(), self._flat).astype(np.float32)
        ok = depth > 0.0
        if exclude_box is not None:
            x0, y0, x1, y1 = exclude_box
            ok &= ~((self._xs >= x0) & (self._xs <= x1) & (self._ys >= y0) & (self._ys <= y1))
        if int(np.count_nonzero(ok)) < _MIN_PIXELS:
            return None
        diff = depth[ok] - self._reference[ok]
        anchor = self.drift_mm if self._started else 0.0
        near = np.abs(diff - anchor) <= self.band_mm
        if int(np.count_nonzero(near)) < _MIN_PIXELS:
            near = np.abs(diff - float(np.median(diff))) <= self.band_mm
            if int(np.count_nonzero(near)) < _MIN_PIXELS:
                return None
        kept = diff[near]
        middle = kept.size // 2
        measured = float(np.partition(kept, middle)[middle])
        if abs(measured) > GUARD_MM:
            return None
        return measured
