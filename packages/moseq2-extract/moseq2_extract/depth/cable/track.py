"""Where the cable model looks: the cabled track's tracker.

``CableTracker`` takes the frames in order (``push``) and hands back each frame once, in order, with the
cable model's output for it and the blob chosen as the animal (``Tracked``). It keeps a predicted
position on the arena grid at scale 1.0 (``(128, 128)`` before the first animal) and whether it is
locked on the animal (not at the start).

**Each frame, as it arrives.** When the tracker is not locked, or ``HEARTBEAT_FRAMES`` (60) frames
have passed since the coarse locator last ran, the *coarse locator* runs: the frame's segmenter
channels are packed over the whole arena grid (``segment.pack_canvas``), the segmenter runs on them,
and the blob at probability ``COARSE_THRESHOLD`` (0.5) nearest the predicted position, within
``COARSE_GATE_PX`` (75) grid pixels, is chosen when the tracker is locked, the best-scoring blob when
not (``select.select_component``). The predicted position moves to the chosen blob's centre and stays
where it was when no blob is chosen; it is the frame's centre. Otherwise the channels are packed only
over the square within ``LOCAL_PAD`` (96) grid pixels of the predicted position, which is the
frame's centre (``segment.pack_grid_region``); the 3D arena test runs over the square's image window.
The frame joins a ring (``refiner.GridFrame``), and frames more than six before the next target leave it.

**Targets, eight at a time.** Once six frames past the next target are in the ring, the next eight
frames are targets (at the end, those left). For each, in order:

1. **The window.** Centred on the predicted position when the tracker is locked and the target was
   packed locally, else on the target's centre. Each of the five frames the window reads that was
   packed locally around a centre more than ``REPACK_MARGIN_PX`` (30) grid pixels away, along either
   axis, is packed again around the window's centre, which becomes its centre.

The cable model runs on the eight windows (``refiner.CableRefiner``). Then for each target, in order:

2. **The animal.** The blob of the body logits nearest the window's centre (``select.select_component``,
   gate 42, against the running reference area).
3. **The retry.** For a target packed locally whose blob has fewer than ``frame.MIN_BODY_PX`` (25)
   pixels, or comes within ``RETRY_EDGE_PX`` (10) pixels of a window edge that lies inside the grid,
   the tracker loses its lock and the coarse locator runs on the target, which is packed over the whole
   arena from then on. Its window is packed again around the new centre (with the neighbours as in
   step 1) and the animal chosen again. When the new centre is more than ``RECENTRE_PX`` (16) pixels
   from the old window's and targets remain in the batch, their windows are packed again as if the
   tracker were locked. The model runs once on the repacked batch; a window's result does not depend on
   the other windows in its batch, so the targets not repacked keep theirs.
4. **The lock.** A target with no animal (fewer than 25 pixels) unlocks the tracker. Otherwise the
   tracker locks when the blob's mean probability is at least ``LOCK_PROBABILITY`` (0.70) and its
   uniform centroid lies at least ``LOCK_MARGIN_PX`` (20) pixels inside every window edge, the
   predicted position moves to that centroid, and the reference area is updated
   (``select.ReferenceArea``).

A frame's ``Tracked.exterior`` is its ``GridFrame.exterior`` when the frame is reached as a target (or
the coarse locator's when it retried), so the crop reuses the 3D arena test the packing ran.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from moseq2_extract.depth import model_contract as mc
from moseq2_extract.depth.cable.frame import MIN_BODY_PX
from moseq2_extract.depth.cable.refiner import (BATCH_SIZE, WINDOW, CableGrid, CableRefiner, GridFrame, Refined, cut,
                                                window_indices)
from moseq2_extract.depth.cable.select import ReferenceArea, Selection, select_component, silhouette_moments
from moseq2_extract.depth.segment import grid_canvas, pack_canvas, pack_grid_region
from moseq2_extract.depth.types import Stage1

__all__ = ["COARSE_GATE_PX", "COARSE_THRESHOLD", "HEARTBEAT_FRAMES", "LOCAL_PAD", "LOCK_MARGIN_PX",
           "LOCK_PROBABILITY", "LOOK_AHEAD", "RECENTRE_PX", "REPACK_MARGIN_PX", "RETRY_EDGE_PX", "CableTracker",
           "Tracked"]

#: The most frames between two runs of the coarse locator while the tracker is locked.
HEARTBEAT_FRAMES = 60
#: How far, in grid pixels, the coarse locator follows the animal from where it was predicted.
COARSE_GATE_PX = 75.0
#: The coarse locator's probability threshold.
COARSE_THRESHOLD = 0.5
#: Half the side of the square a frame is packed over when the coarse locator does not run, in grid pixels.
LOCAL_PAD = WINDOW // 2 + 32
#: How far, in grid pixels along either axis, a window's centre may be from where a frame it reads was packed
#: before the frame is packed again; the square then still holds the whole window.
REPACK_MARGIN_PX = float(max(8, LOCAL_PAD - WINDOW // 2 - 2))
#: How close, in pixels, the animal may come to a window edge inside the grid before the target is retried.
RETRY_EDGE_PX = 10
#: How far, in grid pixels, a retry must move the centre before the rest of the batch is packed again.
RECENTRE_PX = 16.0
#: The mean probability, and the pixels inside every window edge, that lock the tracker.
LOCK_PROBABILITY = 0.70
LOCK_MARGIN_PX = 20.0
#: Frames the cable model's window reads past a target.
LOOK_AHEAD = max(mc.CABLE_FRAME_OFFSETS)
_HALF = WINDOW // 2
_WINDOW_CENTRE = (WINDOW / 2.0, WINDOW / 2.0)


@dataclass
class Tracked:
    """One frame as the tracker hands it back: the raw uint16 frame and its floor drift, the cable model's
    output, the blob chosen as the animal, the 3D arena test's ``(ys, xs)``, and whether the coarse locator
    ran on the frame (``full_arena``)."""

    index: int
    raw: np.ndarray
    drift_mm: float
    refined: Refined
    selection: Selection
    exterior: tuple[np.ndarray, np.ndarray]
    full_arena: bool


class CableTracker:
    """The cabled track's tracker (module docstring) over a recording's frames from ``0``.

    ``grids``: the recording's ``refiner.CableGrid`` on the arena grid at scale 1.0. ``segmenter_session``:
    the segmenter's onnxruntime session. ``refiner``: the cable model. A window is clamped to the last frame
    pushed: before ``finish`` a target waits for six frames past it, so no window reaches the clamp, and after
    the last push the last frame pushed is the recording's last, so its length need not be known beforehand.
    """

    def __init__(self, stage1: Stage1, grids: CableGrid, segmenter_session, refiner: CableRefiner):
        self.stage1 = stage1
        self.grids = grids
        self.grid = grids.grid
        self.session = segmenter_session
        self.input_name = segmenter_session.get_inputs()[0].name
        self.refiner = refiner
        self.canvas = grid_canvas(stage1, self.grid)
        self.reference = ReferenceArea()
        self.locked = False
        self.predicted = (self.grid.size / 2.0, self.grid.size / 2.0)
        self.last_coarse = -HEARTBEAT_FRAMES - 1
        self._ring: dict[int, GridFrame] = {}
        self._raw: dict[int, tuple[np.ndarray, float]] = {}
        self._next = 0
        self._end = -1

    def push(self, index: int, raw: np.ndarray, drift_mm: float) -> list[Tracked]:
        """Take frame ``index`` (the next in order) and hand back the frames now finished."""
        if not self.locked or index - self.last_coarse >= HEARTBEAT_FRAMES:
            frame = self._coarse(index, raw, drift_mm)
        else:
            frame = self._local(index, raw, drift_mm, self.predicted)
        self._ring[index] = frame
        self._raw[index] = (raw, float(drift_mm))
        self._end = index
        return self._flush(force=False)

    def finish(self) -> list[Tracked]:
        """Hand back every frame not yet handed back, after the last frame was pushed."""
        return self._flush(force=True)

    # -- packing ----------------------------------------------------------------------------------------------------

    def _coarse(self, index: int, raw: np.ndarray, drift_mm: float) -> GridFrame:
        """Run the coarse locator on a frame; the predicted position moves to its blob."""
        exterior = pack_canvas(raw, self.stage1, drift_mm, self.canvas)
        x = self.canvas.x
        logits = self.session.run(None, {self.input_name: x})[0][0, 0]
        valid = x[0, 1] > 0.5
        chosen = select_component(logits, self.predicted if self.locked else None, self.reference.value,
                                  allow=self.grids.allow | valid, height_mm=x[0, 0] * 50.0, valid=valid,
                                  static=self.grids.static, gate_px=COARSE_GATE_PX, threshold=COARSE_THRESHOLD)
        if chosen.centre is not None:
            self.predicted = (float(chosen.centre[0]), float(chosen.centre[1]))
        self.last_coarse = index
        return GridFrame.from_channels(index, x[0, 0], x[0, 1], self.predicted, exterior=exterior)

    def _local(self, index: int, raw: np.ndarray, drift_mm: float, centre: tuple[float, float]) -> GridFrame:
        """Pack a frame over the square around ``centre``."""
        size = self.grid.size
        height = np.empty((size, size), dtype=np.float16)
        valid = np.empty((size, size), dtype=bool)
        exterior = pack_grid_region(raw, self.stage1, drift_mm, self.canvas, centre[0], centre[1], LOCAL_PAD, height,
                                    valid)
        return GridFrame(index=int(index), height=height, valid=valid, centre=(float(centre[0]), float(centre[1])),
                         local=True, exterior=exterior)

    def _cover(self, index: int, centre: tuple[float, float]) -> None:
        """Pack a locally packed frame again around ``centre`` when its square no longer holds the window there."""
        frame = self._ring[index]
        if not frame.local:
            return
        if max(abs(centre[0] - frame.centre[0]), abs(centre[1] - frame.centre[1])) <= REPACK_MARGIN_PX:
            return
        raw, drift_mm = self._raw[index]
        self._ring[index] = self._local(index, raw, drift_mm, centre)

    def _pack(self, slot: int, target: int, centre: tuple[float, float], last: int) -> tuple[int, int]:
        for index in window_indices(target, last):
            self._cover(index, centre)
        return self.refiner.pack(slot, target, centre, self._ring, last)

    def _window_centre(self, target: int) -> tuple[float, float]:
        frame = self._ring[target]
        return self.predicted if (self.locked and frame.local) else frame.centre

    # -- targets ----------------------------------------------------------------------------------------------------

    def _flush(self, *, force: bool) -> list[Tracked]:
        out: list[Tracked] = []
        while self._ring:
            ready = self._end if force else self._end - LOOK_AHEAD
            if self._next > ready:
                break
            available = ready - self._next + 1
            if not force and available < BATCH_SIZE:
                break
            targets = list(range(self._next, self._next + min(BATCH_SIZE, available)))
            out.extend(self._batch(targets, self._end))
            self._next = targets[-1] + 1
            for old in [i for i in self._ring if i < self._next - LOOK_AHEAD]:
                del self._ring[old]
                del self._raw[old]
        return out

    def _batch(self, targets: list[int], last: int) -> list[Tracked]:
        k = len(targets)
        windows: list[tuple[tuple[int, int], bool]] = []
        for b, target in enumerate(targets):
            windows.append((self._pack(b, target, self._window_centre(target), last), self._ring[target].local))
        self.refiner.run(k)

        out: list[Tracked] = []
        for b, target in enumerate(targets):
            origin, local = windows[b]
            raw, drift_mm = self._raw[target]
            exterior = self._ring[target].exterior
            refined = self.refiner.output(b, target, origin)
            chosen = self._select(refined)
            n_px = int(np.count_nonzero(chosen.mask))
            if local and (n_px < MIN_BODY_PX or self._at_edge(chosen.mask, origin)):
                old = (origin[0] + _HALF, origin[1] + _HALF)
                self.locked = False
                frame = self._coarse(target, raw, drift_mm)
                self._ring[target] = frame
                exterior = frame.exterior
                local = False
                origin = self._pack(b, target, frame.centre, last)
                if b + 1 < k and math.hypot(frame.centre[0] - old[0], frame.centre[1] - old[1]) > RECENTRE_PX:
                    self.locked = True
                    for rest in range(b + 1, k):
                        windows[rest] = (self._pack(rest, targets[rest], self._window_centre(targets[rest]), last),
                                         self._ring[targets[rest]].local)
                    self.locked = False
                self.refiner.run(k)
                refined = self.refiner.output(b, target, origin)
                chosen = self._select(refined)
                n_px = int(np.count_nonzero(chosen.mask))
            if n_px < MIN_BODY_PX:
                self.locked = False
            else:
                gx, gy = silhouette_moments(chosen.mask)[:2]
                margin = min(gx, gy, WINDOW - 1 - gx, WINDOW - 1 - gy)
                self.locked = chosen.probability >= LOCK_PROBABILITY and margin >= LOCK_MARGIN_PX
                self.predicted = (gx + origin[0], gy + origin[1])
                self.reference.update(n_px, chosen.probability)
            out.append(Tracked(index=target, raw=raw, drift_mm=drift_mm, refined=refined, selection=chosen,
                               exterior=exterior, full_arena=not local))
        return out

    def _select(self, refined: Refined) -> Selection:
        allow = cut(self.grids.allow, refined.origin, False) | refined.valid
        static = cut(self.grids.static, refined.origin, False)
        return select_component(refined.body_logits, _WINDOW_CENTRE, self.reference.value, allow=allow,
                                height_mm=refined.height_mm, valid=refined.valid, static=static)

    def _at_edge(self, mask: np.ndarray, origin: tuple[int, int]) -> bool:
        """Whether the blob comes within ``RETRY_EDGE_PX`` of a window edge that lies inside the grid."""
        u0, v0 = origin
        size, e = self.grid.size, RETRY_EDGE_PX
        return bool((u0 > 0 and mask[:, :e].any()) or (u0 + WINDOW < size and mask[:, -e:].any())
                    or (v0 > 0 and mask[:e].any()) or (v0 + WINDOW < size and mask[-e:].any()))
