"""The cable refiner: the cable model over a five-frame window around the animal.

The cable model reads the segmenter's own input channels on the full arena grid
(``grid.build_arena_grid``, 256 pixels of 2.0 mm at grid scale 1.0): the height channel, stored as
float16 per frame exactly as the model's training data stored it, and the validity channel. Per
target frame ``t``:

- **Frames.** The frames at ``t - 6``, ``t - 3``, ``t``, ``t + 3`` and ``t + 6``
  (``model_contract.CABLE_FRAME_OFFSETS``), each clamped to the recording's first and last frame
  (``window_indices``).
- **Window.** 128 grid pixels square with its top left corner at ``(round(u) - 64, round(v) - 64)``,
  where ``(u, v)`` is the window's centre on the grid, which the tracker chooses (``track``)
  (``window_origin``). All five frames are cut at frame ``t``'s window. Eleven channels
  (``pack_window``): the five height channels, the five validity channels and the wall channel
  (``ArenaGrid.wall_channel``). Where the window reaches past the grid, the height and validity
  channels are 0 and the wall channel is ``CABLE_WALL_PAD`` (-0.5), as in training.
- **Outputs.** The body logits ``y0``, which selection thresholds and turns into probabilities on the
  chosen blob only (``select.select_component``); cable where ``y1`` reaches the logit of 0.45, which
  is where ``sigmoid(y1) >= 0.45``; and the height prior ``max(y2, 0) * 50`` mm, computed the first
  time it is read (``Refined.height_prior_mm``).

``CableRefiner`` runs the model on batches of ``BATCH_SIZE`` windows and fills a short batch with
zero windows. onnxruntime's result for a window may depend on the size of the batch it runs in on
some processors, though not on which other windows share the batch, so a fixed batch size makes every
frame's result the same however the frames are grouped, and running a batch again after some of its
windows were packed again leaves the others' results as they were.

``CableGrid`` holds the per-recording grids the window is cut from: the wall channel, the pixels an
animal may occupy (the arena on the grid, dilated by one pixel) and the static objects on the grid.

The cabled track is mouse-only; ``require_mouse_scale`` raises ``CableTrackScaleError`` for a
recording the startup probe measured at rat scale.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from moseq2_common.errors import ExpectedError

from moseq2_extract.depth import model_contract as mc
from moseq2_extract.depth import models
from moseq2_extract.depth.cable.select import logit
from moseq2_extract.depth.types import ArenaGrid, Probe, Stage1

__all__ = ["BATCH_SIZE", "WINDOW", "CableGrid", "CableRefiner", "CableTrackScaleError", "GridFrame", "Refined",
           "cable_grid", "cut", "pack_window", "require_mouse_scale", "window_indices", "window_origin"]

#: Windows per run of the cable model; a short batch is filled with zero windows.
BATCH_SIZE = 8
#: The window's side, in grid pixels.
WINDOW = mc.CABLE_WINDOW
_HALF = WINDOW // 2
#: Millimetres per unit of the segmenter's height channel (``1 / HEIGHT_CHANNEL_GAIN``).
_HEIGHT_CHANNEL_MM = 50.0
#: A pixel is cable where its cable logit reaches this.
_CABLE_LOGIT = logit(mc.CABLE_PROBABILITY)
_DILATE_3 = np.ones((3, 3), dtype=np.uint8)
_EMPTY = np.empty((0,), dtype=np.int32)


class CableTrackScaleError(ExpectedError):
    """A recording the cabled track can't extract because its animal is rat-sized."""


def require_mouse_scale(probe: Probe, recording: str, *, in_project: bool = True) -> None:
    """Raise ``CableTrackScaleError`` when the probe put ``recording``'s animal at the rat grid scale. The message
    names the project's Animals setting when ``in_project``, else ``moseq2 standalone extract``'s ``--cable``."""
    if probe.grid_scale >= mc.GRID_SCALE_MOUSE:
        return
    found = (f"{recording} holds a rat-sized animal (median area {probe.area_mm2:,.0f} mm², measured by the startup "
             "probe), and ")
    cannot = " The cable repair was trained on mice and can't be used on a rat's recording."
    without = " The recording is then extracted without the cable repair."
    if in_project:
        raise CableTrackScaleError(
            found + "the project's Animals setting says the animals wear a cable or an implant." + cannot,
            title="The cable repair is for mice only",
            fix="in Setup, set Animals to No cable and press Extract again." + without,
            command_line_fix="run `moseq2 setup --no-cable` in the project folder, then `moseq2 extract` again."
                             + without)
    fix = "extract it again with `moseq2 standalone extract --no-cable`." + without
    raise CableTrackScaleError(
        found + "`--cable` (or `tethered: true` in the `--config-file`) says it wears a cable or an implant." + cannot,
        title="The cable repair is for mice only", fix=fix, command_line_fix=fix)


@dataclass(frozen=True)
class CableGrid:
    """One recording's fixed grids for the cable model (module docstring)."""

    grid: ArenaGrid
    allow: np.ndarray
    static: np.ndarray


def cable_grid(stage1: Stage1, grid: ArenaGrid) -> CableGrid:
    """The recording's ``CableGrid`` on the arena grid ``grid``."""
    size = (grid.size, grid.size)

    def on_grid(mask: np.ndarray) -> np.ndarray:
        return cv2.warpAffine(np.asarray(mask, dtype=np.uint8), grid.raw_to_grid, size, flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    allow = cv2.dilate(on_grid(stage1.arena.mask), _DILATE_3) > 0
    static = on_grid(stage1.arena.static_object_mask) > 0
    return CableGrid(grid=grid, allow=allow, static=static)


@dataclass
class GridFrame:
    """One frame's segmenter channels on the arena grid, as the cable model reads them.

    ``height``: float16 ``(G, G)``, the segmenter's height channel (height in mm times 0.02).
    ``valid``: bool ``(G, G)``, the validity channel. ``centre``: the frame's centre ``(u, v)`` on the
    grid (``track``). ``local``: the channels cover only the square around ``centre`` that
    ``segment.pack_grid_region`` packs, and are 0 elsewhere; otherwise they cover the whole arena.
    ``exterior``: ``(ys, xs)``, the pixels the 3D arena test accepted in the image window the channels
    were packed from.
    """

    index: int
    height: np.ndarray
    valid: np.ndarray
    centre: tuple[float, float]
    local: bool = False
    exterior: tuple[np.ndarray, np.ndarray] = (_EMPTY, _EMPTY)

    @classmethod
    def from_channels(cls, index: int, height: np.ndarray, valid: np.ndarray, centre: tuple[float, float], *,
                      local: bool = False, exterior: tuple[np.ndarray, np.ndarray] = (_EMPTY, _EMPTY)) -> GridFrame:
        """A frame from the segmenter's float32 height and validity channels (copied)."""
        return cls(index=int(index), height=np.asarray(height).astype(np.float16),
                   valid=np.asarray(valid) > 0.5, centre=(float(centre[0]), float(centre[1])), local=bool(local),
                   exterior=exterior)


@dataclass
class Refined:
    """One frame's cable model output over its window.

    ``origin``: the window's top left corner ``(u0, v0)`` on the grid. ``body_logits``: float32, the
    body channel's logits. ``cable``: bool. ``prior_logits``: float32, the height channel's output,
    which ``height_prior_mm`` turns into millimetres. ``height_mm`` and ``valid``: the frame's own height
    channel times 50 (float32) and validity channel over the window, which selection and the crop read.
    """

    index: int
    origin: tuple[int, int]
    body_logits: np.ndarray
    cable: np.ndarray
    prior_logits: np.ndarray
    height_mm: np.ndarray
    valid: np.ndarray

    @functools.cached_property
    def height_prior_mm(self) -> np.ndarray:
        """float32: the height prior, ``max(y2, 0) * 50`` mm, computed the first time it is read."""
        return np.maximum(self.prior_logits, np.float32(0.0)) * np.float32(mc.CABLE_HEIGHT_PRIOR_SCALE_MM)


def window_origin(centre: tuple[float, float]) -> tuple[int, int]:
    """The window's top left corner ``(u0, v0)`` on the grid for the centre ``(u, v)``."""
    return int(round(centre[0])) - _HALF, int(round(centre[1])) - _HALF


def window_indices(index: int, last: int) -> tuple[int, ...]:
    """The frames the window for frame ``index`` reads, clamped to ``[0, last]``."""
    return tuple(min(max(index + offset, 0), last) for offset in mc.CABLE_FRAME_OFFSETS)


def _spans(origin: tuple[int, int], size: int, grid_size: int):
    """``(grid slices, window slices)`` of the part of a ``size`` window at ``origin`` that lies on the grid."""
    u0, v0 = origin
    su0, sv0 = max(0, u0), max(0, v0)
    su1, sv1 = min(grid_size, u0 + size), min(grid_size, v0 + size)
    du0, dv0 = su0 - u0, sv0 - v0
    return ((slice(sv0, sv1), slice(su0, su1)),
            (slice(dv0, dv0 + max(sv1 - sv0, 0)), slice(du0, du0 + max(su1 - su0, 0))))


def cut(array: np.ndarray, origin: tuple[int, int], fill, size: int = WINDOW) -> np.ndarray:
    """The ``size`` window of the grid array ``array`` at ``origin``, ``fill`` where it leaves the grid."""
    out = np.full((size, size), fill, dtype=array.dtype)
    src, dst = _spans(origin, size, array.shape[0])
    out[dst] = array[src]
    return out


def pack_window(frames: Sequence[GridFrame], wall: np.ndarray, origin: tuple[int, int],
                out: np.ndarray | None = None) -> np.ndarray:
    """The cable model's float32 ``(11, 128, 128)`` input from the five frames (module docstring)."""
    if out is None:
        out = np.empty((mc.CABLE_CHANNELS, WINDOW, WINDOW), dtype=np.float32)
    n = len(mc.CABLE_FRAME_OFFSETS)
    out[:2 * n] = 0.0
    out[2 * n] = mc.CABLE_WALL_PAD
    src, dst = _spans(origin, WINDOW, wall.shape[0])
    for k, frame in enumerate(frames):
        out[k][dst] = frame.height[src]
        out[n + k][dst] = frame.valid[src]
    out[2 * n][dst] = wall[src]
    return out


class CableRefiner:
    """The cable model, run on batches of windows (module docstring).

    ``threads`` is onnxruntime's thread count. ``session`` is a loaded network to use instead of
    ``models.session("cable_refiner", threads)``, which downloads the model the first time.

    ``pack`` fills a slot of the batch, ``run`` runs the model on the batch and ``output`` reads one
    slot's result from the last run; ``refine`` does all three for a list of frames.
    """

    def __init__(self, grids: CableGrid, threads: int = 1, session=None):
        self.grids = grids
        self.session = session if session is not None else models.session("cable_refiner", threads)
        self._input = self.session.get_inputs()[0].name
        self._x = np.zeros((BATCH_SIZE, mc.CABLE_CHANNELS, WINDOW, WINDOW), dtype=np.float32)
        self._y: np.ndarray | None = None

    def pack(self, slot: int, index: int, centre: tuple[float, float], frames: Mapping[int, GridFrame],
             last: int) -> tuple[int, int]:
        """Pack frame ``index``'s window, centred on the grid point ``centre``, into batch slot ``slot``;
        returns the window's origin. ``frames`` holds every frame the window reads (``window_indices``);
        ``last`` is the recording's last frame index."""
        origin = window_origin(centre)
        pack_window([frames[i] for i in window_indices(index, last)], self.grids.grid.wall_channel, origin,
                    out=self._x[slot])
        return origin

    def run(self, n: int) -> None:
        """Run the model on the batch, whose first ``n`` slots hold windows; the others are zeroed first."""
        self._x[n:] = 0.0
        self._y = self.session.run(None, {self._input: self._x})[0]

    def output(self, slot: int, index: int, origin: tuple[int, int]) -> Refined:
        """Frame ``index``'s result in batch slot ``slot`` from the last run, its window at ``origin``."""
        n = len(mc.CABLE_FRAME_OFFSETS)
        centre = n // 2
        x, y = self._x, self._y
        return Refined(index=int(index), origin=origin, body_logits=y[slot, 0], cable=y[slot, 1] >= _CABLE_LOGIT,
                       prior_logits=y[slot, 2], height_mm=x[slot, centre] * np.float32(_HEIGHT_CHANNEL_MM),
                       valid=x[slot, n + centre] > 0.5)

    def refine(self, targets: Sequence[int], frames: Mapping[int, GridFrame], last: int) -> list[Refined]:
        """The model's output for each frame in ``targets``, in order, each window centred on the frame's
        own centre.

        ``frames`` maps a frame index to its ``GridFrame`` and holds every frame the targets' windows
        read (``window_indices``); ``last`` is the recording's last frame index.
        """
        results: list[Refined] = []
        for start in range(0, len(targets), BATCH_SIZE):
            chunk = targets[start:start + BATCH_SIZE]
            origins = [self.pack(b, index, frames[index].centre, frames, last) for b, index in enumerate(chunk)]
            self.run(len(chunk))
            results.extend(self.output(b, index, origins[b]) for b, index in enumerate(chunk))
        return results
