"""The streaming pass: every frame of a recording read once, its animal found, cropped and handed on.

One loop serves both tracks. Three threads share the work:

- **the reader** (``Prefetch``) decodes frames ahead of the loop into a bounded queue;
- **the main thread** runs the track: segmentation, tracking and the crops for the untethered track
  (``UntetheredTrack``), the cable tracker, the cable model and the cabled crops for the cabled one
  (``CabledTrack``), and the head and tail network for both (``FlipBatch``);
- **the writer** (``Writer``) appends each frame's crop to the pass-one cache (``output.FrameCache``)
  and its picture to the movie (``output.Movie``).

``stream`` drives them: it counts the frames on the first pass's bar (``FIRST_PASS``; the one
``run.extract`` opens when it hands it one) and asks ``moseq2_common.report.checkpoint`` before each one,
and every half second while it waits for the reader, so a Stop lands within a frame even while the reader is
still on its way to the first frame (a ``.tar.gz`` read from its start, a video decoded forward from a
keyframe). When any thread fails, the others stop and the first error is raised from ``stream``; on any exit
the reader and the writer are stopped and joined before ``stream`` returns or raises. The reader stops
through the ``threading.Event`` its loops check (``reader.Recording.frames``); after a Stop or a failure the
writer drops the calls still queued, since the outputs they would write are discarded. A pass over a
recording whose frames are counted as they are read (an ``.mkv``) ends with the file, and sizes its bar and
its columns from the length the file states until then (``stream``'s ``counting``).

A track is the hook the loop calls: ``run(frames)`` with the frames as ``(k, raw)`` in order (``k``
counts from the first frame extracted). It hands each frame back once, in order, through
``Pass1.commit`` with the frame's values, its crop and its mask; a frame can come back several frames
after it was read (the untethered tracker's start, the cable model's look-ahead).

**The untethered track** pushes each frame through ``track.AnimalTracker`` with its neighbours
(``track.with_neighbours``), and for a frame with an animal cuts the head and tail network's crop
from the raw frame, the segmenter's mask brought onto the crop's window, at the tracker's axis.

**The cabled track** follows the research pipeline's order (``cable`` package docstring): each
frame's floor drift is updated and the frame goes to the cable tracker (``track.CableTracker``),
which packs it for the cable model, runs the coarse locator on it when it has to, and hands frames
back in order, eight at a time once six frames past them have arrived, each with the cable model's
output and the blob chosen as the animal. For each frame handed back: its crop, cable flags and
height prior (``frame.cabled_frame``), cut with the 3D arena test the tracker's packing ran.

**Head and tail** (``FlipBatch``): each frame with an animal fills the next slot of the network's
batch of 128, in frame order; a full batch, and the last one, run at once and each frame's
probability that the head lies along its axis is filled in (softened by the cable's share of the
body on the cabled track; ``heading.flip.head_probability``).

Only per-frame numbers (``Columns``) stay in memory: the crops go to disk through the writer.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterator

import numpy as np

from moseq2_common.report import checkpoint, progress
from moseq2_extract.depth import model_contract as mc
from moseq2_extract.depth.cable.frame import cabled_frame
from moseq2_extract.depth.cable.refiner import CableGrid, CableRefiner
from moseq2_extract.depth.cable.track import CableTracker, Tracked
from moseq2_extract.depth.drift import FloorDrift
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.heading.flip import FlipCropper, FlipNetwork, head_probability
from moseq2_extract.depth.track import AnimalTracker, with_neighbours
from moseq2_extract.depth.types import Candidate, Probe, Stage1

__all__ = ["FIRST_PASS", "PASSES", "PREFETCH_FRAMES", "SECOND_PASS", "CabledTrack", "Columns", "FlipBatch", "Pass1",
           "Prefetch", "UntetheredTrack", "Writer", "candidate_window_mask", "stream"]

#: The two stages an extraction's progress shows, each a bar counting the recording's frames: the streaming pass,
#: a frame at a time, then the second pass (``run.second_pass``), a slab of frames at a time, from the heading
#: model until the outputs are written. A project's run shows them in the recording's row, and a cluster job
#: counts them (``moseq2_extract.project``). Claude's drafts, for John.
FIRST_PASS = "Pass 1 of 2"
SECOND_PASS = "Pass 2 of 2"
PASSES = (FIRST_PASS, SECOND_PASS)
#: Frames the reader decodes ahead of the loop.
PREFETCH_FRAMES = 32
#: How long, in seconds, the loop waits for the reader before asking again whether to stop.
_POLL_S = 0.5
#: Blocks the writer holds before the loop waits for it.
_WRITER_DEPTH = 64
#: The fewest frames the columns of a pass that counts its recording grow by when it reads past them.
_COUNTED_GROWTH = 1024


# -- threads ---------------------------------------------------------------------------------------------------------


class _End:
    """The end of a queue's items."""


class _Failed:
    def __init__(self, error: BaseException):
        self.error = error


class Prefetch:
    """``(index, frame)`` of ``recording``'s frames ``[start, stop)``, decoded ahead on a thread.

    Iterating raises what the reader raised; while it waits for a frame it calls ``waiting`` (when given)
    every ``_POLL_S`` seconds, which may raise to end the wait. ``close`` stops the reader and waits for it.
    """

    def __init__(self, recording, start: int, stop: int | None, *, threads: int = 2, depth: int = PREFETCH_FRAMES,
                 waiting: Callable[[], None] | None = None):
        self._items: queue.Queue = queue.Queue(maxsize=max(1, int(depth)))
        self._stopping = threading.Event()
        self._waiting = waiting
        self._source = recording.frames(start, stop, threads=threads, stop_event=self._stopping)
        self._thread = threading.Thread(target=self._read, name="moseq2-extract-reader", daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stopping.is_set():
            try:
                self._items.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _read(self) -> None:
        try:
            for item in self._source:
                if not self._put(item):
                    return
            self._put(_End())
        except BaseException as error:  # noqa: BLE001 -- handed to the loop, which raises it
            self._put(_Failed(error))

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        while True:
            try:
                item = self._items.get(timeout=_POLL_S)
            except queue.Empty:
                if self._waiting is not None:
                    self._waiting()
                continue
            if isinstance(item, _End):
                return
            if isinstance(item, _Failed):
                raise item.error
            yield item

    def close(self) -> None:
        self._stopping.set()
        while True:
            try:
                self._items.get_nowait()
            except queue.Empty:
                break
        self._thread.join()
        close = getattr(self._source, "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: BLE001 -- a generator stopped on another thread can't be closed here
                pass


class Writer:
    """Runs the calls ``submit`` is given, in order, on a thread. A call that raises stops the writer: the next
    ``submit`` and ``close`` raise its error. ``close(raise_error=False)``, after a Stop or a failure, drops the
    calls still queued."""

    def __init__(self, depth: int = _WRITER_DEPTH):
        self._jobs: queue.Queue = queue.Queue(maxsize=max(1, int(depth)))
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._work, name="moseq2-extract-writer", daemon=True)
        self._thread.start()

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            if self._error is not None:
                continue
            try:
                job[0](*job[1])
            except BaseException as error:  # noqa: BLE001 -- raised on the loop's thread
                self._error = error

    def submit(self, call: Callable, *args) -> None:
        if self._error is not None:
            raise self._error
        self._jobs.put((call, args))

    def close(self, *, raise_error: bool = True) -> None:
        """Wait for every call submitted and raise the first error; with ``raise_error`` False, drop the calls
        not yet started, wait for the one running, and raise nothing."""
        if not raise_error:
            while True:
                try:
                    self._jobs.get_nowait()
                except queue.Empty:
                    break
        self._jobs.put(None)
        self._thread.join()
        if raise_error and self._error is not None:
            raise self._error


# -- what the pass keeps ----------------------------------------------------------------------------------------------

#: Each per-frame column, its type and its value before the frame is filled in.
_COLUMNS = {
    "found": (bool, False), "x_px": (np.float64, np.nan), "y_px": (np.float64, np.nan),
    "x_mm": (np.float64, np.nan), "y_mm": (np.float64, np.nan), "z_mm": (np.float64, np.nan),
    "axis": (np.float64, np.nan), "length_mm": (np.float64, np.nan), "width_mm": (np.float64, np.nan),
    "area_mm2": (np.float64, np.nan), "head_probability": (np.float32, 0.5), "probability": (np.float32, 0.0),
    "max_probability": (np.float32, 0.0), "full_arena": (bool, False), "filled_fraction": (np.float32, 0.0),
    "jump_mm": (np.float32, np.nan), "n_blobs": (np.int32, 0), "drift_mm": (np.float32, 0.0),
    "body_px": (np.float32, 0.0), "cable_px": (np.float32, 0.0), "max_height_mm": (np.float32, 0.0),
    "exterior_touch": (bool, False), "cable_fraction": (np.float32, 0.0),
    "window_x0": (np.float32, np.nan), "window_y0": (np.float32, np.nan), "window_x1": (np.float32, np.nan),
    "window_y1": (np.float32, np.nan),
}


class Columns:
    """The pass's per-frame numbers, one array each of ``n`` frames (``_COLUMNS``): whether the animal was found,
    its centroid in the image and in mm from the optical axis, its depth, its body axis, length, width and area,
    the head and tail network's probability, the segmentation's mean and peak probability, whether the full arena
    was searched, the share of the animal's pixels filled, the tracker's jump, the blobs seen, the floor drift,
    on the untethered track the image box of the local window that found the animal (``window_x0`` to
    ``window_y1``, NaN for a full-arena pass), and on the cabled track the crop's body and cable pixels, its
    highest point, whether a cable touches the body from outside and the cable's share of the body."""

    def __init__(self, n: int):
        self.n = int(n)
        for name, (dtype, fill) in _COLUMNS.items():
            setattr(self, name, np.full(self.n, fill, dtype=dtype))

    def as_dict(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in _COLUMNS}

    def resize(self, n: int) -> None:
        """Hold ``n`` frames: each column cut to its first ``n``, or lengthened with its value before a frame is
        filled in. A pass that counts its recording sizes the columns from the length the file states and
        resizes them to the frames it read."""
        n = int(n)
        for name, (dtype, fill) in _COLUMNS.items():
            column = np.full(n, fill, dtype=dtype)
            kept = min(n, self.n)
            column[:kept] = getattr(self, name)[:kept]
            setattr(self, name, column)
        self.n = n


class FlipBatch:
    """The head and tail network's batches, filled in frame order (module docstring)."""

    def __init__(self, network: FlipNetwork, columns: Columns):
        self.network = network
        self.columns = columns
        self._frames: list[int] = []
        self._cable: list[float] = []

    def slot(self, k: int, cable_fraction: float | None = None) -> np.ndarray:
        """The slot frame ``k``'s crop goes in; the batch runs first when it is full."""
        if self.network.full:
            self.run()
        self._frames.append(k)
        self._cable.append(0.0 if cable_fraction is None else float(cable_fraction))
        return self.network.slot()

    def run(self) -> None:
        if not self._frames:
            return
        logits = self.network.run()
        fraction = np.asarray(self._cable, dtype=np.float32)
        probability = head_probability(logits, fraction)
        self.columns.head_probability[np.asarray(self._frames)] = probability
        self._frames.clear()
        self._cable.clear()


class Pass1:
    """What the streaming pass writes: the per-frame ``columns``, the crops through ``writer`` into ``cache``, and
    each frame's picture into ``movie`` (None for none)."""

    def __init__(self, columns: Columns, cache, writer: Writer, movie=None):
        self.columns = columns
        self.cache = cache
        self.writer = writer
        self.movie = movie
        self.committed = 0

    def commit(self, k: int, raw: np.ndarray, drift_mm: float, crop, mask, prior=None, weight=None,
               outline=None) -> None:
        """Frame ``k``'s crop (None without an animal), with its soft outline's ``weight`` and, cabled, its height
        ``prior`` and ``outline`` heights (``output.FrameCache.append``), and its picture, after its columns are
        filled in."""
        if k != self.committed:
            raise RuntimeError(f"frame {k} was handed back out of order; expected {self.committed}")
        self.committed += 1
        self.writer.submit(self.cache.append, crop, mask, prior, weight, outline)
        if self.movie is not None:
            self.writer.submit(self.movie.write, raw, drift_mm)


def candidate_window_mask(candidate: Candidate, window: tuple[int, int, int, int]) -> np.ndarray:
    """The segmenter's mask of ``candidate``, on its grid box, brought onto the image window ``(y0, x0, y1, x1)``
    (bilinear, then at least half covered)."""
    import cv2

    y0, x0, y1, x1 = window
    ax, tx, ay, ty = candidate.grid_to_raw
    u0, v0 = candidate.box[0], candidate.box[1]
    to_window = np.array([[ax, 0.0, ax * u0 + tx - x0], [0.0, ay, ay * v0 + ty - y0]], dtype=np.float32)
    return cv2.warpAffine(np.asarray(candidate.mask, dtype=np.uint8) * 255, to_window, (x1 - x0, y1 - y0),
                          flags=cv2.INTER_LINEAR) >= 128


# -- the tracks -------------------------------------------------------------------------------------------------------


class UntetheredTrack:
    """The untethered track's hook (module docstring).

    ``timestamps_ms`` holds each extracted frame's time (index ``k``); ``nominal_ms`` the frame interval.
    """

    def __init__(self, stage1: Stage1, probe: Probe, out: Pass1, flips: FlipBatch, segmenter_session, *,
                 timestamps_ms: np.ndarray, nominal_ms: float, pixel_size_mm: float):
        self.out = out
        self.flips = flips
        self.cropper = FlipCropper.from_probe(stage1, probe)
        self.tracker = AnimalTracker(stage1, probe, segmenter_session, pixel_size_mm=pixel_size_mm,
                                     nominal_interval_s=nominal_ms / 1000.0)
        self.timestamps_ms = timestamps_ms
        self.nominal_ms = nominal_ms
        self._held: dict[int, tuple] = {}

    def run(self, frames) -> None:
        """Track every ``(k, raw)`` of ``frames`` and commit each frame."""
        for k, raw, previous, following, dt_s in with_neighbours(frames, self.timestamps_ms, self.nominal_ms):
            self._held[k] = (raw, previous, following)
            for result in self.tracker.push(k, raw, previous, following, dt_s):
                self._commit(result)
        for result in self.tracker.finish():
            self._commit(result)
        self.flips.run()

    def _commit(self, result) -> None:
        k = result.index
        raw, previous, following = self._held.pop(k)
        c = self.out.columns
        c.full_arena[k] = result.full_arena_pass
        c.jump_mm[k] = result.jump_mm
        c.n_blobs[k] = result.n_blobs
        c.drift_mm[k] = result.drift_mm
        if result.lost or result.candidate is None:
            self.out.commit(k, raw, result.drift_mm, None, None)
            return
        candidate = result.candidate
        c.found[k] = True
        c.x_px[k], c.y_px[k] = result.centroid_px
        c.x_mm[k], c.y_mm[k] = candidate.x_mm, candidate.y_mm
        c.z_mm[k] = candidate.z_mouse_mm
        c.axis[k] = result.axis_angle_rad
        c.length_mm[k] = candidate.length_mm
        c.width_mm[k] = candidate.width_mm
        c.area_mm2[k] = candidate.area_mm2
        c.probability[k] = result.probability
        c.max_probability[k] = result.max_probability
        c.filled_fraction[k] = result.filled_fraction
        if result.window_px is not None:
            c.window_x0[k], c.window_y0[k], c.window_x1[k], c.window_y1[k] = result.window_px
        window = self.cropper.window(result.centroid_px)
        mask = candidate_window_mask(candidate, window)
        self.cropper.crop(raw, result.centroid_px, result.axis_angle_rad, candidate.z_mouse_mm, result.drift_mm,
                          mask, exterior=(result.exterior_y, result.exterior_x), previous=previous,
                          following=following, out=self.flips.slot(k))
        self.out.commit(k, raw, result.drift_mm, result.outline_mm, result.mask, weight=result.outline_weight)


class CabledTrack:
    """The cabled track's hook (module docstring). ``grids`` is the cable model's grids on the arena grid at
    scale 1.0 (``refiner.cable_grid``). The tracker clamps the cable model's windows to the last frame decoded
    (``cable.track.CableTracker``), so the recording's length need not be known when the pass begins."""

    def __init__(self, stage1: Stage1, probe: Probe, out: Pass1, flips: FlipBatch, segmenter_session,
                 refiner: CableRefiner, grids: CableGrid):
        self.stage1 = stage1
        self.probe = probe
        self.out = out
        self.flips = flips
        self.grid = grids.grid
        self.cropper = FlipCropper.from_probe(stage1, probe)
        self.drift = FloorDrift.from_stage1(stage1)
        self.tracker = CableTracker(stage1, grids, segmenter_session, refiner)

    @classmethod
    def coarse_grid(cls, stage1: Stage1):
        """The arena grid the coarse locator and the cable model work on (scale 1.0)."""
        return build_arena_grid(stage1.arena, stage1.intrinsics, scale=mc.GRID_SCALE_MOUSE)

    def run(self, frames) -> None:
        """Track every ``(k, raw)`` of ``frames`` and commit each frame."""
        for k, raw in frames:
            drift = self.drift.update(raw)
            for tracked in self.tracker.push(k, raw, drift):
                self._commit(tracked)
        for tracked in self.tracker.finish():
            self._commit(tracked)
        self.flips.run()

    def _commit(self, tracked: Tracked) -> None:
        k = tracked.index
        raw, drift = tracked.raw, tracked.drift_mm
        chosen = tracked.selection
        frame = cabled_frame(tracked.refined, chosen, raw, drift, self.stage1, self.grid, self.probe,
                             exterior=tracked.exterior)
        c = self.out.columns
        c.drift_mm[k] = drift
        c.n_blobs[k] = chosen.n_blobs
        c.full_arena[k] = tracked.full_arena
        if not frame.found:
            self.out.commit(k, raw, drift, None, None, None)
            return
        c.found[k] = True
        c.x_px[k], c.y_px[k] = frame.centroid_px
        c.x_mm[k], c.y_mm[k] = frame.centroid_mm
        c.z_mm[k] = frame.z_mouse_mm
        c.axis[k] = frame.axis_rad
        c.length_mm[k] = frame.length_mm
        c.width_mm[k] = frame.width_mm
        c.area_mm2[k] = frame.area_mm2
        c.probability[k] = chosen.probability
        c.max_probability[k] = chosen.max_probability
        c.body_px[k] = frame.body_px
        c.cable_px[k] = frame.cable_px
        c.max_height_mm[k] = frame.max_height_mm
        c.exterior_touch[k] = frame.exterior_touch
        c.cable_fraction[k] = frame.cable_fraction
        window = self.cropper.window(frame.centroid_px)
        body, cable, prior = frame.window_arrays(self.grid, window)
        self.cropper.crop(raw, frame.centroid_px, frame.axis_rad, frame.z_mouse_mm, drift, body,
                          exterior=tracked.exterior, cable_mask=cable, cable_height_mm=prior,
                          out=self.flips.slot(k, frame.cable_fraction))
        self.out.commit(k, raw, drift, frame.heights, frame.flags, frame.prior_heights, frame.outline_weight,
                        frame.outline_mm)


# -- the pass ---------------------------------------------------------------------------------------------------------


def stream(recording, first: int, last: int | None, track, out: Pass1, *, threads: int = 2, counting: bool = False,
           total: int | None = None, bar=None) -> int:
    """Run the streaming pass over ``recording``'s frames ``[first, last)`` through ``track`` (module docstring);
    the number of frames read.

    With ``counting``, the recording's frames are being counted as the pass reads them (an ``.mkv``): the pass
    reads up to ``last``, or to the end of the file when that comes first or ``last`` is None; its own bar counts
    towards ``total``, the length the file states (None when it states none); and ``out.columns`` is lengthened
    as frames arrive past it. Every frame is committed to ``out`` in order when it returns, and the writer has
    written everything submitted. Raises ``moseq2_common.errors.StepStopped`` when the person asks the step to
    stop, and whatever a thread raised. ``bar`` is advanced a frame at a time, and its owner ends it; without one
    the pass opens its own ``FIRST_PASS`` bar, which ends with whatever ended the pass, so a GUI's row reads
    stopped or failed rather than done.
    """
    reader = Prefetch(recording, first, last, threads=threads, waiting=checkpoint)
    finished = False
    read = 0

    def frames(bar):
        nonlocal read
        for index, raw in reader:
            checkpoint()
            k = index - first
            if counting and out.columns is not None and k >= out.columns.n:
                out.columns.resize(max(k + 1, out.columns.n + max(_COUNTED_GROWTH, out.columns.n // 8)))
            read += 1
            yield k, raw
            bar.advance()

    try:
        if bar is not None:
            track.run(frames(bar))
        else:
            with progress(FIRST_PASS, total if counting else last - first, unit="frames") as own:
                track.run(frames(own))
        expected = read if counting else last - first
        if out.committed != expected:
            raise RuntimeError(f"the streaming pass handed back {out.committed} of {expected} frames")
        finished = True
    finally:
        reader.close()
        out.writer.close(raise_error=finished)
    return read
