"""One recording extracted end to end, its startup probe on its own, and what the extraction preview shows.

**Extracting a recording** (``extract``) runs in four parts.

1. *What the passes read* (``prepare``): the recording opened (``reader.open_recording``), with its
   lens (``intrinsics.resolve``) and its ``metadata.json`` (``output.acquisition_metadata``), both read
   before any frame; its timestamps read and matched to its frames (``timestamps.find``,
   ``timestamps.match``): extra timestamps are left unused, up to a second of frames past the last
   timestamp are left out, and more stops the extraction (``timestamps.TimestampCountError``); the frame
   interval the passes use from the median interval of the timestamps read
   (``timestamps.nominal_interval_ms``) and the frame rate written for the steps after from the same
   median to the nearest whole frame per second (``moseq2_common.timestamps.rate_from_timestamps``, else
   the rate the video declares); ``SAMPLE_FRAMES`` frames spread across it (``reader.Recording.sample``), and
   Stage 1 built from them (``stage1.build_stage1``) and the startup probe measured on them
   (``probe.probe_recording``), or both as a project kept them from measuring the recording (``measure``), in
   which case no sample frame is read; and the background switched as the probe found the recording
   (``probe.apply_probe``). The frames extracted are ``[first, last)`` of the frames with a timestamp
   (``frame_range``): ``num_frames`` takes the first of those, and ``frame_trim``'s end trim counts back
   from the last of them.

   A recording whose size or header gives its frame count has its timestamps matched before any frame
   is read. An ``.mkv`` states only its length in time, so its frames are counted by reading them, and
   an extraction counts them in its streaming pass (``prepare``'s ``count_in_pass``) rather than
   reading the file once beforehand: without a timestamp file, it carries one time per frame
   (``timestamps.own_times``), the times of its first ``TIMED_FRAMES`` frames are read for the interval
   and rate the pass starts from, the pass keeps each frame's time as it reads it, and the interval and
   rate are taken again from every time read once it ends; with one, the pass reads up to its last
   timestamp and the rule is applied once it ends, counting at most one frame more than the rule allows
   past it, so a timestamp file that stops too early stops the extraction at the end of the pass, with
   nothing written. The pass's bar and per-frame arrays work from the length the file states until the
   pass reaches the end, and the outputs hold exactly the frames read (``_settle``). An end trim needs the
   count first, and so does ``num_frames`` stopping before a timestamp file's last timestamp, since the
   rule looks past it; those count an ``.mkv`` before the pass as far as they need: without a timestamp
   file to its end (or to ``num_frames``), with one no further than the rule looks.
2. *The streaming pass* (``loop.stream``) over those frames through the track ``tethered`` picks
   (``loop.UntetheredTrack``, ``loop.CabledTrack``), each frame's crop written to the pass-one cache
   (``output.FrameCache``) and its picture to ``results.mp4`` (``output.Movie``). The cabled track
   refuses a rat-sized animal first (``cable.refiner.require_mouse_scale``), naming the project's
   Animals setting when the run's record names a project, else ``--cable``.
3. *The trajectory* (``trajectory``): the heading model over every frame
   (``heading.hmm.heading_hmm``), each frame's crop angle (its body axis, turned by half a turn where
   the heading points against it), and the smoothed heading and centroid (``heading.smooth``).
4. *The second pass*, slab by slab over the cache (``second_pass``). Untethered: each crop's outline
   heights, cut unrotated, are warped to the smoothed pose with the soft outline's weight
   (``heading.smooth.warp_outlines``, ``crop.outline_weight``), heights capped at ``min(height clip,
   ceiling)`` of the probe. Cabled: the repair model is fitted once on the
   recording's clean frames (``cable.repair.fit_repair_model``); per slab of
   ``cable.repair.SLAB_FRAMES`` with its halo, each crop is turned half a turn where its heading
   flipped, the body under the cable repaired (``cable.repair.repair_slab``), the share of the body
   rebuilt measured before the warp, and the crop warped at its crop angle (heights capped at
   ``cable.frame.HEIGHT_CAP_MM``); the warped frames are then cleaned of the cable's striations
   (``cable.striation.clean_striation_slab``) with ``cable.striation.HALO`` frames carried between
   slabs, so every frame is cleaned exactly as cleaning the whole recording would clean it, and the
   stubs the cleaner trims leave the written mask too; the cleaned body and the measured heights off it,
   warped at the same pose, are then weighted by the soft outline. Both tracks write the frames in whole
   mm (``heading.smooth.quantize``) and measure each frame's area on the written mask and its mean height
   on the unweighted heights inside it; a frame whose written mask is empty keeps the streaming pass's
   area.

Then the 17 scalars (``heading.smooth.trajectory_scalars``), the per-frame confidence and its summary
(``qc``), and the contact sheet.

**Progress and Stop.** The extraction's progress is two stages, each a bar counting the recording's frames
(``loop.PASSES``): ``loop.FIRST_PASS`` counts each frame of the streaming pass as it is read (for an ``.mkv``
the pass counts, towards the length the file states), and
``loop.SECOND_PASS`` begins with the trajectory and counts each slab's frames as the second pass writes them,
ending when the outputs are written, so a GUI's row reads done only then. The second pass's time left is
timed from its first slab (``moseq2_common.report.start_clock``), after the trajectory's heading model and,
on the cabled track, the cable repair fit, so their time is not counted as frames' time. A Stop is checked
before each frame, before the trajectory, before each slab of the second pass and before the contact sheet.

``results.h5``, ``results.mp4`` and ``results_qc.png`` are written
under temporary names and renamed when all three are complete, ``results.h5`` last
(``moseq2_common.records.atomic_outputs``), so a recording is extracted exactly when its
``results.h5`` exists; a Stop or a failure leaves the folder's previous outputs as they were. The
pass-one cache (``CACHE_NAME``) is deleted however the extraction ends. Only per-frame numbers stay in
memory; crops are on disk between the passes and in slabs after.

**The output crop.** The frames are cut ``crop_size_px`` pixels square at ``pixel_size_mm`` mm a
pixel: the recording's own probe's, or the project's (``moseq2_extract.project``), the largest over
every included recording, so every session of a project shares one scale.

**The record.** The recording (its frame count, or ``frame_count_at_least`` for an ``.mkv`` read only as
far as ``num_frames``; its frame size, frame rate and lens), the timestamp file and
``metadata.json`` are the run's inputs; what the run found goes in its options (``Record.ran_with``): the
SHA-256 of each model file it ran on (``models.model_fingerprints``), the probe as measured, the background mode,
the lens's source, the output crop, the heights the movie colours from first colour to last
(``movie_heights_mm``), the frames extracted, and the frames past the last timestamp and timestamps past the last
frame that were left out.

**Measuring a recording** (``measure``) runs the first part's Stage 1 and probe without the timestamps,
for a project to keep and every extraction and preview of the recording to read.

**The extraction preview** (``Previewer``) opens a recording once and extracts from it, entirely in
memory: the timeline's points, a few seconds each spread across the recording, each saying how sure the
passes were there (``Previewer.point``); and a clip of ``seconds`` from a frame, with ``margin`` seconds
more on each side so the heading model and the smoother see what they see in the full extraction
(``Previewer.clip``, ``PreviewClip``), with the full-frame view drawn over it (``_overlay``). It reads
only the frames it shows: an ``.mkv`` without a timestamp file has the times of its first
``TIMED_FRAMES`` frames read, and a frame past them is found by its time
(``reader.Recording.place_interval_ms``). ``preview_clip`` opens a recording for one clip.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from moseq2_common.records import Record, StepInputError, atomic_outputs, start_record, write_h5_record
from moseq2_common.report import checkpoint, current, progress, start_clock
from moseq2_common.timestamps import rate_from_timestamps

from moseq2_extract.depth import models
from moseq2_extract.depth import timestamps as ts
from moseq2_extract.depth.heading.hmm import elongation, frame_intervals, heading_hmm
from moseq2_extract.depth.heading.smooth import (
    crop_area_height,
    quantize,
    smooth_centroid,
    smooth_heading,
    trajectory_scalars,
    warp_crops,
    warp_outlines,
)
from moseq2_extract.depth.intrinsics import resolve as resolve_intrinsics
from moseq2_extract.depth.loop import (FIRST_PASS, SECOND_PASS, CabledTrack, Columns, FlipBatch, Pass1,
                                       UntetheredTrack, Writer, stream)
from moseq2_extract.depth.output import (
    MOVIE_HEIGHTS_MM,
    FrameCache,
    MemoryCache,
    Movie,
    ResultsFile,
    acquisition_metadata,
    write_misc_metadata,
)
from moseq2_extract.depth.probe import apply_probe, probe_recording
from moseq2_extract.depth.qc import contact_sheet, frame_qc, sheet_indices, summary
from moseq2_extract.depth.reader import open_recording
from moseq2_extract.depth.stage1 import build_stage1
from moseq2_extract.depth.types import Intrinsics, Probe, Stage1

__all__ = ["CACHE_NAME", "MEASURE_STEPS", "OUTPUT_NAME", "OUTPUT_SUFFIXES", "PREVIEW_MARGIN_S", "PREVIEW_SECONDS",
           "SAMPLE_FRAMES", "SLAB_FRAMES", "TIMED_FRAMES", "TIMELINE_EVERY_S", "TIMELINE_FRAMES", "TIMELINE_POINTS",
           "TIMELINE_ZOOM_POINTS",
           "FrameRangeError", "Prepared", "PreviewClip", "Previewer", "Trajectory", "extract", "frame_range",
           "measure", "prepare", "preview_clip", "second_pass", "timeline_order", "trajectory"]

#: The frames Stage 1 and the probe read, spread across the recording.
SAMPLE_FRAMES = 200
#: The steps measuring a recording counts (``measure``'s ``advance``): each sample frame read, then Stage 1 built,
#: then the probe measured.
MEASURE_STEPS = SAMPLE_FRAMES + 2
#: The outputs' names in the output folder: ``results.h5``, ``results.mp4``, ``results_qc.png``.
OUTPUT_NAME = "results"
OUTPUT_SUFFIXES = (".h5", ".mp4", "_qc.png")
#: The pass-one cache's name in the output folder, deleted when the extraction ends.
CACHE_NAME = ".results.cache.h5"
#: Frames per slab of the untethered track's second pass.
SLAB_FRAMES = 3000
#: The preview's clip: how long it shows, and the margin extracted on each side of it, in seconds.
PREVIEW_SECONDS = 10.0
PREVIEW_MARGIN_S = 5.0
#: Frames from the first whose times are read from an ``.mkv`` without a timestamp file before any frame is
#: extracted, for the frame interval and rate: the extraction's streaming pass starts from them and reads the
#: rest, and the preview finds a frame past them by its time (``reader.Recording.place_interval_ms``).
TIMED_FRAMES = 300
#: The frame rate assumed for a recording whose timestamps give none, frames a second.
_DEFAULT_FPS = 30.0


class FrameRangeError(StepInputError, ValueError):
    """The frames to extract, from ``frame_trim`` and ``num_frames``, are not a range of the recording."""


# -- what the passes read ---------------------------------------------------------------------------------------------


@dataclass
class Prepared:
    """What every pass over a recording reads (module docstring, part 1).

    ``timestamps_ms`` holds one time per frame that can be extracted: every frame of the recording, or those up
    to its last timestamp; for an ``.mkv`` read only as far as ``prepare``'s ``frames``, its first frames, and
    ``complete`` is False until the times read reach its end (``times`` reads past them). ``timestamp_count``
    is how many the timestamps held; ``frames_left_out`` counts the recording's frames past its last timestamp
    and ``timestamps_left_out`` the timestamps past its last frame.
    ``nominal_ms`` is the frame interval the passes use; ``fps`` the frame rate the outputs are written at.
    ``probe`` is the probe as measured; ``output`` the same with the output crop the frames are cut at.
    ``stage1`` is Stage 1 with the probe applied. ``raw_stage1`` is Stage 1 before the probe is applied, as
    ``measure`` keeps it. ``sample_indices`` are the frames Stage 1 was built from, None when it was given (a
    project's, kept from when the recording was measured). ``acquisition`` is the recording's ``metadata.json`` (or its
    stand-in) and ``acquisition_source`` the file read, None for none (``output.acquisition_metadata``).

    ``counted`` is False while the streaming pass is still to count an ``.mkv``'s frames (``prepare``'s
    ``count_in_pass``): ``timestamps_ms`` then holds the times read before the pass (a timestamp file's, not yet
    matched, or an ``.mkv``'s own for its first frames), ``nominal_ms`` and ``fps`` come from them, and
    ``_settle`` matches them to the frames once the pass has read them.
    """

    recording: object
    name: str
    intrinsics: Intrinsics
    stage1: Stage1
    probe: Probe
    output: Probe
    sample_indices: np.ndarray | None = None
    raw_stage1: Stage1 | None = None
    acquisition: dict = field(default_factory=dict)
    acquisition_source: Path | None = None
    timestamps_ms: np.ndarray | None = None
    timestamp_source: str = ""
    timestamp_count: int = 0
    frames_left_out: int = 0
    timestamps_left_out: int = 0
    nominal_ms: float = 1000.0 / _DEFAULT_FPS
    fps: float = _DEFAULT_FPS
    complete: bool = True
    counted: bool = True

    @property
    def n_frames(self) -> int:
        """The frames that can be extracted, as far as their times were read (``complete``)."""
        return int(len(self.timestamps_ms)) if self.timestamps_ms is not None else int(self.recording.n_frames)

    @property
    def own_times(self) -> bool:
        """The times are an ``.mkv``'s own, one per frame (``timestamps.own_times``)."""
        return self.timestamp_source == ts.own_times(self.recording)

    def times(self, first: int, last: int) -> np.ndarray:
        """The times of frames ``[first, last)``, ms: those read, or past them, an ``.mkv``'s own times read now
        for the frames ``recording.frames(first, last)`` reads, which are fewer than asked for past its end."""
        if self.complete or last <= len(self.timestamps_ms):
            return self.timestamps_ms[first:last]
        return self.recording.container_timestamps_ms(first, last)

    def pass_times(self, first: int):
        """The times of frames ``first + k``, by ``k``, for a streaming pass that counts the recording
        (``counted`` False): a timestamp file's, or an ``.mkv``'s own as the reader reads each frame
        (``_CountedTimes``)."""
        if self.own_times:
            return _CountedTimes(self.recording, first)
        return self.timestamps_ms[first:]


class _CountedTimes:
    """Frame ``first + k``'s time in ms at index ``k``, as the reader counted it when it read the frame
    (``reader.Recording.frame_time_ms``). The streaming pass asks for a frame's time only after the reader has
    handed the frame over, so the time is always there."""

    def __init__(self, recording, first: int):
        self._recording = recording
        self._first = int(first)

    def __getitem__(self, k: int) -> float:
        return self._recording.frame_time_ms(self._first + int(k))


def _scene(recording, name: str, segmenter, *, probe: Probe | None, stage1: Stage1 | None = None,
           pixel_size_mm: float | None, crop_size_px: int | None, intrinsics: Intrinsics | None = None,
           threads: int = 1, advance=None) -> Prepared:
    """The recording's Stage 1 and probe, each the one given or measured on ``SAMPLE_FRAMES`` sample frames read
    on ``threads`` threads, the probe applied, with the output crop; ``advance`` counts ``MEASURE_STEPS``."""
    if intrinsics is None:
        intrinsics = resolve_intrinsics(recording)
    step = advance or (lambda n=1: None)
    indices = None
    if stage1 is None or probe is None:
        read = [0]

        def one(n=1):
            read[0] += n
            step(n)

        indices, samples = recording.sample(SAMPLE_FRAMES, threads=threads, advance=one)
        step(SAMPLE_FRAMES - read[0])
        checkpoint()
        if stage1 is None:
            stage1 = build_stage1(samples, intrinsics, name)
        step(1)
        checkpoint()
        if probe is None:
            probe = probe_recording(samples, stage1, segmenter, name)
        step(1)
    else:
        step(MEASURE_STEPS)
    applied = apply_probe(stage1, probe)
    output = replace(probe, pixel_size_mm=float(pixel_size_mm or probe.pixel_size_mm),
                     crop_size_px=int(crop_size_px or probe.crop_size_px))
    return Prepared(recording=recording, name=name, intrinsics=intrinsics, stage1=applied, probe=probe,
                    output=output, sample_indices=indices, raw_stage1=stage1)


def prepare(path: str | os.PathLike, segmenter, *, probe: Probe | None = None, stage1: Stage1 | None = None,
            pixel_size_mm: float | None = None, crop_size_px: int | None = None, frames: int | None = None,
            count_in_pass: bool = False, threads: int = 1, advance=None) -> Prepared:
    """What every pass over the recording at ``path`` reads (module docstring, part 1).

    ``segmenter`` is the segmenter's session (``models.session("segmenter", threads)``). ``probe`` and ``stage1``
    are the probe and Stage 1 (before the probe is applied) a project kept from measuring the recording
    (``measure``), None to measure them on sample frames read on ``threads`` threads, ``advance`` counting
    ``MEASURE_STEPS``; ``pixel_size_mm`` and ``crop_size_px`` the output crop, None for the
    probe's. ``frames`` is the most frames from the first the passes read, None for every frame: an ``.mkv``
    without a timestamp file is counted, and its frames' times read, only that far, and nothing else is read
    past the frames passed over. The lens and the ``metadata.json`` are read first, so a recording without a lens
    (``intrinsics.CameraCalibrationError``) or with a ``metadata.json`` that cannot be read
    (``reader.MetadataError``) stops before any frame is read. Unless ``count_in_pass`` leaves it to the pass, the
    timestamps are matched to the frames here too, so a recording whose timestamps stop too early raises
    ``timestamps.TimestampCountError`` before any frame is read; warns when frames or timestamps are left out. An
    ``.mkv`` with a timestamp file is counted no further than the rule needs (``_match``).

    ``count_in_pass`` leaves an ``.mkv`` whose frames are not counted yet to be counted by the streaming pass
    (``Prepared.counted`` False): without a timestamp file only its first ``TIMED_FRAMES`` frames' times are read
    here, and with one, when ``frames`` reaches its last timestamp, the timestamps are matched only after the
    pass (``_settle``).
    """
    recording = open_recording(path)
    name = str(path)
    intrinsics = resolve_intrinsics(recording)
    acquisition, acquisition_source = acquisition_metadata(recording)
    in_pass = bool(count_in_pass) and recording.n_frames_known is None
    ahead = frames
    if in_pass:
        ahead = TIMED_FRAMES if frames is None else min(int(frames), TIMED_FRAMES)
    found, source = ts.find(recording, ahead)
    fps = rate_from_timestamps(found, ts.TIMESTAMP_UNIT) or float(recording.fps or _DEFAULT_FPS)
    own = source == ts.own_times(recording)
    counted = True
    frames_left_out = timestamps_left_out = 0
    if own:  # a recording no longer than the frames timed is counted already
        matched, counted = found, not in_pass or recording.n_frames_known is not None
    elif in_pass and (frames is None or int(frames) >= found.size):
        matched, counted = found, False
    else:
        matched, frames_left_out, timestamps_left_out = _match(recording, found, fps, name=name, source=source)
    prepared = _scene(recording, name, segmenter, probe=probe, stage1=stage1, pixel_size_mm=pixel_size_mm,
                      crop_size_px=crop_size_px, intrinsics=intrinsics, threads=threads, advance=advance)
    prepared.acquisition = acquisition
    prepared.acquisition_source = acquisition_source
    prepared.timestamps_ms = matched
    prepared.timestamp_source = source
    prepared.timestamp_count = int(found.size)
    prepared.frames_left_out = int(frames_left_out)
    prepared.timestamps_left_out = int(timestamps_left_out)
    prepared.nominal_ms = ts.nominal_interval_ms(matched, recording.fps)
    prepared.fps = fps
    prepared.complete = not own or recording.n_frames_known is not None
    prepared.counted = counted
    return prepared


def _match(recording, found: np.ndarray, fps: float, *, name: str, source: str,
           after_pass: bool = False) -> tuple[np.ndarray, int, int]:
    """``timestamps.match`` for the timestamps ``found`` in ``source``, warning when frames or timestamps are left
    out. A recording whose frames are not all counted yet (an ``.mkv``) is counted only to one frame more than the
    rule allows past the last timestamp, which is as far as the rule looks; ``after_pass`` says the streaming pass
    counted it up to the last timestamp (``_settle``)."""
    if recording.n_frames_known is None:
        n_total = recording.count(int(found.size) + ts.short_frames_allowed(fps) + 1)
    else:
        n_total = int(recording.n_frames_known)
    matched, frames_left_out, timestamps_left_out = ts.match(
        found, n_total, fps, recording=name, source=source, in_tarball=recording.kind == "tar",
        at_least=recording.n_frames_known is None, after_pass=after_pass)
    if frames_left_out:
        current().warning(
            f"{name} has {n_total} frames but {source} holds {found.size} timestamps, so "
            f"{_last_frames(frames_left_out)} after the last timestamp {_left_out(frames_left_out)} of the "
            "extraction. A recording usually ends this way when the camera stopped while the timestamp file was "
            "being written; the frames before it are extracted as usual.")
    elif timestamps_left_out:
        current().warning(
            f"{source} holds {found.size} timestamps for the {n_total} frames of {name}, so the last "
            f"{timestamps_left_out} are not used. If {source} belongs to another recording, put the recording's own "
            "timestamp file beside it and extract it again.")
    return matched, int(frames_left_out), int(timestamps_left_out)


def _settle(prepared: Prepared, read_to: int) -> None:
    """The times of a recording the streaming pass counted (``Prepared.counted`` False), once it has read up to
    frame ``read_to``: an ``.mkv``'s own times, every one the pass read, with the frame interval and rate taken
    again from them; or the timestamp file's matched to the frames (``_match``), which may raise
    ``timestamps.TimestampCountError`` now."""
    recording = prepared.recording
    if prepared.own_times:
        found = recording.container_timestamps_ms(0, read_to)
        prepared.timestamps_ms = found
        prepared.timestamp_count = int(found.size)
        prepared.fps = rate_from_timestamps(found, ts.TIMESTAMP_UNIT) or float(recording.fps or _DEFAULT_FPS)
        prepared.complete = recording.n_frames_known is not None
    else:
        matched, frames_left_out, timestamps_left_out = _match(
            recording, prepared.timestamps_ms, prepared.fps, name=prepared.name, source=prepared.timestamp_source,
            after_pass=True)
        prepared.timestamps_ms = matched
        prepared.frames_left_out = frames_left_out
        prepared.timestamps_left_out = timestamps_left_out
    prepared.nominal_ms = ts.nominal_interval_ms(prepared.timestamps_ms, recording.fps)
    prepared.counted = True


def _last_frames(n: int) -> str:
    return "the last frame" if n == 1 else f"the last {n} frames"


def _left_out(n: int) -> str:
    return "is left out" if n == 1 else "are left out"


def measure(path: str | os.PathLike, *, threads: int = 2, advance=None) -> tuple[Probe, Stage1]:
    """The startup probe of the recording at ``path`` and its Stage 1 before the probe is applied, measured on its
    sample frames read on ``threads`` threads (``probe.probe_recording``, ``stage1.build_stage1``), as an
    extraction or the preview measures them; its timestamps are not read. ``advance``, when given, is called with
    the steps done as they are, ``MEASURE_STEPS`` in all: each sample frame read, Stage 1, the probe."""
    with models.limit_library_threads():
        segmenter = models.session("segmenter", threads)
        prepared = _scene(open_recording(path), str(path), segmenter, probe=None, pixel_size_mm=None,
                          crop_size_px=None, threads=threads, advance=advance)
        return prepared.probe, prepared.raw_stage1


def frame_range(n_total: int, frame_trim: Sequence[int] = (0, 0), num_frames: int | None = None,
                recording: str = "the recording") -> tuple[int, int]:
    """``(first, last)``: the frames of a recording of ``n_total`` frames that are extracted, ``[first, last)``.

    ``num_frames`` takes the recording's first frames only (all of them when it holds fewer, with a warning);
    ``frame_trim`` then leaves out frames at the start and the end: a start trim of every frame is ignored, and
    so is an end trim reaching the frames the start trim leaves. A negative trim or a ``num_frames`` under 1
    raises ``FrameRangeError``.
    """
    trim = _checked_trim(frame_trim, num_frames, recording)
    n = int(n_total)
    if num_frames is not None:
        if int(num_frames) > n:
            current().warning(f"{recording} has {n} frames, fewer than the {num_frames} `extract.num_frames` asks "
                              f"for, so all {n} are extracted.")
        n = min(n, int(num_frames))
    first = trim[0] if 0 < trim[0] < n else 0
    last = n - trim[1] if trim[1] > 0 and first < n - trim[1] else n
    return first, last


def _checked_trim(frame_trim: Sequence[int], num_frames: int | None, recording: str) -> tuple[int, int]:
    """``frame_trim`` as two whole numbers, raising ``FrameRangeError`` for a trim or ``num_frames`` that
    ``frame_range`` cannot take."""
    trim = tuple(int(value) for value in frame_trim)
    if len(trim) != 2 or min(trim) < 0:
        raise FrameRangeError(
            f"The frame trim for {recording} is {list(frame_trim)}; it takes two whole numbers of 0 or more, the "
            "frames to leave out at the start and at the end.",
            fix="set `extract.frame_trim` to two whole numbers of 0 or more, such as [0, 0], and extract the "
                "recording again.")
    if num_frames is not None and int(num_frames) < 1:
        raise FrameRangeError(
            f"The number of frames to extract from {recording} is {num_frames}; it takes 1 or more, or nothing for "
            "every frame.",
            fix="set `extract.num_frames` to 1 or more, or delete the value to extract every frame, and extract "
                "the recording again.")
    return trim


def _open_range(prepared: Prepared, frame_trim: Sequence[int], num_frames: int | None) -> tuple[int, int | None]:
    """``(first, stop)`` for a streaming pass that counts the recording (``Prepared.counted`` False, ``frame_trim``
    without an end trim): it reads from frame ``first`` until frame ``stop``, or to the end of the file when that
    comes first or ``stop`` is None. ``num_frames`` and a timestamp file's last timestamp bound it, and the start
    trim is left out as ``frame_range`` leaves it out, which counts the recording up to it."""
    trim = _checked_trim(frame_trim, num_frames, prepared.name)
    stop = None if num_frames is None else int(num_frames)
    if not prepared.own_times:
        stop = len(prepared.timestamps_ms) if stop is None else min(stop, len(prepared.timestamps_ms))
    start = trim[0]
    kept = 0 < start and (stop is None or start < stop) and prepared.recording.count(start + 1) > start
    return (start if kept else 0), stop


def _stated_frames(prepared: Prepared, first: int, stop: int | None) -> int | None:
    """The frames a pass from ``first`` to ``stop`` reads by the length the recording's file states
    (``reader.Recording.n_frames_hint``), for its bar and the first size of its columns; None when the file states
    no length and ``stop`` is None."""
    hint = prepared.recording.n_frames_hint
    if hint is None:
        return None if stop is None else max(stop - first, 0)
    end = int(hint) if stop is None else min(int(hint), stop)
    return max(end - first, 0)


# -- the passes -------------------------------------------------------------------------------------------------------


def _arena_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0, 0, mask.shape[0], mask.shape[1]
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def _preview_box(stage1: Stage1) -> tuple[int, int, int, int]:
    """``(y0, x0, y1, x1)``: what the preview's full-frame view shows, the arena and the band outside it where the
    3D test keeps a rearing animal's head or body over the wall (``roi3d.outer_band``)."""
    return _arena_box(stage1.arena.mask | stage1.roi3d.outer_band)


def _first_pass(prepared: Prepared, first: int, last: int | None, cache, movie, *, tethered: bool, threads: int,
                segmenter, times_ms=None, counting: bool = False, bar=None) -> Columns:
    """The streaming pass over frames ``[first, last)``, whose times are ``times_ms`` (``prepared.times`` when
    None): the per-frame columns, with every crop in ``cache``. With ``counting``, the pass counts the recording
    as it reads it (``Prepared.counted`` False): it reads to the end of the file when that comes before ``last``
    (or ``last`` is None), and the columns hold exactly the frames read. ``bar`` is the bar it advances a frame
    at a time (``loop.stream``)."""
    from moseq2_extract.depth.heading.flip import FlipNetwork

    if times_ms is None:
        times_ms = prepared.times(first, last)
    total = _stated_frames(prepared, first, last) if counting else last - first
    columns = Columns(total or 0)
    writer = Writer()
    out = Pass1(columns, cache, writer, movie)
    flips = FlipBatch(FlipNetwork(threads), columns)
    stage1, output = prepared.stage1, prepared.output
    if tethered:
        from moseq2_extract.depth.cable.refiner import CableRefiner, cable_grid

        grid = CabledTrack.coarse_grid(stage1)
        grids = cable_grid(stage1, grid)
        track = CabledTrack(stage1, output, out, flips, segmenter, CableRefiner(grids, threads), grids)
    else:
        track = UntetheredTrack(stage1, prepared.probe, out, flips, segmenter,
                                timestamps_ms=times_ms, nominal_ms=prepared.nominal_ms,
                                pixel_size_mm=output.pixel_size_mm)
    read = stream(prepared.recording, first, last, track, out, counting=counting, total=total, bar=bar)
    if counting:
        columns.resize(read)
    cache.close_writing()
    return columns


@dataclass
class Trajectory:
    """The heading and the smoothed pose of every frame (``trajectory``).

    ``flips``: the heading points against the body axis. ``crop_angle``: the body axis turned by half a
    turn where it flipped, NaN where the animal was not found. ``heading``: the smoothed heading.
    ``confidence``: the heading model's. ``x_mm``, ``y_mm``: the smoothed centroid.
    """

    flips: np.ndarray
    crop_angle: np.ndarray
    heading: np.ndarray
    confidence: np.ndarray
    x_mm: np.ndarray
    y_mm: np.ndarray


def trajectory(columns: Columns, timestamps_ms: np.ndarray, nominal_ms: float) -> Trajectory:
    """The heading model over the streaming pass's ``columns``, then the smoothed heading and centroid (module
    docstring, part 3). A frame without a heading from the model keeps its crop angle."""
    found = np.asarray(columns.found, dtype=bool)
    e = elongation(columns.length_mm, columns.width_mm)
    usable = found & np.isfinite(columns.axis) & np.isfinite(e)
    axis = np.where(usable, columns.axis, np.nan)
    result = heading_hmm(axis, np.where(usable, columns.head_probability, np.nan), np.where(usable, e, np.nan),
                         frame_intervals(timestamps_ms), nominal_ms, models.flip_calibration())
    flips = np.asarray(result.flips, dtype=bool) & usable
    turned = np.asarray(columns.axis, dtype=np.float64) + np.where(flips, np.pi, 0.0)
    crop_angle = np.where(found, np.arctan2(np.sin(turned), np.cos(turned)), np.nan)
    hd = np.where(np.isfinite(result.heading), np.asarray(result.heading, dtype=np.float64), crop_angle)
    heading = smooth_heading(hd, e, found)
    x_mm, y_mm = smooth_centroid(columns.x_mm, columns.y_mm, found)
    return Trajectory(flips=flips, crop_angle=crop_angle, heading=np.asarray(heading, dtype=np.float64),
                      confidence=np.asarray(result.confidence, dtype=np.float32), x_mm=x_mm, y_mm=y_mm)


@dataclass
class _Written:
    """What the second pass measured on the frames it wrote."""

    area_mm2: np.ndarray
    height_mm: np.ndarray
    cable_cleaned: np.ndarray


def _cabled_reader(cache, flips: np.ndarray):
    """``read(indices)`` for ``cable.repair.fit_repair_model``: the crops and flags turned where heading flipped."""

    def read(indices):
        heights, flags = cache.take(indices)
        turn = flips[np.asarray(indices, dtype=np.int64)]
        if np.any(turn):
            heights[turn] = heights[turn, ::-1, ::-1]
            flags[turn] = flags[turn, ::-1, ::-1]
        return heights, flags

    return read


def second_pass(cache, columns: Columns, path: Trajectory, output: Probe, write, *, tethered: bool,
                bar=None) -> _Written:
    """The second pass (module docstring, part 4) over the ``cache`` of the streaming pass's crops.

    ``write(start, frames, masks)`` takes each written stretch in order: uint8 frames and bool masks. A Stop is
    checked before each slab (``moseq2_common.report.checkpoint``), and ``bar``, when given, is timed from the first
    slab (``moseq2_common.report.start_clock``) and advances by each slab's frames once they are done,
    ``columns.n`` frames in all.
    """
    n = columns.n
    found = np.asarray(columns.found, dtype=bool)
    pixel = float(output.pixel_size_mm)
    written = _Written(area_mm2=np.zeros(n, np.float32), height_mm=np.full(n, np.nan, np.float32),
                       cable_cleaned=np.zeros(n, np.float32))

    def emit(start: int, frames: np.ndarray, masks: np.ndarray, heights: np.ndarray) -> None:
        write(start, quantize(frames), masks)
        for j in range(len(frames)):
            if found[start + j]:
                written.area_mm2[start + j], written.height_mm[start + j] = crop_area_height(heights[j], masks[j],
                                                                                             pixel)

    if not tethered:
        clip = min(float(output.height_clip_mm), float(output.ceiling_mm))
        zero = np.zeros(n, dtype=np.float64)
        if bar is not None:
            start_clock(bar)
        for s0 in range(0, n, SLAB_FRAMES):
            checkpoint()
            s1 = min(n, s0 + SLAB_FRAMES)
            heights, masks, _ = cache.slab(s0, s1)
            weights, _ = cache.soft(s0, s1)
            outline, weight, kept = warp_outlines(
                heights, masks > 0, weights, found[s0:s1], zero[s0:s1], path.heading[s0:s1], columns.x_mm[s0:s1],
                columns.y_mm[s0:s1], path.x_mm[s0:s1], path.y_mm[s0:s1], pixel, clip)
            emit(s0, outline * weight, kept, outline)
            if bar is not None:
                bar.advance(s1 - s0)
        return written

    from moseq2_extract.depth.cable.frame import FLAG_BODY, HEIGHT_CAP_MM
    from moseq2_extract.depth.cable.repair import SLAB_FRAMES as CABLE_SLAB_FRAMES
    from moseq2_extract.depth.cable.repair import FrameStats, fit_repair_model, repair_slab, slabs
    from moseq2_extract.depth.cable.striation import HALO, clean_striation_slab, kernels

    stats = FrameStats(found=found, body_px=columns.body_px, cable_px=columns.cable_px,
                       max_height_mm=columns.max_height_mm, exterior_touch=columns.exterior_touch)
    model = fit_repair_model(stats, _cabled_reader(cache, path.flips), float(output.height_mm))
    k = kernels(pixel, float(output.width_mm))
    held_frames = np.zeros((0, output.crop_size_px, output.crop_size_px), np.float32)
    held_masks = np.zeros((0, output.crop_size_px, output.crop_size_px), bool)
    held_soft = np.zeros((0, output.crop_size_px, output.crop_size_px), np.float32)
    held_weights = np.zeros((0, output.crop_size_px, output.crop_size_px), np.float32)
    held_from = 0  # the frame the held warped frames start at
    cleaned_to = 0  # the next frame to clean and write
    if bar is not None:
        start_clock(bar)
    for s0, s1, h0, h1 in slabs(n, CABLE_SLAB_FRAMES):
        checkpoint()
        heights, flags, priors = cache.slab(h0, h1)
        weights, outlines = cache.soft(h0, h1)
        turn = path.flips[h0:h1]
        if np.any(turn):
            for images in (heights, priors, flags, weights, outlines):
                images[turn] = images[turn, ::-1, ::-1]
        repaired, cable = repair_slab(heights, priors, flags, found[h0:h1], model)
        lo, hi = s0 - h0, s1 - h0
        body = (flags[lo:hi] & FLAG_BODY) > 0
        body_px = body.sum(axis=(1, 2))
        rebuilt = (cable[lo:hi] & body).sum(axis=(1, 2))
        written.cable_cleaned[s0:s1] = np.where(found[s0:s1] & (body_px > 0),
                                                rebuilt / np.maximum(body_px, 1), 0.0).astype(np.float32)
        pose = (found[s0:s1], path.crop_angle[s0:s1], path.heading[s0:s1], columns.x_mm[s0:s1], columns.y_mm[s0:s1],
                path.x_mm[s0:s1], path.y_mm[s0:s1], pixel, HEIGHT_CAP_MM)
        frames, kept = warp_crops(repaired[lo:hi], body, *pose)
        # The soft outline: the repaired body and the measured heights off it, the two never overlapping.
        soft, weight, _ = warp_outlines(np.where(body, repaired[lo:hi], outlines[lo:hi]), body, weights[lo:hi], *pose)
        held_frames = np.concatenate([held_frames, frames])
        held_masks = np.concatenate([held_masks, kept])
        held_soft = np.concatenate([held_soft, soft])
        held_weights = np.concatenate([held_weights, weight])
        clean_to = s1 if s1 == n else s1 - HALO
        if clean_to > cleaned_to:
            # The cleaner returns the frames it cleaned, [a, b) of the held frames, and nothing else.
            a, b = cleaned_to - held_from, clean_to - held_from
            cleaned, _, stubs = clean_striation_slab(held_frames, held_masks, a, b, k)
            masks = held_masks[a:b] & ~stubs
            inside = np.where(masks, cleaned, 0.0)
            # Off the body the measured heights; a stub the cleaner trimmed was body, and stays out.
            soft = np.where(masks, cleaned, np.where(held_masks[a:b], 0.0, held_soft[a:b]))
            emit(cleaned_to, soft * held_weights[a:b], masks, inside)
            cleaned_to = clean_to
        keep_from = max(0, cleaned_to - HALO)
        held_frames = held_frames[keep_from - held_from:]
        held_masks = held_masks[keep_from - held_from:]
        held_soft = held_soft[keep_from - held_from:]
        held_weights = held_weights[keep_from - held_from:]
        held_from = keep_from
        if bar is not None:
            bar.advance(s1 - s0)
    return written


def _scalars(prepared: Prepared, columns: Columns, path: Trajectory, written: _Written) -> dict:
    found = np.asarray(columns.found, dtype=bool)
    area = np.where(written.area_mm2 > 0, written.area_mm2, np.nan_to_num(columns.area_mm2)).astype(np.float64)
    return trajectory_scalars(found, path.x_mm, path.y_mm, columns.z_mm, path.heading, columns.length_mm,
                              columns.width_mm, area, written.height_mm, prepared.stage1.arena.mask,
                              prepared.intrinsics)


# -- one recording ----------------------------------------------------------------------------------------------------


def _describe(record: Record, prepared: Prepared, acquisition_source, tethered: bool) -> None:
    recording = prepared.recording
    count = recording.n_frames_known
    facts = {"path": str(recording.path),
             **({"frame_count": int(count)} if count is not None else {"frame_count_at_least": prepared.n_frames}),
             "resolution": [int(recording.width), int(recording.height)], "frame_rate": round(prepared.fps, 6),
             "camera": prepared.intrinsics.source}
    inputs: list = [facts]
    source = Path(prepared.timestamp_source)
    if source.is_file():
        inputs.append({"path": str(source), "timestamp_count": prepared.timestamp_count})
    if acquisition_source is not None:
        inputs.append(str(acquisition_source))
    elif recording.kind != "tar" or "metadata.json" not in recording.text_files:
        folder = Path(recording.path).parent
        record.note("metadata_json", f"{folder} has no metadata.json: SessionName is the folder's name and "
                                     "SubjectName is empty")
    record.add_inputs(inputs)


def _ran_with(prepared: Prepared, first: int, last: int, tethered: bool) -> dict:
    return {"models": models.model_fingerprints(tethered), "probe": asdict(prepared.probe),
            "background_mode": prepared.stage1.background_mode,
            "intrinsics_source": prepared.intrinsics.source, "pixel_size_mm": float(prepared.output.pixel_size_mm),
            "crop_size_px": int(prepared.output.crop_size_px), "movie_heights_mm": list(MOVIE_HEIGHTS_MM),
            "first_frame": int(first), "last_frame": int(last), "frames_left_out": prepared.frames_left_out,
            "timestamps_left_out": prepared.timestamps_left_out}


def extract(path: str | os.PathLike, folder: str | os.PathLike, options, *, record: Record | None = None,
            uuid: str, probe: Probe | None = None, stage1: Stage1 | None = None, pixel_size_mm: float | None = None,
            crop_size_px: int | None = None) -> Path:
    """Extract the recording at ``path`` into ``folder`` (module docstring); the ``results.h5`` written.

    ``options`` is a ``moseq2_extract.options.ExtractOptions``: its ``tethered`` picks the track, its
    ``frame_trim`` and ``num_frames`` the frames, its ``threads`` the cores. ``record`` is the run's record (a new
    one when None); ``uuid`` the session's. ``probe`` and ``stage1`` are what a project kept from measuring the
    recording (``measure``), None to measure them;
    ``pixel_size_mm`` and ``crop_size_px`` the project's output crop, None for the probe's. Raises
    ``moseq2_common.errors.StepStopped`` when the person asks the step to stop (module docstring, "Progress and
    Stop").
    """
    folder = Path(folder)
    threads = max(1, int(options.threads))
    tethered = bool(options.tethered)
    if record is None:
        record = start_record("extract", options, [])
    trim = tuple(options.frame_trim)
    with models.limit_library_threads():
        segmenter = models.session("segmenter", threads)
        prepared = prepare(path, segmenter, probe=probe, stage1=stage1, pixel_size_mm=pixel_size_mm,
                           crop_size_px=crop_size_px, frames=options.num_frames,
                           count_in_pass=len(trim) == 2 and trim[1] == 0, threads=threads)
        if tethered:
            from moseq2_extract.depth.cable.refiner import require_mouse_scale

            require_mouse_scale(prepared.probe, prepared.name, in_project=record.data.get("project") is not None)
        if prepared.counted:
            first, last = frame_range(prepared.n_frames, options.frame_trim, options.num_frames, prepared.name)
        else:
            first, last = _open_range(prepared, options.frame_trim, options.num_frames)
        folder.mkdir(parents=True, exist_ok=True)
        with atomic_outputs(folder / OUTPUT_NAME, OUTPUT_SUFFIXES) as stem:
            _extract_into(prepared, first, last, folder, stem, record, uuid, options, tethered=tethered,
                          threads=threads, segmenter=segmenter)
    return folder / f"{OUTPUT_NAME}.h5"


def _extract_into(prepared: Prepared, first: int, last: int | None, folder: Path, stem: Path, record: Record,
                  uuid: str, options, *, tethered: bool, threads: int, segmenter) -> None:
    """The passes and the outputs, from frame ``first`` to ``last``; for a recording the streaming pass counts
    (``Prepared.counted`` False), ``last`` is where ``_open_range`` stops it, and the frames extracted are settled
    once it ends (``_settle``)."""
    output = prepared.output
    stage1 = prepared.stage1
    cache = FrameCache(folder / CACHE_NAME, output.crop_size_px, cabled=tethered)
    movie = results = None
    try:
        # two stages, each counting frames; the second ends when the outputs are written (module docstring,
        # "Progress and Stop")
        movie = Movie(f"{stem}.mp4", _arena_box(stage1.arena.mask), stage1.effective_background_mm,
                      stage1.height_background_valid, prepared.fps)
        stated = last - first if prepared.counted else _stated_frames(prepared, first, last)
        with progress(FIRST_PASS, stated, unit="frames") as bar:
            if prepared.counted:
                timestamps_ms = prepared.times(first, last)
                columns = _first_pass(prepared, first, last, cache, movie, tethered=tethered, threads=threads,
                                      segmenter=segmenter, times_ms=timestamps_ms, bar=bar)
            else:
                columns = _first_pass(prepared, first, last, cache, movie, tethered=tethered, threads=threads,
                                      segmenter=segmenter, times_ms=prepared.pass_times(first), counting=True,
                                      bar=bar)
                _settle(prepared, first + columns.n)
                first, last = frame_range(prepared.n_frames, options.frame_trim, options.num_frames, prepared.name)
                if last - first != columns.n:
                    raise RuntimeError(f"the streaming pass read {columns.n} frames of {prepared.name}, but the "
                                       f"frames to extract are [{first}, {last})")
                timestamps_ms = prepared.times(first, last)
            movie.close()
            movie = None
        n = last - first
        _describe(record, prepared, prepared.acquisition_source, tethered)
        record.ran_with(_ran_with(prepared, first, last, tethered))
        with progress(SECOND_PASS, n, unit="frames") as bar:
            checkpoint()
            path = trajectory(columns, timestamps_ms, prepared.nominal_ms)
            results = ResultsFile(f"{stem}.h5", n, output.crop_size_px)
            shown = sheet_indices(n)
            sheet = np.zeros((len(shown), output.crop_size_px, output.crop_size_px), np.uint8)

            def write(start, frames, masks):
                results.write_frames(start, frames, masks)
                stop = start + len(frames)
                for j in np.nonzero((shown >= start) & (shown < stop))[0]:
                    sheet[j] = frames[shown[j] - start]

            written = second_pass(cache, columns, path, output, write, tethered=tethered, bar=bar)
            scalars = _scalars(prepared, columns, path, written)
            qc = frame_qc(columns, path.confidence, written.cable_cleaned, tethered=tethered)
            gaps = int(np.count_nonzero(ts.gaps(timestamps_ms, prepared.nominal_ms)))
            overview = summary(qc, fps=prepared.fps, gaps=gaps, flips=path.flips, crop_angle=path.crop_angle,
                               smoothed_heading=path.heading, probe=prepared.probe)
            results.write_trajectory(scalars, timestamps_ms)
            results.write_metadata(uuid=uuid, fps=prepared.fps, acquisition=prepared.acquisition,
                                   roi=stage1.arena.mask,
                                   true_depth_mm=float(stage1.arena.floor_depth_mm), frame_range=(first, last),
                                   probe=asdict(prepared.probe),
                                   crop={"pixel_size_mm": float(output.pixel_size_mm),
                                         "crop_size_px": int(output.crop_size_px)},
                                   qc_frames=qc, qc_summary=overview)
            write_misc_metadata(results.file, Path(prepared.recording.path).parent)
            checkpoint()
            contact_sheet(f"{stem}_qc.png", sheet, shown, qc, fps=prepared.fps, title=prepared.name)
            finished = record.finish({
                "frames": results.frames, "frames_mask": results.masks, "timestamps": results.file["timestamps"],
                "files": {"h5": str(folder / f"{OUTPUT_NAME}.h5"), "movie": str(folder / f"{OUTPUT_NAME}.mp4"),
                          "qc": str(folder / f"{OUTPUT_NAME}_qc.png")},
                "qc": overview})
            write_h5_record(results.file, finished)
            results.close()
            results = None
    finally:
        cache.close()
        if movie is not None:
            try:
                movie.close()
            except Exception:  # noqa: BLE001 -- the extraction's own error is the one to raise
                pass
        if results is not None:
            results.close()


# -- the extraction preview -------------------------------------------------------------------------------------------


class _NoCache:
    """A pass-one cache that keeps nothing, for the timeline's points, which need only the per-frame numbers."""

    def append(self, crop, mask, prior=None, weight=None, outline=None) -> None:
        pass

    def close_writing(self) -> None:
        pass


@dataclass
class PreviewClip:
    """What the extraction preview shows of one stretch of a recording (``Previewer.clip``).

    - ``frames``: the recording's frame index of each frame shown; ``fps`` its frame rate.
    - ``overlay``: uint8 ``(n, H, W, 3)``, each frame's heights over ``overlay_box`` (``(y0, x0, y1, x1)`` in
      the image: the arena and the band outside it a rearing animal reaches, ``_preview_box``), enlarged ``overlay_scale`` times, in the movie's colours (``_overlay``).
    - ``unrotated``: float32 ``(n, C, C)``, the streaming pass's crops in mm before the warp, each cut along the
      image's axes around the animal (the cabled track's crops, cut along the body axis, turned back).
    - ``final``: uint8 ``(n, C, C)``, the frames as ``results.h5`` would hold them.
    - ``traces``: the per-frame confidence (``qc.frame_qc``) of the frames shown, with ``jump_mm``, how far the
      animal's centroid moved since the frame before (NaN where either frame has no animal).
    """

    recording: str
    tethered: bool
    fps: float
    frames: np.ndarray
    overlay_box: tuple
    overlay_scale: int
    overlay: np.ndarray
    unrotated: np.ndarray
    final: np.ndarray
    traces: dict
    probe: Probe


#: Frames each point of the timeline extracts, by track: the untethered tracker's start
#: (``track.BOOTSTRAP_FRAMES``) and as many frames tracked after it; on the cabled track, slower, fewer.
TIMELINE_FRAMES = {False: 60, True: 20}
#: One timeline point every this many seconds of the recording, by track, between the fewest and the most.
TIMELINE_EVERY_S = {False: 10.0, True: 30.0}
TIMELINE_POINTS = {False: (12, 120), True: (12, 40)}
#: The most points a stretch of the timeline the person zooms to is read at, by track (``Previewer.zoom_starts``).
TIMELINE_ZOOM_POINTS = {False: 30, True: 12}
#: The longer side the overlay is enlarged towards, in pixels, by a whole factor.
OVERLAY_SIDE = 480
#: The overlay's colours: the arena's outline, the outline on a frame that searched the whole arena, and the
#: pixels that hold no depth.
OVERLAY_ARENA = (255, 255, 255)
OVERLAY_WHOLE_ARENA = (250, 178, 25)
OVERLAY_NO_DEPTH = (230, 0, 230)


def timeline_order(n: int) -> list[int]:
    """``range(n)`` coarse to fine: the first point, then each gap halved in turn, so the points done first are
    spread across the whole timeline."""
    order: list[int] = []
    seen: set[int] = set()
    step = 1 << max(0, (n - 1).bit_length())
    while step >= 1:
        for i in range(0, n, step):
            if i not in seen:
                seen.add(i)
                order.append(i)
        step //= 2
    return order


def _still(prepared: Prepared) -> dict:
    stage1 = prepared.stage1
    flatness = np.where(stage1.arena.mask, stage1.arena.floor_plane_mm - stage1.background.depth_mm, np.nan)
    return {"background_mm": stage1.effective_background_mm, "arena_mask": stage1.arena.mask,
            "floor_flatness_mm": flatness.astype(np.float32), "dist_to_wall_mm": stage1.arena.dist_to_wall_mm,
            "burnt_in_patch": stage1.burnt_in_patch}


def _steps_mm(columns: Columns) -> np.ndarray:
    """How far the animal's centroid moved from each frame's previous one, mm; NaN for the first frame and where
    either frame has no animal."""
    x = np.where(columns.found, columns.x_mm, np.nan)
    y = np.where(columns.found, columns.y_mm, np.nan)
    out = np.full(columns.n, np.nan, np.float32)
    if columns.n > 1:
        out[1:] = np.hypot(np.diff(x), np.diff(y))
    return out


def _upright(crops: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """The cabled track's crops, cut along each frame's body axis ``axes``, turned back to the image's axes."""
    import cv2

    size = crops.shape[-1]
    half = (size - 1) / 2.0
    out = np.zeros_like(crops)
    for i, (crop, axis) in enumerate(zip(crops, axes)):
        if not np.isfinite(axis):
            continue
        ca, sa = math.cos(float(axis)), math.sin(float(axis))
        to_crop = np.array([[ca, sa, half - ca * half - sa * half], [-sa, ca, half + sa * half - ca * half]],
                           dtype=np.float32)
        out[i] = cv2.warpAffine(crop, to_crop, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return out


def _dashed_box(image: np.ndarray, x0: float, y0: float, x1: float, y1: float, colour, dash: int = 6) -> None:
    import cv2

    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    for (ax, ay), (bx, by) in zip(corners, corners[1:]):
        length = math.hypot(bx - ax, by - ay)
        if length <= 0:
            continue
        for start in np.arange(0.0, length, 2 * dash):
            stop = min(length, start + dash)
            p = (int(round(ax + (bx - ax) * start / length)), int(round(ay + (by - ay) * start / length)))
            q = (int(round(ax + (bx - ax) * stop / length)), int(round(ay + (by - ay) * stop / length)))
            cv2.line(image, p, q, colour, 1, cv2.LINE_AA)


def _overlay(prepared: Prepared, raw_boxes: list, box: tuple, scale: int, shown: dict, masks: np.ndarray,
             *, tethered: bool) -> np.ndarray:
    """The full-frame view of each frame shown: the heights over ``box`` (``_preview_box``: the arena and the band
    outside it a rearing animal can reach over the wall) as
    ``results.mp4`` colours them, enlarged ``scale`` times, with the pixels that hold no depth in
    ``OVERLAY_NO_DEPTH``; the arena's outline, on the untethered track in ``OVERLAY_WHOLE_ARENA`` and thicker on
    a frame that searched the whole arena; the animal's outline (its crop's mask brought back onto the image) and
    its centroid; and on the untethered track the local window the tracker searched, dashed. ``raw_boxes`` are
    the raw frames cut to ``box``; ``shown`` the streaming pass's columns of the frames shown; ``masks`` their
    crops' masks."""
    import cv2
    import matplotlib

    from moseq2_extract.depth.cable.frame import FLAG_BODY
    from moseq2_extract.depth.crop import crop_matrix

    stage1 = prepared.stage1
    y0, x0, y1, x1 = box
    h, w = y1 - y0, x1 - x0
    background = stage1.effective_background_mm[y0:y1, x0:x1].astype(np.float32)
    usable = stage1.height_background_valid[y0:y1, x0:x1]
    colours = (matplotlib.colormaps["jet"](np.arange(256))[:, :3] * 255).astype(np.uint8)
    low, high = MOVIE_HEIGHTS_MM
    shift = 4
    unit = float(1 << shift)
    outline, _ = cv2.findContours(stage1.arena.mask[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_NONE)
    arena = [np.round((c.astype(np.float32) + 0.5) * scale * unit).astype(np.int32) for c in outline]
    output = prepared.output
    size = output.crop_size_px
    out = np.empty((len(raw_boxes), h * scale, w * scale, 3), np.uint8)
    for i, depth in enumerate(raw_boxes):
        depth = depth.astype(np.float32)
        heights = (background + np.float32(shown["drift_mm"][i])) - depth
        missing = depth <= 0
        heights[missing | ~usable] = 0.0
        image = colours[np.clip((heights - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)]
        image[missing] = OVERLAY_NO_DEPTH
        image = np.ascontiguousarray(np.repeat(np.repeat(image, scale, axis=0), scale, axis=1))
        whole = not tethered and bool(shown["full_arena"][i])
        cv2.polylines(image, arena, True, OVERLAY_WHOLE_ARENA if whole else OVERLAY_ARENA, 3 if whole else 1,
                      cv2.LINE_AA, shift)
        if not tethered and np.isfinite(shown["window_x0"][i]):
            _dashed_box(image, (shown["window_x0"][i] - x0) * scale, (shown["window_y0"][i] - y0) * scale,
                        (shown["window_x1"][i] - x0) * scale, (shown["window_y1"][i] - y0) * scale,
                        (255, 255, 255))
        if shown["found"][i]:
            cx, cy = float(shown["x_px"][i]), float(shown["y_px"][i])
            z = float(shown["z_mm"][i]) if np.isfinite(shown["z_mm"][i]) else float(stage1.arena.floor_depth_mm)
            angle = float(shown["axis"][i]) if tethered else 0.0
            to_image = crop_matrix(cx - x0, cy - y0, angle, z, stage1.intrinsics, size, output.pixel_size_mm)
            to_image[:, :2] *= scale
            to_image[:, 2] = (to_image[:, 2] + 0.5) * scale - 0.5
            body = (masks[i] & FLAG_BODY) if tethered else masks[i]
            on_image = cv2.warpAffine((body > 0).astype(np.uint8), to_image, (w * scale, h * scale),
                                      flags=cv2.INTER_NEAREST)
            animal, _ = cv2.findContours(on_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(image, animal, -1, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.drawContours(image, animal, -1, (255, 255, 255), 1, cv2.LINE_AA)
            centre = (int(round((cx - x0 + 0.5) * scale * unit)), int(round((cy - y0 + 0.5) * scale * unit)))
            radius = int(round(max(2.0, 1.5 * scale) * unit))
            cv2.circle(image, centre, radius + int(unit), (0, 0, 0), -1, cv2.LINE_AA, shift)
            cv2.circle(image, centre, radius, (255, 255, 255), -1, cv2.LINE_AA, shift)
        out[i] = image
    return out


class Previewer:
    """One recording opened for the extraction preview: read once (``prepare``), then any number of timeline
    points (``point``) and clips (``clip``) from it, nothing written.

    ``tethered``, ``probe``, ``stage1``, ``pixel_size_mm`` and ``crop_size_px`` are as ``extract`` takes them,
    and ``advance`` counts the ``MEASURE_STEPS`` of measuring the recording when they are not given; on the cabled
    track a rat-sized animal is refused here (``cable.refiner.require_mouse_scale``). ``threads`` is the cores
    the networks run on. ``still`` is what the preview shows once per recording: ``background_mm`` (the
    background heights are measured against), ``arena_mask``, ``floor_flatness_mm`` (the background's height
    above the fitted floor plane inside the arena, NaN outside), ``dist_to_wall_mm`` (the arena's, each floor
    pixel's distance to the wall) and ``burnt_in_patch``.

    **The timeline** is the points ``timeline_starts`` spreads evenly across the recording, one every
    ``TIMELINE_EVERY_S`` seconds within the track's fewest and most ``TIMELINE_POINTS``, each extracting
    ``TIMELINE_FRAMES`` frames from its start through the streaming pass and the heading model, as ``extract``
    does. A stretch the person zooms to is read more finely (``zoom_starts``).

    **The clip's full-frame view** shows the arena and the band outside it where a rearing animal's head or body
    over the wall is kept (``_preview_box``).

    **An .mkv without a timestamp file** has the times of its first ``TIMED_FRAMES`` frames read, for its
    frame rate; past them, frame ``k`` is found by its time, one frame at that rate after the last frame read for
    each frame between (``reader.Recording.place_interval_ms``), and ``n_frames`` is how many such frames the
    length the container states holds, less one. The rate rather than the median interval places them, since a
    few hundred intervals are only as fine as the container's time base, and an error that small adds up over
    an hour. A frame found that way is a frame earlier than its number says for each frame the camera dropped
    between.
    """

    def __init__(self, recording: str | os.PathLike, *, tethered: bool = False, probe: Probe | None = None,
                 stage1: Stage1 | None = None, pixel_size_mm: float | None = None, crop_size_px: int | None = None,
                 threads: int = 2, advance=None):
        self.tethered = bool(tethered)
        self.threads = int(threads)
        with models.limit_library_threads():
            self.segmenter = models.session("segmenter", self.threads)
            prepared = prepare(recording, self.segmenter, probe=probe, stage1=stage1, pixel_size_mm=pixel_size_mm,
                               crop_size_px=crop_size_px, frames=TIMED_FRAMES, threads=self.threads,
                               advance=advance)
        if self.tethered:
            from moseq2_extract.depth.cable.refiner import require_mouse_scale

            require_mouse_scale(prepared.probe, prepared.name)
        self.still = _still(prepared)
        self.prepared = prepared
        self._n_frames = prepared.n_frames
        if not prepared.complete:
            length_s = prepared.recording.duration_s
            if length_s:
                times, interval = prepared.timestamps_ms, 1000.0 / prepared.fps
                after = (float(times[0]) + 1000.0 * float(length_s) - float(times[-1])) / interval
                self._n_frames = len(times) + max(0, int(math.floor(after)) - 1)
                prepared.recording.place_interval_ms = interval
            else:  # nothing states how long it is: count it
                prepared.timestamps_ms = prepared.recording.container_timestamps_ms()
                prepared.complete = True
                self._n_frames = prepared.n_frames

    @property
    def name(self) -> str:
        return self.prepared.name

    @property
    def probe(self) -> Probe:
        """The probe as measured, or as the project cached it."""
        return self.prepared.probe

    @property
    def n_frames(self) -> int:
        """The frames the preview can show (class docstring)."""
        return self._n_frames

    @property
    def fps(self) -> float:
        return self.prepared.fps

    def time_s(self, frame: int) -> float:
        """Seconds from the recording's first frame to ``frame``, by its timestamps; past the times read, by the
        frame rate (class docstring)."""
        times = self.prepared.timestamps_ms
        frame = min(max(0, int(frame)), self.n_frames - 1)
        if frame < len(times):
            return float(times[frame] - times[0]) / 1000.0
        interval = self.prepared.recording.place_interval_ms
        return (float(times[-1] - times[0]) + (frame - len(times) + 1) * interval) / 1000.0

    @property
    def duration_s(self) -> float:
        return self.time_s(self.n_frames - 1) + 1.0 / self.fps

    def frame_at(self, seconds: float) -> int:
        """The first frame at or after ``seconds`` from the recording's first frame, by its timestamps (past the times
        read, by the frame rate: class docstring); the last frame past the end."""
        times = self.prepared.timestamps_ms
        target = float(seconds) * 1000.0 - 1e-6
        if self.prepared.complete or target <= float(times[-1] - times[0]):
            at = int(np.searchsorted(times - times[0], target))
        else:
            interval = self.prepared.recording.place_interval_ms
            at = len(times) - 1 + int(math.ceil((target - float(times[-1] - times[0])) / interval))
        return min(max(0, at), self.n_frames - 1)

    def _times(self, first: int, last: int) -> tuple[np.ndarray, int]:
        """The times of frames ``[first, last)`` and the frame after the last of them, which is ``last`` unless the
        recording ends sooner."""
        times = self.prepared.times(first, last)
        if not len(times):
            from moseq2_extract.depth.reader import RecordingError

            raise RecordingError(
                f"{self.name} holds no frame from {self.time_s(first):.1f} s on, though the length its file states "
                f"goes on to {self.duration_s:.1f} s.",
                fix="check that the file finished copying. If it is damaged or was cut short, copy it again from "
                    "where it was recorded.")
        return times, first + len(times)

    def timeline_starts(self) -> np.ndarray:
        """The first frame of each timeline point, in time order (class docstring)."""
        length = TIMELINE_FRAMES[self.tethered]
        fewest, most = TIMELINE_POINTS[self.tethered]
        room = max(0, self.n_frames - length)
        n = int(min(max(fewest, round(self.duration_s / TIMELINE_EVERY_S[self.tethered])), most))
        n = max(1, min(n, room // length + 1))
        return np.unique(np.linspace(0, room, n).round().astype(np.int64))

    def zoom_starts(self, from_s: float, to_s: float) -> np.ndarray:
        """The first frame of each point a stretch of the timeline from ``from_s`` to ``to_s`` seconds is read at,
        for a person narrowing down a dip: evenly spread across the stretch, at most ``TIMELINE_ZOOM_POINTS`` and
        no two closer than a point's length, each a whole point inside the recording."""
        length = TIMELINE_FRAMES[self.tethered]
        room = max(0, self.n_frames - length)
        first = min(self.frame_at(min(from_s, to_s)), room)
        end = self.n_frames if max(from_s, to_s) >= self.duration_s else self.frame_at(max(from_s, to_s))
        last = min(max(first, end - length), room)
        n = int(min(TIMELINE_ZOOM_POINTS[self.tethered], (last - first) // length + 1))
        return np.unique(np.linspace(first, last, max(1, n)).round().astype(np.int64))

    def point(self, start_frame: int) -> dict:
        """One timeline point: ``TIMELINE_FRAMES`` frames from ``start_frame`` through the streaming pass and the
        heading model. ``frame``, ``time_s`` and ``frames`` say which; then, over those frames, ``found`` (the
        share with an animal), ``segmentation`` (the segmenter's mean probability, 0 for a frame without an
        animal), ``heading`` (the heading model's mean confidence over the frames with an animal; None for none),
        ``jump_mm`` (the largest step of the centroid from one frame to the next), and by track ``whole_arena``
        (untethered: the share of the frames after the tracker's start that searched the whole arena) or
        ``cable`` (cabled: the cable's mean share of the body; None with no animal)."""
        from moseq2_extract.depth.track import BOOTSTRAP_FRAMES

        prepared = self.prepared
        length = TIMELINE_FRAMES[self.tethered]
        first = min(max(0, int(start_frame)), max(0, self.n_frames - length))
        times, last = self._times(first, min(self.n_frames, first + length))
        with models.limit_library_threads():
            columns = _first_pass(prepared, first, last, _NoCache(), None, tethered=self.tethered,
                                  threads=self.threads, segmenter=self.segmenter, times_ms=times)
            path = trajectory(columns, times, prepared.nominal_ms)
        found = np.asarray(columns.found, bool)
        steps = _steps_mm(columns)
        point = {"frame": first, "time_s": self.time_s(first), "frames": last - first,
                 "found": float(found.mean()) if found.size else 0.0,
                 "segmentation": float(np.mean(columns.probability)) if found.size else 0.0,
                 "heading": float(np.mean(path.confidence[found])) if found.any() else None,
                 "jump_mm": float(np.nanmax(steps)) if np.isfinite(steps).any() else 0.0}
        if self.tethered:
            point["cable"] = float(np.mean(columns.cable_fraction[found])) if found.any() else None
        else:
            tracked = columns.full_arena[BOOTSTRAP_FRAMES:] if last - first > BOOTSTRAP_FRAMES else columns.full_arena
            point["whole_arena"] = float(np.mean(tracked)) if tracked.size else 0.0
        return point

    def clip(self, start_frame: int, seconds: float = PREVIEW_SECONDS,
             margin: float = PREVIEW_MARGIN_S) -> PreviewClip:
        """Extract ``seconds`` from frame ``start_frame`` (``PreviewClip``), with ``margin`` seconds more on each
        side, as far as the recording goes, so the heading model and the smoother see what they see in the full
        extraction; the cabled track's repair is fitted on the clip and its margins only."""
        from moseq2_extract.depth.qc import frame_qc as qc_of

        prepared = self.prepared
        tethered = self.tethered
        n_total = self.n_frames
        fps = prepared.fps
        start = min(max(0, int(start_frame)), max(0, n_total - 1))
        stop = min(n_total, start + max(1, int(round(seconds * fps))))
        pad = int(round(margin * fps))
        first = max(0, start - pad)
        times, last = self._times(first, min(n_total, stop + pad))
        start, stop = min(start, last - 1), min(stop, last)
        size = prepared.output.crop_size_px
        box = _preview_box(prepared.stage1)
        y0, x0, y1, x1 = box
        scale = max(1, int(round(OVERLAY_SIDE / max(y1 - y0, x1 - x0))))
        cache = MemoryCache(size, cabled=tethered)
        raw_boxes: list = []

        class _Keep:
            """Holds the full-frame view's box of each raw frame shown, beside the cache, as the writer appends."""

            def __init__(self):
                self.k = 0

            def write(self, raw, drift_mm):
                if start <= first + self.k < stop:
                    raw_boxes.append(np.array(raw[y0:y1, x0:x1], copy=True))
                self.k += 1

            def close(self):
                pass

        with models.limit_library_threads():
            columns = _first_pass(prepared, first, last, cache, _Keep(), tethered=tethered, threads=self.threads,
                                  segmenter=self.segmenter, times_ms=times)
            path = trajectory(columns, times, prepared.nominal_ms)
            finals = np.zeros((last - first, size, size), np.uint8)

            def write(at, frames, masks):
                finals[at:at + len(frames)] = frames

            written = second_pass(cache, columns, path, prepared.output, write, tethered=tethered)
            shown = slice(start - first, stop - first)
            crops, masks, _ = cache.slab(start - first, stop - first)
            values = {key: value[shown] for key, value in columns.as_dict().items()}
            unrotated = _upright(crops, values["axis"]) if tethered else crops * cache.soft(start - first,
                                                                                           stop - first)[0]
            traces = qc_of(columns, path.confidence, written.cable_cleaned, tethered=tethered)
            traces = {key: value[shown] for key, value in traces.items()}
            traces["jump_mm"] = _steps_mm(columns)[shown]
            overlay = _overlay(prepared, raw_boxes, box, scale, values, masks, tethered=tethered)
        return PreviewClip(recording=prepared.name, tethered=tethered, fps=fps, frames=np.arange(start, stop),
                           overlay_box=box, overlay_scale=scale, overlay=overlay, unrotated=unrotated,
                           final=finals[shown], traces=traces, probe=prepared.probe)


def preview_clip(recording: str | os.PathLike, start_frame: int, seconds: float = PREVIEW_SECONDS,
                 margin: float = PREVIEW_MARGIN_S, *, tethered: bool = False, probe: Probe | None = None,
                 pixel_size_mm: float | None = None, crop_size_px: int | None = None,
                 threads: int = 2) -> PreviewClip:
    """One clip of ``recording`` (``Previewer.clip``), opening the recording for that clip alone."""
    return Previewer(recording, tethered=tethered, probe=probe, pixel_size_mm=pixel_size_mm,
                     crop_size_px=crop_size_px, threads=threads).clip(start_frame, seconds, margin)
