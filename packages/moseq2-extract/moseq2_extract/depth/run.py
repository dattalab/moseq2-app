"""One recording extracted end to end, its startup probe on its own, and the clip the extraction preview shows.

**Extracting a recording** (``extract``) runs in four parts.

1. *What the passes read* (``prepare``): the recording opened (``reader.open_recording``); its
   timestamps read and matched to its frames before any frame is read (``timestamps.find``,
   ``timestamps.match``): extra timestamps are left unused, up to a second of frames past the last
   timestamp are left out, and more stops the extraction (``timestamps.TimestampCountError``); the
   frame interval the passes use from the timestamps' median interval
   (``timestamps.nominal_interval_ms``) and the frame rate written for the steps after from the same
   median to the nearest whole frame per second (``moseq2_common.timestamps.rate_from_timestamps``, else
   the rate the video declares); its lens (``intrinsics.resolve``); ``SAMPLE_FRAMES`` frames spread across
   it and Stage 1 built from them (``stage1.build_stage1``); the startup probe, measured on those frames
   (``probe.probe_recording``) or the one a project cached, and the background switched as the probe found
   the recording (``probe.apply_probe``). The frames extracted are ``[first, last)`` of the frames with a
   timestamp (``frame_range``): ``num_frames`` takes the first of those, and ``frame_trim``'s end trim
   counts back from the last of them.
2. *The streaming pass* (``loop.stream``) over those frames through the track ``tethered`` picks
   (``loop.UntetheredTrack``, ``loop.CabledTrack``), each frame's crop written to the pass-one cache
   (``output.FrameCache``) and its picture to ``results.mp4`` (``output.Movie``). The cabled track
   refuses a rat-sized animal first (``cable.refiner.require_mouse_scale``).
3. *The trajectory* (``trajectory``): the heading model over every frame
   (``heading.hmm.heading_hmm``), each frame's crop angle (its body axis, turned by half a turn where
   the heading points against it), and the smoothed heading and centroid (``heading.smooth``).
4. *The second pass*, slab by slab over the cache (``second_pass``). Untethered: each crop, cut
   unrotated, is warped to the smoothed pose (``heading.smooth.warp_crops``), heights capped at
   ``min(height clip, ceiling)`` of the probe. Cabled: the repair model is fitted once on the
   recording's clean frames (``cable.repair.fit_repair_model``); per slab of
   ``cable.repair.SLAB_FRAMES`` with its halo, each crop is turned half a turn where its heading
   flipped, the body under the cable repaired (``cable.repair.repair_slab``), the share of the body
   rebuilt measured before the warp, and the crop warped at its crop angle (heights capped at
   ``cable.frame.HEIGHT_CAP_MM``); the warped frames are then cleaned of the cable's striations
   (``cable.striation.clean_striation_slab``) with ``cable.striation.HALO`` frames carried between
   slabs, so every frame is cleaned exactly as cleaning the whole recording would clean it, and the
   stubs the cleaner trims leave the written mask too. Both tracks write the frames in whole mm
   (``heading.smooth.quantize``) and measure each frame's area and mean height on what was written;
   a frame whose written mask is empty keeps the streaming pass's area.

Then the 17 scalars (``heading.smooth.trajectory_scalars``), the per-frame confidence and its summary
(``qc``), and the contact sheet. ``results.h5``, ``results.mp4`` and ``results_qc.png`` are written
under temporary names and renamed when all three are complete, ``results.h5`` last
(``moseq2_common.records.atomic_outputs``), so a recording is extracted exactly when its
``results.h5`` exists; a Stop or a failure leaves the folder's previous outputs as they were. The
pass-one cache (``CACHE_NAME``) is deleted however the extraction ends. Only per-frame numbers stay in
memory; crops are on disk between the passes and in slabs after.

**The output crop.** The frames are cut ``crop_size_px`` pixels square at ``pixel_size_mm`` mm a
pixel: the recording's own probe's, or the project's (``moseq2_extract.project``), the largest over
every included recording, so every session of a project shares one scale.

**The record.** The recording (its frame count, frame size, frame rate and lens), the timestamp file and
``metadata.json`` are the run's inputs; what the run found goes in its options (``Record.ran_with``): the
SHA-256 of each model file it ran on (``model_fingerprints``), the probe as measured, the background mode,
the lens's source, the output crop, the heights the movie colours from first colour to last
(``movie_heights_mm``), the frames extracted, and the frames past the last timestamp and timestamps past the last
frame that were left out.

**The startup probe alone** (``measure_probe``) runs the first part's probe without the timestamps,
for the project's probe cache.

**The preview's clip** (``preview_clip``) extracts ``seconds`` from a frame, with ``margin`` seconds
more on each side so the heading model and the smoother see what they see in the full extraction,
entirely in memory, and returns what the extraction preview shows (``PreviewClip``).
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from moseq2_common.records import Record, StepInputError, atomic_outputs, start_record, write_h5_record
from moseq2_common.report import current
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
)
from moseq2_extract.depth.intrinsics import resolve as resolve_intrinsics
from moseq2_extract.depth.loop import CabledTrack, Columns, FlipBatch, Pass1, UntetheredTrack, Writer, stream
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

__all__ = ["CACHE_NAME", "OUTPUT_NAME", "OUTPUT_SUFFIXES", "PREVIEW_MARGIN_S", "PREVIEW_SECONDS", "SAMPLE_FRAMES",
           "SLAB_FRAMES", "FrameRangeError", "Prepared", "PreviewClip", "Trajectory", "extract", "frame_range",
           "measure_probe", "model_fingerprints", "model_keys", "prepare", "preview_clip", "second_pass", "trajectory"]

#: The frames Stage 1 and the probe read, spread across the recording.
SAMPLE_FRAMES = 200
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
#: The frame rate assumed for a recording whose timestamps give none, frames a second.
_DEFAULT_FPS = 30.0


class FrameRangeError(StepInputError, ValueError):
    """The frames to extract, from ``frame_trim`` and ``num_frames``, are not a range of the recording."""


# -- what the passes read ---------------------------------------------------------------------------------------------


@dataclass
class Prepared:
    """What every pass over a recording reads (module docstring, part 1).

    ``timestamps_ms`` holds one time per frame that can be extracted: every frame of the recording, or those up
    to its last timestamp. ``timestamp_count`` is how many the timestamps held; ``frames_left_out`` counts the
    recording's frames past its last timestamp and ``timestamps_left_out`` the timestamps past its last frame.
    ``nominal_ms`` is the frame interval the passes use; ``fps`` the frame rate the outputs are written at.
    ``probe`` is the probe as measured; ``output`` the same with the output crop the frames are cut at.
    ``stage1`` is Stage 1 with the probe applied.
    """

    recording: object
    name: str
    intrinsics: Intrinsics
    stage1: Stage1
    probe: Probe
    output: Probe
    samples: np.ndarray
    sample_indices: np.ndarray
    timestamps_ms: np.ndarray | None = None
    timestamp_source: str = ""
    timestamp_count: int = 0
    frames_left_out: int = 0
    timestamps_left_out: int = 0
    nominal_ms: float = 1000.0 / _DEFAULT_FPS
    fps: float = _DEFAULT_FPS

    @property
    def n_frames(self) -> int:
        return int(len(self.timestamps_ms)) if self.timestamps_ms is not None else int(self.recording.n_frames)


def _scene(recording, name: str, segmenter, *, probe: Probe | None, pixel_size_mm: float | None,
           crop_size_px: int | None) -> Prepared:
    intrinsics = resolve_intrinsics(recording)
    indices, samples = recording.sample(SAMPLE_FRAMES)
    stage1 = build_stage1(samples, intrinsics, name)
    if probe is None:
        probe = probe_recording(samples, stage1, segmenter, name)
    stage1 = apply_probe(stage1, probe)
    output = replace(probe, pixel_size_mm=float(pixel_size_mm or probe.pixel_size_mm),
                     crop_size_px=int(crop_size_px or probe.crop_size_px))
    return Prepared(recording=recording, name=name, intrinsics=intrinsics, stage1=stage1, probe=probe,
                    output=output, samples=samples, sample_indices=indices)


def prepare(path: str | os.PathLike, segmenter, *, probe: Probe | None = None, pixel_size_mm: float | None = None,
            crop_size_px: int | None = None) -> Prepared:
    """What every pass over the recording at ``path`` reads (module docstring, part 1).

    ``segmenter`` is the segmenter's session (``models.session("segmenter", threads)``). ``probe`` is the probe a
    project cached, None to measure it; ``pixel_size_mm`` and ``crop_size_px`` the output crop, None for the
    probe's. The timestamps are matched to the frames first, so a recording whose timestamps stop too early
    raises ``timestamps.TimestampCountError`` before any frame is read; warns when frames or timestamps are left
    out.
    """
    recording = open_recording(path)
    name = str(path)
    found, source = ts.find(recording)
    n_total = int(recording.n_frames)
    fps = rate_from_timestamps(found, ts.TIMESTAMP_UNIT) or float(recording.fps or _DEFAULT_FPS)
    matched, frames_left_out, timestamps_left_out = ts.match(found, n_total, fps, recording=name, source=source,
                                                             in_tarball=recording.kind == "tar")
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
    prepared = _scene(recording, name, segmenter, probe=probe, pixel_size_mm=pixel_size_mm,
                      crop_size_px=crop_size_px)
    prepared.timestamps_ms = matched
    prepared.timestamp_source = source
    prepared.timestamp_count = int(found.size)
    prepared.frames_left_out = int(frames_left_out)
    prepared.timestamps_left_out = int(timestamps_left_out)
    prepared.nominal_ms = ts.nominal_interval_ms(matched, recording.fps)
    prepared.fps = fps
    return prepared


def _last_frames(n: int) -> str:
    return "the last frame" if n == 1 else f"the last {n} frames"


def _left_out(n: int) -> str:
    return "is left out" if n == 1 else "are left out"


def measure_probe(path: str | os.PathLike, *, threads: int = 2) -> Probe:
    """The startup probe of the recording at ``path``, measured on its sample frames (``probe.probe_recording``);
    its timestamps are not read."""
    with models.limit_library_threads():
        segmenter = models.session("segmenter", threads)
        return _scene(open_recording(path), str(path), segmenter, probe=None, pixel_size_mm=None,
                      crop_size_px=None).probe


def frame_range(n_total: int, frame_trim: Sequence[int] = (0, 0), num_frames: int | None = None,
                recording: str = "the recording") -> tuple[int, int]:
    """``(first, last)``: the frames of a recording of ``n_total`` frames that are extracted, ``[first, last)``.

    ``num_frames`` takes the recording's first frames only (all of them when it holds fewer, with a warning);
    ``frame_trim`` then leaves out frames at the start and the end: a start trim of every frame is ignored, and
    so is an end trim reaching the frames the start trim leaves. A negative trim or a ``num_frames`` under 1
    raises ``FrameRangeError``.
    """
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
    n = int(n_total)
    if num_frames is not None:
        if int(num_frames) > n:
            current().warning(f"{recording} has {n} frames, fewer than the {num_frames} `extract.num_frames` asks "
                              f"for, so all {n} are extracted.")
        n = min(n, int(num_frames))
    first = trim[0] if 0 < trim[0] < n else 0
    last = n - trim[1] if trim[1] > 0 and first < n - trim[1] else n
    return first, last


def model_keys(tethered: bool) -> tuple[str, ...]:
    """The model files an extraction runs on (``models.MODELS``): the segmenter, the head and tail network and its
    calibration, and on the cabled track the cable model."""
    return ("segmenter", "flip", "flip_calibration", *(("cable_refiner",) if tethered else ()))


# -- the passes -------------------------------------------------------------------------------------------------------


def _arena_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0, 0, mask.shape[0], mask.shape[1]
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def _first_pass(prepared: Prepared, first: int, last: int, cache, movie, *, tethered: bool, threads: int,
                segmenter) -> Columns:
    """The streaming pass over frames ``[first, last)``: the per-frame columns, with every crop in ``cache``."""
    from moseq2_extract.depth.heading.flip import FlipNetwork

    n = last - first
    columns = Columns(n)
    writer = Writer()
    out = Pass1(columns, cache, writer, movie)
    flips = FlipBatch(FlipNetwork(threads), columns)
    stage1, output = prepared.stage1, prepared.output
    if tethered:
        from moseq2_extract.depth.cable.refiner import CableRefiner, cable_grid

        grid = CabledTrack.coarse_grid(stage1)
        grids = cable_grid(stage1, grid)
        track = CabledTrack(stage1, output, out, flips, segmenter, CableRefiner(grids, threads), grids, n)
    else:
        track = UntetheredTrack(stage1, prepared.probe, out, flips, segmenter,
                                timestamps_ms=prepared.timestamps_ms[first:last], nominal_ms=prepared.nominal_ms,
                                pixel_size_mm=output.pixel_size_mm)
    stream(prepared.recording, first, last, track, out)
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


def second_pass(cache, columns: Columns, path: Trajectory, output: Probe, write, *, tethered: bool) -> _Written:
    """The second pass (module docstring, part 4) over the ``cache`` of the streaming pass's crops.

    ``write(start, frames, masks)`` takes each written stretch in order: uint8 frames and bool masks.
    """
    n = columns.n
    found = np.asarray(columns.found, dtype=bool)
    pixel = float(output.pixel_size_mm)
    written = _Written(area_mm2=np.zeros(n, np.float32), height_mm=np.full(n, np.nan, np.float32),
                       cable_cleaned=np.zeros(n, np.float32))

    def emit(start: int, frames: np.ndarray, masks: np.ndarray) -> None:
        write(start, quantize(frames, masks), masks)
        for j in range(len(frames)):
            if found[start + j]:
                written.area_mm2[start + j], written.height_mm[start + j] = crop_area_height(frames[j], masks[j],
                                                                                             pixel)

    if not tethered:
        clip = min(float(output.height_clip_mm), float(output.ceiling_mm))
        zero = np.zeros(n, dtype=np.float64)
        for s0 in range(0, n, SLAB_FRAMES):
            s1 = min(n, s0 + SLAB_FRAMES)
            heights, masks, _ = cache.slab(s0, s1)
            frames, kept = warp_crops(heights, masks > 0, found[s0:s1], zero[s0:s1], path.heading[s0:s1],
                                      columns.x_mm[s0:s1], columns.y_mm[s0:s1], path.x_mm[s0:s1], path.y_mm[s0:s1],
                                      pixel, clip)
            emit(s0, frames, kept)
        return written

    from moseq2_extract.depth.cable.frame import FLAG_BODY, HEIGHT_CAP_MM
    from moseq2_extract.depth.cable.repair import FrameStats, fit_repair_model, repair_slab, slabs
    from moseq2_extract.depth.cable.striation import HALO, clean_striation_slab, kernels

    stats = FrameStats(found=found, body_px=columns.body_px, cable_px=columns.cable_px,
                       max_height_mm=columns.max_height_mm, exterior_touch=columns.exterior_touch)
    model = fit_repair_model(stats, _cabled_reader(cache, path.flips), float(output.height_mm))
    k = kernels(pixel, float(output.width_mm))
    held_frames = np.zeros((0, output.crop_size_px, output.crop_size_px), np.float32)
    held_masks = np.zeros((0, output.crop_size_px, output.crop_size_px), bool)
    held_from = 0  # the frame the held warped frames start at
    cleaned_to = 0  # the next frame to clean and write
    for s0, s1, h0, h1 in slabs(n):
        heights, flags, priors = cache.slab(h0, h1)
        turn = path.flips[h0:h1]
        if np.any(turn):
            heights[turn] = heights[turn, ::-1, ::-1]
            priors[turn] = priors[turn, ::-1, ::-1]
            flags[turn] = flags[turn, ::-1, ::-1]
        repaired, cable = repair_slab(heights, priors, flags, found[h0:h1], model)
        lo, hi = s0 - h0, s1 - h0
        body = (flags[lo:hi] & FLAG_BODY) > 0
        body_px = body.sum(axis=(1, 2))
        rebuilt = (cable[lo:hi] & body).sum(axis=(1, 2))
        written.cable_cleaned[s0:s1] = np.where(found[s0:s1] & (body_px > 0),
                                                rebuilt / np.maximum(body_px, 1), 0.0).astype(np.float32)
        frames, kept = warp_crops(repaired[lo:hi], body, found[s0:s1], path.crop_angle[s0:s1], path.heading[s0:s1],
                                  columns.x_mm[s0:s1], columns.y_mm[s0:s1], path.x_mm[s0:s1], path.y_mm[s0:s1],
                                  pixel, HEIGHT_CAP_MM)
        held_frames = np.concatenate([held_frames, frames])
        held_masks = np.concatenate([held_masks, kept])
        clean_to = s1 if s1 == n else s1 - HALO
        if clean_to > cleaned_to:
            cleaned, _, stubs = clean_striation_slab(held_frames, held_masks, cleaned_to - held_from,
                                                     clean_to - held_from, k)
            masks = held_masks[cleaned_to - held_from:clean_to - held_from] & ~stubs[cleaned_to - held_from:
                                                                                     clean_to - held_from]
            emit(cleaned_to, np.where(masks, cleaned[cleaned_to - held_from:clean_to - held_from], 0.0), masks)
            cleaned_to = clean_to
        keep_from = max(0, cleaned_to - HALO)
        held_frames = held_frames[keep_from - held_from:]
        held_masks = held_masks[keep_from - held_from:]
        held_from = keep_from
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
    facts = {"path": str(recording.path), "frame_count": int(recording.n_frames),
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


def model_fingerprints(tethered: bool) -> dict:
    """The SHA-256 of each model file an extraction runs on (``model_keys``), by key: the files ``models`` checks
    before loading them."""
    return {key: models.MODELS[key].sha256 for key in model_keys(tethered)}


def _ran_with(prepared: Prepared, first: int, last: int, tethered: bool) -> dict:
    return {"models": model_fingerprints(tethered), "probe": asdict(prepared.probe),
            "background_mode": prepared.stage1.background_mode,
            "intrinsics_source": prepared.intrinsics.source, "pixel_size_mm": float(prepared.output.pixel_size_mm),
            "crop_size_px": int(prepared.output.crop_size_px), "movie_heights_mm": list(MOVIE_HEIGHTS_MM),
            "first_frame": int(first), "last_frame": int(last), "frames_left_out": prepared.frames_left_out,
            "timestamps_left_out": prepared.timestamps_left_out}


def extract(path: str | os.PathLike, folder: str | os.PathLike, options, *, record: Record | None = None,
            uuid: str, probe: Probe | None = None, pixel_size_mm: float | None = None,
            crop_size_px: int | None = None) -> Path:
    """Extract the recording at ``path`` into ``folder`` (module docstring); the ``results.h5`` written.

    ``options`` is a ``moseq2_extract.options.ExtractOptions``: its ``tethered`` picks the track, its
    ``frame_trim`` and ``num_frames`` the frames, its ``threads`` the cores. ``record`` is the run's record (a new
    one when None); ``uuid`` the session's. ``probe`` is the probe a project cached, None to measure it;
    ``pixel_size_mm`` and ``crop_size_px`` the project's output crop, None for the probe's. Raises
    ``moseq2_common.errors.StepStopped`` when the person asks the step to stop.
    """
    folder = Path(folder)
    threads = max(1, int(options.threads))
    tethered = bool(options.tethered)
    if record is None:
        record = start_record("extract", options, [])
    with models.limit_library_threads():
        segmenter = models.session("segmenter", threads)
        prepared = prepare(path, segmenter, probe=probe, pixel_size_mm=pixel_size_mm, crop_size_px=crop_size_px)
        if tethered:
            from moseq2_extract.depth.cable.refiner import require_mouse_scale

            require_mouse_scale(prepared.probe, prepared.name)
        first, last = frame_range(prepared.n_frames, options.frame_trim, options.num_frames, prepared.name)
        acquisition, acquisition_source = acquisition_metadata(prepared.recording)
        _describe(record, prepared, acquisition_source, tethered)
        record.ran_with(_ran_with(prepared, first, last, tethered))
        folder.mkdir(parents=True, exist_ok=True)
        with atomic_outputs(folder / OUTPUT_NAME, OUTPUT_SUFFIXES) as stem:
            _extract_into(prepared, first, last, folder, stem, record, uuid, acquisition, tethered=tethered,
                          threads=threads, segmenter=segmenter)
    return folder / f"{OUTPUT_NAME}.h5"


def _extract_into(prepared: Prepared, first: int, last: int, folder: Path, stem: Path, record: Record, uuid: str,
                  acquisition: dict, *, tethered: bool, threads: int, segmenter) -> None:
    n = last - first
    output = prepared.output
    stage1 = prepared.stage1
    cache = FrameCache(folder / CACHE_NAME, output.crop_size_px, cabled=tethered)
    movie = results = None
    try:
        movie = Movie(f"{stem}.mp4", _arena_box(stage1.arena.mask), stage1.effective_background_mm,
                      stage1.height_background_valid, prepared.fps)
        columns = _first_pass(prepared, first, last, cache, movie, tethered=tethered, threads=threads,
                              segmenter=segmenter)
        movie.close()
        movie = None
        timestamps_ms = prepared.timestamps_ms[first:last]
        path = trajectory(columns, timestamps_ms, prepared.nominal_ms)
        results = ResultsFile(f"{stem}.h5", n, output.crop_size_px)
        shown = sheet_indices(n)
        sheet = np.zeros((len(shown), output.crop_size_px, output.crop_size_px), np.uint8)

        def write(start, frames, masks):
            results.write_frames(start, frames, masks)
            stop = start + len(frames)
            for j in np.nonzero((shown >= start) & (shown < stop))[0]:
                sheet[j] = frames[shown[j] - start]

        written = second_pass(cache, columns, path, output, write, tethered=tethered)
        scalars = _scalars(prepared, columns, path, written)
        qc = frame_qc(columns, path.confidence, written.cable_cleaned, tethered=tethered)
        gaps = int(np.count_nonzero(ts.gaps(timestamps_ms, prepared.nominal_ms)))
        overview = summary(qc, fps=prepared.fps, gaps=gaps, flips=path.flips, crop_angle=path.crop_angle,
                           smoothed_heading=path.heading, probe=prepared.probe)
        results.write_trajectory(scalars, timestamps_ms)
        results.write_metadata(uuid=uuid, fps=prepared.fps, acquisition=acquisition, roi=stage1.arena.mask,
                               true_depth_mm=float(stage1.arena.floor_depth_mm), frame_range=(first, last),
                               probe=asdict(prepared.probe),
                               crop={"pixel_size_mm": float(output.pixel_size_mm),
                                     "crop_size_px": int(output.crop_size_px)},
                               qc_frames=qc, qc_summary=overview)
        write_misc_metadata(results.file, Path(prepared.recording.path).parent)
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


# -- the preview's clip -----------------------------------------------------------------------------------------------


@dataclass
class PreviewClip:
    """What the extraction preview shows of one recording (``preview_clip``).

    - ``frames``: the recording's frame index of each frame shown; ``fps`` its frame rate.
    - ``still``: once per recording, ``background_mm`` (the background heights are measured against),
      ``arena_mask``, ``floor_flatness_mm`` (the background's height above the fitted floor plane inside the
      arena, NaN outside) and ``burnt_in_patch``.
    - ``overlay``: uint8 ``(n, H, W, 3)``, each frame's heights over the arena's bounding box ``overlay_box``
      (``(y0, x0, y1, x1)`` in the image) in the movie's colours, with the arena's outline, the output crop's
      square at the smoothed pose and an arrow along the smoothed heading.
    - ``unrotated``: float32 ``(n, C, C)``, the streaming pass's crops in mm, before the warp: cut along the image's
      axes on the untethered track, along the body axis on the cabled one. ``final``: uint8 ``(n, C, C)``, the
      frames as ``results.h5`` would hold them.
    - ``traces``: the per-frame confidence (``qc.frame_qc``) of the frames shown.
    - ``timeline``: over the whole recording, from the sample frames Stage 1 read: ``frame``, ``time_s``,
      ``found``, ``probability`` (the segmenter's peak over the animal) and ``n_blobs``, each frame on its own;
      and ``probe``, the probe's facts.
    """

    recording: str
    tethered: bool
    fps: float
    frames: np.ndarray
    still: dict
    overlay_box: tuple
    overlay: np.ndarray
    unrotated: np.ndarray
    final: np.ndarray
    traces: dict
    timeline: dict
    probe: Probe


def _timeline(prepared: Prepared, segmenter) -> dict:
    from moseq2_extract.depth.drift import FloorDrift
    from moseq2_extract.depth.segment import Segmenter

    seg = Segmenter(prepared.stage1, prepared.probe, segmenter)
    n = len(prepared.samples)
    found = np.zeros(n, bool)
    probability = np.zeros(n, np.float32)
    n_blobs = np.zeros(n, np.int32)
    for i, raw in enumerate(prepared.samples):
        drift = FloorDrift.from_stage1(prepared.stage1).update(raw)
        result = seg.full_pass(raw, drift)
        n_blobs[i] = result.n_blobs
        if result.candidates:
            found[i] = True
            probability[i] = max(c.max_probability for c in result.candidates)
    times = prepared.timestamps_ms
    frames = np.asarray(prepared.sample_indices, dtype=np.int64)
    time_s = (times[np.minimum(frames, len(times) - 1)] - times[0]) / 1000.0 if times is not None and len(times) \
        else frames / prepared.fps
    probe = prepared.probe
    facts = {"found_fraction": float(probe.found_fraction), "burn_in": bool(probe.burn_in),
             "cable_detected": bool(probe.cable_detected), "cable_confidence": str(probe.cable_confidence),
             "cable_score": float(probe.cable_score), "pixel_size_mm": float(prepared.output.pixel_size_mm),
             "background_mode": prepared.stage1.background_mode}
    return {"frame": frames, "time_s": np.asarray(time_s, np.float64), "found": found, "probability": probability,
            "n_blobs": n_blobs, "probe": facts}


def _overlay(prepared: Prepared, raw_frames: list, drifts: np.ndarray, scalars: dict, path: Trajectory,
             found: np.ndarray, z_mm: np.ndarray) -> tuple[tuple, np.ndarray]:
    import cv2
    import matplotlib

    stage1 = prepared.stage1
    box = _arena_box(stage1.arena.mask)
    y0, x0, y1, x1 = box
    background = stage1.effective_background_mm[y0:y1, x0:x1].astype(np.float32)
    usable = stage1.height_background_valid[y0:y1, x0:x1]
    colours = (matplotlib.colormaps["jet"](np.arange(256))[:, :3] * 255).astype(np.uint8)
    low, high = MOVIE_HEIGHTS_MM
    outline, _ = cv2.findContours(stage1.arena.mask[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)
    rows, cols = np.nonzero(stage1.arena.mask)
    left, top = (float(cols.min()), float(rows.min())) if cols.size else (0.0, 0.0)
    fx = prepared.intrinsics.fx
    side_mm = prepared.output.crop_size_px * prepared.output.pixel_size_mm
    out = np.empty((len(raw_frames), y1 - y0, x1 - x0, 3), np.uint8)
    for i, raw in enumerate(raw_frames):
        depth = raw[y0:y1, x0:x1].astype(np.float32)
        heights = (background + np.float32(drifts[i])) - depth
        heights[(depth <= 0) | ~usable] = 0.0
        image = colours[np.clip((heights - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)].copy()
        cv2.polylines(image, outline, True, (255, 255, 255), 1)
        if found[i] and np.isfinite(scalars["centroid_x_px"][i]):
            cx = float(scalars["centroid_x_px"][i]) + left - x0
            cy = float(scalars["centroid_y_px"][i]) + top - y0
            z = float(z_mm[i]) if np.isfinite(z_mm[i]) and z_mm[i] > 100 else float(stage1.arena.floor_depth_mm)
            side = side_mm * fx / z
            angle = float(path.heading[i])
            corners = cv2.boxPoints(((cx, cy), (side, side), math.degrees(angle))).astype(np.int32)
            cv2.polylines(image, [corners], True, (255, 255, 255), 1)
            tip = (int(round(cx + 0.45 * side * math.cos(angle))), int(round(cy + 0.45 * side * math.sin(angle))))
            cv2.arrowedLine(image, (int(round(cx)), int(round(cy))), tip, (255, 255, 255), 1, tipLength=0.3)
        out[i] = image
    return box, out


def preview_clip(recording: str | os.PathLike, start_frame: int, seconds: float = PREVIEW_SECONDS,
                 margin: float = PREVIEW_MARGIN_S, *, tethered: bool = False, probe: Probe | None = None,
                 pixel_size_mm: float | None = None, crop_size_px: int | None = None,
                 threads: int = 2) -> PreviewClip:
    """Extract ``seconds`` of ``recording`` from frame ``start_frame`` for the extraction preview (``PreviewClip``).

    ``margin`` seconds more are extracted on each side, as far as the recording goes, so the heading model
    and the smoother see what they see in the full extraction; the cabled track's repair is fitted on the
    clip and its margins only. ``probe``, ``pixel_size_mm`` and ``crop_size_px`` are as ``extract`` takes them.
    Nothing is written.
    """
    from moseq2_extract.depth.qc import frame_qc as qc_of

    with models.limit_library_threads():
        segmenter = models.session("segmenter", threads)
        prepared = prepare(recording, segmenter, probe=probe, pixel_size_mm=pixel_size_mm,
                           crop_size_px=crop_size_px)
        if tethered:
            from moseq2_extract.depth.cable.refiner import require_mouse_scale

            require_mouse_scale(prepared.probe, prepared.name)
        n_total = prepared.n_frames
        fps = prepared.fps
        start = min(max(0, int(start_frame)), max(0, n_total - 1))
        stop = min(n_total, start + max(1, int(round(seconds * fps))))
        pad = int(round(margin * fps))
        first, last = max(0, start - pad), min(n_total, stop + pad)
        size = prepared.output.crop_size_px
        cache = MemoryCache(size, cabled=tethered)
        raw_frames: list = []

        class _Keep:
            """Holds the raw frames shown, beside the cache, as the writer appends."""

            def __init__(self):
                self.k = 0

            def write(self, raw, drift_mm):
                if start <= first + self.k < stop:
                    raw_frames.append(np.array(raw, copy=True))
                self.k += 1

            def close(self):
                pass

        columns = _first_pass(prepared, first, last, cache, _Keep(), tethered=tethered, threads=threads,
                              segmenter=segmenter)
        path = trajectory(columns, prepared.timestamps_ms[first:last], prepared.nominal_ms)
        finals = np.zeros((last - first, size, size), np.uint8)

        def write(at, frames, masks):
            finals[at:at + len(frames)] = frames

        written = second_pass(cache, columns, path, prepared.output, write, tethered=tethered)
        scalars = _scalars(prepared, columns, path, written)
        shown = slice(start - first, stop - first)
        unrotated = cache.slab(start - first, stop - first)[0]
        traces = qc_of(columns, path.confidence, written.cable_cleaned, tethered=tethered)
        traces = {key: value[shown] for key, value in traces.items()}
        found = np.asarray(columns.found, bool)[shown]
        box, overlay = _overlay(prepared, raw_frames, columns.drift_mm[shown],
                                {key: value[shown] for key, value in scalars.items()},
                                Trajectory(*(getattr(path, f)[shown] for f in ("flips", "crop_angle", "heading",
                                                                                "confidence", "x_mm", "y_mm"))),
                                found, columns.z_mm[shown])
        stage1 = prepared.stage1
        flatness = np.where(stage1.arena.mask, stage1.arena.floor_plane_mm - stage1.background.depth_mm, np.nan)
        still = {"background_mm": stage1.effective_background_mm, "arena_mask": stage1.arena.mask,
                 "floor_flatness_mm": flatness.astype(np.float32), "burnt_in_patch": stage1.burnt_in_patch}
        timeline = _timeline(prepared, segmenter)
    return PreviewClip(recording=prepared.name, tethered=tethered, fps=fps, frames=np.arange(start, stop),
                       still=still, overlay_box=box, overlay=overlay, unrotated=unrotated, final=finals[shown],
                       traces=traces, timeline=timeline, probe=prepared.probe)
