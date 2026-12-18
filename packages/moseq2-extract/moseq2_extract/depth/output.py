"""What one extraction writes: the pass-one cache, ``results.h5``, ``results.mp4`` and the acquisition metadata.

**The pass-one cache** (``FrameCache``) holds each frame's crop on disk between the streaming pass and
the second pass, so memory does not grow with the recording: float16 heights, uint8 masks and the soft
outline's weight in 255ths (``crop.outline_weight``); the cabled track's flags in place of the masks, and
beside them its float16 height prior and its float16 outline heights off the body. The untethered
track's heights are its outline heights, not zeroed off the mask; the cabled track's are the body's
alone, as its repair reads them. Appended in blocks of ``CACHE_BLOCK`` frames and read back in slabs or
by index. It is a temporary file in the output folder, deleted when the extraction ends, however it
ends.

**``results.h5``** (``ResultsFile``), the contract every later step reads:

- ``/frames``: uint8 ``(N, C, C)``, each frame's height above the floor in whole mm, cropped around
  the animal at the project's pixel size and turned so the head points along ``+x``, its outline soft
  (``crop.outline_weight``), so heights fade to 0 over a few pixels either side of the mask; zero where
  no animal was found. ``/frames_mask``: bool, the animal's pixels in it. The frames are not zero
  outside the mask, so the mask is ``/frames_mask``, never ``frames > 0``.
- ``/scalars/<name>``: the 17 float32 scalars (``heading.smooth.SCALAR_NAMES``), each with its
  ``description``; NaN where no animal was found, except areas and heights, which are 0.
- ``/timestamps``: float64, each frame's time in ms, attribute ``unit`` ``milliseconds``.
- ``/metadata/uuid``, ``/metadata/fps`` (frames a second, from the timestamps' median interval to the
  nearest whole frame),
  ``/metadata/acquisition/<key>`` (``metadata.json`` as the acquisition software wrote it, or its
  stand-in: ``SessionName`` the recording's folder, ``SubjectName`` and ``StartTime`` empty).
- ``/metadata/extraction/roi``: bool ``(H, W)``, the arena floor in the raw frame, whose bounding box's
  corner is the origin of the ``*_px`` centroids. ``flips``: bool, False on every frame, since each
  crop in ``/frames`` is already turned by the animal's heading; crowd movies read it when it is
  present. ``true_depth``: the floor's depth in mm.
  ``first_frame_idx``, ``last_frame_idx``: the frames of the recording extracted, ``[first, last)``.
- ``/metadata/extraction/probe``: the startup probe's values as attributes (``types.Probe``), with
  ``pixel_size_mm`` and ``crop_size_px``, the output crop the frames were cut at.
- ``/metadata/extraction/qc``: per-frame confidence (``qc.frame_qc``) and the run's summary
  (``qc.summary``) as attributes.
- ``/metadata/misc/<name>/data`` and ``timestamps``: the real-time files an acquisition can leave beside
  the recording (``MISC_FILES``), copied as they are (``write_misc_metadata``).
- the ``/provenance`` attribute: the run's record (``moseq2_common.records``).

It is written under a temporary name and renamed when the extraction is complete (``run.extract``),
so a recording is extracted exactly when its ``results.h5`` exists.

**``results.mp4``** (``Movie``): one frame per extracted frame, H.264 in ``yuv420p`` with the index at
the front, showing the heights over the arena's bounding box in matplotlib's ``jet`` from
``MOVIE_HEIGHTS_MM[0]`` to ``MOVIE_HEIGHTS_MM[1]`` mm, as the streaming pass measured them. Its frames
are coloured on the streaming pass's writer thread (``loop.Writer``) and encoded at x264's ``MOVIE_PRESET`` on
``MOVIE_THREADS`` threads of the encoder's own, whatever the extraction's thread count, so a recording's movie is
the same file however many cores it was extracted with.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

import h5py
import numpy as np

from moseq2_common.timestamps import FRAME_RATE_PATH

__all__ = ["CACHE_BLOCK", "FLIPS_DESCRIPTION", "MISC_FILES", "MOVIE_HEIGHTS_MM", "MOVIE_PRESET", "MOVIE_THREADS",
           "SCALAR_DESCRIPTIONS", "FrameCache", "MemoryCache", "Movie", "ResultsFile", "acquisition_metadata", "write_misc_metadata"]

#: Frames per block the cache appends, and its h5 chunk length.
CACHE_BLOCK = 64
#: The heights, in mm, the movie colours with its first and last colour.
MOVIE_HEIGHTS_MM = (0.0, 100.0)
#: The movie's longest side at most, in pixels; a larger arena box is scaled down.
MOVIE_MAX_SIDE = 480
#: The movie encoder's threads. x264 encodes a different (equally good) file for each thread count, so the count
#: is fixed rather than taken from the cores an extraction is given.
MOVIE_THREADS = 2
#: The movie encoder's x264 preset. The movie is a preview: ``veryfast`` encodes a frame in about half the CPU time
#: of x264's default (``medium``), time the streaming pass's networks share the extraction's cores with.
MOVIE_PRESET = "veryfast"
#: Frames per block written to ``results.h5``'s chunked datasets.
_H5_CHUNK = 256
#: ``results.h5``'s compression: gzip at level 1, which writes in about half the time of h5py's default level 4.
_GZIP = {"compression": "gzip", "compression_opts": 1}

#: Each scalar's description, as ``results.h5`` stores it.
SCALAR_DESCRIPTIONS = {
    "centroid_x_px": "X centroid (pixels), from the left of the arena's bounding box",
    "centroid_y_px": "Y centroid (pixels), from the top of the arena's bounding box",
    "velocity_2d_px": "2D velocity (pixels / frame); missing frames are not accounted for",
    "velocity_3d_px": "3D velocity (pixels / frame), with height in mm; missing frames are not accounted for",
    "width_px": "Animal width (pixels)",
    "length_px": "Animal length (pixels)",
    "area_px": "Animal area (pixels)",
    "centroid_x_mm": "X centroid (mm from the camera's optical axis)",
    "centroid_y_mm": "Y centroid (mm from the camera's optical axis)",
    "velocity_2d_mm": "2D velocity (mm / frame); missing frames are not accounted for",
    "velocity_3d_mm": "3D velocity (mm / frame); missing frames are not accounted for",
    "width_mm": "Animal width (mm)",
    "length_mm": "Animal length (mm)",
    "area_mm": "Animal area (mm^2)",
    "height_ave_mm": "Animal mean height (mm)",
    "angle": "Heading (radians, counterclockwise with y up, unwrapped)",
    "velocity_theta": "Direction of the 2D velocity (radians, arctan2(vy, vx))",
}

#: The description ``results.h5`` stores with ``/metadata/extraction/flips``.
FLIPS_DESCRIPTION = ("False on every frame: each crop in /frames is already turned by the animal's heading "
                     "(scalars/angle), so the head points along +x")


#: The real-time files an acquisition can leave beside a recording, copied into ``results.h5`` under
#: ``/metadata/misc/<name>``: (file, name, data type).
MISC_FILES = (
    ("feedback_ts.txt", "realtime_feedback", bool),
    ("predictions.txt", "realtime_predictions", int),
    ("pc_scores.txt", "realtime_pc_scores", np.float32),
)


def _text_data(path: Path, dtype) -> tuple[np.ndarray, np.ndarray]:
    """``(data, timestamps)`` of a real-time file: each line a timestamp, a space and comma-separated values."""
    data, times = [], []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            stamp, values = line.split(" ", 1)
            times.append(int(float(stamp)))
            data.append(np.array([piece for piece in values.strip().split(",") if piece], dtype=float).astype(dtype))
    return np.stack(data, axis=0).squeeze(), np.array(times, dtype=int)


def write_misc_metadata(h5: h5py.File, folder: str | os.PathLike) -> None:
    """Copy the real-time files in ``folder`` (``MISC_FILES``) into the open ``h5``; one that cannot be read is named
    in a warning and left out."""
    for filename, name, dtype in MISC_FILES:
        path = Path(folder) / filename
        if not path.is_file():
            continue
        try:
            data, times = _text_data(path, dtype)
        except Exception as error:  # noqa: BLE001 -- a file that cannot be read is named and left out
            warnings.warn(f"{path} could not be read ({error}), so it is not copied into the extraction. Check that "
                          "each line holds a timestamp, a space and comma-separated values, then extract the "
                          "recording again to include it.")
            continue
        h5.create_dataset(f"metadata/misc/{name}/data", data=data)
        h5.create_dataset(f"metadata/misc/{name}/timestamps", data=times)


def acquisition_metadata(recording) -> tuple[dict, Path | None]:
    """``(metadata, source)`` for an open ``reader.Recording``: its ``metadata.json`` (beside the recording, or
    inside its ``.tar.gz``) as written, and the file read; without one, the stand-in (``SessionName`` the
    recording's folder name, ``SubjectName`` and ``StartTime`` empty) and None. A ``metadata.json`` that is not a
    JSON object raises ``reader.MetadataError`` (``reader.read_metadata``)."""
    from moseq2_extract.depth.reader import read_metadata

    path = Path(recording.path)
    if recording.kind == "tar" and "metadata.json" in recording.text_files:
        return read_metadata(recording.text_files["metadata.json"], f"The metadata.json inside {path}",
                             in_archive=True), None
    beside = path.parent / "metadata.json"
    if beside.is_file():
        return read_metadata(beside.read_bytes(), beside), beside
    name = path.name.replace(".tar.gz", "").replace(".tgz", "") if recording.kind == "tar" else path.parent.name
    return {"SubjectName": "", "SessionName": name, "StartTime": ""}, None


class FrameCache:
    """The pass-one cache: each frame's crop on disk (module docstring).

    ``size`` is the crop's side; ``cabled`` adds the height prior and the outline heights. ``append`` takes one
    frame's float32 ``crop``, its ``mask`` (bool, or the cabled track's uint8 flags), its float32 soft outline
    ``weight`` (the hard mask when None) and, cabled, its float32 ``prior`` and ``outline`` (0 when None). ``close_writing`` flushes the last block;
    ``slab`` and ``take`` read back float32 heights and the masks or flags, and ``soft`` the weights and outline
    heights.
    """

    def __init__(self, path: str | os.PathLike, size: int, *, cabled: bool = False):
        self.path = Path(path)
        self.size = int(size)
        self.cabled = bool(cabled)
        self.n = 0
        self._file = h5py.File(self.path, "w")
        shape, chunks = (0, self.size, self.size), (CACHE_BLOCK, self.size, self.size)
        self._crops = self._file.create_dataset("crops", shape, np.float16, maxshape=(None, self.size, self.size),
                                                chunks=chunks)
        self._masks = self._file.create_dataset("masks", shape, np.uint8, maxshape=(None, self.size, self.size),
                                                chunks=chunks)
        self._priors = (self._file.create_dataset("priors", shape, np.float16, maxshape=(None, self.size, self.size),
                                                  chunks=chunks) if self.cabled else None)
        self._weights = self._file.create_dataset("weights", shape, np.uint8, maxshape=(None, self.size, self.size),
                                                  chunks=chunks)
        self._outlines = (self._file.create_dataset("outlines", shape, np.float16,
                                                    maxshape=(None, self.size, self.size), chunks=chunks)
                          if self.cabled else None)
        self._block = np.zeros((CACHE_BLOCK, self.size, self.size), np.float16)
        self._block_masks = np.zeros((CACHE_BLOCK, self.size, self.size), np.uint8)
        self._block_priors = np.zeros((CACHE_BLOCK, self.size, self.size), np.float16) if self.cabled else None
        self._block_weights = np.zeros((CACHE_BLOCK, self.size, self.size), np.uint8)
        self._block_outlines = np.zeros((CACHE_BLOCK, self.size, self.size), np.float16) if self.cabled else None
        self._filled = 0

    def append(self, crop: np.ndarray | None, mask: np.ndarray | None, prior: np.ndarray | None = None,
               weight: np.ndarray | None = None, outline: np.ndarray | None = None) -> None:
        """Add the next frame; None for a frame without an animal."""
        k = self._filled
        if crop is None:
            self._block[k] = 0
            self._block_masks[k] = 0
            self._block_weights[k] = 0
            if self.cabled:
                self._block_priors[k] = 0
                self._block_outlines[k] = 0
        else:
            self._block[k] = crop
            self._block_masks[k] = mask
            self._block_weights[k] = _weight_u8(weight, mask)
            if self.cabled:
                self._block_priors[k] = prior
                self._block_outlines[k] = 0 if outline is None else outline
        self._filled += 1
        if self._filled == CACHE_BLOCK:
            self._flush()

    def _flush(self) -> None:
        k = self._filled
        if k == 0:
            return
        start = self.n
        for dataset, block in ((self._crops, self._block), (self._masks, self._block_masks),
                               (self._priors, self._block_priors), (self._weights, self._block_weights),
                               (self._outlines, self._block_outlines)):
            if dataset is None:
                continue
            dataset.resize(start + k, axis=0)
            dataset[start:start + k] = block[:k]
        self.n += k
        self._filled = 0

    def close_writing(self) -> None:
        """Write the frames still held."""
        self._flush()
        self._file.flush()

    def slab(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """``(heights, masks, priors)`` of frames ``[start, stop)``: float32, uint8 and float32 (None untethered)."""
        heights = self._crops[start:stop].astype(np.float32)
        masks = self._masks[start:stop]
        priors = self._priors[start:stop].astype(np.float32) if self.cabled else None
        return heights, masks, priors

    def soft(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray | None]:
        """``(weights, outlines)`` of frames ``[start, stop)``: float32, the weights within ``[0, 1]`` and the outline
        heights (None untethered, whose heights are its outline heights)."""
        weights = self._weights[start:stop].astype(np.float32) / np.float32(255.0)
        outlines = self._outlines[start:stop].astype(np.float32) if self.cabled else None
        return weights, outlines

    def take(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(heights, masks)`` of the increasing frame ``indices``: float32 and uint8."""
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            empty = (0, self.size, self.size)
            return np.zeros(empty, np.float32), np.zeros(empty, np.uint8)
        return self._crops[indices].astype(np.float32), self._masks[indices]

    def close(self) -> None:
        """Close the file and delete it."""
        try:
            self._file.close()
        finally:
            self.path.unlink(missing_ok=True)


class MemoryCache:
    """``FrameCache`` held in memory, for a short clip (``run.preview_clip``): the same ``append``, ``slab`` and
    ``take``."""

    def __init__(self, size: int, *, cabled: bool = False):
        self.size = int(size)
        self.cabled = bool(cabled)
        self._crops: list[np.ndarray] = []
        self._masks: list[np.ndarray] = []
        self._priors: list[np.ndarray] = []
        self._weights: list[np.ndarray] = []
        self._outlines: list[np.ndarray] = []

    @property
    def n(self) -> int:
        return len(self._crops)

    def append(self, crop, mask, prior=None, weight=None, outline=None) -> None:
        shape = (self.size, self.size)
        self._crops.append(np.zeros(shape, np.float16) if crop is None else np.asarray(crop, np.float16))
        self._masks.append(np.zeros(shape, np.uint8) if mask is None else np.asarray(mask, np.uint8))
        self._weights.append(np.zeros(shape, np.uint8) if crop is None else _weight_u8(weight, mask))
        if self.cabled:
            self._priors.append(np.zeros(shape, np.float16) if prior is None else np.asarray(prior, np.float16))
            self._outlines.append(np.zeros(shape, np.float16) if crop is None or outline is None
                                  else np.asarray(outline, np.float16))

    def close_writing(self) -> None:
        pass

    def slab(self, start: int, stop: int):
        heights = np.asarray(self._crops[start:stop], np.float32).reshape(-1, self.size, self.size)
        masks = np.asarray(self._masks[start:stop], np.uint8).reshape(-1, self.size, self.size)
        priors = (np.asarray(self._priors[start:stop], np.float32).reshape(-1, self.size, self.size)
                  if self.cabled else None)
        return heights, masks, priors

    def soft(self, start: int, stop: int):
        weights = np.asarray(self._weights[start:stop], np.float32).reshape(-1, self.size, self.size) / np.float32(255)
        outlines = (np.asarray(self._outlines[start:stop], np.float32).reshape(-1, self.size, self.size)
                    if self.cabled else None)
        return weights, outlines

    def take(self, indices):
        indices = [int(i) for i in indices]
        heights = np.asarray([self._crops[i] for i in indices], np.float32).reshape(-1, self.size, self.size)
        masks = np.asarray([self._masks[i] for i in indices], np.uint8).reshape(-1, self.size, self.size)
        return heights, masks

    def close(self) -> None:
        self._crops.clear()
        self._masks.clear()
        self._priors.clear()
        self._weights.clear()
        self._outlines.clear()


def _weight_u8(weight: np.ndarray | None, mask: np.ndarray) -> np.ndarray:
    """A soft outline weight within ``[0, 1]`` in 255ths; with none given, the hard mask (the body's bit of the
    cabled track's flags)."""
    if weight is None:
        return np.where((np.asarray(mask, dtype=np.uint8) & 1) > 0, 255, 0).astype(np.uint8)
    return np.rint(np.clip(np.asarray(weight, dtype=np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)


def _even(n: int) -> int:
    return max(2, n + (n % 2))


class Movie:
    """``results.mp4`` (module docstring), written one frame at a time from the raw frames.

    ``box`` is the arena's bounding box ``(y0, x0, y1, x1)`` in the image, ``background`` the effective
    background the heights are measured against and ``usable`` where it holds a depth; ``fps`` the
    recording's rate; ``threads`` the encoder's.
    """

    def __init__(self, path: str | os.PathLike, box: tuple[int, int, int, int], background: np.ndarray,
                 usable: np.ndarray, fps: float, threads: int = MOVIE_THREADS):
        import matplotlib

        from moseq2_common.video import VideoWriter

        y0, x0, y1, x1 = box
        self.box = box
        self._background = np.ascontiguousarray(background[y0:y1, x0:x1], dtype=np.float32)
        self._usable = np.ascontiguousarray(usable[y0:y1, x0:x1], dtype=bool)
        h, w = y1 - y0, x1 - x0
        scale = min(1.0, MOVIE_MAX_SIDE / max(h, w))
        self.size = (_even(int(round(w * scale))), _even(int(round(h * scale))))
        self._colours = (matplotlib.colormaps["jet"](np.arange(256))[:, :3] * 255).astype(np.uint8)
        self._writer = VideoWriter(path, "h264", "yuv420p", self.size, fps if fps and math.isfinite(fps) else 30,
                                   max(1, int(threads)), options={"preset": MOVIE_PRESET})
        low, high = MOVIE_HEIGHTS_MM
        self._low, self._gain = np.float32(low), np.float32(255.0 / (high - low))
        self.n = 0

    def write(self, raw: np.ndarray, drift_mm: float) -> None:
        """Add the frame of the raw uint16 frame ``raw`` measured with floor drift ``drift_mm``."""
        import cv2

        y0, x0, y1, x1 = self.box
        depth = raw[y0:y1, x0:x1].astype(np.float32)
        heights = (self._background + np.float32(drift_mm)) - depth
        heights[(depth <= 0) | ~self._usable] = 0.0
        levels = np.clip((heights - self._low) * self._gain, 0, 255).astype(np.uint8)
        image = self._colours[levels]
        if image.shape[1] != self.size[0] or image.shape[0] != self.size[1]:
            image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        self._writer.write(np.ascontiguousarray(image), "rgb24")
        self.n += 1

    def close(self) -> None:
        """Flush the encoder and close the file."""
        self._writer.communicate()


def _plain(value):
    if isinstance(value, (np.generic,)):
        return value.item()
    return value


class ResultsFile:
    """``results.h5`` (module docstring), open for writing at ``path``.

    ``n`` frames of ``size`` pixels. The frames, masks and areas are written slab by slab (``write_frames``);
    everything else once (``write_trajectory``, ``write_metadata``).
    """

    def __init__(self, path: str | os.PathLike, n: int, size: int):
        self.path = Path(path)
        self.n = int(n)
        self.size = int(size)
        self.file = h5py.File(self.path, "w")
        chunks = (min(_H5_CHUNK, max(1, self.n)), self.size, self.size)
        self.frames = self.file.create_dataset("frames", (self.n, self.size, self.size), np.uint8,
                                               chunks=chunks, **_GZIP)
        self.frames.attrs["description"] = ("Height above the floor in whole mm, cropped around the animal and "
                                            "turned so its head points along +x (frames x rows x columns)")
        self.masks = self.file.create_dataset("frames_mask", (self.n, self.size, self.size), bool, chunks=chunks,
                                              **_GZIP)
        self.masks.attrs["description"] = "The animal's pixels in each frame: true is the animal"

    def write_frames(self, start: int, frames: np.ndarray, masks: np.ndarray) -> None:
        """Frames ``[start, start + len(frames))``: uint8 heights and bool masks."""
        stop = start + len(frames)
        self.frames[start:stop] = frames
        self.masks[start:stop] = masks

    def write_trajectory(self, scalars: dict, timestamps_ms: np.ndarray) -> None:
        """The 17 scalars, the timestamps and the flips, False on every frame."""
        for name, values in scalars.items():
            dataset = self.file.create_dataset(f"scalars/{name}", data=np.asarray(values, np.float32),
                                               **_GZIP)
            dataset.attrs["description"] = SCALAR_DESCRIPTIONS[name]
        ts = self.file.create_dataset("timestamps", data=np.asarray(timestamps_ms, np.float64), **_GZIP)
        ts.attrs["description"] = "Each frame's time"
        ts.attrs["unit"] = "milliseconds"
        flipped = self.file.create_dataset("metadata/extraction/flips", data=np.zeros(len(timestamps_ms), bool),
                                           **_GZIP)
        flipped.attrs["description"] = FLIPS_DESCRIPTION

    def write_metadata(self, *, uuid: str, fps: float, acquisition: dict, roi: np.ndarray, true_depth_mm: float,
                       frame_range: tuple[int, int], probe: dict, crop: dict, qc_frames: dict, qc_summary: dict,
                       ) -> None:
        """The session's metadata (module docstring)."""
        f = self.file
        f.create_dataset("metadata/uuid", data=uuid)
        rate = f.create_dataset(FRAME_RATE_PATH, data=float(fps))
        rate.attrs["description"] = "Frame rate in frames per second, from the timestamps' median interval"
        for key, value in acquisition.items():
            if isinstance(value, list) and value and isinstance(value[0], str):
                value = [item.encode("utf8") for item in value]
            if value is None:
                f.create_dataset(f"metadata/acquisition/{key}", dtype="f")
            elif isinstance(value, dict):
                f.create_dataset(f"metadata/acquisition/{key}", data=json.dumps(value))
            else:
                f.create_dataset(f"metadata/acquisition/{key}", data=value)
        roi_set = f.create_dataset("metadata/extraction/roi", data=np.asarray(roi, bool), **_GZIP)
        roi_set.attrs["description"] = "The arena floor in the raw frame"
        depth = f.create_dataset("metadata/extraction/true_depth", data=float(true_depth_mm))
        depth.attrs["description"] = "The arena floor's depth, in mm"
        f.create_dataset("metadata/extraction/first_frame_idx", data=[int(frame_range[0])])
        f.create_dataset("metadata/extraction/last_frame_idx", data=[int(frame_range[1])])
        group = f.create_group("metadata/extraction/probe")
        for key, value in {**probe, **crop}.items():
            group.attrs[key] = _plain(value)
        qc = f.create_group("metadata/extraction/qc")
        for key, values in qc_frames.items():
            qc.create_dataset(key, data=values, **_GZIP)
        qc.attrs["summary"] = json.dumps(qc_summary)

    def close(self) -> None:
        self.file.close()
