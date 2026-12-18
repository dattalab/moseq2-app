"""Reading a depth recording: an ``.avi``, an Azure Kinect ``.mkv``, a raw ``.dat``, or a ``.tar.gz`` holding one.

``open_recording`` reads what the recording says about itself (frame size, frame rate, length, an
Azure Kinect's calibration) without decoding a frame. ``Recording.frames`` then reads frames in
order, from any start frame, in one pass, and nothing past the last frame asked for;
``Recording.sample`` reads frames spread across the whole recording for the background: on a long
``.avi``, the keyframe nearest before each of evenly spaced points, through one open file per reading
thread (``Recording.sample``). ``frames`` takes a
``threading.Event`` that ends the pass when set: every loop that reads, decodes or passes over frames
checks it, so a reader thread stops within a frame (or one 16 MB read of a ``.tar.gz``) of being asked,
even while still on its way to the start frame.

Every frame comes back as a ``(H, W)`` uint16 array of depths in mm, in the machine's byte order.
For speed a frame is not copied out of the buffer it was read into, so it is read-only for a
``.dat``; a caller that keeps or changes a frame copies it first.

- ``.avi``: decoded by PyAV with frame threading (``threads`` decoder threads).
- ``.mkv``: the track titled ``DEPTH``. An Azure Kinect stores raw 16-bit samples, which are taken
  straight from each packet without decoding.
- ``.dat``: headerless 16-bit samples. The frame size and byte order are the ``DepthResolution``
  (``[width, height]``) and ``IsLittleEndian`` of the ``metadata.json`` beside it; without one, the
  frame size is the known camera size that divides the file into whole frames (when several do,
  the one whose rows line up best).
- ``.tar.gz``: the ``depth.dat`` inside, with the archive's ``metadata.json``. A gzip stream can only
  be read forwards, so every read is one pass from the start of the archive.

A video is checked for a copy that did not finish. Opening an ``.avi`` whose header counts its frames
walks the file's top-level RIFF chunks, and opening an ``.mkv`` reads the size of its Matroska Segment,
which the writer records when it closes the file; when either ends past the end of the file, its whole
frames are counted without decoding them, and fewer than the header states (for an ``.mkv``, a shorter
span than the header's duration) raises ``IncompleteRecordingError``. Reading an ``.avi`` raises the same
when the frames run out before the header's count, and any video raises it when its decoder fails partway
(a file cut in the middle of a frame).

A ``metadata.json`` (beside a ``.dat``, or inside a ``.tar.gz``) that is not a JSON object raises
``MetadataError`` naming the file and where the problem is (``read_metadata``).

Reaching a start frame in a video seeks to the keyframe before it and decodes forward. An ``.avi``
stamps frames at a constant rate, so a frame's time follows from its index. An ``.mkv`` stamps each
frame when it was captured and its header does not count its frames, so its frames are counted, and
each one's time kept, as they are read: ``Recording.frames`` counts each frame it reads past the
frames counted, and ``Recording.count`` (with ``Recording.container_timestamps_ms`` and
``Recording.n_frames``) reads packets without decoding them, on from the last frame counted, only as
far as a caller asks. What was counted is kept, and the count is exact once a read reaches the end
(``Recording.n_frames_known``), so an extraction that reads every frame counts the file in the same
read. ``Recording.frame_time_ms`` gives a counted frame's time. Reaching a start frame past the frames
counted counts up to it, unless ``Recording.place_interval_ms`` is set, which finds it by its time
instead (the extraction preview); a read that starts at a frame found by its time counts nothing. A
recording is read by one thread at a time.
"""

from __future__ import annotations

import json
import os
import struct
import tarfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np

from moseq2_common.records import InputError

__all__ = ["KNOWN_SIZES", "IncompleteRecordingError", "MetadataError", "Recording", "RecordingError",
           "open_recording", "read_metadata"]

#: The depth image sizes of the cameras MoSeq2 knows, ``(width, height)``.
KNOWN_SIZES = ((512, 424), (640, 576), (640, 480), (320, 288), (1024, 1024))
#: Frames read from a ``.dat`` at a time.
_DAT_BATCH = 16
#: Members of a ``.tar.gz`` kept in memory as they pass, for the timestamps and metadata.
TEXT_MEMBERS = ("depth_ts.txt", "timestamps.csv", "metadata.json")
#: Fewer sampled frames than this, out of the number asked for, and sampling reads the recording in order.
_MIN_SEEK_SAMPLES = 10
#: Frames at indices spread over no more than this many frames apiece are read in order rather than sought.
_DENSE_SAMPLES = 3
_SAMPLE_SEED = 31


class RecordingError(InputError):
    """A depth recording that cannot be read."""


class IncompleteRecordingError(RecordingError):
    """A recording that holds fewer frames than its header states, or whose decoder fails partway."""


class MetadataError(RecordingError):
    """A recording's ``metadata.json`` that is not a JSON object."""


#: What to do about a recording that is incomplete or damaged.
COPY_AGAIN = ("copy the recording again from the acquisition computer or wherever it is kept, check that the "
              "copy finished, and extract it again.")


def _incomplete(path, decoded: int, stated: int | None, error: Exception | None = None) -> IncompleteRecordingError:
    """``IncompleteRecordingError`` for ``path``, which holds ``decoded`` frames where its header states ``stated``
    (None when it states none), or whose decoder failed with ``error`` after ``decoded`` frames."""
    if error is not None:
        said = f"; its header says it holds {stated:,}" if stated else ""
        return IncompleteRecordingError(
            f"{path} could not be decoded past frame {decoded:,} ({error}){said}. The file is incomplete or damaged, "
            "most often because a copy did not finish.", fix=COPY_AGAIN)
    return IncompleteRecordingError(
        f"{path} ends after {decoded:,} frames, and its header says it holds {stated:,}. The file is incomplete, most "
        "often because a copy did not finish.", fix=COPY_AGAIN)


@dataclass
class Recording:
    """An open depth recording; see the module docstring.

    ``kind`` is ``"avi"``, ``"mkv"``, ``"dat"`` or ``"tar"``. ``fps`` is the rate the video
    declares (None for a ``.dat``), ``duration_s`` its length in seconds when the container records
    one, and ``n_frames_hint`` its frame count from the header or the duration, or exact for a
    ``.dat`` and an ``.avi`` whose header counts its frames (``exact_count``). ``calibration`` is the
    Azure Kinect calibration file stored in an ``.mkv`` and
    ``depth_mode`` its ``K4A_DEPTH_MODE``. ``time_base`` is a video's time base in seconds.
    ``text_files`` holds the small files of a ``.tar.gz`` (``TEXT_MEMBERS``) by name.

    A video whose header does not count its frames (every ``.mkv``) is counted from the start as far as
    a caller asks or a read goes: each frame's presentation time, in the stream's time base, joins the
    frames counted, which are kept, and reaching the end makes the count exact. ``place_interval_ms``,
    when set, finds a start frame past the frames counted by its time instead of counting up to it, and
    the count then stays as it is: frame ``k`` is the first frame at or after the last frame counted,
    frame ``last``, plus ``k - last`` intervals of that many ms (the first frame plus ``k`` of them when
    none is counted). That is frame ``k`` when the camera dropped no frame between, and a frame earlier
    for each frame it dropped; the extraction preview reads this way, where reading up to the frame
    would cost more than the frames it shows.
    """

    path: Path
    kind: str
    width: int
    height: int
    fps: float | None = None
    duration_s: float | None = None
    n_frames_hint: int | None = None
    exact_count: bool = False
    calibration: bytes | None = None
    depth_mode: str = ""
    stream_index: int = 0
    time_base: float | None = None
    dtype: str = "<u2"
    member: str = "depth.dat"
    text_files: dict = field(default_factory=dict)
    place_interval_ms: float | None = None
    _counted: list = field(default_factory=list, init=False, repr=False, compare=False)
    _counted_all: bool = field(default=False, init=False, repr=False, compare=False)

    @property
    def n_frames(self) -> int:
        """The exact number of frames: from the size of a ``.dat``, the header of an ``.avi``, or by counting
        every frame of an ``.mkv``, which reads through the file once, past what is counted already."""
        return self.count()

    @property
    def n_frames_known(self) -> int | None:
        """The exact number of frames when it is known without reading further, else None: a ``.mkv`` is
        known once a read has counted its frames to the end."""
        if self.exact_count:
            return int(self.n_frames_hint)
        return len(self._counted) if self._counted_all else None

    def count(self, stop: int | None = None) -> int:
        """The frames from the first, counted as far as ``stop`` (to the end when None): ``stop`` when the recording
        holds that many, else every frame it holds, and then the count is exact (``n_frames_known``). A recording
        whose size or header gives its count reads nothing; an ``.mkv`` reads its packets without decoding them, on
        from the last frame counted."""
        if self.exact_count:
            total = int(self.n_frames_hint)
            return total if stop is None else min(total, int(stop))
        self._count_to(stop)
        return len(self._counted) if stop is None else min(len(self._counted), int(stop))

    def frame_time_ms(self, index: int) -> float:
        """Frame ``index``'s presentation time in ms, from the frames counted: the same value
        ``container_timestamps_ms`` gives for it. The frame must be counted already (``count``, or a read that has
        passed it)."""
        return float(self._counted[index]) * self._time_base() * 1000.0

    def _count_to(self, stop: int | None) -> None:
        """Count the video's frames until ``stop`` are counted or the file ends (None: to the end), reading its
        packets without decoding them, on from the last frame counted (from the start when the seek to it misses)."""
        if self._counted_all or (stop is not None and len(self._counted) >= stop):
            return
        if self._counted and self._count_on(stop):
            return
        self._counted.clear()
        self._count_on(stop)

    def _count_on(self, stop: int | None) -> bool:
        """``_count_to`` from the last frame counted, found by a seek to its time: False, counting nothing, when the
        seek lands past it."""
        counted = self._counted
        skip, last = 0, None
        if counted:
            last = counted[-1]
            for pts in reversed(counted):  # the frames counted at the last time, to pass over again
                if pts != last:
                    break
                skip += 1
        reached_end = True
        with _open(self.path) as container:
            stream = container.streams[self.stream_index]
            if last is not None:
                container.seek(last, stream=stream, backward=True, any_frame=False)
            for packet in container.demux(stream):
                if packet.pts is None or not packet.size:
                    continue
                pts = int(packet.pts)
                if skip:
                    if pts < last:
                        continue
                    if pts > last:
                        return False
                    skip -= 1
                    continue
                counted.append(pts)
                if stop is not None and len(counted) >= stop:
                    reached_end = False
                    break
        self._counted_all = reached_end
        return True

    def _counting(self, start: int) -> bool:
        """Whether a read from frame ``start`` counts the frames it reads past the frames counted: a video counted
        by reading, read from a frame whose index is exact (not one found by its time, ``place_interval_ms``)."""
        return not self.exact_count and (start == 0 or start < len(self._counted) or not self._placing())

    def _count_read(self, index: int, pts) -> bool:
        """Count frame ``index``, read with presentation time ``pts``, when it is the next frame to count. False when
        the frame carries no time, which ends counting for the read."""
        if pts is None:
            return False
        if index == len(self._counted) and not self._counted_all:
            self._counted.append(int(pts))
        return True

    def _read_to_end(self, index: int) -> None:
        """A counting read reached the end of the file at frame ``index``: the count is exact when it holds every
        frame before it."""
        if index == len(self._counted):
            self._counted_all = True

    def _time_base(self) -> float:
        if self.time_base is not None:
            return float(self.time_base)
        with _open(self.path) as container:
            return float(container.streams[self.stream_index].time_base)

    def _placing(self) -> bool:
        """Frames past those counted are found by their time (class docstring), and the count stays as it is."""
        return self.place_interval_ms is not None and not self._counted_all

    def _placed_pts(self, stream, start: int) -> int:
        """The time, in ``stream``'s time base, at or after which frame ``start`` is found by its time."""
        step = float(self.place_interval_ms) / 1000.0 / float(stream.time_base)
        if self._counted:
            return int(self._counted[-1]) + int(round((start - len(self._counted) + 1) * step))
        return int(stream.start_time or 0) + int(round(start * step))

    def container_timestamps_ms(self, start: int = 0, stop: int | None = None) -> np.ndarray | None:
        """The presentation time of frames ``[start, stop)`` (to the end when ``stop`` is None) from the video
        container, in ms, read only as far as ``stop``: the same frames ``frames(start, stop)`` reads, so fewer
        than asked for past the end. None for a ``.dat`` or ``.tar.gz``."""
        if self.kind in ("dat", "tar"):
            return None
        start = max(0, int(start))
        if stop is not None and stop <= start:
            return np.zeros(0, dtype=np.float64)
        if self._placing() and (stop is None or stop > len(self._counted)):
            with _open(self.path) as container:
                stream = container.streams[self.stream_index]
                first_pts = self._counted[start] if start < len(self._counted) else self._placed_pts(stream, start)
                container.seek(first_pts, stream=stream, backward=True, any_frame=False)
                found = []
                for packet in container.demux(stream):
                    if packet.pts is None or not packet.size or packet.pts < first_pts:
                        continue
                    found.append(int(packet.pts))
                    if stop is not None and len(found) >= stop - start:
                        break
                time_base = float(stream.time_base)
        else:
            self._count_to(stop)
            found = self._counted[start:stop]
            time_base = self._time_base()
        return np.asarray(found, dtype=np.float64) * time_base * 1000.0

    def frames(self, start: int = 0, stop: int | None = None, threads: int = 2, *,
               stop_event: threading.Event | None = None) -> Iterator[tuple[int, np.ndarray]]:
        """``(index, frame)`` for frames ``start`` up to ``stop`` (the end when None), in order. The frames
        end early, without an error, once ``stop_event`` is set."""
        start = max(0, int(start))
        if stop is not None and stop <= start:
            return iter(())
        if self.kind == "dat":
            return self._dat_frames(start, stop, stop_event)
        if self.kind == "tar":
            return self._tar_frames(start, stop, stop_event)
        return self._video_frames(start, stop, threads, stop_event)

    def _frame_bytes(self) -> int:
        return self.width * self.height * 2

    def _from_buffer(self, buffer, n: int) -> np.ndarray:
        frames = np.frombuffer(buffer, dtype=self.dtype, count=n * self.width * self.height)
        frames = frames.reshape(n, self.height, self.width)
        return frames if frames.dtype == np.uint16 else frames.astype(np.uint16)

    def _read_batches(self, f, start: int, stop: int | None, stop_event=None) -> Iterator[tuple[int, np.ndarray]]:
        frame_bytes = self._frame_bytes()
        index = start
        while (stop is None or index < stop) and not _stopped(stop_event):
            want = _DAT_BATCH if stop is None else min(_DAT_BATCH, stop - index)
            buffer = f.read(want * frame_bytes)
            n = len(buffer) // frame_bytes
            if n == 0:
                return
            batch = self._from_buffer(buffer, n)
            for j in range(n):
                if _stopped(stop_event):
                    return
                yield index, batch[j]
                index += 1
            if n < want:
                return

    def _dat_frames(self, start, stop, stop_event=None):
        with open(self.path, "rb") as f:
            f.seek(start * self._frame_bytes())
            yield from self._read_batches(f, start, stop, stop_event)

    def _tar_frames(self, start, stop, stop_event=None):
        with tarfile.open(self.path, "r|gz") as tar:
            for member in tar:
                if _stopped(stop_event):
                    return
                if member.name == self.member:
                    f = tar.extractfile(member)
                    _skip(f, start * self._frame_bytes(), stop_event)
                    yield from self._read_batches(f, start, stop, stop_event)
                    return

    def _video_frames(self, start, stop, threads, stop_event=None):
        with _open(self.path) as container:
            stream = container.streams[self.stream_index]
            counting = self._counting(start)
            first_pts = None
            if start > 0:
                first_pts = self._start_pts(stream, start)
                if first_pts is None:
                    return
                container.seek(first_pts, stream=stream, backward=True, any_frame=False)
            codec = stream.codec_context
            if codec.name == "rawvideo" and codec.pix_fmt in ("gray16be", "gray16le"):
                yield from self._raw_packets(container, stream, start, stop, first_pts, stop_event, counting)
                return
            codec.thread_type = "AUTO"
            codec.thread_count = max(1, int(threads))
            index = start
            decoded = container.decode(stream)
            while True:
                try:
                    frame = next(decoded)
                except StopIteration:
                    break
                except av.FFmpegError as error:
                    raise _incomplete(self.path, index, self._stated(), error) from error
                if _stopped(stop_event):
                    return
                if first_pts is not None and frame.pts is not None and frame.pts < first_pts:
                    continue
                if stop is not None and index >= stop:
                    return
                if counting:
                    counting = self._count_read(index, frame.pts)
                yield index, _as_depth(frame.to_ndarray())
                index += 1
                if stop is not None and index >= stop:  # read nothing past the last frame asked for
                    return
            if counting:
                self._read_to_end(index)
            self._check_ended(index, stop)

    def _stated(self) -> int | None:
        """The frame count the header states, or None when it states none."""
        return int(self.n_frames_hint) if self.exact_count else None

    def _check_ended(self, index: int, stop: int | None) -> None:
        """Raise ``IncompleteRecordingError`` when a read meant to reach frame ``stop`` (the header's count when
        None) of a recording whose header counts its frames ended at frame ``index``. The frames the file holds
        are counted then, since a read that started past them ends at its start."""
        stated = self._stated()
        if stated is None:
            return
        expected = stated if stop is None else min(int(stop), stated)
        if index < expected:
            with _open(self.path) as container:
                held, _ = _held(container, container.streams[self.stream_index])
            raise _incomplete(self.path, min(held, index), stated)

    def _start_pts(self, stream, start: int) -> int | None:
        """The presentation time of frame ``start``, or None past the end. An ``.avi`` stamps its frames at
        a constant rate, one frame duration apart, so the time follows from the index; an ``.mkv`` stamps
        each frame when it was captured, so frame ``start``'s time is the one counted for it, counting up to
        it the first time, or with ``place_interval_ms`` past the frames counted, the time it is found at or
        after (class docstring)."""
        if self.kind == "avi" and stream.base_rate:
            if self.exact_count and start >= self.n_frames_hint:
                return None
            step = 1.0 / (float(stream.base_rate) * float(stream.time_base))
            return int(stream.start_time or 0) + int(round(start * step))
        if start < len(self._counted):
            return self._counted[start]
        if self._placing():
            return self._placed_pts(stream, start)
        self._count_to(start + 1)
        return self._counted[start] if start < len(self._counted) else None

    def _raw_packets(self, container, stream, start, stop, first_pts, stop_event=None, counting=False):
        dtype = ">u2" if stream.codec_context.pix_fmt == "gray16be" else "<u2"
        expected = self._frame_bytes()
        index = start
        for packet in container.demux(stream):
            if _stopped(stop_event):
                return
            if packet.dts is None:
                continue
            if first_pts is not None and packet.pts is not None and packet.pts < first_pts:
                continue
            if stop is not None and index >= stop:
                return
            if packet.size == expected:
                if counting:
                    counting = self._count_read(index, packet.pts)
                frame = np.frombuffer(packet, dtype=dtype).reshape(self.height, self.width)
                yield index, frame if frame.dtype == np.uint16 else frame.astype(np.uint16)
                index += 1
            else:
                try:
                    frames = packet.decode()
                except av.FFmpegError as error:
                    raise _incomplete(self.path, index, self._stated(), error) from error
                for decoded in frames:
                    if (stop is not None and index >= stop) or _stopped(stop_event):
                        return
                    if counting:
                        counting = self._count_read(index, decoded.pts)
                    yield index, _as_depth(decoded.to_ndarray())
                    index += 1
            if stop is not None and index >= stop:  # read nothing past the last frame asked for
                return
        if counting:
            self._read_to_end(index)
        self._check_ended(index, stop)

    def sample(self, n: int = 200, *, threads: int = 1, advance=None) -> tuple[np.ndarray, np.ndarray]:
        """``(indices, frames)``: up to ``n`` frames spread evenly across the recording, as a ``(K, H, W)``
        uint16 array, with each one's frame index. ``advance``, when given, is called once for each frame read
        (from the reading threads, one call at a time); ``threads`` is how many threads read a long video's
        frames, each through one open file of its own.

        A ``.dat``, a ``.tar.gz``, and a video the indices cover densely, give the frames at ``min(n, count)``
        evenly spaced indices from the first frame to the last, each read exactly as ``frames`` reads it, so the
        same frames in another of these containers sample the same.

        An ``.avi`` whose header counts its frames (``exact_count``) and is long against ``n`` gives, for each
        of the ``n`` evenly spaced indices, the keyframe at or before it, decoded from its own packet only: with
        a keyframe every 12 frames, at most 11 frames (0.4 s at 30 frames a second) from the index. Where two
        indices would give the same keyframe (a video whose keyframes are far apart), it gives the frames at
        the evenly spaced indices themselves instead, each reached by seeking to the keyframe before it and
        decoding forward.

        A video whose header does not count its frames (every ``.mkv``) would have to be read to its end to
        count them, so it seeks to evenly spaced times over its first 99% instead and keeps the first
        keyframe at or after each; a time that lands on a keyframe already kept adds nothing, and a
        keyframe's index comes from its time and the declared rate. When the video is too short for that, or
        seeking finds fewer than 10 frames, it is read in order, keeping every ``total // n``-th frame (a
        seeded reservoir when the length was unknown).
        """
        n = max(1, int(n))
        step = _Stepper(advance)
        if self.exact_count:
            total = int(self.n_frames_hint)
            indices = np.unique(np.linspace(0, max(0, total - 1), min(n, total), dtype=np.int64))
            if self._sparse(indices):
                found = self._keyframe_samples(indices, threads, step)
                if found is not None:
                    return found
                step.reset()
                return indices, self._exact_samples(indices, threads, step)
            return indices, self._read_indices(indices, step)
        indices, frames = self._seek_samples(n, step)
        if len(frames) < min(_MIN_SEEK_SAMPLES, n):
            step.reset()
            indices, frames = self._stream_samples(n)
            step(len(frames))
        return np.asarray(indices, dtype=np.int64), np.stack(frames)

    def _sparse(self, indices: np.ndarray) -> bool:
        """Whether ``indices`` are read by seeking to each rather than in one pass (``_read_indices``)."""
        stop = int(indices[-1]) + 1 if len(indices) else 0
        return self.kind not in ("dat", "tar") and stop > _DENSE_SAMPLES * len(indices)

    def _read_indices(self, indices: np.ndarray, step=None) -> np.ndarray:
        """The frames at ``indices`` (ascending), each as ``frames`` reads it: a ``.dat`` by its offset, a
        ``.tar.gz`` (which can only be read forwards) or a video the indices cover densely in one pass in
        order, and a video sparsely by seeking to each (``_exact_samples``). ``step`` (a ``_Stepper``) is called
        once for each frame kept."""
        step = step or _Stepper(None)
        out = np.empty((len(indices), self.height, self.width), dtype=np.uint16)
        frame_bytes = self._frame_bytes()
        if self.kind == "dat":
            with open(self.path, "rb") as f:
                for k, i in enumerate(indices):
                    f.seek(int(i) * frame_bytes)
                    out[k] = self._from_buffer(f.read(frame_bytes), 1)[0]
                    step(1)
            return out
        if not self._sparse(indices):
            stop = int(indices[-1]) + 1 if len(indices) else 0
            wanted = {int(i): k for k, i in enumerate(indices)}
            for i, frame in self.frames(0, stop):
                if i in wanted:
                    out[wanted[i]] = frame
                    step(1)
            return out
        return self._exact_samples(indices, 1, step)

    def _pts_step(self, stream) -> tuple[int, float]:
        """An ``.avi`` stream's first time and its frame duration, in its time base."""
        return int(stream.start_time or 0), 1.0 / (float(stream.base_rate) * float(stream.time_base))

    def _in_parts(self, indices: np.ndarray, threads: int, read) -> list:
        """``read(part)`` over ``indices`` split into up to ``threads`` runs in order, each on a thread of its own;
        the parts' results in order."""
        parts = [part for part in np.array_split(np.asarray(indices), max(1, min(int(threads), len(indices))))
                 if len(part)]
        if len(parts) == 1:
            return [read(parts[0])]
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(parts), thread_name_prefix="moseq2-sample") as pool:
            return list(pool.map(read, parts))

    def _keyframe_samples(self, indices: np.ndarray, threads: int, step) -> tuple[np.ndarray, np.ndarray] | None:
        """The keyframe at or before each of ``indices`` (``sample``), each decoded from its own packet; None when
        two of them are the same keyframe, or a keyframe is missing."""

        def read(part):
            found = []
            with _open(self.path) as container:
                stream = container.streams[self.stream_index]
                start, frame_step = self._pts_step(stream)
                for i in part:
                    try:
                        container.seek(start + int(round(int(i) * frame_step)), stream=stream, backward=True,
                                       any_frame=False)
                    except (av.FFmpegError, OSError):
                        return None
                    got = None
                    for packet in container.demux(stream):
                        try:
                            decoded = packet.decode()
                        except av.FFmpegError:
                            return None
                        if decoded:
                            got = decoded[0]
                            break
                    if got is None or got.pts is None:
                        return None
                    found.append((int(got.pts), int(round((int(got.pts) - start) / frame_step)),
                                  np.array(_as_depth(got.to_ndarray()), dtype=np.uint16)))
                    step(1)
            return found

        parts = self._in_parts(indices, threads, read)
        if any(part is None for part in parts):
            return None
        found = [item for part in parts for item in part]
        if len({pts for pts, _, _ in found}) < len(indices):
            return None
        return (np.asarray([index for _, index, _ in found], dtype=np.int64),
                np.stack([frame for _, _, frame in found]))

    def _exact_samples(self, indices: np.ndarray, threads: int, step) -> np.ndarray:
        """The frames at ``indices``, each reached by seeking to the keyframe before it and decoding forward, as
        ``frames(i, i + 1)`` reads it, through one open file per thread."""

        def read(part):
            out = []
            with _open(self.path) as container:
                stream = container.streams[self.stream_index]
                stream.codec_context.thread_count = 1
                start, frame_step = self._pts_step(stream)
                for i in part:
                    pts = start + int(round(int(i) * frame_step))
                    container.seek(pts, stream=stream, backward=True, any_frame=False)
                    got = None
                    try:
                        for frame in container.decode(stream):
                            if frame.pts is not None and frame.pts < pts:
                                continue
                            got = frame
                            break
                    except av.FFmpegError as error:
                        raise _incomplete(self.path, int(i), self._stated(), error) from error
                    if got is None:
                        raise _incomplete(self.path, int(i), self._stated())
                    out.append(np.array(_as_depth(got.to_ndarray()), dtype=np.uint16))
                    step(1)
            return out

        return np.stack([frame for part in self._in_parts(indices, threads, read) for frame in part])

    def _seek_samples(self, n: int, step=None) -> tuple[list, list]:
        step = step or _Stepper(None)
        frames, indices = [], []
        fps = self.fps if self.fps and self.fps > 0 else 30.0
        duration = self.duration_s
        if duration is None and self.n_frames_hint is not None:
            duration = self.n_frames_hint / fps
        if duration is None or duration <= 1.0 or (self.n_frames_hint is not None and self.n_frames_hint <= n * 3):
            return indices, frames
        with _open(self.path) as container:
            stream = container.streams[self.stream_index]
            time_base = float(stream.time_base)
            start_pts = int(stream.start_time) if stream.start_time is not None else 0
            start_s = start_pts * time_base
            seen = set()
            for t in np.linspace(0.0, max(0.0, duration * 0.99), n):
                try:
                    container.seek(start_pts + int(round(t / time_base)), stream=stream, backward=True,
                                   any_frame=False)
                except (av.FFmpegError, OSError):
                    continue
                found = _first_keyframe(container, stream)
                if found is None or found[0] in seen:
                    continue
                pts, frame = found
                seen.add(pts)
                indices.append(max(0, int(round((pts * time_base - start_s) * fps))))
                frames.append(frame)
                step(1)
        return indices, frames

    def _stream_samples(self, n: int) -> tuple[list, list]:
        total = self.n_frames_hint
        stride = max(1, int(total // max(n, 1))) if (total and total > n) else 1
        rng = np.random.default_rng(_SAMPLE_SEED)
        indices, frames, seen = [], [], 0
        for i, frame in self.frames():
            if i % stride:
                continue
            if len(frames) < n:
                indices.append(i)
                frames.append(np.array(frame, dtype=np.uint16))
            else:
                j = int(rng.integers(0, seen + 1))
                if j < n:
                    indices[j] = i
                    frames[j] = np.array(frame, dtype=np.uint16)
            seen += 1
        if not frames:
            raise RecordingError(f"{self.path} holds no frames that could be read.",
                                 fix="check that the file finished copying and is the recording's depth file.")
        order = np.argsort(indices)
        return [indices[k] for k in order], [frames[k] for k in order]


class _Stepper:
    """``advance`` called for each frame a sample reads, one call at a time whichever thread reads it; ``reset``
    takes back what was counted, for a sample read again another way."""

    def __init__(self, advance):
        self._advance = advance
        self._lock = threading.Lock()
        self._done = 0

    def __call__(self, n: int = 1) -> None:
        if self._advance is None or n <= 0:
            return
        with self._lock:
            self._done += n
            self._advance(n)

    def reset(self) -> None:
        with self._lock:
            if self._advance is not None and self._done:
                self._advance(-self._done)
            self._done = 0


def _stopped(stop_event: threading.Event | None) -> bool:
    return stop_event is not None and stop_event.is_set()


def _skip(f, n_bytes: int, stop_event: threading.Event | None = None) -> None:
    while n_bytes > 0 and not _stopped(stop_event):
        got = len(f.read(min(n_bytes, 1 << 24)))
        if got == 0:
            return
        n_bytes -= got


def _as_depth(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3:
        array = array[..., 0]
    return array if array.dtype == np.uint16 else array.astype(np.uint16)


def _first_keyframe(container, stream):
    """``(pts, frame)`` of the first keyframe decoded after a seek, or None at the end."""
    for packet in container.demux(stream):
        for frame in packet.decode():
            if frame.key_frame:
                pts = int(frame.pts) if frame.pts is not None else -1
                return pts, np.array(_as_depth(frame.to_ndarray()), dtype=np.uint16)
    return None


def _open(path):
    try:
        return av.open(str(path))
    except (OSError, av.FFmpegError) as error:
        raise RecordingError(
            f"{path} could not be opened as a video ({error}).",
            fix="check that the file finished copying and plays in a video player such as VLC. If it is damaged, "
                "copy it again from where it was recorded.") from error


def _is_16_bit(stream) -> bool:
    fmt = stream.codec_context.format
    return fmt is None or "16" in fmt.name


def _depth_stream(container, path):
    """The depth track: titled ``DEPTH`` (or an Azure Kinect depth track), else the first 16-bit one."""
    streams = list(container.streams.video)
    for stream in streams:
        if (stream.metadata.get("title") or "").upper() == "DEPTH" or "K4A_DEPTH_TRACK" in stream.metadata:
            return stream
    for stream in streams:
        if _is_16_bit(stream):
            return stream
    found = ", ".join(f"{s.metadata.get('title') or 'untitled'} ({s.codec_context.pix_fmt})" for s in streams)
    raise RecordingError(f"{path} holds no 16-bit depth video: its video tracks are {found or 'none'}.",
                         fix="point the extraction at the recording's depth file rather than an infrared or "
                             "color video.")


def _calibration(container) -> bytes | None:
    for stream in container.streams:
        if stream.type != "attachment":
            continue
        name = stream.metadata.get("filename", "") or getattr(stream, "name", "") or ""
        if "calibration" in name.lower() and getattr(stream, "data", None):
            return bytes(stream.data)
    return None


def _riff_cut_short(path: Path) -> bool:
    """Whether the top-level RIFF chunks of the ``.avi`` at ``path`` end past the end of the file: its header was
    written for more than the file holds."""
    size = os.path.getsize(path)
    offset = 0
    with open(path, "rb") as f:
        while offset + 12 <= size:
            f.seek(offset)
            tag, length = struct.unpack("<4sI", f.read(8))
            if tag != b"RIFF":
                return False
            offset += 8 + length + (length & 1)
    return offset > size


def _ebml_number(f, *, keep_marker: bool) -> tuple[int | None, int]:
    """One EBML variable-length number read from ``f``: ``(value, bytes read)``. An element ID keeps its length
    marker (``keep_marker``); a size drops it, and a size of all ones (unknown) is None."""
    first = f.read(1)
    if not first:
        return None, 0
    length = 1
    while length <= 8 and not first[0] & (0x80 >> (length - 1)):
        length += 1
    if length > 8:
        return None, 1
    value = first[0] if keep_marker else first[0] & ((0x80 >> (length - 1)) - 1)
    for byte in f.read(length - 1):
        value = (value << 8) | byte
    if not keep_marker and value == (1 << (7 * length)) - 1:
        return None, length
    return value, length


#: The EBML IDs of a Matroska file's header and of its Segment, which holds everything else.
_EBML_HEADER, _MATROSKA_SEGMENT = 0x1A45DFA3, 0x18538067


def _matroska_cut_short(path: Path) -> bool:
    """Whether the Segment of the ``.mkv`` at ``path`` ends past the end of the file: the size its writer recorded
    when it closed the file is more than the file holds. A Segment of unknown size (a writer that never closed
    the file) is taken as complete."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        element, n_id = _ebml_number(f, keep_marker=True)
        length, n_length = _ebml_number(f, keep_marker=False)
        if element != _EBML_HEADER or length is None:
            return False
        f.seek(n_id + n_length + length)
        element, n_id = _ebml_number(f, keep_marker=True)
        length, n_length = _ebml_number(f, keep_marker=False)
        if element != _MATROSKA_SEGMENT or length is None:
            return False
        return f.tell() + length > size


def _held(container, stream) -> tuple[int, float]:
    """The whole frames ``stream`` holds, counted from its packets without decoding them (a packet the file
    ends inside is not one), and the seconds from the first frame's time to the end of the last one's."""
    held, first, last = 0, None, None
    for packet in container.demux(stream):
        if not packet.size or packet.is_corrupt:
            continue
        held += 1
        if packet.pts is not None:
            first = packet.pts if first is None else first
            last = packet.pts
    rate = float(stream.average_rate) if stream.average_rate else 30.0
    span = float((last - first) * stream.time_base) + 1.0 / rate if first is not None else 0.0
    return held, span


def _open_video(path: Path, kind: str) -> Recording:
    with _open(path) as container:
        stream = _depth_stream(container, path)
        fps = float(stream.average_rate) if stream.average_rate else None
        duration = float(container.duration) / av.time_base if container.duration else None
        exact = kind == "avi" and bool(stream.frames and stream.frames > 0)
        hint = int(stream.frames) if exact else None
        if exact and _riff_cut_short(path):
            held, _ = _held(container, stream)
            if held < hint:
                raise _incomplete(path, held, hint)
        if kind == "mkv" and duration and _matroska_cut_short(path):
            held, span = _held(container, stream)
            if span < duration - 0.5 / (fps or 30.0):
                raise IncompleteRecordingError(
                    f"{path} ends after {held:,} frames, {span:,.1f} s into the recording, and its header says the "
                    f"recording lasts {duration:,.1f} s. The file is incomplete, most often because a copy did not "
                    "finish.", fix=COPY_AGAIN)
        if hint is None and duration:
            hint = max(1, int(round(duration * (fps or 30.0))))
        return Recording(path=path, kind=kind, width=int(stream.codec_context.width),
                         height=int(stream.codec_context.height), fps=fps, duration_s=duration, n_frames_hint=hint,
                         exact_count=exact,
                         calibration=_calibration(container) if kind == "mkv" else None,
                         depth_mode=stream.metadata.get("K4A_DEPTH_MODE", ""), stream_index=stream.index,
                         time_base=float(stream.time_base) if stream.time_base else None)


#: What a JSON value other than an object is, as ``MetadataError`` names it.
_JSON_KINDS = {list: "a list", str: "a string", int: "a number", float: "a number", bool: "true or false",
               type(None): "null"}


def read_metadata(text: bytes | str | None, source: str | os.PathLike, *, in_archive: bool = False) -> dict:
    """The acquisition's ``metadata.json`` from its ``text`` (``{}`` for None). Raises ``MetadataError`` naming
    ``source`` (the file, as a message names it; ``in_archive`` when it is inside a ``.tar.gz``) when the text is
    not a JSON object."""
    if text is None:
        return {}
    fix = ("unpack the archive, correct its metadata.json (a comma after the last value or a missing quote is the "
           "usual cause) and extract the unpacked depth.dat instead." if in_archive else
           "correct the file (a comma after the last value or a missing quote is the usual cause), or move it out of "
           "the recording's folder, then extract the recording again.")
    try:
        found = json.loads(text)
    except UnicodeDecodeError as error:
        raise MetadataError(f"{source} could not be read: it is not text ({error}).", fix=fix) from None
    except json.JSONDecodeError as error:
        raise MetadataError(f"{source} could not be read as JSON: {error.msg} at line {error.lineno}, column "
                            f"{error.colno}.", fix=fix) from None
    if not isinstance(found, dict):
        raise MetadataError(f"{source} could not be read: it holds {_JSON_KINDS.get(type(found), 'a value')} "
                            "where the acquisition's metadata, an object between braces, was expected.", fix=fix)
    return found


def _frame_size(path, size_bytes, metadata, first_bytes, dtype, frame_size):
    """``(width, height, source)`` of a raw recording's frames; see the module docstring."""
    if frame_size is not None:
        return int(frame_size[0]), int(frame_size[1]), "the camera's settings"
    resolution = metadata.get("DepthResolution")
    if isinstance(resolution, list) and len(resolution) == 2:
        return int(resolution[0]), int(resolution[1]), "its metadata.json"
    dividing = [(w, h) for w, h in KNOWN_SIZES if size_bytes % (w * h * 2) == 0]
    if not dividing:
        sizes = ", ".join(f"{w}x{h}" for w, h in KNOWN_SIZES)
        raise RecordingError(
            f"The frame size of {path} cannot be told: there is no metadata.json naming its DepthResolution, and "
            f"its size, {size_bytes:,} bytes, is a whole number of frames of none of the camera sizes MoSeq2 knows "
            f"({sizes}).",
            fix="put the recording's metadata.json back beside it, as the acquisition software wrote it.")
    if len(dividing) == 1:
        return *dividing[0], "its size"
    # Of the sizes that divide the file, the one whose rows line up: the true stride gives the smallest
    # mean step between one row and the next.
    best = min(dividing, key=lambda wh: float(np.mean(np.abs(np.diff(
        np.frombuffer(first_bytes[: wh[0] * wh[1] * 2], dtype=dtype).reshape(wh[1], wh[0]).astype(np.int32),
        axis=0)))))
    return *best, "its size"


def _raw(path, kind, size_bytes, metadata, first_bytes, frame_size, member="depth.dat", text_files=None):
    dtype = ">u2" if metadata.get("IsLittleEndian") is False else "<u2"
    width, height, source = _frame_size(path, size_bytes, metadata, first_bytes, dtype, frame_size)
    frame_bytes = width * height * 2
    if size_bytes == 0 or size_bytes % frame_bytes:
        raise RecordingError(
            f"{path} is {size_bytes:,} bytes, which is not a whole number of {width}x{height} frames of "
            f"{frame_bytes:,} bytes each (the frame size {source} gives).",
            fix="check the DepthResolution in the recording's metadata.json. If the file was cut short while copying, "
                "copy it again from where it was recorded.")
    return Recording(path=path, kind=kind, width=width, height=height, n_frames_hint=size_bytes // frame_bytes,
                     exact_count=True, dtype=dtype, member=member, text_files=text_files or {})


def _open_dat(path: Path, frame_size) -> Recording:
    beside = path.parent / "metadata.json"
    metadata = read_metadata(beside.read_bytes(), beside) if beside.is_file() else {}
    size_bytes = os.path.getsize(path)
    with open(path, "rb") as f:
        first = f.read(max(w * h * 2 for w, h in KNOWN_SIZES))
    return _raw(path, "dat", size_bytes, metadata, first, frame_size)


def _open_tar(path: Path, frame_size) -> Recording:
    texts, depth, first = {}, None, b""
    try:
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                name = os.path.basename(member.name)
                if name in TEXT_MEMBERS and member.isfile() and name not in texts:
                    texts[name] = tar.extractfile(member).read()
                elif name == "depth.dat" and depth is None:
                    depth = member
                    first = tar.extractfile(member).read(max(w * h * 2 for w, h in KNOWN_SIZES))
    except (tarfile.TarError, OSError, EOFError) as error:
        raise RecordingError(f"{path} could not be read as a .tar.gz archive ({error}).",
                             fix="check that the file finished copying. If it is damaged, copy it again from where "
                                 "it was recorded.") from error
    if depth is None:
        raise RecordingError(f"{path} holds no depth.dat.",
                             fix="check that the archive is the recording's own, holding the depth.dat the "
                                 "acquisition software wrote.")
    metadata = read_metadata(texts.get("metadata.json"), f"The metadata.json inside {path}", in_archive=True)
    return _raw(path, "tar", depth.size, metadata, first, frame_size, member=depth.name, text_files=texts)


def open_recording(path, frame_size: tuple[int, int] | None = None) -> Recording:
    """Open the depth recording at ``path``; see the module docstring.

    ``frame_size`` (``(width, height)``) sets the frame size of a ``.dat`` or ``.tar.gz`` whose
    ``metadata.json`` does not. Raises ``RecordingError`` for a file that is missing, of a kind that
    cannot be read, damaged, or of a size that holds no whole number of frames.
    """
    path = Path(path)
    name = path.name.lower()
    if not path.is_file():
        raise RecordingError(f"The recording {path} does not exist.",
                             fix="check the path, and that the drive holding the recording is connected.")
    if name.endswith((".tar.gz", ".tgz")):
        return _open_tar(path, frame_size)
    kind = path.suffix.lower().lstrip(".")
    if kind == "dat":
        return _open_dat(path, frame_size)
    if kind in ("avi", "mkv"):
        return _open_video(path, kind)
    raise RecordingError(
        f"{path} is not a depth recording MoSeq2 can read: the kinds it reads are .avi, .mkv, .dat and .tar.gz.",
        fix="point the extraction at the recording's depth file: depth.avi, depth.dat, an Azure Kinect .mkv, or a "
            ".tar.gz holding a depth.dat.")
