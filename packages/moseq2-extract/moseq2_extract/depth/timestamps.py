"""Each frame's time, in milliseconds, and the gaps where the camera dropped frames.

``find`` reads a recording's timestamps: its timestamp file (``depth_ts.txt``,
``<name>_ts.txt``, ``timestamps.csv``, or another ``*depth*_ts.txt`` that is not an infrared
one, beside the recording or inside its ``.tar.gz``), or for an ``.mkv`` without one, the time the
container stamps on each frame (``own_times``), read only as far as the frames asked for. A
recording with neither stops with the error every extraction gives for it.

``parse`` reads the first column of a timestamp file. Columns are separated by whitespace (by
commas in a ``.csv``), a field with one comma and no point is a decimal comma, a first line that is
words is a header, and lines starting with ``#`` are comments. The unit follows from the median
step between lines: under 1 is seconds, over 5,000 is microseconds, anything else milliseconds.

``match`` matches the timestamps to the frames the video holds, and no timestamp is ever made up. A
longer list is cut to the frames. A shorter one by up to ``SHORT_SECONDS`` of frames means the camera
stopped while the timestamp file was being written: the frames past the last timestamp are left out.
A shorter one by more stops the extraction (``TimestampCountError``). A recording whose frames are
counted by reading them (an ``.mkv``) needs counting only to one frame more than that allows past the
last timestamp, so its error can name the frames it holds as at least that many; and an extraction
counts them during its first pass, so its error can come once that pass has read up to the last
timestamp, which the error says. ``nominal_interval_ms`` is the camera's frame interval and ``gaps``
marks every frame that follows an interval of more than ``GAP_INTERVALS`` of them: one dropped frame
or more.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from moseq2_common.errors import in_sentence
from moseq2_common.records import InputError, StepInputError

__all__ = ["GAP_INTERVALS", "SHORT_SECONDS", "TIMESTAMP_UNIT", "TimestampCountError", "TimestampsError", "find",
           "gaps", "match", "nominal_interval_ms", "own_times", "parse", "short_frames_allowed"]

#: The unit ``results.h5``'s ``/timestamps`` are in, as its ``unit`` attribute names it.
TIMESTAMP_UNIT = "milliseconds"

#: A frame interval longer than this many nominal intervals is a gap: at least one frame was dropped.
GAP_INTERVALS = 1.75
#: The most frames, in seconds of the recording, that may follow the last timestamp: they are left out.
SHORT_SECONDS = 1.0
#: The median frame interval is the nominal one when it falls in this range, in ms.
_PLAUSIBLE_INTERVAL_MS = (5.0, 200.0)
_DEFAULT_FPS = 30.0


class TimestampsError(StepInputError, FileNotFoundError):
    """A recording's timestamps cannot be found, or hold none."""


class TimestampCountError(StepInputError, ValueError):
    """A recording's timestamps stop more than ``SHORT_SECONDS`` of frames before its frames do."""


def _no_timestamps_error(recording, looked_in, empty=None, where="next to it") -> TimestampsError:
    """The error for a recording with no per-frame timestamps from any source: the places looked in last, one per
    line, when there are more than two."""
    looked_in = [str(place) for place in looked_in]
    found = f" ({empty} is empty)" if empty else ""
    return TimestampsError(
        f"No frame timestamps were found for {recording}{found}, looking in "
        f"{in_sentence(looked_in, below='the {n} places listed below')}. Without the time of each frame, the frames "
        "the camera dropped cannot be found, and every later step (PCA, changepoints, modeling) would assume none "
        f"were dropped. Put the recording's depth_ts.txt back {where}, as the acquisition software wrote it, and run "
        "the extraction again.", items=looked_in)


def _field(line: str, csv: bool) -> str:
    if csv:
        return line.split(",")[0].strip()
    first = line.split()[0]
    if "," in first and "." not in first:
        whole, _, fraction = first.partition(",")
        if "," not in fraction and whole.lstrip("+-").isdigit() and fraction.isdigit():
            return f"{whole}.{fraction}"
        return whole
    return first.split(",")[0]


def parse(source, name: str | None = None) -> np.ndarray:
    """The timestamps in ``source`` (a path, or a timestamp file's bytes), in ms; see the module docstring.

    ``name`` is the file as a message names it (``source`` itself for a path). Returns an empty array
    for a file with no timestamps; raises ``InputError`` for a line whose first field is not a number.
    """
    if isinstance(source, (bytes, bytearray)):
        text = io.StringIO(bytes(source).decode("utf-8-sig", errors="replace"))
        name = name or "the timestamp file"
    else:
        path = Path(source)
        name = name or str(path)
        text = open(path, encoding="utf-8-sig", errors="replace")
    csv = str(name).lower().endswith(".csv")
    values = []
    with text:
        for number, line in enumerate(text, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            field = _field(line, csv)
            try:
                values.append(float(field))
            except ValueError:
                if number == 1 and any(c.isalpha() for c in field):
                    continue
                raise InputError(
                    f"Could not read a timestamp from line {number} of {name}: column 0 holds {field!r}, "
                    f'which is not a number. Each line should hold whitespace-separated numbers, such as '
                    f'"674717230.8241 0".',
                    fix="check that the file is the recording's own timestamp file and is not damaged.") from None
    found = np.asarray(values, dtype=np.float64)
    if found.size >= 2:
        step = float(np.median(np.diff(found)))
        if 0.0 < step < 1.0:
            found = found * 1000.0
        elif step > 5000.0:
            found = found / 1000.0
    return found


def _beside(path: Path) -> list[Path]:
    folder = path.parent
    named = [folder / "depth_ts.txt", folder / f"{path.stem}_ts.txt", folder / "timestamps.csv"]
    others = sorted(p for p in folder.glob("*depth*_ts.txt")
                    if not p.name.lower().startswith(("ir_", "ir-")) and "_ir_" not in p.name.lower())
    return list(dict.fromkeys(named + others))


def own_times(recording) -> str:
    """The ``source`` ``find`` names for an ``.mkv``'s own frame times: they are the times of its frames, one per
    frame, so nothing needs matching to the frames."""
    return f"the frame timestamps inside {recording.path}"


def find(recording, stop: int | None = None) -> tuple[np.ndarray, str]:
    """``(timestamps_ms, source)`` for an open ``reader.Recording``; ``source`` names where they were read.

    A timestamp file is read whole. An ``.mkv``'s own frame times (``source`` is ``own_times(recording)``) are
    read for its first ``stop`` frames only (every frame when None), so a recording that holds fewer gives fewer.
    Raises the extraction's ``TimestampsError`` when no source holds any.
    """
    path = recording.path
    if recording.kind == "tar":
        looked_in = [f"{member} inside {path}" for member in ("depth_ts.txt", "timestamps.csv")]
        for member, place in zip(("depth_ts.txt", "timestamps.csv"), looked_in):
            if member in recording.text_files:
                found = parse(recording.text_files[member], name=member)
                if found.size == 0:
                    raise _no_timestamps_error(path, looked_in, empty=place, where="inside the tarball")
                return found, place
        raise _no_timestamps_error(path, looked_in, where="inside the tarball")
    candidates = _beside(path)
    looked_in = [str(p) for p in candidates[:3]]
    for candidate in candidates:
        if candidate.is_file():
            found = parse(candidate)
            if found.size == 0:
                raise _no_timestamps_error(path, looked_in, empty=candidate)
            return found, str(candidate)
    if recording.kind == "mkv":
        place = own_times(recording)
        found = recording.container_timestamps_ms(0, None if stop is None else max(1, int(stop)))
        if found is not None and found.size:
            return found, place
        looked_in.append(place)
    raise _no_timestamps_error(path, looked_in)


def short_frames_allowed(fps: float) -> int:
    """The most frames a recording at ``fps`` frames a second may hold past its last timestamp:
    ``SHORT_SECONDS`` of them, to the nearest frame."""
    return int(round(SHORT_SECONDS * float(fps)))


def match(timestamps_ms: np.ndarray, n_frames: int, fps: float, *, recording: str, source: str,
          in_tarball: bool = False, at_least: bool = False, after_pass: bool = False) -> tuple[np.ndarray, int, int]:
    """``(timestamps, frames_left_out, timestamps_left_out)``: ``timestamps_ms`` matched to a recording of
    ``n_frames`` frames at ``fps`` frames a second (module docstring). ``timestamps`` holds one per frame that is
    extracted from: every frame, or the frames up to the last timestamp.

    Raises ``TimestampCountError``, naming ``recording`` and ``source`` (where the timestamps were read), when
    more than ``short_frames_allowed(fps)`` frames follow the last timestamp; ``in_tarball`` says the file
    belongs inside the recording's ``.tar.gz``. ``at_least`` says the recording holds at least ``n_frames``
    frames, counted no further, and ``after_pass`` that they were counted by the extraction's first pass; the
    error says both.
    """
    found = np.asarray(timestamps_ms, dtype=np.float64)
    if found.size >= n_frames:
        return found[:n_frames].copy(), 0, int(found.size - n_frames)
    short = int(n_frames - found.size)
    allowed = short_frames_allowed(fps)
    if short > allowed:
        where = "inside the tarball" if in_tarball else "beside it"
        bound = "at least " if at_least else ""
        when = (" An .mkv's frames are counted as the extraction reads them, so this was found only once it had "
                "read the recording up to the last timestamp; nothing it wrote was kept.") if after_pass else ""
        raise TimestampCountError(
            f"{recording} has {bound}{n_frames} frames but {source} holds {found.size} timestamps, {bound}{short} "
            f"fewer. A recording can end at most {allowed} frames (one second) after its last timestamp, when the "
            "camera stopped while the timestamp file was being written; this many fewer usually means the timestamp "
            f"file belongs to another recording, was cut short when copied, or could not be read in full.{when}",
            fix=f"put the recording's own full timestamp file {where}, as the acquisition software wrote it, and "
                "extract the recording again.")
    return found.copy(), short, 0


def nominal_interval_ms(timestamps_ms: np.ndarray, fps: float | None = None) -> float:
    """The camera's frame interval in ms: the median interval between timestamps when it is between 5 and
    200 ms, otherwise one over ``fps`` (the rate the video declares), otherwise one over 30 frames a second."""
    found = np.asarray(timestamps_ms, dtype=np.float64)
    if found.size >= 2:
        step = float(np.median(np.diff(found)))
        if _PLAUSIBLE_INTERVAL_MS[0] <= step <= _PLAUSIBLE_INTERVAL_MS[1]:
            return step
    return 1000.0 / max(float(fps or _DEFAULT_FPS), 1.0)


def gaps(timestamps_ms: np.ndarray, nominal_ms: float) -> np.ndarray:
    """Bool per frame: True where the interval since the previous frame exceeds ``GAP_INTERVALS`` nominal ones.
    The first frame is never a gap."""
    found = np.asarray(timestamps_ms, dtype=np.float64)
    out = np.zeros(found.size, dtype=bool)
    if found.size >= 2:
        out[1:] = np.diff(found) > GAP_INTERVALS * float(nominal_ms)
    return out
