"""Step 4, Extraction diagnostics, as a GUI: the recordings worth looking at first, how every recording compares,
any recording's measures frame by frame, clips of any stretch of it, and leaving recordings out.

``diagnostics()`` opens it on the project in the notebook's folder. Opening it
runs ``moseq2_app.diagnostics.check_extractions``, the step ``moseq2
check-extractions`` runs, which compares every extracted recording and saves its
chart, its list, a clip of each recording it flags and its exports in the
project; while what it saved is up to date with the extractions and the
``mouse_threshold`` setting, opening the GUI again, or reading the project
again after any GUI saves, shows that without comparing anything. When an
included recording has not finished extracting, the panel says so instead,
naming each by its folder (W25).

The page shows, top to bottom:

- "Where to start looking": each flagged recording (the page calls it "worth a
  look") with why, in plain sentences, a
  "Show extraction" button and, apart from it, a switch between "Keep
  recording" and "Leave out".
- "How every recording compares": one row per measure, a dot per recording.
  Clicking dots picks the recordings to follow below, flagged or not, at most
  ``MOST_PICKED`` at once (``picked``); the flagged ones start picked.
- "Frame by frame": one timeline on which each picked recording draws one
  trace of the per-frame measure its menu picks (``measure``; one of
  ``moseq2_app.diagnostics.FRAME_MEASURES``; it starts on the measure behind the
  first flagged recording's first reason, ``measure_behind``), over a band of
  that measure's middle 90% across every recording's frames
  (``typical_range``). Its strip of the whole recording zooms and pans it.
  Dragging across it marks a stretch of at most ``LONGEST_STRETCH`` seconds;
  clicking it marks the ``CLICKED_STRETCH`` seconds around the moment clicked
  (``span``, ``[start, end]`` in seconds into each recording).
- Once a stretch is marked, a section headed with it: a two-panel clip of it
  for each picked recording (``moseq2_app.diagnostics.write_clip``), playing in
  step under one set of controls, each with "Hide extraction" and the same
  switch.

"Show extraction" (``{"action": "show", "id": key}``) picks its recording and,
when no stretch is marked, marks the middle ``CLIP_SECONDS`` of it; while the
recording is picked and a stretch is marked it reads "Hide extraction", and
pressing it stops following the recording.

The page asks for what it lacks, and the GUI answers with bytes, so nothing
depends on which folder the notebook server serves: a per-frame series
(``{"action": "series", "id", "measure"}``, answered by ``{"series", "measure",
"fps", "frames", "band"}`` carrying the values as little-endian float32, NaN
where a frame has none, or ``"missing": true`` when there is no such series),
and the clips of a stretch (``{"action": "clips",
"start", "end", "ids"}``). Clips are made one at a time on a thread of their
own, so the notebook stays usable, newest stretch first: asking for another
stretch abandons the clips of the one before. Each is answered, as it is
ready, by ``{"clip", "start", "end", "part", "parts"}`` messages carrying its
bytes in pieces of at most ``EXPORT_PIECE``, or ``{"clip", "start", "end",
"missing": true}`` when the recording has no extraction movie, or ``"failed":
true`` with ``text``. The last ``KEPT_CLIPS`` clips are kept, so a stretch
watched again is sent at once; reading the project again forgets them.

Save (``{"action": "save", "left_out": [...]}``) writes the project's
``exclude``, the list of recordings every step after extraction leaves out,
which Setup's recording checklist shows too; every GUI open on the project then
reads it again (``moseq2_app.notebook._state``). Each recording is named by its
session's folder (``session_labels``). The Export button offers the step's
exports.
"""

from __future__ import annotations

import math
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path

import traitlets

from moseq2_app.notebook._widget import StepWidget, session_labels, static_text
from moseq2_common.clock import time_of_day
from moseq2_common.errors import ExpectedError
from moseq2_common.project import Project, read_exclude

__all__ = ["DiagnosticsWidget", "diagnostics"]


def _plain(value: float) -> float | None:
    """A number the page can draw; None where there is none (JSON carries no NaN)."""
    return float(value) if value is not None and math.isfinite(value) else None


class _ClipMaker:
    """Makes the clips the page asks for, one at a time on a thread of its own, for the stretch asked for last; a
    clip of another stretch is abandoned part way through. The thread ends once nothing is left to make."""

    def __init__(self, send: Callable[[str, tuple, Callable[[], bool]], None]):
        self._send = send
        self._lock = threading.Lock()
        self._stretch: tuple | None = None
        self._queue: list[str] = []
        self._thread: threading.Thread | None = None

    def want(self, stretch: tuple, keys) -> None:
        with self._lock:
            if stretch != self._stretch:
                self._stretch, self._queue = stretch, []
            self._queue += [key for key in keys if key not in self._queue]
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="moseq2-diagnostics-clips", daemon=True)
                self._thread.start()

    def idle(self, timeout: float | None = None) -> bool:
        """Wait until nothing is left to make (or ``timeout`` seconds); whether that is so."""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
        with self._lock:
            return self._thread is None or not self._thread.is_alive()

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._thread = None
                    return
                key, stretch = self._queue.pop(0), self._stretch
            self._send(key, stretch, lambda: self._stretch != stretch)


class DiagnosticsWidget(StepWidget):
    """The Extraction diagnostics step's GUI (module docstring)."""

    STEP = "check-extractions"
    PHASE = "extraction"
    #: The most recordings the timeline follows at once: each draws a trace in one of four colours that stay apart
    #: in every pairing, for every kind of colour vision, and has a clip of its own.
    MOST_PICKED = 4
    #: The stretch a click on the timeline marks, in seconds, around the moment clicked.
    CLICKED_STRETCH = 10
    #: How many clips the GUI keeps once made.
    KEPT_CLIPS = 12

    recordings = traitlets.List().tag(sync=True)
    measures = traitlets.List().tag(sync=True)
    frame_measures = traitlets.List().tag(sync=True)
    left_out = traitlets.List().tag(sync=True)
    saved_at = traitlets.Unicode("").tag(sync=True)
    picked = traitlets.List().tag(sync=True)
    measure = traitlets.Unicode("area_mm").tag(sync=True)
    span = traitlets.List().tag(sync=True)
    limits = traitlets.Dict().tag(sync=True)
    _esm = static_text("kit.js", "diagnostics.js")
    _css = static_text("kit.css", "diagnostics.css")

    def __init__(self, project: Project | None = None):
        from moseq2_app.diagnostics import CLIP_SECONDS, FRAME_MEASURES, LONGEST_STRETCH, MEASURES

        #: Each compared recording's extraction, by session key.
        self._h5s: dict[str, Path] = {}
        #: Each per-frame measure's typical range over every recording, once asked for.
        self._bands: dict[str, list | None] = {}
        #: The clips made, by (session key, start, end).
        self._made: OrderedDict = OrderedDict()
        self._made_lock = threading.Lock()
        self._clips = _ClipMaker(self._send_clip)
        #: Whether the picked recordings and the measure have been set from what the comparison found.
        self._started = False
        super().__init__(project, measures=[dict(m) for m in MEASURES],
                         frame_measures=[{k: m[k] for k in ("key", "label", "unit")} for m in FRAME_MEASURES],
                         limits={"picked": self.MOST_PICKED, "longest": LONGEST_STRETCH,
                                 "clicked": self.CLICKED_STRETCH, "shown": CLIP_SECONDS})
        self.refresh()

    # ---- reading the project
    def _read(self) -> None:
        from moseq2_app.diagnostics import (UnfinishedExtractionsError, check_extractions, extraction_files,
                                            measure_behind)
        from moseq2_common.bookkeeping import folder_labels

        self.left_out = read_exclude(self.project)
        try:
            found = check_extractions(self.project, reuse_saved=True)
        except UnfinishedExtractionsError as unfinished:
            self.recordings, self._h5s = [], {}
            raise unfinished.named_by(folder_labels(self.project)) from None
        except Exception:
            self.recordings, self._h5s = [], {}
            raise
        every = extraction_files(self.project)
        self._h5s = {key: every[key] for key in found.values if key in every}
        self._bands = {}
        with self._made_lock:
            self._made.clear()
        labels = session_labels(list(found.values))
        flagged = {item.key: item for item in found.flagged}
        self.recordings = [{"id": key, "label": labels[key],
                            "reasons": list(flagged[key].reasons) if key in flagged else [],
                            "movie": key in self._h5s and self._h5s[key].with_suffix(".mp4").is_file(),
                            "values": {name: _plain(value) for name, value in values.items()}}
                           for key, values in found.values.items()]
        if not self._started:
            self._started = True
            self.picked = [item.key for item in found.flagged][:self.MOST_PICKED]
            behind = next((measure_behind(reason) for item in found.flagged for reason in item.reasons
                           if measure_behind(reason)), None)
            self.measure = behind or "area_mm"
        else:
            self.picked = [key for key in self.picked if key in found.values]
        self.problem = {}

    # ---- leaving recordings out
    def _on_save(self, content: Mapping) -> None:
        from moseq2_common.options import save_settings
        from moseq2_extract.options import ProjectOptions

        if not self.has_project():
            return
        left_out = [str(key) for key in content.get("left_out", [])]
        save_settings(self.project, ProjectOptions, {"exclude": left_out})
        self.left_out = read_exclude(self.project)
        self.saved_at = time_of_day(datetime.now(), at=True)
        from moseq2_app.notebook import _state

        _state.changed(self.project)

    # ---- following recordings
    def _on_show(self, content: Mapping) -> None:
        """Pick the recording and, when no stretch is marked, mark its middle ``CLIP_SECONDS`` (module docstring)."""
        from moseq2_app.diagnostics import CLIP_SECONDS, frame_series

        key = content.get("id")
        h5 = self._h5s.get(key)
        if h5 is None:
            return
        if key not in self.picked:
            if len(self.picked) >= self.MOST_PICKED:
                return
            self.picked = [*self.picked, key]
        if not self.span:
            series = frame_series(h5, "area_mm")
            length = len(series.values) / series.fps
            start = max(0.0, (length - CLIP_SECONDS) / 2)
            self.span = [round(start, 3), round(min(length, start + CLIP_SECONDS), 3)]

    def _on_series(self, content: Mapping) -> None:
        from moseq2_app.diagnostics import frame_series, typical_range

        key, measure = content.get("id"), content.get("measure")
        h5 = self._h5s.get(key)
        if h5 is None:
            self.send({"series": key, "measure": measure, "missing": True})
            return
        try:
            found = frame_series(h5, measure)
            if measure not in self._bands:
                band = typical_range(self._h5s.values(), measure)
                self._bands[measure] = list(band) if band is not None else None
        except Exception:
            self.send({"series": key, "measure": measure, "missing": True})
            raise
        self.send({"series": key, "measure": measure, "fps": found.fps, "frames": len(found.values),
                   "band": self._bands[measure]}, buffers=[found.values.astype("<f4").tobytes()])

    def _on_clips(self, content: Mapping) -> None:
        from moseq2_app.diagnostics import LONGEST_STRETCH

        start, end = float(content.get("start", 0)), float(content.get("end", 0))
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start or start < 0:
            return
        end = min(end, start + LONGEST_STRETCH)
        self._clips.want((content.get("start"), content.get("end"), start, end),
                         [key for key in content.get("ids", []) if key in self._h5s])

    def _send_clip(self, key: str, asked: tuple, stop: Callable[[], bool]) -> None:
        """Make (or take from those kept) the clip of ``key`` over the stretch ``asked`` (as the page sent it, then
        in seconds), and send it in pieces; abandoned once ``stop`` says the stretch is no longer wanted."""
        from moseq2_app.diagnostics import ClipStopped, write_clip

        sent_start, sent_end, start, end = asked
        head = {"clip": key, "start": sent_start, "end": sent_end}
        h5 = self._h5s.get(key)
        if h5 is None or not h5.with_suffix(".mp4").is_file():
            self.send({**head, "missing": True})
            return
        with self._made_lock:
            data = self._made.get((key, start, end))
        if data is None:
            try:
                with tempfile.TemporaryDirectory(prefix="moseq2-clip-") as folder:
                    clip = Path(folder) / "clip.mp4"
                    write_clip(h5, clip, start=start, seconds=end - start, stop=stop)
                    data = clip.read_bytes()
            except ClipStopped:
                return
            except Exception as error:  # noqa: BLE001 -- shown on the clip's card, a bug in the problem panel too
                self.send({**head, "failed": True, "text": error.message if isinstance(error, ExpectedError)
                           else "Something unexpected went wrong making this clip; the panel above has the details."})
                if not isinstance(error, ExpectedError):
                    self.report_problem(error)
                return
            with self._made_lock:
                self._made[(key, start, end)] = data
                while len(self._made) > self.KEPT_CLIPS:
                    self._made.popitem(last=False)
        if stop():
            return
        view = memoryview(data)
        pieces = [view[i:i + self.EXPORT_PIECE] for i in range(0, len(view), self.EXPORT_PIECE)] or [view]
        for part, piece in enumerate(pieces):
            self.send({**head, "part": part, "parts": len(pieces)}, buffers=[piece])

    def clips_made(self, timeout: float | None = None) -> bool:
        """Wait until every clip asked for is made and sent (or ``timeout`` seconds); whether they are."""
        return self._clips.idle(timeout)


def diagnostics() -> DiagnosticsWidget:
    """Open Extraction diagnostics: the recordings to check, how every recording compares, any recording's measures
    frame by frame and clips of its extraction, and leaving recordings out."""
    return DiagnosticsWidget()
