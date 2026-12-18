"""Step 2, Extraction preview, as a GUI: how extraction will go on any recording, before extracting any.

``extraction_preview()`` opens it on the project in the notebook's folder. It
changes no setting and writes nothing but the startup probes Extract would
measure (``moseq2_app.preview.open_previewer``). The page shows, top to bottom:

- "Recording": a menu of the included recordings (``recordings``; the first is
  opened as the GUI opens), what the preview found about the one picked
  (``opened``: its length, its animals' size, how often the startup probe saw an
  animal, whether one was burnt into the background, the output crop), any
  warning opening it raised (``warnings``), and its still: the background with
  the arena outlined, and how flat the empty floor is.
- "Where to look": the timeline (``timeline``), points spread across the
  recording (``depth.run.Previewer.timeline_starts``), each a few seconds
  extracted as Extract would (``Previewer.point``), filled in coarse to fine
  (``depth.run.timeline_order``) and drawn as one trace per measure of how sure
  extraction was: finding the animal, telling head from tail, how far the
  animal jumped, and on the untethered track how often it searched the whole
  arena, on the cabled track how much of the body the cable covered. Hovering
  marks the nearest point and reads out its values; a click picks it, and
  "Preview 10 seconds" sends ``{"action": "clip", "time_s"}`` with a start
  ``POINT_LEAD_S`` before the point, so the dip sits inside the clip. Dragging
  across a stretch zooms the timeline to it and sends ``{"action": "zoom",
  "from_s", "to_s"}``: the stretch is read at more points
  (``Previewer.zoom_starts``), before any point still unread elsewhere.
- The clip (``clip``): ``PREVIEW_SECONDS`` from that moment, extracted with a
  margin either side (``Previewer.clip``), as three clips playing in step (the
  whole frame with what extraction drew over it, the crop around the animal,
  the final crop) over a chart of the clip's frames.
- "What to do": where each kind of problem leads (``POINTERS``).

The work runs on one thread of the GUI's own, one piece at a time, so the
notebook stays usable: the clip asked for last first, then opening the picked
recording, then its timeline's next point (a zoomed stretch's first). Picking another recording or asking
for another clip stops the piece running at its next frame
(``moseq2_common.report.checkpoint``); a timeline point stopped for a clip is
done again after it. Recordings opened and their points are kept while the
project's Animals setting and its recordings stay as they are; reading the
project again after another GUI saves forgets them when either changed.

``working`` says what the thread is doing: ``{"what", "text", "done",
"total"}``, ``what`` one of ``opening``, ``timeline`` and ``clip``. The still
and the clips arrive as bytes: ``{"still": id, "kind"}`` with a PNG, ``kind``
``background`` or ``flatness``; ``{"movie": kind, "clip": serial, "part",
"parts"}`` with pieces of an MP4 of at most ``EXPORT_PIECE`` bytes, ``kind``
``overlay``, ``unrotated`` or ``final``, ``serial`` the clip's. A page drawn
again (the cell's output shown once more) sends ``{"action": "media"}``, and the
GUI sends the opened recording's still and the ready clip's movies again.

``pick`` (``{"action": "pick", "id"}``) opens another recording.
"""

from __future__ import annotations

import io
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping

import traitlets

from moseq2_app.notebook._widget import StepWidget, problem_of, session_labels, static_text
from moseq2_common import capture
from moseq2_common.errors import ExpectedError, StepStopped
from moseq2_common.report import reporting

__all__ = ["POINTERS", "PreviewWidget", "extraction_preview"]

#: The wiki's address, and the help pages the pointers lead to (Claude's drafts, for John; not published yet).
WIKI = "https://github.com/dattalab/moseq2-app/wiki/"
REPORT_PAGE = "How do I Report a Problem Early in Extraction?"
SEGMENTATION_PAGE = "How do I Fine-Tune the Segmentation and Tracking Model?"
FLIP_PAGE = "How do I Fine-Tune the Head and Tail Classifier?"
ISSUES = "https://github.com/dattalab/moseq2-app/issues"
#: How long before a picked timeline point the clip starts, in seconds, so the point's stretch sits inside the clip
#: with a lead-in.
POINT_LEAD_S = 2.0


def wiki_link(page: str) -> str:
    """The wiki address of the page titled ``page``."""
    from urllib.parse import quote

    return WIKI + quote(page.replace(" ", "-"), safe="-")


#: "What to do": each kind of problem the clips can show, what it means and where it leads (Claude's drafts, for
#: John).
POINTERS = (
    {"key": "early", "title": "Something looks wrong before the crop",
     "text": "The arena's outline misses the floor or takes in the walls, the floor isn't flat in the still, or "
             "whole patches of the frame have no depth. That's a problem in the first part of extraction, which "
             "should work on every recording. Please tell us about it, with the recording's name and a screenshot "
             "of this page.",
     "page": REPORT_PAGE, "link": wiki_link(REPORT_PAGE)},
    {"key": "segmentation", "title": "The animal's outline or the crop looks wrong",
     "text": "The outline misses part of the animal or takes in the wall, a cable or bedding, the crop loses the "
             "animal, or the tracker jumps to something else. The segmentation and tracking model can be "
             "fine-tuned on a few frames of your recordings.",
     "page": SEGMENTATION_PAGE, "link": wiki_link(SEGMENTATION_PAGE)},
    {"key": "flip", "title": "The final crop faces the wrong way",
     "text": "The outline and the crop look right, but in the final crop the animal faces left instead of right, "
             "or flips head to tail. The head and tail classifier can be fine-tuned on a few frames of your "
             "recordings.",
     "page": FLIP_PAGE, "link": wiki_link(FLIP_PAGE)},
)

#: How many recordings the GUI keeps opened, and timelines it keeps.
KEPT_OPENED = 3
KEPT_TIMELINES = 12
#: The least time between two updates of a clip's progress, in seconds.
_PROGRESS_EVERY_S = 0.25


def _minutes(info) -> str:
    if info is None or info.minutes is None:
        return ""
    seconds = round(info.minutes * 60)
    return f"{seconds} s" if seconds < 60 else f"{info.minutes:.0f} min"


class _Stopped(Exception):
    """The piece of work running is no longer wanted."""


class _Bar:
    def __init__(self, reporter: _WorkReporter, total: int | None):
        self.reporter, self.total, self.done = reporter, total, 0

    def advance(self, n: int = 1) -> None:
        self.done += n
        self.reporter.advanced(self.done, self.total)

    def __enter__(self) -> _Bar:
        self.reporter.advanced(0, self.total)
        return self

    def __exit__(self, *exc) -> None:
        pass


class _WorkReporter:
    """Where a piece of the preview's work reports: status lines and progress into ``working``, warnings into
    ``warnings``, and a stop as soon as the piece is no longer wanted."""

    def __init__(self, widget: PreviewWidget, what: str, wanted, *, bars: bool):
        self.widget, self.what, self.wanted, self.bars = widget, what, wanted, bars
        self._last = 0.0

    def status(self, text: str) -> None:
        self.widget.working = {**self.widget.working, "what": self.what, "text": text}

    def warning(self, text: str) -> None:
        self.widget.warnings = [*self.widget.warnings, text]

    def progress(self, label: str, total: int | None = None, *, unit: str = ""):
        return _Bar(self, total) if self.bars else _NoBar()

    def advanced(self, done: int, total: int | None) -> None:
        now = time.monotonic()
        if done and total and done < total and now - self._last < _PROGRESS_EVERY_S:
            return
        self._last = now
        self.widget.working = {**self.widget.working, "what": self.what, "done": done, "total": total}

    def stop_requested(self) -> bool:
        return not self.wanted()


class _NoBar:
    def advance(self, n: int = 1) -> None:
        pass

    def __enter__(self) -> _NoBar:
        return self

    def __exit__(self, *exc) -> None:
        pass


class PreviewWidget(StepWidget):
    """The Extraction preview step's GUI (module docstring)."""

    STEP = "extraction-preview"
    NAME = "Extraction preview"
    PHASE = "extraction"

    recordings = traitlets.List().tag(sync=True)
    recording = traitlets.Unicode("").tag(sync=True)
    opened = traitlets.Dict().tag(sync=True)
    warnings = traitlets.List().tag(sync=True)
    timeline = traitlets.Dict().tag(sync=True)
    clip = traitlets.Dict().tag(sync=True)
    working = traitlets.Dict().tag(sync=True)
    pointers = traitlets.List().tag(sync=True)
    limits = traitlets.Dict().tag(sync=True)
    _esm = static_text("kit.js", "preview.js")
    _css = static_text("kit.css", "diagnostics.css", "preview.css")

    def __init__(self, project=None, *, threads: int | None = None):
        from moseq2_extract.depth.run import PREVIEW_SECONDS

        self._threads = threads
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        #: What the recordings are opened with: the Animals setting and the included recordings.
        self._signature: tuple | None = None
        self._paths: dict = {}
        #: Recordings opened, by key; timelines, by key: their points' start frames in time order, the points
        #: done by start frame, and the start frames still to read, next first.
        self._opened: OrderedDict = OrderedDict()
        self._timelines: OrderedDict = OrderedDict()
        #: Keys that failed to open, with the problem, until the project is read again.
        self._failed: dict = {}
        #: Each opened recording's still (its two PNGs and the flatness legend), by key; the last clip's movies,
        #: with its serial, so a page drawn again can ask for them.
        self._stills: dict = {}
        self._movies: tuple = (None, {})
        #: The clip asked for last, ``(serial, key, seconds)``, until its work starts.
        self._asked: tuple | None = None
        self._serial = 0
        self._closed = False
        super().__init__(project, pointers=[dict(p) for p in POINTERS],
                         limits={"seconds": PREVIEW_SECONDS, "lead": POINT_LEAD_S, "issues": ISSUES})
        self.refresh()

    # ---- reading the project
    def _read(self) -> None:
        from moseq2_app.preview import _tethered, preview_recordings
        from moseq2_extract.project import recordings_info

        found = preview_recordings(self.project)
        info = {item.key: item for item in recordings_info(self.project)}
        labels = session_labels([key for key, _ in found])
        signature = (_tethered(self.project), tuple(str(path) for _, path in found))
        with self._lock:
            if signature != self._signature:
                self._signature = signature
                self._opened.clear()
                self._timelines.clear()
                self._stills.clear()
                self._failed.clear()
                self._asked = None
                self.clip = {}
            self._paths = dict(found)
        self.recordings = [{"id": key, "label": labels[key], "meta": _minutes(info.get(key))} for key, _ in found]
        keys = [key for key, _ in found]
        if self.recording not in keys:
            self._pick(keys[0] if keys else "")
        else:
            self._show(self.recording)
            self._wake()
        if not keys:
            raise ExpectedError("This project has no recordings to preview: every recording is left out, or none "
                                "was found in the project folder.",
                                fix="include a recording in Setup, or put the recordings in the project folder and "
                                    "run Setup again.")
        self.problem = self._failed.get(self.recording, {})

    @property
    def tethered(self) -> bool:
        return bool(self._signature and self._signature[0])

    # ---- what the page asks
    def _on_pick(self, content: Mapping) -> None:
        key = str(content.get("id", ""))
        if key in self._paths and key != self.recording:
            self._pick(key)

    def _on_media(self, _content: Mapping) -> None:
        """Send again the still of the recording shown and the clip's movies, for a page drawn again."""
        with self._lock:
            still = self._stills.get(self.recording)
            serial, movies = self._movies
        if still is not None:
            self._send_still(self.recording, still)
        if movies and self.clip.get("serial") == serial and self.clip.get("state") == "ready":
            self._send_movies(serial, movies)

    def _send_still(self, key: str, still: Mapping) -> None:
        for kind in ("background", "flatness"):
            self.send({"still": key, "kind": kind}, buffers=[still[kind]])

    def _send_movies(self, serial: int, movies: Mapping) -> None:
        for kind, data in movies.items():
            view = memoryview(data)
            pieces = [view[j:j + self.EXPORT_PIECE] for j in range(0, len(view), self.EXPORT_PIECE)] or [view]
            for part, piece in enumerate(pieces):
                self.send({"movie": kind, "clip": serial, "part": part, "parts": len(pieces)}, buffers=[piece])

    def _on_clip(self, content: Mapping) -> None:
        try:
            seconds = float(content.get("time_s"))
        except (TypeError, ValueError):
            return
        with self._lock:
            self._serial += 1
            self._asked = (self._serial, self.recording, max(0.0, seconds))
            self.clip = {"serial": self._serial, "id": self.recording, "state": "making", "start_s": seconds}
        self._wake()

    def _on_zoom(self, content: Mapping) -> None:
        """Read the stretch of the timeline the page zoomed to at more points, before the rest still unread."""
        try:
            from_s, to_s = float(content.get("from_s")), float(content.get("to_s"))
        except (TypeError, ValueError):
            return
        with self._lock:
            key = self.recording
            previewer = self._opened.get(key)
            timeline = self._timelines.get(key)
            if previewer is None or timeline is None:
                return
            from moseq2_extract.depth.run import TIMELINE_FRAMES, timeline_order

            length = TIMELINE_FRAMES[previewer.tethered]
            have = timeline["starts"]
            fresh = [int(s) for s in previewer.zoom_starts(from_s, to_s)
                     if all(abs(int(s) - old) >= length for old in have)]
            if not fresh:
                return
            timeline["starts"] = sorted([*have, *fresh])
            first = [fresh[i] for i in timeline_order(len(fresh))]
            timeline["todo"] = first + [s for s in timeline["todo"] if s not in first]
        self.timeline = self._timeline_view(key)
        self._wake()

    def _pick(self, key: str) -> None:
        with self._lock:
            self.recording = key
            self.warnings = []
            self.clip = {}
            self._asked = None
            self._failed.pop(key, None)
        self._show(key)
        self._wake()

    def _show(self, key: str) -> None:
        """Show what is kept of recording ``key``: opened or not, and its timeline as far as it goes."""
        with self._lock:
            previewer = self._opened.get(key)
            self.opened = self._opened_view(key, previewer) if previewer is not None else {}
            self.timeline = self._timeline_view(key)
            problem = self._failed.get(key)
        if problem is not None:
            self.problem = problem

    def _opened_view(self, key: str, previewer) -> dict:
        from moseq2_app.preview import recording_facts

        return {"id": key, "facts": recording_facts(previewer), "legend": self._stills.get(key, {}).get("legend", {})}

    def _timeline_view(self, key: str) -> dict:
        found = self._timelines.get(key)
        if found is None:
            return {}
        return {"id": key, "tethered": self.tethered, "total": len(found["starts"]),
                "points": [found["points"].get(start) for start in found["starts"]]}

    # ---- the work (module docstring)
    def _wake(self) -> None:
        with self._lock:
            if self._thread is None and not self._closed:
                self._thread = threading.Thread(target=self._run, name="moseq2-preview", daemon=True)
                self._thread.start()

    def idle(self, timeout: float | None = None) -> bool:
        """Wait until the work asked for is done (or ``timeout`` seconds); whether it is."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                thread = self._thread
            if thread is None:
                return True
            thread.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
            if deadline is not None and time.monotonic() >= deadline:
                with self._lock:
                    return self._thread is None

    def _next(self):
        """The next piece of work and whether it is still wanted, or None when nothing is left."""
        key = self.recording
        if not key or key not in self._paths or key in self._failed:
            return None
        if key not in self._opened:
            return self._open(key), lambda: self.recording == key and not self._closed
        if self._asked is not None and self._asked[1] == key:
            serial = self._asked[0]
            return (self._make_clip(serial, key),
                    lambda: self.clip.get("serial") == serial and self.recording == key and not self._closed)
        timeline = self._timelines.get(key)
        if timeline is not None and timeline["todo"]:
            start = timeline["todo"][0]
            return (self._point(key, start),
                    lambda: self.recording == key and self._asked is None and not self._closed)
        return None

    def _run(self) -> None:
        while True:
            with self._lock:
                job = self._next()
                if job is None:
                    self._thread = None
                    self.working = {}
                    return
            work, wanted = job
            try:
                work_reporter = _WorkReporter(self, "", wanted, bars=False)
                with reporting(work_reporter), capture.captured(work_reporter, io.StringIO()):
                    work(wanted)
            except (StepStopped, _Stopped):
                continue
            except Exception as error:  # noqa: BLE001 -- shown in the GUI, never as a traceback in the cell
                self.report_problem(error)

    def _open(self, key: str):
        def run(wanted):
            from moseq2_app.preview import open_previewer, still_images

            reporter = _WorkReporter(self, "opening", wanted, bars=False)
            self.working = {"what": "opening", "text": ""}
            try:
                previewer = open_previewer(self.project, key, threads=self._threads, reporter=reporter)
                with reporting(reporter):
                    still = still_images(previewer)
            except (StepStopped, _Stopped):
                raise
            except Exception as error:  # noqa: BLE001 -- the recording's problem, shown until it is picked again
                with self._lock:
                    self._failed[key] = problem_of(error)
                if self.recording == key:
                    self.problem = self._failed[key]
                if not isinstance(error, ExpectedError):
                    raise
                return
            with self._lock:
                self._stills[key] = still
                self._opened[key] = previewer
                while len(self._opened) > KEPT_OPENED:
                    self._opened.popitem(last=False)
                if key not in self._timelines:
                    from moseq2_extract.depth.run import timeline_order

                    starts = [int(s) for s in previewer.timeline_starts()]
                    self._timelines[key] = {"starts": starts, "points": {},
                                            "todo": [starts[i] for i in timeline_order(len(starts))]}
                    while len(self._timelines) > KEPT_TIMELINES:
                        self._timelines.popitem(last=False)
            if self.recording == key:
                self.problem = {}
                self._show(key)
                self._send_still(key, still)

        return run

    def _point(self, key: str, start: int):
        def run(wanted):
            from moseq2_app.preview import plain_point

            with self._lock:
                previewer = self._opened.get(key)
                timeline = self._timelines.get(key)
            if previewer is None or timeline is None:
                raise _Stopped()
            done = len(timeline["points"])
            self.working = {"what": "timeline", "done": done, "total": len(timeline["starts"])}
            reporter = _WorkReporter(self, "timeline", wanted, bars=False)
            with reporting(reporter):
                point = plain_point(previewer.point(start))
            with self._lock:
                timeline["points"][start] = point
                if start in timeline["todo"]:
                    timeline["todo"].remove(start)
            if self.recording == key:
                self.timeline = self._timeline_view(key)

        return run

    def _make_clip(self, serial: int, key: str):
        def run(wanted):
            from moseq2_app.preview import clip_movies, clip_traces
            from moseq2_extract.depth.run import PREVIEW_MARGIN_S, PREVIEW_SECONDS

            with self._lock:
                previewer = self._opened.get(key)
                asked = self._asked
                if asked is not None and asked[0] == serial:
                    self._asked = None
            if previewer is None or asked is None or asked[0] != serial:
                raise _Stopped()
            seconds = asked[2]
            fps = previewer.fps
            start = min(previewer.frame_at(seconds),
                        max(0, previewer.n_frames - int(round(PREVIEW_SECONDS * fps))))
            reporter = _WorkReporter(self, "clip", wanted, bars=True)
            self.working = {"what": "clip", "done": 0, "total": None}
            try:
                with reporting(reporter):
                    clip = previewer.clip(start, PREVIEW_SECONDS, PREVIEW_MARGIN_S)
                    if not wanted():
                        raise _Stopped()
                    self.working = {"what": "clip", "text": "encoding"}
                    movies = clip_movies(clip, threads=max(1, min(2, previewer.threads)))
            except (StepStopped, _Stopped):
                raise
            except Exception as error:  # noqa: BLE001 -- shown in the clip's place, a bug in the panel too
                if wanted():
                    self.clip = {**self.clip, "state": "failed",
                                 "text": error.message if isinstance(error, ExpectedError) else
                                 "Something unexpected went wrong extracting this clip; the panel above has the "
                                 "details."}
                if not isinstance(error, ExpectedError):
                    raise
                return
            if not wanted():
                raise _Stopped()
            with self._lock:
                self._movies = (serial, movies)
            self._send_movies(serial, movies)
            self.clip = {"serial": serial, "id": key, "state": "ready", "start_s": previewer.time_s(start),
                         "frame": int(clip.frames[0]), "frames": int(len(clip.frames)), "fps": float(clip.fps),
                         "seconds": len(clip.frames) / float(clip.fps), "tethered": clip.tethered,
                         "traces": clip_traces(clip)}

        return run

    def close(self) -> None:
        with self._lock:
            self._closed = True
        super().close()


def extraction_preview() -> PreviewWidget:
    """Open the Extraction preview: how extraction will go on any recording, before extracting any."""
    return PreviewWidget()
