"""Step 2, Arena tool: the arena widget, under a frame that gets head/tail detection ready.

``arena_tool()`` opens it on the project in the notebook's folder. The frame
(``ArenaFrame``) says nothing unless head/tail detection matters. When the
project's detection is the published classifier for its animals and camera
(``moseq2_extract.project.head_tail_detection``) and that is not in the project
folder yet, the frame downloads it in the background
(``ensure_head_tail_detection``) and shows one line while it does; if the
download fails, it shows the problem and the fix. A classifier named in
``config.yaml``, or one trained in the project, is ready at once.

Under the frame is the arena widget (``moseq2_app.roi.widget.ArenaMaskWidget``):
pick a recording, adjust its arena and the mouse settings while watching the
preview, and save them as that recording's entry in ``session_config.yaml``.
It lists every recording in the project, extracted or not, so an extracted
recording's arena can be checked, or adjusted and the recording extracted again.
Its extraction preview waits for the download and uses the project's head/tail
detection, as extraction does (``ArenaFrame.head_tail``). What opening the
widget prints is kept out of the cell: when it finds no recording to show, the
frame shows what its search found instead.

Outside a project (no ``config.yaml`` in the notebook's folder) the frame says
how to start one, and no widget opens.
"""

from __future__ import annotations

import io
import threading
from pathlib import Path

import traitlets

from moseq2_app.notebook._widget import StepWidget, _LineReporter, static_text
from moseq2_common import capture
from moseq2_common.project import Project
from moseq2_common.report import reporting

__all__ = ["ArenaFrame", "ArenaTool", "arena_tool"]

#: What ``detection`` holds once head/tail detection is in the project, or needs nothing downloaded.
READY = {"state": "ready"}


class _DownloadReporter(_LineReporter):
    """Where the download reports: its status line is the frame's download line; a warning is kept in ``lines``."""

    def status(self, text: str) -> None:
        self._widget.detection = {"state": "downloading", "text": text}


class ArenaFrame(StepWidget):
    """The Arena tool's frame (module docstring). ``detection`` is ``{"state": "ready"}``, ``{"state":
    "downloading", "text": <the download line>}`` or ``{"state": "failed"}``, the failure shown as the problem
    panel."""

    STEP = "arena"
    PHASE = "extraction"

    detection = traitlets.Dict().tag(sync=True)
    _esm = static_text("kit.js", "arena.js")

    def __init__(self, project: Project | None = None):
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        #: The error the latest download ended with; None while none has failed.
        self._failed: BaseException | None = None
        #: The problem panel a failed download showed, so a later download can take it away.
        self._download_problem: dict = {}
        super().__init__(project, detection=dict(READY))
        self.refresh()

    def _read(self) -> None:
        """Start downloading the project's head/tail detection when it is the published classifier and not in the
        project folder yet; otherwise say nothing. A download already going on is left to finish."""
        from moseq2_extract import project as extraction

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            detection = extraction.head_tail_detection(self.project)
            self._failed = None
            if self._download_problem and self.problem == self._download_problem:
                self.problem = {}
            self._download_problem = {}
            if detection.source != "published" or detection.path.is_file():
                self.detection = dict(READY)
                return
            self.detection = {"state": "downloading", "text": extraction.DOWNLOAD_LINE.format(label=detection.label)}
            self._thread = capture.in_background(
                lambda: extraction.ensure_head_tail_detection(self.project), reporter=_DownloadReporter(self),
                on_finish=self._downloaded)

    def _downloaded(self, outcome: capture.Outcome) -> None:
        if outcome.error is None:
            self.detection = dict(READY)
            return
        self._failed = outcome.error
        self.report_problem(outcome.error, outcome.details)
        self._download_problem = dict(self.problem)
        self.detection = {"state": "failed"}

    def wait(self, timeout: float | None = None) -> dict:
        """Wait for a download going on to end (or ``timeout`` seconds); the ``detection`` dict."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return dict(self.detection)

    def head_tail(self):
        """The project's head/tail detection (``moseq2_extract.project.HeadTail``), for the arena widget's
        preview: once a download going on has ended; the download's error when it failed."""
        from moseq2_extract import project as extraction

        self.wait()
        if self._failed is not None:
            raise self._failed
        return extraction.head_tail_detection(self.project)


class ArenaTool:
    """What the Arena tool's cell returns: the frame, then the arena widget under it (module docstring).
    ``arena`` is None outside a project, or when the widget could not open (the frame says why)."""

    def __init__(self, project: Project | None = None):
        self.frame = ArenaFrame(project)
        self.arena = self._open_widget() if Path(self.frame.project.config_file).is_file() else None

    def _open_widget(self):
        """The arena widget on the frame's project, listing every recording, extracted or not, and opened with
        what it prints kept out of the cell. When it finds no recording to show, what its search printed becomes
        the frame's notes; when it cannot open, the frame shows the problem."""
        from moseq2_app.roi.widget import ArenaMaskWidget

        reporter = _LineReporter(self.frame)
        details = io.StringIO()
        try:
            with reporting(reporter), capture.captured(reporter, details):
                arena = ArenaMaskWidget(str(self.frame.project.folder), skip_extracted=False,
                                        head_tail=self.frame.head_tail)
        except Exception as error:  # noqa: BLE001 -- shown in the frame, never as a traceback in the cell
            self.frame.report_problem(error, details.getvalue())
            return None
        if arena.view is None:
            for line in details.getvalue().splitlines():
                if line.strip():
                    self.frame._line("warning", line.strip())
        return arena

    def _ipython_display_(self) -> None:
        from IPython.display import display

        display(self.frame)
        if self.arena is not None and self.arena.view is not None:
            import panel as pn

            # the widget is a panel layout: the page needs panel's scripts before it can draw one
            pn.extension()
            display(self.arena)


def arena_tool() -> ArenaTool:
    """Open the Arena tool: adjust each recording's arena and mouse settings while watching a preview."""
    return ArenaTool()
