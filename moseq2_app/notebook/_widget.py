"""What every step's GUI shares: finding its project, showing a problem, and running long work.

``StepWidget`` is a step's GUI: an anywidget whose page is ``static/kit.js``
(the controls and the problem panel) and the step's own script, styled by
``static/kit.css``. It finds its project in the kernel's working folder, where
the notebook sits (``Project.at(Path.cwd())``), and shows a problem panel
(``problem``) when that folder holds no ``config.yaml``. An expected error
(``moseq2_common.errors.ExpectedError``) is shown as its message, its fix and
its help page; anything else as a panel saying something unexpected went wrong,
with the traceback and what the step printed folded under "Details for a bug
report". Nothing a step prints reaches the cell: ``moseq2_common.capture``
keeps it. An expected error that ends with a list (``ExpectedError.items``)
gives the panel ``items``, shown after the fix, one per line.

A step's exports (``moseq2_common.exports``) are what ``exports/<step>/`` holds,
``<step>`` being ``EXPORTS``, or ``STEP`` when that is empty. ``exportable``
says whether there are any, and is read again with the project (``refresh``),
so a run that writes them shows it; ``exportButton(model)`` in ``kit.js`` draws
the Export button while it is true. Pressing it sends ``{"action": "export",
"id": ...}``, and the GUI answers with the exports zipped (``export_zip``), in
pieces of at most ``EXPORT_PIECE`` bytes, each a message ``{"export": id,
"name", "part", "parts"}`` carrying its bytes; ``{"export": id, "missing":
true}`` when there is nothing to export, ``{"export": id, "failed": true}`` when
zipping failed, with the problem panel saying why.

What the notebook saves of a step's GUI is its step's sentence, "Run this cell
to open Setup." (``REOPENED``), not the widget (``moseq2_app.notebook._saving``),
so a reopened notebook shows that rather than an error until the cell runs.

``RunningStep`` is a step that does long work. Its run button sends
``{"action": "start", "settings": {...}}``; ``start`` saves nothing itself and
returns at once, running the step's work in a background thread
(``moseq2_common.capture.in_background``) with a ``GuiReporter``, so the notebook
stays usable while it runs. A step whose work computes on this computer runs it
in a process of its own (``_apart``, ``moseq2_common.apart.run_apart``), which
gives back all its memory when it ends, ends the step rather than the kernel
when it runs out of memory, and ends with the kernel; the background thread
follows the process's log and replays it into the ``GuiReporter``. The press
changes the status at once, before any check the step makes, to ``CHECKING``,
until the step says what it is doing. ``stop`` asks the work to stop at its next
chunk; ``wait`` blocks until the run ends. Every ``{"action": "poll"}`` the page
sends is answered with ``{"pong": true}``, so the page can say when the notebook
has stopped answering (``pollWhile`` in ``static/kit.js``). The ``run`` trait is what the page draws:
``{"state", "where", "items", "checked", "finished_at"}``, ``state`` one of
``idle``, ``running``, ``finished``, ``failed``, ``stopped``.

Each of ``items`` is one row: ``{"state", "done", "total", "step_times",
"problem"}``. A row is ``waiting`` until the work on its item begins
(``moseq2_common.report.working_on``), ``starting`` until its bar begins, then
``running``, counting its steps with the times of the latest
(``step_times``, as a progress file keeps them, from which the page estimates
the time left), and ``done``, ``failed`` or ``stopped``. Work on an item that
goes in stages, each counted on a bar of its own (``GuiReporter.stage_progress``:
an extraction's two passes), adds ``stage``, the one being counted, and the row
is ``done`` once the last stage ends. ``checked`` is when
the page last heard how the run going on stands (``checked_now``): every
change to a row, and every time the page asks while it shows the run going on
(``_checked``), so its "Last updated" moves while the run does.

A step that runs on an earlier step (``moseq2_common.up_to_date``) keeps its
button live while that step is out of date or running, rather than one that has
never run, and its status (``_status_of``) carries ``behind``, the note naming
it, which the page shows beside the button. Pressing the button starts the run,
whose step stops first on what it cannot go ahead with, as on the command line,
then asks before any work (``moseq2_common.project.EarlierOutOfDate``, decision
9): the run ends without doing anything, and the status carries ``question``,
``{"title", "text"}``, which the page shows with "Go ahead anyway", sending
``{"action": "go_ahead"}``, and "Cancel", sending ``{"action": "cancel"}``.
Going ahead starts the run again with the settings the button sent, told to go
ahead (``even_if_out_of_date``); Cancel closes the question. A press that only
asks leaves the problem panel, the lines and the run shown as they were before
it, so Cancel leaves the page as it was; they are cleared once a run goes
ahead.
"""

from __future__ import annotations

import contextlib
import io
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import ClassVar

import anywidget
import traitlets

from moseq2_app.notebook._saving import SAVED_MARK
from moseq2_common import capture
from moseq2_common.bookkeeping import session_labels
from moseq2_common.clock import time_of_day
from moseq2_common.errors import ExpectedError, StepRunning, StepStopped, details_for_bug
from moseq2_common.exports import export_files, export_zip
from moseq2_common.project import EarlierOutOfDate, OutOfDateEarlier, Project, StepStatus
from moseq2_common.report import mark_step, reporting

__all__ = ["GuiReporter", "RunningStep", "StepWidget", "checked_now", "problem_of", "session_labels",
           "static_text"]

#: The bug panel's title and text (W6); its traceback is folded under "Details for a bug report".
BUG_TITLE = "Something unexpected went wrong"
BUG_TEXT = ("This looks like a bug in MoSeq2, not a problem with your data or settings. Please report it at "
            "https://github.com/dattalab/moseq2-app/issues and include the details below.")
#: What a step's status says from the moment its button is pressed until the step says what it is doing
#: (Claude's draft, for John).
CHECKING = "Checking that the earlier steps are up to date…"
#: What a step's output says in a saved notebook, reopened, until its cell runs again (Claude's draft, for John).
REOPENED = "Run this cell to open {step}."


def static_text(*names: str) -> str:
    """The files ``names`` of ``static/``, joined in order."""
    folder = resources.files("moseq2_app.notebook") / "static"
    return "\n".join((folder / name).read_text(encoding="utf-8") for name in names)


def checked_now() -> str:
    """The time now as a live table's "Last updated" shows it: ``2:05:09 pm``."""
    return time_of_day(datetime.now(), seconds=True)


def problem_of(error: BaseException, details: str = "") -> dict:
    """The problem panel for ``error``: an expected error's message, fix, help page and, when it ends with one, its
    list (``items``); or the bug panel."""
    if isinstance(error, ExpectedError):
        return {"kind": "expected", "title": error.title or error.message,
                "text": error.message if error.title else "", "fix": error.fix or "", "help": error.help_page or "",
                **({"items": list(error.items)} if error.items else {})}
    return {"kind": "bug", "title": BUG_TITLE, "text": BUG_TEXT, "details": details_for_bug(error, details)}


def no_project(folder: Path) -> ExpectedError:
    """What a step's GUI says when the notebook is not in a project folder (W7)."""
    return ExpectedError(f"This notebook isn't in a MoSeq2 project folder yet: there's no config.yaml in {folder}.",
                         fix="run Setup (step 1) and press Save, or move this notebook into your project folder "
                             "and open it from there.")


def _question(found: OutOfDateEarlier) -> dict:
    """"Go ahead anyway?" as the page shows it: what is out of date, and what going ahead means, then the lists
    that names (``messageParts`` in ``static/kit.js`` shows them one per line)."""
    return {"title": found.note, "text": found.ending(found.means)}


class StepWidget(anywidget.AnyWidget):
    """A step's GUI in the notebook (module docstring)."""

    #: The step, as ``moseq2_common.project.step_lock`` names it.
    STEP: ClassVar[str] = ""
    #: The step's name in its sentences, for a step ``moseq2_common.up_to_date.STEPS`` does not name.
    NAME: ClassVar[str] = ""
    #: The pipeline phase the step belongs to, for its colour: ``extraction``, ``pca``, ``modeling``, ``analysis``.
    PHASE: ClassVar[str] = ""
    #: The step whose exports the Export button offers (``exports/<step>/``), when it is not ``STEP``.
    EXPORTS: ClassVar[str] = ""
    #: The most bytes of an export one message to the page carries.
    EXPORT_PIECE: ClassVar[int] = 4 * 1024 * 1024

    phase = traitlets.Unicode("").tag(sync=True)
    problem = traitlets.Dict().tag(sync=True)
    lines = traitlets.List().tag(sync=True)
    exportable = traitlets.Bool(False).tag(sync=True)
    _css = static_text("kit.css")

    def __init__(self, project: Project | None = None, **kwargs):
        super().__init__(phase=self.PHASE, **kwargs)
        capture.install()
        self.project = project if project is not None else Project.at(Path.cwd())
        self.on_msg(self._on_msg)
        from moseq2_app.notebook import _state

        _state.opened(self)

    def _repr_mimebundle_(self, **kwargs):
        """The widget's view, its step's sentence as the text a saved notebook keeps (``REOPENED``), and
        ``SAVED_MARK`` in its metadata (module docstring)."""
        bundle = super()._repr_mimebundle_(**kwargs)
        if not bundle:
            return bundle
        data, metadata = bundle if isinstance(bundle, tuple) else (bundle, {})
        from moseq2_common.up_to_date import STEPS

        text = REOPENED.format(step=STEPS.get(self.STEP, self.NAME or "this step"))
        return ({**data, "text/plain": text, "text/markdown": f"_{text}_"},
                {**(metadata or {}), SAVED_MARK: {"step": self.STEP}})

    def has_project(self) -> bool:
        """Whether the project has its ``config.yaml``; when not, the problem panel says so (and stops saying
        so once it has one)."""
        missing = problem_of(no_project(Path(self.project.folder)))
        if Path(self.project.config_file).is_file():
            if self.problem == missing:
                self.problem = {}
            return True
        self.problem = missing
        return False

    def report_problem(self, error: BaseException, details: str = "") -> None:
        """Show ``error`` as the GUI's problem panel."""
        self.problem = problem_of(error, details)

    def refresh(self) -> None:
        """Read the project again (another GUI saved, or a run ended). What reading it prints is kept out of the
        cell, a warning is kept in ``lines``, and a problem is shown in the panel."""
        if not self.has_project():
            return
        from moseq2_common.up_to_date import one_walk

        reporter = _LineReporter(self)
        try:
            with reporting(reporter), capture.captured(reporter, io.StringIO()), one_walk(self.project):
                self._read()
        except Exception as error:  # noqa: BLE001 -- shown in the GUI, never as a traceback in the cell
            self.report_problem(error)
        self.exportable = bool(self.export_step) and bool(export_files(self.project, self.export_step))

    def _read(self) -> None:
        """Read what the GUI shows from the project; each step's own."""

    # ---- exports (module docstring)
    @property
    def export_step(self) -> str:
        """The step whose exports the Export button offers: ``EXPORTS``, or ``STEP``."""
        return self.EXPORTS or self.STEP

    def _on_export(self, content: Mapping) -> None:
        request = content.get("id")
        try:
            packed = export_zip(self.project, self.export_step)
        except Exception:
            self.send({"export": request, "failed": True})
            raise
        if packed is None:
            self.send({"export": request, "missing": True})
            return
        data = memoryview(packed.data)
        pieces = [data[start:start + self.EXPORT_PIECE] for start in range(0, len(data), self.EXPORT_PIECE)] or [data]
        for part, piece in enumerate(pieces):
            self.send({"export": request, "name": packed.name, "part": part, "parts": len(pieces)},
                      buffers=[piece])

    def _line(self, kind: str, text: str) -> None:
        self.lines = [*self.lines[-199:], {"kind": kind, "text": text}]

    def _on_msg(self, _widget, content, _buffers) -> None:
        handler = getattr(self, f"_on_{content.get('action')}", None)
        if handler is not None:
            try:
                handler(content)
            except Exception as error:  # noqa: BLE001 -- shown in the GUI, never as a traceback in the cell
                self.report_problem(error)
        if content.get("action") == "poll":
            self.send({"pong": True})  # the page says when these stop coming (``pollWhile`` in kit.js)


class _LineReporter:
    """Where reading a project reports outside a run: its status lines and warnings kept in ``lines``."""

    def __init__(self, widget: StepWidget):
        self._widget = widget

    def status(self, text: str) -> None:
        self._widget._line("status", text)

    def warning(self, text: str) -> None:
        self._widget._line("warning", text)

    def progress(self, label: str, total: int | None = None, *, unit: str = ""):
        return _NoBar()

    def stop_requested(self) -> bool:
        return False


class _Row:
    """The progress bar of one item's row: a run's progress labelled with the item's key, or one stage of the work
    on the item (``GuiReporter.stage_progress``), after which the row is done only when the stage is the ``last``."""

    def __init__(self, reporter: GuiReporter, key: str, total: int | None, *, stage: str | None = None,
                 last: bool = True):
        self._reporter, self._key, self._last = reporter, key, last
        self._done = 0
        #: Steps done since the row's clock began, and a clock restarted since the row last went to the page.
        self._since_clock = 0
        self._clock: list | None = None
        begun = {"stage": stage} if stage is not None else {}
        reporter.update(key, state="running", **begun, done=0, total=total, step_times=mark_step([], 0))

    def advance(self, n: int = 1) -> None:
        self._done += n
        self._since_clock += n
        self._reporter.advance(self._key, n, clock=self._clock)
        self._clock = None

    def start_clock(self) -> None:
        """Time the row from now (``moseq2_common.report.start_clock``). A row with no step done since its clock
        began reads the same timed from now, since its time left waits for steps, so the new clock goes to the
        page with the row's next step rather than as an update of its own (an extraction's second pass starts
        its clock before its first slab)."""
        clock = mark_step([], self._done)
        if self._since_clock:
            self._reporter.update(self._key, step_times=clock)
        else:
            self._clock = clock
        self._since_clock = 0

    def __enter__(self) -> _Row:
        return self

    def __exit__(self, kind, error, _traceback) -> None:
        if error is None or isinstance(error, GeneratorExit):
            if self._last:
                self._reporter.update(self._key, state="done")
        elif isinstance(error, StepStopped):
            self._reporter.update(self._key, state="stopped")
        elif isinstance(error, Exception):
            self._reporter.update(self._key, state="failed", problem=problem_of(error))


class _NoBar:
    def advance(self, n: int = 1) -> None:
        pass

    def __enter__(self) -> _NoBar:
        return self

    def __exit__(self, *exc) -> None:
        pass


class GuiReporter:
    """A step's reporter in its GUI: a progress labelled with one of the run's item keys drives that item's
    row; other bars are not drawn. Status lines and warnings are kept in the widget's ``lines``."""

    def __init__(self, widget: RunningStep, keys: Sequence[str] = ()):
        self._widget = widget
        self._keys = set(keys)

    def status(self, text: str) -> None:
        self._widget._line("status", text)

    def warning(self, text: str) -> None:
        self._widget._line("warning", text)

    def progress(self, label: str, total: int | None = None, *, unit: str = ""):
        if label in self._keys:
            return _Row(self, label, total)
        return _NoBar()

    def stage_progress(self, key: str, stage: str, total: int | None = None, *, unit: str = "",
                       last: bool = True):
        """The bar of one stage of the work on the item ``key`` (an extraction's first or second pass): its row
        says ``stage`` and counts the stage's steps from 0, and is done when the stage that is the ``last`` ends."""
        if key in self._keys:
            return _Row(self, key, total, stage=stage, last=last)
        return _NoBar()

    def stop_requested(self) -> bool:
        return self._widget._stopping.is_set()

    @contextlib.contextmanager
    def working_on(self, key: str):
        """The run's work on its item ``key`` (``moseq2_common.report.working_on``): its row is ``starting`` until
        its bar begins, and ``failed``, with the problem, or ``stopped`` when the work raises before then."""
        if key not in self._keys:
            yield
            return
        self.update(key, state="starting")
        try:
            yield
        except StepStopped:
            self._widget._update_item(key, {"state": "stopped"}, only_from="starting")
            raise
        except Exception as error:
            self._widget._update_item(key, {"state": "failed", "problem": problem_of(error)}, only_from="starting")
            raise

    def update(self, key: str, **values) -> None:
        self._widget._update_item(key, values)

    def advance(self, key: str, n: int, *, clock: list | None = None) -> None:
        """``n`` more steps on the row of ``key``; ``clock``, when given, the row's step times from a clock
        restarted since its last update (``_Row.start_clock``)."""
        self._widget._advance_item(key, n, clock=clock)


class RunningStep(StepWidget):
    """A step that does long work in the background (module docstring)."""

    sections = traitlets.List().tag(sync=True)
    saved = traitlets.Dict().tag(sync=True)
    status = traitlets.Dict().tag(sync=True)
    results = traitlets.Dict().tag(sync=True)
    run = traitlets.Dict().tag(sync=True)

    #: How many status lines and warnings ``lines`` keeps.
    KEPT_LINES = 200

    def __init__(self, project: Project | None = None, **kwargs):
        self._lock = threading.RLock()
        self._stopping = threading.Event()
        self._finished = threading.Event()
        self._finished.set()
        self._thread = None
        #: The settings the button sent while "go ahead anyway?" is open; None while it is not.
        self._asking: dict | None = None
        #: Whether the run going on, or the last, was told to go ahead while the step before was out of date.
        self._going_ahead = False
        #: The settings the run going on, or the last, started with.
        self._started_with: dict = {}
        #: The problem panel, lines and run shown before the run going on, or the last, started: shown again when
        #: it only asks whether to go ahead.
        self._shown_before: dict = {}
        #: While a start refused for a run elsewhere holding the step is shown: the panel saying so, and the run
        #: shown before that press, shown again once that run ends.
        self._refused: tuple[dict, dict] | None = None
        #: Whether the status last read showed a run of the step elsewhere (``elsewhere``).
        self._watching = False
        super().__init__(project, run={"state": "idle", "items": {}}, **kwargs)

    # ---- what a step gives
    def _work(self, settings: Mapping, reporter: GuiReporter):
        """Run the step with ``settings`` (as the page sends them), reporting to ``reporter``; its result."""
        raise NotImplementedError

    def _items(self) -> list[str]:
        """The keys of the rows a run draws."""
        return []

    def _apart(self, function, reporter, **kwargs):
        """``function(**kwargs, reporter=...)`` in a process of its own (module docstring), reported to ``reporter``;
        what it returns, or the error it raises."""
        from moseq2_common.apart import run_apart
        from moseq2_common.up_to_date import STEPS

        return run_apart(function, project_folder=self.project.folder, step=self.STEP,
                         name=STEPS.get(self.STEP, self.NAME or "This step"), reporter=reporter, **kwargs)

    def _where(self, settings: Mapping) -> str:
        return "this computer"

    def _finish(self, outcome: capture.Outcome) -> dict:
        """The final ``run`` dict for ``outcome``: a run whose step found the step before out of date did nothing,
        and asks whether to go ahead, with the page as it was before the press (module docstring)."""
        with self._lock:
            run = dict(self.run)
        error = outcome.error
        if isinstance(error, EarlierOutOfDate):
            shown = self._shown_before
            with self._lock:
                self.problem = dict(shown.get("problem") or {})
                self.lines = list(shown.get("lines") or [])
                self.status = dict(shown.get("status") or {})
            self._ask(error.found, self._started_with)
            return dict(shown.get("run") or {"state": "idle", "items": {}})
        if error is None:
            run["state"] = "finished"
        elif isinstance(error, StepStopped):
            run["state"] = "stopped"
        else:
            run["state"] = "failed"
            self.report_problem(error, outcome.details)
            if isinstance(error, StepRunning):
                self._refused = (dict(self.problem), dict(self._shown_before.get("run") or {"state": "idle",
                                                                                            "items": {}}))
        run["finished_at"] = time_of_day(datetime.now())
        return run

    # ---- going ahead while the step before is out of date (module docstring)
    def _status_of(self, found: StepStatus) -> dict:
        """The ``status`` trait for the step's status ``found``: its state and text; ``blocked``, which keeps the
        button from being pressed, only while it waits (there is nothing to run on); ``made`` while it runs or
        waits, whether it has made its outputs before, which names the button (the other states say so
        themselves); ``behind`` while the step before is out of date or running; ``question`` while "go ahead
        anyway?" is open, which closes once the step before no longer is."""
        shown = {"state": found.state, "text": found.text, "blocked": found.state == "blocked"}
        if found.state in ("running", "blocked"):
            shown["made"] = found.has_output
        if found.earlier is None:
            self._asking = None
            return shown
        shown["behind"] = found.earlier.ending(found.earlier.note)
        if self._asking is not None:
            shown["question"] = _question(found.earlier)
        return shown

    def _ask(self, found: OutOfDateEarlier, settings: Mapping) -> None:
        """Open "go ahead anyway?" for the step before, ``found``, to start with ``settings`` once answered."""
        self._asking = dict(settings)
        self.status = {**self.status, "blocked": False, "behind": found.ending(found.note),
                       "question": _question(found)}

    def _close_question(self) -> dict | None:
        """Close "go ahead anyway?"; the settings it would have started with, None when it was not open."""
        settings, self._asking = self._asking, None
        self.status = {key: value for key, value in self.status.items() if key != "question"}
        return settings

    # ---- a run of the step elsewhere (module docstring)
    def refresh(self) -> None:
        """Read the project again (``StepWidget.refresh``), then note whether its status shows a run of the step
        elsewhere (``_note_elsewhere``)."""
        super().refresh()
        self._note_elsewhere()

    def _note_elsewhere(self) -> None:
        """Mark the status ``elsewhere`` while it shows a run of the step going on that is not this GUI's, which
        holds the button and has the page ask after it (``poll_elsewhere``); once that run has ended, take away the
        panel of a start it refused, and show the run shown before that press again."""
        with self._lock:
            elsewhere = self.status.get("state") == "running" and self.run.get("state") != "running"
            if bool(self.status.get("elsewhere")) != elsewhere:
                self.status = {**self.status, "elsewhere": elsewhere}
            ended, self._watching = self._watching and not elsewhere, elsewhere
            if ended and self._refused is not None:
                panel, before = self._refused
                self._refused = None
                if self.problem == panel:
                    self.problem = {}
                    if self.run.get("state") == "failed":
                        self.run = before

    def poll_elsewhere(self) -> bool:
        """While the status shows a run of the step elsewhere, read the project again; once that run has ended,
        every other GUI open on the project reads it too. Whether the status showed one."""
        if not self.status.get("elsewhere"):
            return False
        self.refresh()
        if not self.status.get("elsewhere"):
            from moseq2_app.notebook import _state

            _state.changed(self.project, skip=self)
        return True

    def _on_go_ahead(self, _content: Mapping) -> None:
        settings = self._close_question()
        if settings is not None:
            self.start(settings, even_if_out_of_date=True)

    def _on_cancel(self, _content: Mapping) -> None:
        self._close_question()

    def _answer(self) -> bool | None:
        """What the run passes as ``even_if_out_of_date``: True when told to go ahead, else None, so a step before
        that is out of date by the time the run starts is asked about again."""
        return True if self._going_ahead else None

    # ---- running
    def start(self, settings: Mapping | None = None, *, even_if_out_of_date: bool | None = None) -> None:
        """Start the step's work in the background with ``settings`` (as the run button sends them); returns at
        once. A start while a run is going is ignored. While the step before is out of date or running, the step
        asks before any work (module docstring), unless ``even_if_out_of_date`` says to go ahead."""
        if not self._finished.is_set() or not self.has_project():
            return
        settings = dict(settings or {})
        with self._lock:
            if not self._finished.is_set():
                return
            if not self.has_project():
                return
            if "question" in self.status:
                self._close_question()
            self._going_ahead = bool(even_if_out_of_date)
            self._started_with = settings
            self._refused = None
            self._shown_before = {"problem": dict(self.problem), "lines": list(self.lines), "run": dict(self.run)}
            self.problem = {}
            self.lines = []
            self._stopping.clear()
            self._finished.clear()
            self._shown_before["status"] = dict(self.status)
            self.status = {key: value for key, value in self.status.items() if key not in ("question", "behind")} | {
                "state": "running", "text": CHECKING, "blocked": False}
            keys = self._items()
            self.run = {"state": "running", "where": self._where(settings), "checked": checked_now(),
                        "items": {key: {"state": "waiting", "done": 0, "total": None, "problem": {}} for key in keys}}
        reporter = GuiReporter(self, keys)
        self._thread = capture.in_background(lambda: self._work(settings, reporter), reporter=reporter,
                                             on_finish=self._ended)

    def stop(self) -> None:
        """Ask the run to stop at its next chunk of work."""
        self._stopping.set()

    def wait(self, timeout: float | None = None) -> dict:
        """Wait for the run to end (or ``timeout`` seconds); the ``run`` dict."""
        self._finished.wait(timeout)
        return dict(self.run)

    def _ended(self, outcome: capture.Outcome) -> None:
        try:
            run = self._finish(outcome)
        except Exception as error:  # noqa: BLE001 -- shown in the GUI
            run = {**self.run, "state": "failed"}
            self.report_problem(error, outcome.details)
        with self._lock:
            self.run = run
        from moseq2_app.notebook import _state

        if not isinstance(outcome.error, EarlierOutOfDate):  # asked before doing anything: nothing changed
            _state.changed(self.project)
        self._finished.set()
        if _state.superseded(self):
            _state.forget(self)

    def _on_start(self, content: Mapping) -> None:
        self.start(content.get("settings"))

    def _on_stop(self, _content: Mapping) -> None:
        self.stop()

    def _on_poll(self, _content: Mapping) -> None:
        self.poll_elsewhere()

    # ---- the rows, from the reporter
    def _line(self, kind: str, text: str) -> None:
        with self._lock:
            self.lines = [*self.lines[-(self.KEPT_LINES - 1):], {"kind": kind, "text": text}]

    def _checked(self) -> None:
        """Note that the page has just heard how the run going on stands (``run["checked"]``, module docstring)."""
        with self._lock:
            if self.run.get("state") == "running":
                self.run = {**self.run, "checked": checked_now()}

    def _update_item(self, key: str, values: Mapping, *, only_from: str | None = None) -> None:
        """Update the row of ``key`` with ``values``; with ``only_from``, only while the row's state is that one."""
        with self._lock:
            items = {k: dict(v) for k, v in self.run.get("items", {}).items()}
            item = items.setdefault(key, {"state": "waiting", "done": 0, "total": None, "problem": {}})
            if only_from is not None and item["state"] != only_from:
                return
            item.update(values)
            if values.get("state") == "done" and item.get("total"):
                item["done"] = item["total"]
            run = {**self.run, "items": items}
            if run.get("state") == "running":
                run["checked"] = checked_now()
            self.run = run

    def _advance_item(self, key: str, n: int, *, clock: list | None = None) -> None:
        with self._lock:
            item = self.run.get("items", {}).get(key, {})
            done = item.get("done", 0) + n
            marks = clock if clock is not None else item.get("step_times") or []
            self._update_item(key, {"done": done, "step_times": mark_step(marks, done)})
