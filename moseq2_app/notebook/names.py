"""Step 8, Name syllables, as a GUI: each group of similar syllables with its crowd movies playing in step, and a
name box for every syllable.

``name_syllables()`` opens it on the project in the notebook's folder. Opening it
reads the project and writes nothing. "Status" is
``moseq2_app.status.step_status`` for ``name-syllables``: how many syllables have
names, names given before Fit model ran again, or, while Fit model has never
run, waiting for it, when the page shows nothing else.

"Syllables" is what ``moseq2_viz.names.page`` gives: the syllables every view
shows (the n that make up 99% of the times syllables occur), group by group,
most central syllable first, then the syllables in no group. Each group's crowd
movies play side by side in step, as one movie (``syllable_results.group_movie``),
which the page asks for as the group comes into view; each syllable has its key
numbers (usage, median duration, speed, height) and a name box. A name is saved
as it is typed (``moseq2_viz.labels.save_syllable_names``), where every later
step reads names from, and the exports are written again shortly after
(``moseq2_viz.names.write_spreadsheet``). A threshold over the groups cuts them
again at another value (``cut``), for exploring: nothing is saved, and the
groups go back to the fit's with "Back to the fit's groups". A note names the
recordings Apply model labelled after the fit, which the numbers and movies
leave out.

While names given for an earlier fit, or another model, are kept, the name
boxes are greyed out and a panel says so, with "Clear the old names", which
deletes them (``moseq2_viz.labels.clear_earlier_names``).

A model fitted before Fit model's run computed the syllables' results (or a run
stopped after the model was saved) has none, or some: "Statistics, crowd movies
and groups" then lists the four stages with each one's state, and the button
computes those missing in the background (``moseq2_viz.names.compute_results``,
the function ``moseq2 name-syllables`` calls, holding Fit model's lock and this
step's), each stage's row with a bar and the time it has left; Stop ends it at
its next movie or recording, keeping what is done. When it ends, every GUI open
on the project reads it again.

The Export button downloads ``exports/name-syllables/``, written first so it
holds the names as they are. What the page sends: ``start``, ``stop``, ``name``
(``syllable``, ``name``), ``cut`` (``tau``, None for the fit's), ``movie``
(``key``, ``syllables``; the movie comes back in pieces of at most
``EXPORT_PIECE`` bytes, each ``{"movie": key, "part", "parts"}`` with its bytes,
or ``{"movie": key, "missing": true}``), ``clear_names`` and ``export``.
"""

from __future__ import annotations

import io
import queue
import threading
from collections.abc import Mapping

import traitlets

from moseq2_app.notebook._widget import GuiReporter, RunningStep, _LineReporter, session_labels, static_text
from moseq2_common import capture
from moseq2_common.project import Project
from moseq2_common.report import reporting
from moseq2_common.syllables import AFTER_FIT

__all__ = ["NamesWidget", "name_syllables"]

#: How long, in seconds, after the latest name is saved the exports are written again.
EXPORT_AFTER = 2.0

#: What the page says (Claude's drafts, for John): its lead, the threshold's label and notes, the groups' titles.
LEAD = ("Now it's your job to check that each syllable is one movement that makes sense, and to give it a name. "
        "Similar syllables are grouped together to make that easier: each group's crowd movies play side by side, "
        "in step. Names are saved as you type, and every later step uses them.")
CUT_LABEL = "How often syllables must be grouped together to share a group"
CUT_HELP = ("The grouping was tried many times; at a higher share only syllables almost always put together share a "
            "group, at a lower one groups grow.")
CUT_AT_FIT = "These are the groups found when the model was fitted, at {percent}."
CUT_MOVED = ("Groups at {percent}, for exploring: the groups saved with the model and in the exports stay at "
             "{fitted}.")
ADDED = ("The numbers and movies here come from the recordings the model was fitted to. {which} labelled with the "
         "model afterwards (Apply model), so {they} not in them.")
#: The earlier names' panel (W50's form, Claude's drafts).
EARLIER_TITLE = "Syllable names from an earlier fit"
EARLIER_TEXT = ("The {count} saved in {file} were given for the model fitted {when}, and the model was fitted again "
                "since, so each number may now be a different movement. Clear them to name this model's syllables; "
                "copy {file} somewhere safe first if you want to keep them.")
OTHER_TEXT = ("The {count} saved in {file} were given for another model, so each number may be a different movement. "
              "Clear them to name this model's syllables; copy {file} somewhere safe first if you want to keep them.")
CLEAR = "Clear the old names"
#: "Statistics, crowd movies and groups" while some are missing (Claude's drafts).
MISSING_TITLE = "Statistics, crowd movies and groups"
MISSING_NONE = ("This model's syllables have no statistics, crowd movies or groups yet: Fit model computes them after "
                "fitting, and this model was fitted before it did. Compute them to name the syllables.")
MISSING_SOME = ("Some of this model's syllable results are missing or unfinished (a fit stopped before it was done "
                "with them). Compute the rest to name every syllable.")
COMPUTE = "Compute"


def _stage_rows(missing) -> list[dict]:
    from moseq2_viz.syllable_files import STAGES

    return [{"key": label, "name": label, "stage": key, "state": "none" if key in missing else "current"}
            for key, label in STAGES.items()]


class _Stages:
    """The compute run's reporter: a stage up to date (``syllable_results.SKIPPED``) marks its row done; the rest
    goes to the GUI's reporter."""

    def __init__(self, reporter: GuiReporter):
        from moseq2_viz.syllable_files import STAGES
        from moseq2_viz.syllable_results import SKIPPED, TITLES

        self._reporter = reporter
        self._skipped = {SKIPPED.format(title=TITLES[key]): label for key, label in STAGES.items()}

    def status(self, text: str) -> None:
        if text in self._skipped:
            self._reporter.update(self._skipped[text], state="done")
        self._reporter.status(text)

    def __getattr__(self, name):
        return getattr(self._reporter, name)


class NamesWidget(RunningStep):
    """The Name syllables step's GUI (module docstring)."""

    STEP = "name-syllables"
    PHASE = "modeling"

    #: What ``moseq2_viz.names.page`` gives, as the page draws it: ``syllables``, ``groups``, ``tau``,
    #: ``fitted_tau``, ``added`` (the recordings by folder), ``version`` (changes when the movies are made again);
    #: empty while the step waits.
    page = traitlets.Dict().tag(sync=True)
    #: The stages of the syllables' results while any is missing: ``{"key", "name", "stage", "state"}`` (``stage``
    #: as ``moseq2_viz.syllable_files.STAGES`` keys it); else empty.
    stages = traitlets.List().tag(sync=True)
    #: The names saved for this model, by syllable number (as text).
    names = traitlets.Dict().tag(sync=True)
    #: Whether the name boxes take names: not while names given for an earlier fit are kept.
    naming = traitlets.Bool(False).tag(sync=True)
    #: The earlier names' panel while they are kept: ``{"title", "text", "choices": [{"action", "label"}]}``.
    decision = traitlets.Dict().tag(sync=True)
    #: What the page's text says, from here so it is in one place.
    words = traitlets.Dict().tag(sync=True)
    _esm = static_text("kit.js", "steps.js", "names.js")

    def __init__(self, project: Project | None = None):
        #: The cut the groups are shown at; None for the fit's.
        self._tau: float | None = None
        self._exporting = threading.Lock()
        self._timer: threading.Timer | None = None
        self._movies: queue.Queue = queue.Queue()
        self._mover: threading.Thread | None = None
        super().__init__(project, words={"lead": LEAD, "cut_label": CUT_LABEL, "cut_help": CUT_HELP,
                                         "cut_at_fit": CUT_AT_FIT, "cut_moved": CUT_MOVED,
                                         "missing_title": MISSING_TITLE, "missing_none": MISSING_NONE,
                                         "missing_some": MISSING_SOME, "compute": COMPUTE})
        self.refresh()

    # ---- reading the project
    def _labels(self) -> dict:
        from moseq2_common.bookkeeping import load

        try:
            keys = list(load(self.project).sessions)
        except Exception:  # noqa: BLE001 -- a project that lists no sessions yet names none
            keys = []
        return session_labels(keys)

    def _read(self) -> None:
        from moseq2_app.status import step_status
        from moseq2_viz import labels as names_files
        from moseq2_viz import names

        labels = self._labels()
        found = step_status(self.project, self.STEP, label=lambda key: labels.get(key, key))
        self.status = self._status_of(found)
        if found.state == "blocked":
            self.page, self.stages, self.names, self.decision, self.naming = {}, [], {}, {}, False
            return
        shown = names.page(self.project, self._tau)
        saved = names_files.syllable_names(self.project)
        self.page = self._page(shown, labels)
        running = self.run.get("state") == "running"
        self.stages = _stage_rows(shown.missing) if shown.missing or running else []
        self.names = {str(syllable): name for syllable, name in saved.names.items()}
        self.decision = _earlier(saved) if saved.earlier else {}
        self.naming = bool(shown.syllables) and not saved.earlier

    def _page(self, shown, labels: Mapping) -> dict:
        from moseq2_viz.syllable_files import GROUP_MOVIES, results_folder, stage_record

        if not shown.syllables:
            return {}
        record = stage_record(results_folder(self.project), GROUP_MOVIES)
        version = str(record.stat().st_mtime_ns) if record.is_file() else ""
        added = [labels.get(key, key) for key in shown.added]
        return {"syllables": shown.syllables, "groups": shown.groups, "tau": shown.tau,
                "fitted_tau": shown.fitted_tau, "added": added, "added_text": _added_text(added) if added else "",
                "version": version}

    def refresh(self) -> None:
        """Read the project again; the Export button shows whenever there are syllables, since pressing it writes
        the exports first."""
        super().refresh()
        if self.page.get("syllables"):
            self.exportable = True

    # ---- computing what is missing
    def _items(self) -> list[str]:
        return list(AFTER_FIT)

    def _work(self, settings: Mapping, reporter: GuiReporter):
        from moseq2_viz import names

        self.stages = _stage_rows(names.missing_results(self.project))
        return names.compute_results(self.project, reporter=_Stages(reporter))

    # ---- what the page asks
    def _on_msg(self, widget, content, buffers) -> None:
        """Each request from the page, with whatever it prints kept out of the cell."""
        reporter = _LineReporter(self)
        with reporting(reporter), capture.captured(reporter, io.StringIO()):
            super()._on_msg(widget, content, buffers)

    def _on_name(self, content: Mapping) -> None:
        """Save the name typed for a syllable, then write the exports again shortly after."""
        from moseq2_viz.labels import save_syllable_names

        if not self.naming:
            return
        syllable = int(content.get("syllable"))
        if syllable not in {item["syllable"] for item in self.page.get("syllables") or []}:
            return
        name = str(content.get("name") or "").strip()
        if self.names.get(str(syllable), "") == name:
            return
        saved = save_syllable_names(self.project, {syllable: name})
        self.names = {str(s): n for s, n in saved.items()}
        self._status_again()
        self._export_later()

    def _status_again(self) -> None:
        from moseq2_app.status import step_status

        labels = self._labels()
        self.status = self._status_of(step_status(self.project, self.STEP, label=lambda key: labels.get(key, key)))

    def _on_cut(self, content: Mapping) -> None:
        """Show the groups at another cut (``tau``), or at the fit's (None)."""
        from moseq2_viz import names

        tau = content.get("tau")
        self._tau = None if tau is None else min(1.0, max(0.0, float(tau)))
        if self._tau is not None and self.page.get("fitted_tau") is not None \
                and abs(self._tau - float(self.page["fitted_tau"])) < 1e-9:
            self._tau = None
        self.page = self._page(names.page(self.project, self._tau), self._labels())

    def _on_clear_names(self, _content: Mapping) -> None:
        """Delete the names given for an earlier fit, and let the name boxes take names."""
        from moseq2_viz.labels import clear_earlier_names

        if not self.decision:
            return
        clear_earlier_names(self.project)
        self.refresh()

    def _on_movie(self, content: Mapping) -> None:
        """Make or read a group's movie in the background, then send it to the page (module docstring)."""
        self._movies.put((str(content.get("key")), [int(s) for s in content.get("syllables") or []]))
        if self._mover is None or not self._mover.is_alive():
            self._mover = threading.Thread(target=self._send_movies, daemon=True)
            self._mover.start()

    def _send_movies(self) -> None:
        from moseq2_viz.syllable_results import group_movie

        while True:
            try:
                key, syllables = self._movies.get(timeout=1.0)
            except queue.Empty:
                return
            reporter = _LineReporter(self)
            try:
                with reporting(reporter), capture.captured(reporter, io.StringIO()):
                    movie = group_movie(self.project, syllables) if syllables else None
                data = movie.read_bytes() if movie is not None and movie.is_file() else b""
            except Exception as error:  # noqa: BLE001 -- shown in the GUI
                self.report_problem(error)
                data = b""
            if not data:
                self.send({"movie": key, "missing": True})
                continue
            view = memoryview(data)
            pieces = [view[start:start + self.EXPORT_PIECE] for start in range(0, len(view), self.EXPORT_PIECE)]
            for part, piece in enumerate(pieces):
                self.send({"movie": key, "part": part, "parts": len(pieces)}, buffers=[piece])

    # ---- exports
    def _write_exports(self) -> None:
        from moseq2_viz.names import write_spreadsheet

        with self._exporting:
            write_spreadsheet(self.project, reporter=_LineReporter(self))

    def _export_later(self) -> None:
        """Write the exports again ``EXPORT_AFTER`` seconds after the latest name, in the background."""
        if self._timer is not None:
            self._timer.cancel()

        def write():
            try:
                self._write_exports()
            except Exception as error:  # noqa: BLE001 -- shown in the GUI
                self.report_problem(error)

        self._timer = threading.Timer(EXPORT_AFTER, write)
        self._timer.daemon = True
        self._timer.start()

    def _on_export(self, content: Mapping) -> None:
        """The exports, written first so they hold the names as they are, then sent (``StepWidget._on_export``)."""
        if self._timer is not None:
            self._timer.cancel()
        self._write_exports()
        super()._on_export(content)


def _added_text(added) -> str:
    from moseq2_common.errors import with_list

    which = (f"{added[0]} was" if len(added) == 1 else f"{added[0]} and {added[1]} were" if len(added) == 2
             else f"The {len(added)} recordings listed below were")
    return with_list(ADDED.format(which=which, they="it is" if len(added) == 1 else "they are"), added)


def _count(n: int) -> str:
    return "name of 1 syllable" if n == 1 else f"names of {n} syllables"


def _earlier(saved) -> dict:
    """The earlier names' panel for ``saved`` (``moseq2_viz.labels.SyllableNames``)."""
    from moseq2_common.clock import time_of_day

    earlier = saved.earlier
    count = _count(int(earlier.get("count") or 0))
    fitted = earlier.get("fitted")
    text = (EARLIER_TEXT.format(count=count, file=saved.file, when=time_of_day(fitted, at=True)) if fitted
            else OTHER_TEXT.format(count=count, file=saved.file))
    return {"title": EARLIER_TITLE, "text": text, "choices": [{"action": "clear_names", "label": CLEAR}]}


def name_syllables() -> NamesWidget:
    """Open Name syllables: each group of similar syllables, with their crowd movies and a name box for each."""
    return NamesWidget()
