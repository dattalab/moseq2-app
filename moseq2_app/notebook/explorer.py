"""Step 8, the Syllable explorer, as a GUI: a map of every syllable, a chart of how the picked ones differ, their
crowd movies and their tags.

``syllable_explorer()`` opens it on the project in the notebook's folder. Opening
it reads the project and writes nothing. "Status" is
``moseq2_app.status.step_status`` for ``syllable-explorer``: how many syllables
have tags, tags saved before Fit model ran again, or, while Fit model has never
run, waiting for it, when the page shows nothing else.

The page draws what ``moseq2_viz.explorer.page`` gives. The map places each
syllable so that syllables that move alike sit together (a t-SNE of their
measures), at the perplexity a slider picks, from clumped to spread out. Clicking
a dot picks it and dragging a box picks the dots inside it, into two groups of any
size: the compared syllables and those they are compared against (all syllables
while that group is empty). The map can be colored by any measure and narrowed to
the syllables with chosen tags; while it is narrowed, only the syllables it shows
can be picked, and one button compares all of them against all syllables. The
chart has a row per measure, each picked syllable's (or group's) instances drawn as a
histogram on the row's axis with its own value marked and a dashed line at the
median of every syllable's value, ordered by how far one picked syllable sits
from the middle of all syllables, or, with more, by how little the compared
group's histogram overlaps the other's; the heading row draws circular
histograms instead. With one compared syllable and more picks than the chart has
colors (six), the syllables it is compared against are pooled into one shape, as a
group's are. Under the map, each picked syllable's crowd movie, asked for
as it is picked, and its tags.

The tags start as those drawn from the measures; each change saves every
syllable's tags (``moseq2_viz.explorer.save_syllable_tags``), where every later
step reads them from, and the exports are written again shortly after
(``moseq2_viz.explorer.write_exports``).

A model whose syllables' results are missing or unfinished (a fit stopped after
the model was saved) lists "Statistics, crowd movies, groups and measures": the
four stages with each one's state, and the button computes those missing in the
background (``moseq2_viz.explorer.compute_results``, the function ``moseq2
syllable-explorer`` calls, holding Fit model's lock and this step's), each
stage's row with a bar and the time it has left; Stop ends it at its next movie
or recording, keeping what is done. When it ends, every GUI open on the project
reads it again.

The Export button downloads ``exports/syllable-explorer/``, written first so it
holds the tags as they are. What the page sends: ``start``, ``stop``, ``movie``
(``syllable``; the movie comes back in pieces of at most ``EXPORT_PIECE``
bytes, each ``{"movie": syllable, "part", "parts"}`` with its bytes, or
``{"movie": syllable, "missing": true}``) and ``export``; the tags come as the
``tags`` trait.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Mapping

import traitlets

from moseq2_app.notebook._widget import GuiReporter, RunningStep, _LineReporter, static_text
from moseq2_common import capture
from moseq2_common.project import Project
from moseq2_common.report import reporting
from moseq2_common.syllables import AFTER_FIT

__all__ = ["ExplorerWidget", "syllable_explorer"]

#: How long, in seconds, after the latest change to the tags the exports are written again.
EXPORT_AFTER = 2.0

#: "Statistics, crowd movies, groups and measures" while some are missing (Claude's drafts).
MISSING_TITLE = "Statistics, crowd movies, groups and measures"
MISSING_NONE = ("This model's syllables have no statistics, crowd movies, groups or measures yet: Fit model computes "
                "them after fitting, and this model was fitted before it did. Compute them to explore the "
                "syllables.")
MISSING_SOME = ("Some of this model's syllable results are missing or unfinished (a fit stopped before it was done "
                "with them). Compute the rest to explore the syllables.")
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


class ExplorerWidget(RunningStep):
    """The Syllable explorer's GUI (module docstring)."""

    STEP = "syllable-explorer"
    PHASE = "modeling"

    #: What ``moseq2_viz.explorer.page`` gives; empty while the step waits or the measures are missing.
    data = traitlets.Dict().tag(sync=True)
    #: The stages of the syllables' results while any is missing: ``{"key", "name", "stage", "state"}`` (``stage``
    #: as ``moseq2_viz.syllable_files.STAGES`` keys it); else empty.
    stages = traitlets.List().tag(sync=True)
    #: The picked syllables, the compared ones first (the page keeps which group each is in).
    picked = traitlets.List(traitlets.Int()).tag(sync=True)
    #: Each syllable's tags, by its number as text; the page sets it as the person changes them.
    tags = traitlets.Dict().tag(sync=True)
    #: What the page's text says, from here so it is in one place.
    words = traitlets.Dict().tag(sync=True)
    _esm = static_text("kit.js", "steps.js", "explorer.js")
    _css = static_text("kit.css", "explorer.css")

    def __init__(self, project: Project | None = None):
        self._exporting = threading.Lock()
        self._timer: threading.Timer | None = None
        #: Whether the tags are being set from the project, not by the person: nothing is saved then.
        self._reading = False
        super().__init__(project, words={"missing_title": MISSING_TITLE, "missing_none": MISSING_NONE,
                                         "missing_some": MISSING_SOME, "compute": COMPUTE})
        self.refresh()

    # ---- reading the project
    def _read(self) -> None:
        from moseq2_app.status import step_status
        from moseq2_viz import explorer

        found = step_status(self.project, self.STEP)
        self.status = self._status_of(found)
        self._reading = True
        try:
            if found.state == "blocked":
                self.data, self.stages, self.tags = {}, [], {}
                return
            missing = explorer.missing_results(self.project)
            running = self.run.get("state") == "running"
            self.data = explorer.page(self.project)
            self.stages = _stage_rows(missing) if missing or running else []
            shown = {str(item["id"]) for item in self.data.get("syllables") or []}
            self.tags = {str(s): list(own) for s, own in explorer.syllable_tags(self.project).tags.items()
                         if str(s) in shown}
        finally:
            self._reading = False

    def refresh(self) -> None:
        """Read the project again; the Export button shows whenever there are syllables, since pressing it writes
        the exports first."""
        super().refresh()
        if self.data.get("syllables"):
            self.exportable = True

    # ---- computing what is missing
    def _items(self) -> list[str]:
        return list(AFTER_FIT)

    def _work(self, settings: Mapping, reporter: GuiReporter):
        from moseq2_viz import explorer

        self.stages = _stage_rows(explorer.missing_results(self.project))
        return explorer.compute_results(self.project, reporter=_Stages(reporter))

    # ---- what the page asks
    def _on_msg(self, widget, content, buffers) -> None:
        """Each request from the page, with whatever it prints kept out of the cell."""
        reporter = _LineReporter(self)
        with reporting(reporter), capture.captured(reporter, io.StringIO()):
            super()._on_msg(widget, content, buffers)

    @traitlets.observe("tags")
    def _save_tags(self, change) -> None:
        """Save the tags the page changed, then write the exports again shortly after."""
        if self._reading or change["new"] == change["old"]:
            return
        from moseq2_viz.explorer import save_syllable_tags

        try:
            old = change["old"] or {}
            changed = {int(s): list(own or []) for s, own in change["new"].items() if old.get(s) != own}
            if not changed:
                return
            save_syllable_tags(self.project, changed)
            self._status_again()
            self._export_later()
        except Exception as error:  # noqa: BLE001 -- shown in the GUI
            self.report_problem(error)

    def _status_again(self) -> None:
        from moseq2_app.status import step_status

        self.status = self._status_of(step_status(self.project, self.STEP))

    def _on_movie(self, content: Mapping) -> None:
        """Send the page a syllable's crowd movie (module docstring)."""
        from moseq2_viz.syllable_results import crowd_movie

        syllable = int(content.get("syllable"))
        movie = crowd_movie(self.project, syllable)
        data = movie.read_bytes() if movie is not None else b""
        if not data:
            self.send({"movie": syllable, "missing": True})
            return
        view = memoryview(data)
        pieces = [view[start:start + self.EXPORT_PIECE] for start in range(0, len(view), self.EXPORT_PIECE)]
        for part, piece in enumerate(pieces):
            self.send({"movie": syllable, "part": part, "parts": len(pieces)}, buffers=[piece])

    # ---- exports
    def _write_exports(self) -> None:
        from moseq2_viz.explorer import write_exports

        with self._exporting:
            write_exports(self.project, reporter=_LineReporter(self))

    def _export_later(self) -> None:
        """Write the exports again ``EXPORT_AFTER`` seconds after the latest change, in the background."""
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
        """The exports, written first so they hold the tags as they are, then sent (``StepWidget._on_export``)."""
        if self._timer is not None:
            self._timer.cancel()
        self._write_exports()
        super()._on_export(content)


def syllable_explorer() -> ExplorerWidget:
    """Open the Syllable explorer: a map of the syllables, how the picked ones differ, their crowd movies and
    tags."""
    return ExplorerWidget()
