"""Step 10, Analysis, as a GUI: what is computed, then how the groups compare: syllable by syllable or tag by tag,
in their transitions and in their behavior overall.

``analysis()`` opens it on the project in the notebook's folder. Opening it
reads the project and computes nothing. "Computed" holds the step's status
(``moseq2_app.status.analysis_status``: not run yet, up to date, or out of date
and why, W51) and each part of the analysis (``moseq2_viz.project.PARTS``) with
whether it is up to date. While Fit model hasn't been run, or the project can't
be analyzed as it stands, the step waits, saying so, and shows nothing else.
While Fit model is out of date or running, the step says why it is out of date,
lists its parts and shows what it computed before, and its button stays live
with a note saying so and asks first whether to go ahead with the model as it is
(``moseq2_app.notebook._widget``, decision 9).

Once the analysis has run, the page draws what ``moseq2_viz.project.views``
gives for the project's model, the groups now and the view settings, every
syllable labelled with its tags from the Syllable explorer:

- the comparison settings, which every comparison follows: the point and spread
  estimates, whether each recording is shown, the significance test, the post-hoc
  test and the multiple comparisons correction (with every recording in one
  group, only the first three, since there is nothing to test);
- "How the groups differ" (with one group, "Each syllable" or "Each tag"), the
  measure chosen for every syllable, or for every tag, each recording's labels
  with every syllable under the tag counted as the tag, as the choice beside the
  measure says, with the asterisks of its test;
- "Behavioral summary", the same over each recording's mean of each measure,
  then the fingerprints (``moseq2_viz.project.figure_data``) while their part is
  up to date;
- "Transitions", each group's, in the order of the communities Fit model found
  among them, with what each cell shows as a control.

Only the choices that go together are offered (``moseq2_viz.group_stats``): the
standard error goes with the mean, a post-hoc test with its own test and only
with more than two groups, and a choice made impossible by another is changed
to one that goes with it. Each choice is saved to the project as it is made
(``config.yaml``'s ``analysis`` section), the page drawn again from it, and the
figures and exports written again a moment after the last choice
(``moseq2_viz.project.write_views``), in the background; during a run, the run
writes them as it ends. Export downloads ``exports/analyze/``.

The button, "Analyze" ("Compute again" once it has run), starts
``moseq2_viz.project.analyze``, the function ``moseq2 analyze`` runs, in the
background in the notebook's own Python, on this computer. Each part's row
follows it, the part being computed with a spinner. Stop ends the run between
parts, keeping what is done. When it ends, every GUI open on the project reads
it again.

Each request from the page is a message: ``start``, ``stop``, ``go_ahead``,
``cancel``, ``export`` and ``view`` (``key``, ``value``: a view setting chosen).
Nothing any of them prints reaches the cell.
"""

from __future__ import annotations

import dataclasses
import io
import threading
from collections.abc import Mapping

import traitlets

from moseq2_app.notebook._widget import _LineReporter, _NoBar, RunningStep, session_labels, static_text
from moseq2_common import capture
from moseq2_common.project import Project
from moseq2_common.report import reporting
from moseq2_viz.project import PARTS, SKIPPED, WROTE

__all__ = ["AnalysisWidget", "analysis"]

#: Each part's row under "Computed", by its ``PARTS`` key (Claude's drafts).
PART_NAMES = {
    "statistics": "Syllable statistics",
    "measures": "Each recording's syllable measures",
    "tag_measures": "Each recording's tag measures",
    "transition_matrices": "Transition matrices",
    "fingerprints": "Behavioral summary",
    "scalar_summary": "Speed, height and size by group",
    "group_heatmaps": "Where each group spends its time",
    "recording_heatmaps": "Where each recording spends its time",
    "transition_graph": "Transition graph",
    "usage": "How often each syllable is used",
    "views": "The comparisons' figures and exports",
}

#: The parts whose figure the page draws from the numbers the part saved (``moseq2_viz.project.figure_data``).
SHOWN_FIGURES = ("fingerprints",)

#: The view settings, in the order the page shows them, by where: the comparison settings, the measure and whether
#: syllables or tags are compared above the group chart, and the transitions' own.
COMPARISON = ("point_estimate", "spread", "show_recordings", "test", "post_hoc", "correction")
VIEW_SETTINGS = (*COMPARISON, "measure", "compare_by", "transitions")

#: What the significance test's choices are called for two groups and for more (Claude's drafts).
TEST_LABELS = {True: {"parametric": "Welch's t-test (parametric)", "nonparametric": "Mann-Whitney U (nonparametric)"},
               False: {"parametric": "One-way ANOVA (parametric)", "nonparametric": "Kruskal-Wallis (nonparametric)"}}

#: How long after the last choice the figures and exports are written again, in seconds.
WRITE_AFTER = 1.5

#: Each part's line as the run ends it, written or skipped, and the part it ends.
_ENDED = {**{WROTE.format(title=title): key for key, title in PARTS.items()},
          **{SKIPPED.format(title=title): key for key, title in PARTS.items()}}


class _AnalysisReporter:
    """The reporter the analysis runs with in its GUI: the line that ends each part ("Wrote ..." or "Up to date,
    ...") ends that part's row and starts the next. Status lines, warnings and Stop are the GUI's reporter's."""

    def __init__(self, widget: AnalysisWidget, reporter):
        self._widget, self._reporter = widget, reporter

    def status(self, text: str) -> None:
        self._reporter.status(text)
        key = _ENDED.get(text)
        if key is not None:
            self._widget._part_ended(key)

    def warning(self, text: str) -> None:
        self._reporter.warning(text)

    def progress(self, label: str, total: int | None = None, *, unit: str = ""):
        return _NoBar()

    def stop_requested(self) -> bool:
        return self._reporter.stop_requested()


def fitting(settings, groups: int):
    """``settings`` (``AnalysisOptions``) with every choice that doesn't go with the others for ``groups`` groups
    changed to one that does: the standard error, with the median, to the interquartile range; a post-hoc test
    that doesn't follow the test to none."""
    from moseq2_viz import group_stats

    changes = {}
    if settings.spread == "sem" and settings.point_estimate != "mean":
        changes["spread"] = "iqr"
    if settings.post_hoc not in group_stats.post_hocs(settings.test, max(groups, 3)):
        changes["post_hoc"] = "none"
    return dataclasses.replace(settings, **changes) if changes else settings


def controls(settings, groups: int) -> dict:
    """The page's controls for the view settings (``moseq2_common.options.gui_fields``), by key, offering only the
    choices that go with ``settings`` for ``groups`` groups: the standard error with the mean only, the test's
    choices named for two groups or for more, the post-hoc tests that follow the test. The test, the post-hoc
    test and the correction are left out with one group, and the post-hoc test with two."""
    from moseq2_common.options import gui_fields, to_gui
    from moseq2_viz import group_stats
    from moseq2_viz.options import AnalysisOptions

    values = to_gui(settings, VIEW_SETTINGS)
    found = {field["key"]: field for field in gui_fields(AnalysisOptions, VIEW_SETTINGS, values)}
    if settings.point_estimate != "mean":
        found["spread"]["choices"] = [c for c in found["spread"]["choices"] if c["value"] != "sem"]
    names = TEST_LABELS[groups == 2]
    found["test"]["choices"] = [{**c, "label": names.get(c["value"], c["label"])} for c in found["test"]["choices"]]
    allowed = group_stats.post_hocs(settings.test, max(groups, 3))
    found["post_hoc"]["choices"] = [c for c in found["post_hoc"]["choices"] if c["value"] in allowed]
    if groups < 2:
        for key in ("test", "post_hoc", "correction"):
            found.pop(key)
    elif groups == 2:
        found.pop("post_hoc")
    if settings.test == "none":
        found.pop("post_hoc", None)
        found.pop("correction", None)
    return found


class AnalysisWidget(RunningStep):
    """The Analysis step's GUI (module docstring)."""

    STEP = "analyze"
    PHASE = "analysis"

    #: Each part under "Computed", in order: ``{"key", "name", "state"}``, ``state`` ``current``, ``stale`` or
    #: ``none``; none while the step waits for Fit model.
    parts = traitlets.List().tag(sync=True)
    #: The fingerprints' numbers while their part is up to date (``moseq2_viz.steps.fingerprint_data``), by part.
    figures = traitlets.Dict().tag(sync=True)
    #: What the views draw (``moseq2_viz.project.views``); empty before the analysis has run.
    views = traitlets.Dict().tag(sync=True)
    #: The view settings' controls, by key (``controls``), and their values as the controls show them.
    controls = traitlets.Dict().tag(sync=True)
    values = traitlets.Dict().tag(sync=True)
    _esm = static_text("kit.js", "steps.js", "analysis.js")
    _css = static_text("kit.css", "analysis.css")

    def __init__(self, project: Project | None = None):
        #: Whether an analysis was started here, after which the page shows whatever the status says.
        self._ran = False
        #: What the views are drawn from (``moseq2_viz.project.view_inputs``), and the view settings shown.
        self._inputs = None
        self._settings = None
        #: The figures and exports waiting to be written again after a choice, and whether a run going on has to
        #: write them again once it ends.
        self._timer: threading.Timer | None = None
        self._write_after_run = False
        super().__init__(project)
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
        from moseq2_app.status import analysis_status
        from moseq2_viz import project as analysis

        labels = self._labels()
        judged = analysis_status(self.project, label=lambda key: labels.get(key, key))
        state = judged.status
        self.status = self._status_of(state)
        self.parts = [{"key": key, "name": PART_NAMES.get(key, key), "state": value}
                      for key, value in judged.parts.items()]
        # while Fit model is out of date or running, what was computed before still shows
        computed = any(value != "none" for value in judged.parts.values())
        shown = not self.status["blocked"] and (self._ran or state.state in ("current", "stale") or computed)
        self._inputs = analysis.view_inputs(self.project) if shown else None
        self._show(analysis.view_settings(self.project))
        self.figures = self._figures()

    def _groups(self) -> int:
        return len(self._inputs.groups) if self._inputs is not None else 0

    def _show(self, settings) -> None:
        """Draw the views with ``settings`` (``AnalysisOptions``), changed to choices that go together."""
        from moseq2_common.options import to_gui
        from moseq2_viz import project as analysis

        settings = fitting(settings, self._groups())
        self._settings = settings
        self.values = to_gui(settings, VIEW_SETTINGS)
        self.controls = controls(settings, self._groups()) if self._inputs is not None else {}
        self.views = analysis.views(self._inputs, settings)

    def _current(self) -> set[str]:
        """The parts up to date: as last read, and those a run going on has ended."""
        current = {part["key"] for part in self.parts if part["state"] == "current"}
        with self._lock:
            if self.run.get("state") == "running":
                current |= {key for key, item in (self.run.get("items") or {}).items() if item.get("state") == "done"}
        return current

    def _figures(self) -> dict:
        from moseq2_viz.project import figure_data

        if not self.views:
            return {}
        current = self._current()
        shown = {}
        for key in SHOWN_FIGURES:
            data = figure_data(self.project, key) if key in current else None
            if data is not None:
                shown[key] = data
        return shown

    # ---- running
    def start(self, settings: Mapping | None = None, *, even_if_out_of_date: bool | None = None) -> None:
        """Start the analysis in the background (``RunningStep.start``), the project read again first; nothing
        starts while it waits for a Fit model that hasn't been run, or while a run is going. While Fit model is out
        of date or running it asks first, unless ``even_if_out_of_date`` says to go ahead."""
        if not self._finished.is_set():
            return
        self.refresh()
        if self.status.get("blocked"):
            return
        super().start(settings, even_if_out_of_date=even_if_out_of_date)

    def _items(self) -> list[str]:
        return [part["key"] for part in self.parts] or list(PARTS)

    def _work(self, settings: Mapping, reporter):
        from moseq2_viz import project as analysis

        self._ran = True
        self._write_after_run = False
        self._next_part()
        return analysis.analyze(self.project, even_if_out_of_date=self._answer(),
                                reporter=_AnalysisReporter(self, reporter))

    def _next_part(self) -> None:
        """Start the first part still waiting."""
        with self._lock:
            items = self.run.get("items") or {}
            key = next((key for key, item in items.items() if item.get("state") == "waiting"), None)
        if key is not None:
            self._update_item(key, {"state": "running"})

    def _part_ended(self, key: str) -> None:
        self._update_item(key, {"state": "done"})
        if key in SHOWN_FIGURES:
            self.figures = self._figures()
        self._next_part()

    def _finish(self, outcome: capture.Outcome) -> dict:
        run = super()._finish(outcome)
        if run["state"] in ("stopped", "failed"):
            run["items"] = {key: {**item, "state": run["state"]} if item.get("state") == "running" else item
                            for key, item in (run.get("items") or {}).items()}
        return run

    def _ended(self, outcome: capture.Outcome) -> None:
        super()._ended(outcome)
        if self._write_after_run:
            self._write_after_run = False
            self._write_later()

    # ---- what the page asks
    def _on_msg(self, widget, content, buffers) -> None:
        """Each request from the page, with whatever it prints kept out of the cell."""
        reporter = _LineReporter(self)
        with reporting(reporter), capture.captured(reporter, io.StringIO()):
            super()._on_msg(widget, content, buffers)

    def _on_view(self, content: Mapping) -> None:
        """A view setting chosen: saved to the project with any other it changes, the views drawn again, and the
        figures and exports written again a moment after the last choice."""
        from moseq2_common.options import from_gui, save_settings
        from moseq2_viz.options import AnalysisOptions

        key = str(content.get("key"))
        if key not in VIEW_SETTINGS or self._settings is None:
            return
        chosen = dataclasses.replace(self._settings, **from_gui(AnalysisOptions, {key: content.get("value")}))
        changed = fitting(chosen, self._groups())
        saved = {name: getattr(changed, name) for name in VIEW_SETTINGS
                 if getattr(changed, name) != getattr(self._settings, name)}
        if not saved:
            return
        save_settings(self.project, AnalysisOptions, saved)
        self._show(changed)
        self._write_later()

    def _write_later(self) -> None:
        """Write the figures and exports again ``WRITE_AFTER`` seconds from now, in the background, unless another
        choice comes first; during a run, once it ends."""
        if self._timer is not None:
            self._timer.cancel()
        self._timer = threading.Timer(WRITE_AFTER, self._write_views)
        self._timer.daemon = True
        self._timer.start()

    def _write_views(self) -> None:
        from moseq2_viz import project as analysis

        if not self._finished.is_set():
            self._write_after_run = True
            return
        reporter = _LineReporter(self)
        try:
            with reporting(reporter), capture.captured(reporter, io.StringIO()):
                analysis.write_views(self.project, self._settings, inputs=self._inputs, reporter=reporter)
        except Exception as error:  # noqa: BLE001 -- shown in the GUI, never as a traceback in the cell
            self.report_problem(error)
        else:
            self.parts = [{**part, "state": "current"} if part["key"] == "views" else part for part in self.parts]
        from moseq2_common.exports import export_files

        self.exportable = bool(export_files(self.project, self.export_step))


def analysis() -> AnalysisWidget:
    """Open Analysis: what is computed, then how the groups compare, syllable by syllable or tag by tag, in their
    transitions and their behavior."""
    return AnalysisWidget()
