"""Step 9, Analysis, as a GUI: what is computed, then a dashboard of the syllables (name each one, watch its crowd
movie), how the groups differ, how syllables follow each other, and the figures the analysis saves.

``analysis()`` opens it on the project in the notebook's folder. Opening it
reads the project and computes nothing. "Computed" holds the step's status
(``moseq2_app.status.analysis_status``: not run yet, up to date, or out of date
and why, W51) and each part of the analysis (``moseq2_viz.project.PARTS``) with
whether it is up to date. While Fit model hasn't been run, or the project can't
be analyzed as it stands, the step waits, saying so, and shows nothing else.
While Fit model is out of date or running, the step says why it is out of date,
lists its parts and shows what it computed before, and its button stays live
with a note saying so and asks first whether to go ahead with the model as it is
(``moseq2_app.notebook._widget``, decision 9). Once the analysis
has run, the dashboard
draws what ``moseq2_viz.project.analysis_results`` gives for the project's model
and the groups now: "Syllables", those that make up 99% of the times syllables
occur, in the model's numbering, which puts the one that occurs most first, each
with a name box, its usage (its share of the times syllables occur), its median
length and, once its crowd movie is ready, Watch, which plays the movie under
its row; "How the groups differ", each group's share of frames for the
``GROUP_CHART`` most used, with standard-error whiskers; "Transitions", a grid
per group for the ``TRANSITION_CHART`` most used; "Behavioral summary" (the
fingerprints) and "Syllables that move alike" (the dendrogram), each drawn from
the numbers its part saved beside its figure
(``moseq2_viz.project.figure_data``) while the part is up to date. Every chart
drawn here is also saved by the analysis (``moseq2_viz.project.FIGURES``).

The button, "Analyze" ("Compute again" once it has run), starts
``moseq2_viz.project.analyze``, the function ``moseq2 analyze`` runs, in the
background in the notebook's own Python, on this computer. Each part's row
follows it: the part being computed has a spinner, and the crowd movies' row a
bar counting movies, with Watch appearing beside each syllable as its movie is
done (the movies are rendered in order, most used first). Stop ends the run
between parts or movies, keeping what is done. When it ends, every GUI open on
the project reads it again.

A name typed into a syllable's box is saved as it is typed (``syll_info.yaml``
in the analysis folder), with the record of saving it beside it naming the
model it names the syllables of (``moseq2_viz.labels``). Names saved for an
earlier fit of the model don't fit this one: the step shows a decision before
the name boxes (W50), "Clear the old names" or "Not now", and the boxes stay
hidden until the old names are cleared.

Each request from the page is a message: ``start``, ``stop``, ``go_ahead``,
``cancel``, ``name`` (``syllable``, ``name``), ``movie`` (``syllable``; the
movie's bytes come back), ``clear_names`` and ``not_now``. Nothing any of them prints reaches the cell.
"""

from __future__ import annotations

import io
import os
import struct
from collections.abc import Mapping
from pathlib import Path

import traitlets

from moseq2_app.notebook._widget import _LineReporter, _NoBar, RunningStep, session_labels, static_text
from moseq2_common import capture
from moseq2_common.clock import time_of_day
from moseq2_common.project import Project
from moseq2_common.report import reporting
from moseq2_viz.project import GROUP_CHART, NAMES_FILE, PARTS, SKIPPED, WROTE

__all__ = ["AnalysisWidget", "analysis"]

#: Each part's row under "Computed", by its ``PARTS`` key (Claude's drafts).
PART_NAMES = {
    "statistics": "Syllable statistics",
    "transition_matrices": "Transition matrices",
    "fingerprints": "Behavioral summary",
    "dendrogram": "Syllables that move alike",
    "share_of_frames": "How the groups differ",
    "transition_grids": "Transitions",
    "scalar_summary": "Speed, height and size by group",
    "group_heatmaps": "Where each group spends its time",
    "recording_heatmaps": "Where each recording spends its time",
    "transition_graph": "Transition graph",
    "usage": "How often each syllable is used",
    "crowd_movies": "Crowd movies",
}

#: The parts whose figure the dashboard draws from the numbers the part saved (``moseq2_viz.project.figure_data``).
SHOWN_FIGURES = ("fingerprints", "dendrogram")

#: The crowd movies' progress bar (``moseq2_viz.io.video.write_crowd_movies``); a render per group adds " ({group})".
MOVIE_BAR = "Rendering crowd movies"

#: W50: names saved for an earlier fit, a decision before the name boxes show; and its singular form (Claude's
#: draft).
EARLIER_TITLE = "Syllable names from an earlier fit"
EARLIER_TEXT = ("{n} syllables have names you gave them for the model fitted {when}. The model was fitted again since "
                "then, so each number may now be a different movement.")
EARLIER_ONE = ("1 syllable has a name you gave it for the model fitted {when}. The model was fitted again since then, "
               "so its number may now be a different movement.")
#: The same, for names saved for another model whose record gives no time it was fitted (Claude's drafts).
OTHER_TEXT = "{n} syllables have names you gave them for another model, so each number may be a different movement."
OTHER_ONE = "1 syllable has a name you gave it for another model, so its number may be a different movement."
CLEAR = "Clear the old names"
NOT_NOW = "Not now"

#: Each part's line as the run ends it, written or skipped, and the part it ends.
_ENDED = {**{WROTE.format(title=title): key for key, title in PARTS.items()},
          **{SKIPPED.format(title=title): key for key, title in PARTS.items()}}


def _whole(path: Path) -> bool:
    """Whether the movie at ``path`` is whole: its index (``moov``) is there, and its top-level boxes fill the file
    exactly. A movie still being written, or one whose writing was cut off, has no index yet, or a box (the frames,
    ``mdat``) running past the end of the file or to it unsized."""
    try:
        size = os.path.getsize(path)
        indexed = False
        with open(path, "rb") as handle:
            offset = 0
            while offset < size:
                if offset + 8 > size:
                    return False
                handle.seek(offset)
                length, kind = struct.unpack(">I4s", handle.read(8))
                if length == 1:
                    length = struct.unpack(">Q", handle.read(8))[0]
                elif length == 0:  # a box to the end of the file: the last one, written while the file is open
                    return False
                if length < 8 or offset + length > size:
                    return False
                indexed = indexed or kind == b"moov"
                offset += length
    except (OSError, struct.error):
        return False
    return indexed


def _earlier(info: Mapping) -> dict:
    """W50's decision for names saved for another fit, described by ``info`` (``count``, ``fitted``)."""
    n = int(info.get("count") or 0)
    if info.get("fitted"):
        when = time_of_day(info["fitted"], at=True)
        text = EARLIER_ONE.format(when=when) if n == 1 else EARLIER_TEXT.format(n=n, when=when)
    else:
        text = OTHER_ONE if n == 1 else OTHER_TEXT.format(n=n)
    return {"title": EARLIER_TITLE, "text": text,
            "choices": [{"action": "clear_names", "label": CLEAR}, {"action": "not_now", "label": NOT_NOW}]}


def _names_file(project: Project) -> Path:
    from moseq2_viz.project import analysis_folder

    return analysis_folder(project) / NAMES_FILE


def _save_name(project: Project, syllable: int, name: str) -> bool:
    """Save ``name`` as ``syllable``'s (an empty one clears it) in the analysis folder's names file, keeping every
    other entry, then the record of saving it, which names the model; False when there is no model to name the
    syllables of."""
    from moseq2_common.records import atomic_output
    from moseq2_common.yaml import write_yaml
    from moseq2_viz.labels import SYLLABLE_LABELS_STEP, read_syllable_labels, save_record
    from moseq2_viz.project import model_file

    model = model_file(project)
    if model is None:
        return False
    path = _names_file(project)
    saved = {}
    if path.is_file():
        for key, value in read_syllable_labels(path).items():
            try:
                saved[int(key)] = value
            except (TypeError, ValueError):
                saved[key] = value
    entry = saved.get(syllable)
    saved[syllable] = {**(entry if isinstance(entry, Mapping) else {}), "label": name}
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as temporary:
        write_yaml(saved, str(temporary))
    save_record(path, SYLLABLE_LABELS_STEP, [model], project=project)
    return True


class _MovieBar:
    """The crowd movies' bar: the crowd movies' row counts them, and each one done can be watched."""

    def __init__(self, widget: AnalysisWidget, total: int | None):
        self._widget, self._done = widget, 0
        widget._movies_done(0, total)

    def advance(self, n: int = 1) -> None:
        self._done += n
        self._widget._movies_done(self._done)

    def __enter__(self) -> _MovieBar:
        return self

    def __exit__(self, *exc) -> None:
        pass


class _AnalysisReporter:
    """The reporter the analysis runs with in its GUI: the line that ends each part ("Wrote ..." or "Up to date,
    ...") ends that part's row and starts the next, and the crowd movies' bar is that row's. Status lines, warnings
    and Stop are the GUI's reporter's."""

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
        if label == MOVIE_BAR or label.startswith(f"{MOVIE_BAR} ("):
            return _MovieBar(self._widget, total)
        return _NoBar()

    def stop_requested(self) -> bool:
        return self._reporter.stop_requested()


class AnalysisWidget(RunningStep):
    """The Analysis step's GUI (module docstring)."""

    STEP = "analyze"
    PHASE = "analysis"

    #: Each part under "Computed", in order: ``{"key", "name", "state"}``, ``state`` ``current``, ``stale`` or
    #: ``none``; none while the step waits for Fit model.
    parts = traitlets.List().tag(sync=True)
    #: The syllables whose crowd movie is ready to watch.
    movies = traitlets.List().tag(sync=True)
    #: The numbers of the figures the dashboard draws, by part (``SHOWN_FIGURES``), each while its part is up to
    #: date: ``moseq2_viz.steps.fingerprint_data``'s and ``tree_data``'s.
    figures = traitlets.Dict().tag(sync=True)
    #: The syllable names saved for this model, by syllable number (as text).
    names = traitlets.Dict().tag(sync=True)
    #: Whether the name boxes show: not while names saved for an earlier fit are kept.
    labeler = traitlets.Bool(False).tag(sync=True)
    #: W50's decision while it is open: ``{"title", "text", "choices": [{"action", "label"}]}``; else empty.
    decision = traitlets.Dict().tag(sync=True)
    _esm = static_text("kit.js", "steps.js", "analysis.js")

    def __init__(self, project: Project | None = None):
        #: Whether an analysis was started here, after which the dashboard shows whatever the status says.
        self._ran = False
        #: Whether "Not now" was pressed: names from an earlier fit are then kept, and no name box shows.
        self._later = False
        #: While crowd movies render: how many, in order, are done; None otherwise.
        self._rendered: int | None = None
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
        self._show(analysis.analysis_results(self.project) if shown else {})

    def _show(self, results: Mapping) -> None:
        """Show ``results`` (``analysis_results``): the dashboard, the names and W50's decision, the figures and the
        crowd movies ready."""
        results = dict(results)
        earlier = results.pop("earlier_names", None)
        names = results.pop("names", None) or {}
        if results:
            results["group_chart"] = GROUP_CHART
        asked = bool(earlier and earlier.get("count"))
        self.results = results
        self.names = {str(syllable): str(name) for syllable, name in names.items()}
        self.decision = _earlier(earlier) if asked and not self._later else {}
        self.labeler = bool(results) and not asked
        self.figures = self._figures()
        self.movies = self._ready()

    def _current(self) -> set[str]:
        """The parts up to date: as last read, and those a run going on has ended."""
        current = {part["key"] for part in self.parts if part["state"] == "current"}
        with self._lock:
            if self.run.get("state") == "running":
                current |= {key for key, item in (self.run.get("items") or {}).items() if item.get("state") == "done"}
        return current

    def _figures(self) -> dict:
        from moseq2_viz.project import figure_data

        if not self.results:
            return {}
        current = self._current()
        shown = {}
        for key in SHOWN_FIGURES:
            data = figure_data(self.project, key) if key in current else None
            if data is not None:
                shown[key] = data
        return shown

    def _ready(self) -> list[int]:
        """The syllables whose crowd movie can be watched: whole, for this model, and, while they render, among
        those done."""
        from moseq2_viz.project import crowd_movie

        count = len(self.results.get("syllables") or [])
        if self._rendered is not None:
            count = min(count, self._rendered)
        ready = []
        for syllable in range(count):
            movie = crowd_movie(self.project, syllable)
            if movie is not None and _whole(movie):
                ready.append(syllable)
        return ready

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
        self._show(analysis.analysis_results(self.project))
        self._next_part()
        return analysis.analyze(self.project, settings=dict(settings) or None, even_if_out_of_date=self._answer(),
                                reporter=_AnalysisReporter(self, reporter))

    def _next_part(self) -> None:
        """Start the first part still waiting; the crowd movies' row starts with none of its movies done."""
        with self._lock:
            items = self.run.get("items") or {}
            key = next((key for key, item in items.items() if item.get("state") == "waiting"), None)
        if key is None:
            return
        self._update_item(key, {"state": "running"})
        if key == "crowd_movies":
            self._rendered = 0
            self.movies = self._ready()

    def _part_ended(self, key: str) -> None:
        self._update_item(key, {"state": "done"})
        if key == "crowd_movies":
            self._rendered = None
            self.movies = self._ready()
        if key in SHOWN_FIGURES:
            self.figures = self._figures()
        self._next_part()

    def _movies_done(self, done: int, total: int | None = None) -> None:
        values = {"state": "running", "done": done}
        if total is not None:
            values["total"] = total
        self._update_item("crowd_movies", values)
        self._rendered = done
        self.movies = self._ready()

    def _finish(self, outcome: capture.Outcome) -> dict:
        run = super()._finish(outcome)
        self._rendered = None
        if run["state"] in ("stopped", "failed"):
            run["items"] = {key: {**item, "state": run["state"]} if item.get("state") == "running" else item
                            for key, item in (run.get("items") or {}).items()}
        return run

    # ---- what the page asks
    def _on_msg(self, widget, content, buffers) -> None:
        """Each request from the page, with whatever it prints kept out of the cell."""
        reporter = _LineReporter(self)
        with reporting(reporter), capture.captured(reporter, io.StringIO()):
            super()._on_msg(widget, content, buffers)

    def _on_name(self, content: Mapping) -> None:
        """Save the name typed for a syllable, while the name boxes show."""
        if not self.labeler:
            return
        syllable = int(content.get("syllable"))
        if syllable not in (self.results.get("syllables") or []):
            return
        name = str(content.get("name") or "").strip()
        if self.names.get(str(syllable), "") == name:
            return
        if _save_name(self.project, syllable, name):
            names = {key: value for key, value in self.names.items() if key != str(syllable)}
            self.names = {**names, str(syllable): name} if name else names

    def _on_movie(self, content: Mapping) -> None:
        """Send the page a syllable's crowd movie, or say there is none to watch."""
        from moseq2_viz.project import crowd_movie

        syllable = int(content.get("syllable"))
        movie = crowd_movie(self.project, syllable) if syllable in self.movies else None
        if movie is None or not _whole(movie):
            self.send({"movie": syllable, "missing": True})
            return
        self.send({"movie": syllable}, buffers=[movie.read_bytes()])

    def _on_clear_names(self, _content: Mapping) -> None:
        """W50's first choice: delete the names saved for an earlier fit, and show the name boxes."""
        from moseq2_viz.labels import remove_labels

        if not self.decision and not self._later:
            return
        remove_labels(_names_file(self.project))
        self._later = False
        self.refresh()

    def _on_not_now(self, _content: Mapping) -> None:
        """W50's second choice: keep the names saved for an earlier fit, and the name boxes hidden."""
        self._later = True
        self.decision = {}


def analysis() -> AnalysisWidget:
    """Open Analysis: what is computed, then the syllables, how the groups differ, and transitions."""
    return AnalysisWidget()
