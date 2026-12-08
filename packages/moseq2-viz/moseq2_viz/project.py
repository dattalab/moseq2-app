"""Analysis in a project: the project layer.

``analyze(project)`` is the Analysis step, which ``moseq2 analyze`` calls. It
analyzes the project's model (the current model ``moseq2-project.yaml`` names,
``models/model.p`` as Fit model writes it) for the included recordings the model
labels, each in the group ``config.yaml`` gives it, and writes everything into
the model's analysis folder (``analysis_folder``: ``models/model/``):

- ``moseq_df`` and ``stats_df``, each as ``.parquet`` and ``.csv``;
- each group's transition matrix and syllable counts (``.csv``, the group named
  in the file name by ``steps.group_file_names``);
- figures in ``plots/``, each as ``.png`` and ``.pdf`` with its record: the
  fingerprints and the syllable dendrogram, each with the numbers it draws
  beside it (``.json``, which the notebook's Analysis step draws from,
  ``figure_data``), the transition matrices, the share of frames by group and
  the transition grids (the charts the notebook's Analysis step draws, from
  ``analysis_results``), and the figures 1.x's plotting commands drew (scalar
  summary, group and per-recording position heatmaps, transition graph, usage
  plot);
- a crowd movie of each syllable (``crowd_movies/``), most used first; one
  deleted by hand makes the crowd movies out of date, so the next run renders
  them again.

Syllables are numbered as the model numbers them, everywhere in it: by how many
times each occurred in the recordings it was fitted to, the one that occurred
most numbered 0 (``moseq2_common.syllables``, 1.x's "usage sort"). A model
fitted before labels other recordings in its own numbering, so a syllable has
the same number in every project the model labels. The analysis covers
syllables 0 to n - 1, the n that make up 99% of the times syllables occur
(``covering``), as 1.x counted.

It works in parts (``PARTS``), each written with its record beside its main
output, by the file layer (``moseq2_viz.steps``). In order, each part is skipped
when its record shows it up to date: written from the same model and
extractions, matched by the run that wrote them or their content and never by
file time, with the same settings and, for a part that uses the groups, the same
group for each recording. The run says, part by part, what it wrote and what it
skipped. Changing a recording's group redoes every part but the dendrogram and
the crowd movies (unless those are rendered per group); fitting the model again
redoes them all.

Before any work it asks, while Fit model is out of date or running, whether to
go ahead with the model as it is (``moseq2_common.project.EarlierOutOfDate``,
answered by ``even_if_out_of_date``, decision 9), and does nothing when told
not to; saves the crowd-movie settings typed for the run to ``config.yaml``'s
``crowd_movies`` section; stops when the project has no model (W47), when it
leaves out every recording, or when the model labels none of those it includes;
and holds the step's lock (``step_lock``). The recordings
``config.yaml``'s ``exclude`` lists are left out of every part. With every
recording in one group it warns and leaves out the share of frames by group
(W48); it names the recordings whose group changed since the model was fitted,
and leaves syllable names given for another fit of the model out of the
figures, saying so (W50). It ends with W49.

``status`` says whether the analysis is up to date, and why not (W51), or,
when the project can't be analyzed as it stands, what ``analyze`` would stop
with; ``status_by_part`` adds each part's own state; ``analysis_results`` and
``figure_data`` are what the notebook's Analysis step draws; ``crowd_movie``
finds a syllable's crowd movie, and ``FIGURES`` names each part's figure in
``plots/``.

The file layer is reached through its module (``steps.make_df``), never by a name
imported from it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import time
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from os.path import abspath
from pathlib import Path

import numpy as np

from moseq2_common import capture, report, syllables
from moseq2_common.bookkeeping import BookkeepingError, load, resolve_path, session_index, sessions_folder
from moseq2_common.clock import time_of_day
from moseq2_common.errors import ExpectedError
from moseq2_common.options import read_settings, save_settings, setting_fields
from moseq2_common.project import Project, StepStatus, check_not_old, earlier_out_of_date, going_ahead, step_lock
from moseq2_common.records import Record, check_inputs, fingerprint, record_text, run_of, start_record
from moseq2_common.report import Reporter, reporting
from moseq2_common.yaml import read_yaml
from moseq2_viz import labels as syllable_labels
from moseq2_viz import steps
from moseq2_viz.options import (CROWD_MOVIE_STAGE, CrowdMovieOptions, HeatmapOptions, ScalarSummaryOptions,
                                StatsPlotOptions, TransitionGraphOptions)

__all__ = ["ANALYZE_SETTINGS", "CROWD_MOVIES", "FIGURES", "GROUP_CHART", "MODEL_FILE", "NAMES_FILE", "PARTS", "PLOTS",
           "SHARE", "TRANSITION_CHART", "AnalysisRun", "AnalysisStatus", "analysis_folder", "analysis_results",
           "analyze", "covering", "crowd_movie", "figure_data", "model_file", "status", "status_by_part"]

#: Where Fit model writes the project's model, for a project whose ``moseq2-project.yaml`` names none.
MODEL_FILE = "models/model.p"
#: The share of the times syllables occur that the analysis's syllables make up.
SHARE = 0.99
#: How many syllables, most used first, the share-of-frames chart and the transition grids show.
GROUP_CHART = 12
TRANSITION_CHART = 8
#: In the analysis folder: the figures, the crowd movies, and the syllable names the notebook saves.
PLOTS = "plots"
CROWD_MOVIES = "crowd_movies"
NAMES_FILE = "syll_info.yaml"

#: The crowd-movie settings ``analyze`` takes: every one but those that choose and number the syllables, which are
#: the analysis's (the syllables making up 99% of the times syllables occur, in the model's numbering).
ANALYZE_SETTINGS = tuple(name for name in setting_fields(CrowdMovieOptions)
                         if name not in ("max_syllable", "n_explained", "specific_syllable", "sort", "count"))

#: The parts of the analysis, in the order they are written, each as the run names it.
PARTS = {
    "statistics": "the syllable statistics (moseq_df and stats_df)",
    "transition_matrices": "the transition matrices",
    "fingerprints": "the fingerprints",
    "dendrogram": "the syllable dendrogram",
    "share_of_frames": "the share of frames by group",
    "transition_grids": "the transition grids",
    "scalar_summary": "the scalar summary",
    "group_heatmaps": "the group position heatmaps",
    "recording_heatmaps": "the position heatmap of each recording",
    "transition_graph": "the transition graph",
    "usage": "the usage plot",
    "crowd_movies": "the crowd movies",
}

#: Each part's figure in ``plots/``, by the stem its ``.png``, ``.pdf`` and record share.
FIGURES = {
    "transition_matrices": "transition_matrices",
    "fingerprints": "moseq_fingerprint",
    "dendrogram": "syllable_dendrogram",
    "share_of_frames": "share_of_frames",
    "transition_grids": "transitions_most_used",
    "scalar_summary": "scalars_summary",
    "group_heatmaps": "group_heat_map",
    "recording_heatmaps": "session_heat_map",
    "transition_graph": "transitions",
    "usage": "syll_stat",
}


@dataclass(frozen=True)
class AnalysisRun:
    """What ``analyze`` did."""

    folder: Path
    #: The recordings analyzed, by session key, and their groups.
    recordings: list[str]
    groups: list[str]
    #: How many syllables the analysis covers.
    syllables: int
    #: The parts written and those skipped as up to date (``PARTS`` keys).
    written: list[str]
    skipped: list[str]
    seconds: float


@dataclass(frozen=True)
class AnalysisStatus:
    """The analysis's status (``status``) and each part's own (``status_by_part``)."""

    status: StepStatus
    #: Each part a run would write now (``PARTS`` keys, in order): ``current`` (up to date), ``stale`` (out of date)
    #: or ``none`` (not written yet). Empty when there is no model, or none that can be read.
    parts: dict[str, str]


# ------------------------------------------------------------------------------- wording

#: W47: no model to analyze.
NO_MODEL = "`moseq2 analyze` analyzes the project's model, and this project has none yet."
NO_MODEL_FIX = "fit one with `moseq2 fit-model` (or the notebook's Fit model step) first."
#: W48: every recording in one group.
ONE_GROUP = ("Every recording is in group {group}, so there are no groups to compare, and the group comparisons are "
             "left out.")
ONE_GROUP_FIX = ("give the recordings their groups with `moseq2 assign-groups` (or the notebook's Assign groups "
                 "step), then run `moseq2 analyze` again.")
#: W49: the closing line.
CLOSING = ("Analyzed {recordings} in {groups} ({syllables} syllables) in {duration}: {written} written, {skipped} "
           "already up to date. They are in {folder}.")
#: W50: syllable names given for another fit.
EARLIER_NAMES = ("The syllable names were given for the model fitted {date} and are left out of the figures. Clear "
                 "them in the notebook's Analysis step to name this model's syllables.")
OTHER_NAMES = ("The syllable names were given for another model and are left out of the figures. Clear them in the "
               "notebook's Analysis step to name this model's syllables.")
#: The recordings whose group changed since the fit (said before the analysis).
GROUPS_CHANGED = ("{n} sessions are in a different group now than when {model} was fit: {listed}. The analysis uses "
                  "the groups in config.yaml.")
#: Each part as it is written or skipped (Claude's drafts).
WROTE = "Wrote {title}."
SKIPPED = "Up to date, so not computed again: {title}."
#: The model labels none of the included recordings (Claude's draft).
NOTHING_LABELLED = ("The model labels none of the {n} recordings this project includes, so there is nothing to "
                    "analyze: it was fitted to other recordings.")
NOTHING_LABELLED_FIX = "fit the model to these recordings with `moseq2 fit-model`, then run `moseq2 analyze` again."
#: Every recording left out (Claude's draft).
NOTHING_INCLUDED = "This project leaves out all {n} of its recordings, so there is nothing to analyze."
NOTHING_INCLUDED_ONE = "This project leaves out its only recording, so there is nothing to analyze."
NOTHING_INCLUDED_FIX = ("include the recordings to analyze again in the notebook's Setup step, or with `moseq2 setup "
                        "--include RECORDING` for each one, then run `moseq2 analyze` again.")
#: W51: the step's status.
NOT_RUN = "Not run yet."
CURRENT = "Up to date: {recordings} in {groups}, {when}."
MODEL_AGAIN = "Out of date: the model was fitted again since it ran."
GROUPS_AGAIN = "Out of date: groups changed since it ran ({keys})."
WAITING = "Waiting for Fit model, which hasn't been run yet. Run it first."
#: The step's other out-of-date statuses (Claude's drafts, after W43's).
LEFT_OUT = "Out of date: {keys} {verb} left out after it ran."
INCLUDED = "Out of date: {keys} {verb} included again since it ran."
EXTRACTED_AGAIN = "Out of date: recordings were extracted again since it ran."
SETTINGS_AGAIN = "Out of date: its settings changed since it ran ({names})."
SCORES_AGAIN = "Out of date: Scores and changepoints ran again since it ran."
NAMES_AGAIN = "Out of date: the syllable names changed since it ran."
UNFINISHED = "Out of date: it stopped before it finished, or some of its results are missing."
#: The status when the project can't be analyzed as it stands, saying why, or can't be read (Claude's drafts).
CANT_ANALYZE = "Can't be analyzed. {problem}"
CANT_ANALYZE_FIX = " To fix it: {fix}"
UNREADABLE = ("Can't tell whether it is up to date: reading the project and its model failed ({error}). Run it "
              "(`moseq2 analyze`, or Analyze) to see the whole problem.")


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _were(keys: Sequence[str]) -> str:
    return "was" if len(keys) == 1 else "were"


# ------------------------------------------------------------------------------- where things are


def model_file(project: Project) -> Path | None:
    """The project's model: the current model ``moseq2-project.yaml`` names, else ``MODEL_FILE``; None when that
    file does not exist."""
    try:
        current = load(project).models.get("current")
    except BookkeepingError:
        current = None
    path = resolve_path(project, current) if current else Path(project.folder) / MODEL_FILE
    return path if path.is_file() else None


def analysis_folder(project: Project) -> Path:
    """The folder the project's model is analyzed into: the one ``moseq2-project.yaml`` names for the current model,
    else the model's path without its extension (``models/model/`` for ``models/model.p``)."""
    try:
        models = load(project).models
    except BookkeepingError:
        models = {}
    current = models.get("current") or MODEL_FILE
    stored = (models.get("analysis") or {}).get(current)
    return resolve_path(project, stored if stored else os.path.splitext(current)[0])


def _scores_file(project: Project) -> Path:
    try:
        stored = load(project).pca.get("scores")
    except BookkeepingError:
        stored = None
    return resolve_path(project, stored) if stored else Path(project.folder) / "_pca" / "pca_scores.h5"


def covering(labels: Sequence[np.ndarray], share: float = SHARE) -> int:
    """How many syllables, counted from 0, make up ``share`` of the times syllables occur in ``labels`` (in the
    model's numbering, labels below 0 no syllable): the smallest n for which syllables 0 to n - 1 occur at least
    that share of the time, as 1.x counted (``moseq2_common.syllables.covering``). With the labels the model was
    fitted to, these are the n syllables that occur most."""
    return syllables.covering(labels, share)


# ------------------------------------------------------------------------------- what the analysis reads


@dataclass
class _Context:
    project: Project
    folder: Path
    model: Path
    scores: Path
    #: The recordings analyzed, by session key, in recording order, with their uuid, group and extraction.
    keys: list[str]
    uuids: dict[str, str]
    groups: dict[str, str]
    extractions: list[Path]
    #: The model: its labels in its own numbering (by the uuid each labels), the number the fit first gave each
    #: syllable, its fps.
    labels: dict[str, np.ndarray]
    ordering: list[int]
    fps: float
    fitted_groups: dict[str, str]
    syllables: int
    #: The syllable names to draw, and the names file when they are drawn.
    names: dict[int, str]
    names_file: Path | None
    #: Why the names file is not drawn: None when it is, or there is none.
    names_problem: str | None
    #: Names given for another fit: how many syllables they name, and when that model was fitted (ISO, or None when
    #: its record says no time); None when there are none.
    earlier_names: dict | None = None

    @property
    def by_uuid(self) -> dict[str, str]:
        return {self.uuids[key]: self.groups[key] for key in self.keys}

    @property
    def group_names(self) -> list[str]:
        return sorted(set(self.groups.values()))


def _index(project: Project, *, quiet: bool) -> dict:
    """``session_index(project)``; what reading it prints (recordings left out, names that are not recordings)
    becomes status lines of the running step, or nothing when ``quiet``."""
    sessions_folder(project)  # stops, saying why, when moseq2-project.yaml lists no sessions or can't be read
    printed = io.StringIO()
    capture.install()
    with capture.captured(report.current(), printed):  # this thread's printing only
        index = session_index(project)
    if not quiet:
        for line in printed.getvalue().splitlines():
            if line.strip():
                report.current().status(line)
    return index


def _load_model(path: Path) -> tuple[dict[str, np.ndarray], list[int], float, dict[str, str]]:
    """The model's labels in its own numbering, by uuid; the number the fit first gave each syllable; the model's
    fps; the group each recording was fitted in."""
    from moseq2_viz.model.util import model_numbering, parse_model_results

    model = parse_model_results(str(path))
    uuids = [str(uuid) for uuid in model.get("train_list", model["keys"])]
    labels, ordering = model_numbering({**model, "labels": [np.asarray(item) for item in model["labels"]]})
    fps = float((model.get("run_parameters") or {}).get("fps") or 30.0)
    fitted = {str(uuid): str(group) for uuid, group in ((model.get("metadata") or {}).get("groups") or {}).items()}
    return dict(zip(uuids, labels)), [int(s) for s in ordering], fps, fitted


def _named(path: Path) -> dict[int, str]:
    """The syllables the names file at ``path`` gives a name, with their names; none when it can't be read."""
    try:
        saved = syllable_labels.read_syllable_labels(path)
    except Exception:  # noqa: BLE001 -- a names file that can't be read names nothing
        return {}
    names = {}
    for key, value in saved.items():
        label = value.get("label") if isinstance(value, Mapping) else value
        with contextlib.suppress(TypeError, ValueError):
            if label:
                names[int(key)] = str(label)
    return names


def _names(folder: Path, model: Path, project: Project) -> tuple[dict[int, str], Path | None, str | None, dict | None]:
    """The syllable names saved in the analysis folder that fit ``model``, and their file; with names given for
    another fit, none, what to say about them (W50), and how many there are with when that model was fitted."""
    path = folder / NAMES_FILE
    if not path.is_file():
        return {}, None, None, None
    if syllable_labels.stale_syllable_labels(path, model, project) is not None:
        entry = (syllable_labels.labelled_in(path) or [{}])[0]
        ended = (entry.get("run") or {}).get("ended")
        earlier = {"count": len(_named(path)), "fitted": str(ended) if ended else None}
        if ended:
            date = datetime.fromisoformat(str(ended)).strftime("%Y-%m-%d")
            return {}, None, EARLIER_NAMES.format(date=date), earlier
        return {}, None, OTHER_NAMES, earlier
    names = _named(path)
    return names, (path if names else None), None, None


def _context(project: Project, *, quiet: bool) -> _Context:
    """What the analysis of ``project`` reads; W47 without a model."""
    model = model_file(project)
    if model is None:
        raise ExpectedError(NO_MODEL, fix=NO_MODEL_FIX)
    index = _index(project, quiet=quiet)
    if not index["files"] and index.get("excluded"):
        n = len(index["excluded"])
        raise ExpectedError(NOTHING_INCLUDED_ONE if n == 1 else NOTHING_INCLUDED.format(n=n), fix=NOTHING_INCLUDED_FIX)
    labels, ordering, fps, fitted = _load_model(model)
    files = [entry for entry in index["files"] if str(entry["uuid"]) in labels]
    if not files:
        raise ExpectedError(NOTHING_LABELLED.format(n=len(index["files"])), fix=NOTHING_LABELLED_FIX)
    folder = analysis_folder(project)
    names, names_file, problem, earlier = _names(folder, model, project)
    return _Context(
        project=project, folder=folder, model=model, scores=_scores_file(project),
        keys=[entry["key"] for entry in files], uuids={entry["key"]: str(entry["uuid"]) for entry in files},
        groups={entry["key"]: str(entry["group"]) for entry in files},
        extractions=[Path(entry["path"][0]) for entry in files],
        labels=labels, ordering=ordering, fps=fps, fitted_groups=fitted,
        syllables=covering(list(labels.values())), names=names, names_file=names_file, names_problem=problem,
        earlier_names=earlier)


def _crowd_options(project: Project, typed: Mapping | None = None) -> CrowdMovieOptions:
    config = read_settings(project.config_file, CrowdMovieOptions, stage_classes=CROWD_MOVIE_STAGE)
    return CrowdMovieOptions.resolve(config=config, explicit=dict(typed or {}))


# ------------------------------------------------------------------------------- the parts


@dataclass
class _Part:
    key: str
    #: The record written with the part's outputs, which says what they were made from.
    record: Path
    outputs: list[Path]
    inputs: list[Path]
    options: dict
    #: Whether the part uses the recordings' groups.
    uses_groups: bool
    run: Callable[[Record], object]
    #: Settings that say how the part is made, not what it shows.
    not_compared: tuple = ()

    @property
    def title(self) -> str:
        return PARTS[self.key]


def _figure(stem: Path) -> list[Path]:
    return [stem.with_name(f"{stem.name}.png"), stem.with_name(f"{stem.name}.pdf")]


def _record_of(stem: Path) -> Path:
    return stem.with_name(f"{stem.name}.yaml")


def _data_of(stem: Path) -> Path:
    """The numbers a figure the page draws itself is drawn from (``steps.fingerprints``, ``steps.dendrogram``)."""
    return stem.with_name(f"{stem.name}.json")


def _parts(ctx: _Context, crowd: CrowdMovieOptions) -> list[_Part]:
    """The parts of the analysis for ``ctx``, in order; the share of frames by group only with groups to compare."""
    folder, plots = ctx.folder, ctx.folder / PLOTS
    model, scores, extractions, groups, n = ctx.model, ctx.scores, ctx.extractions, ctx.by_uuid, ctx.syllables
    recordings = [model, *extractions]
    group_names = ctx.group_names
    safe = steps.group_file_names(group_names)
    matrices = [folder / f"{safe[group]}_{steps.TRANSITION_NORMALIZE}_transition_matrix.csv" for group in group_names]
    counts = [folder / f"{safe[group]}_syllable_counts.csv" for group in group_names]
    tables = [folder / f"{stem}.{ext}" for stem in ("moseq_df", "stats_df") for ext in ("parquet", "csv")]
    dendrogram_inputs = [model, scores, *extractions, *([ctx.names_file] if ctx.names_file else [])]
    movies = replace(crowd, max_syllable=n, specific_syllable=None, sort=True, count="usage")
    stem = {key: plots / name for key, name in FIGURES.items()}
    parts = [
        _Part("statistics", folder / "moseq_df.yaml", tables, [model, scores, *extractions], dict(steps.STATISTICS),
              True, lambda record: steps.make_df(model, extractions, scores, folder, groups=groups, record=record)),
        _Part("transition_matrices", _record_of(stem["transition_matrices"]),
              [*matrices, *counts, *_figure(stem["transition_matrices"])], recordings,
              {"normalize": steps.TRANSITION_NORMALIZE, "max_syllable": n}, True,
              lambda record: steps.transition_matrices(model, extractions, folder, stem["transition_matrices"],
                                                       max_syllable=n, groups=groups, record=record)),
        _Part("fingerprints", _record_of(stem["fingerprints"]), [*_figure(stem["fingerprints"]),
                                                                 _data_of(stem["fingerprints"])],
              # what the statistics are made from too, so a refit or an extraction puts them out of date with the rest
              [folder / "moseq_df.parquet", folder / "stats_df.parquet", model, scores, *extractions],
              dict(steps.FINGERPRINT), True,
              lambda record: steps.fingerprints(folder / "moseq_df.parquet", folder / "stats_df.parquet",
                                                stem["fingerprints"], record=record)),
        _Part("dendrogram", _record_of(stem["dendrogram"]),
              [*_figure(stem["dendrogram"]), _data_of(stem["dendrogram"])],
              dendrogram_inputs, {"distance": "ar[init]", "linkage": "complete", "max_syllable": n,
                                  "names": bool(ctx.names)}, False,
              lambda record: steps.dendrogram(model, extractions, scores, stem["dendrogram"],
                                              max_syllable=n, names=ctx.names, record=record)),
        _Part("share_of_frames", _record_of(stem["share_of_frames"]), _figure(stem["share_of_frames"]), recordings,
              {"syllables": n, "shown": GROUP_CHART}, True,
              lambda record: _share_of_frames(_results(ctx), stem["share_of_frames"], record)),
        _Part("transition_grids", _record_of(stem["transition_grids"]), _figure(stem["transition_grids"]),
              recordings, {"syllables": n, "shown": TRANSITION_CHART}, True,
              lambda record: _transition_grids(_results(ctx), stem["transition_grids"], record)),
        # the scalar summary's step names its figure from a stem of its own, adding "_summary"
        _Part("scalar_summary", _record_of(stem["scalar_summary"]), _figure(stem["scalar_summary"]), recordings,
              ScalarSummaryOptions().as_dict(), True,
              lambda record: steps.plot_scalar_summary(extractions, plots / "scalars", ScalarSummaryOptions(),
                                                       groups=groups, record=record)),
        _Part("group_heatmaps", _record_of(stem["group_heatmaps"]), _figure(stem["group_heatmaps"]), recordings,
              HeatmapOptions().as_dict(), True,
              lambda record: steps.plot_group_position_heatmaps(extractions, stem["group_heatmaps"],
                                                                HeatmapOptions(), groups=groups, record=record)),
        _Part("recording_heatmaps", _record_of(stem["recording_heatmaps"]), _figure(stem["recording_heatmaps"]),
              recordings, HeatmapOptions().as_dict(), True,
              lambda record: steps.plot_verbose_position_heatmaps(extractions, stem["recording_heatmaps"],
                                                                  HeatmapOptions(), groups=groups, record=record)),
        _Part("transition_graph", _record_of(stem["transition_graph"]), _figure(stem["transition_graph"]), recordings,
              TransitionGraphOptions(max_syllable=n).as_dict(), True,
              lambda record: steps.plot_transition_graph(model, extractions, stem["transition_graph"],
                                                         TransitionGraphOptions(max_syllable=n), groups=groups,
                                                         record=record)),
        _Part("usage", _record_of(stem["usage"]), _figure(stem["usage"]), [model, scores, *extractions],
              StatsPlotOptions(max_syllable=n).as_dict(), True,
              lambda record: steps.plot_stats(model, extractions, scores, stem["usage"],
                                              StatsPlotOptions(max_syllable=n), groups=groups, record=record)),
        _Part("crowd_movies", folder / f"{CROWD_MOVIES}.yaml", [folder / CROWD_MOVIES], [model, scores, *extractions],
              movies.as_dict(), crowd.separate_by == "groups",
              lambda record: steps.make_crowd_movies(model, extractions, scores, folder / CROWD_MOVIES, movies,
                                                     groups=groups, syllables=range(n), record=record),
              not_compared=steps.NOT_COMPARED),
    ]
    if len(group_names) < 2:
        parts = [part for part in parts if part.key != "share_of_frames"]
    return parts


# ------------------------------------------------------------------------------- whether a part is up to date


def _relative(project: Project, path) -> str | None:
    try:
        return Path(os.path.relpath(abspath(path), Path(project.folder).resolve())).as_posix()
    except ValueError:
        return None


def _entry_for(entries: Sequence[Mapping], project: Project, path) -> Mapping | None:
    """The input among ``entries`` that is ``path``: by its path relative to the project, else its absolute path."""
    relative, absolute = _relative(project, path), abspath(path)
    for item in entries:
        if (relative is not None and item.get("relative_path") == relative) or item.get("path") == absolute:
            return item
    return None


class _Identities:
    """Each input's run (``run_of``) and, only when needed, its content (``fingerprint``), read once per check."""

    def __init__(self):
        self._runs, self._prints = {}, {}

    def unchanged(self, entry: Mapping, path: Path) -> bool:
        """``moseq2_common.records.unchanged``, with each file read once."""
        key = abspath(path)
        if key not in self._runs:
            self._runs[key] = run_of(path)
        run = self._runs[key]
        if run is not None or entry.get("run") is not None:
            return run == entry.get("run")
        recorded = entry.get("fingerprint")
        if not isinstance(recorded, Mapping):
            return False
        if key not in self._prints:
            self._prints[key] = fingerprint(path)
        now = self._prints[key]
        return (now["size"], now["sha256"]) == (recorded.get("size"), recorded.get("sha256"))


def _as_recorded(values: Mapping) -> dict:
    """``values`` as a record holds them once read back (tuples as lists, paths as text)."""
    return read_yaml(io.StringIO(record_text(dict(values)))) or {}


def _changes(ctx: _Context, part: _Part, identities: _Identities) -> list[tuple[str, object]]:
    """Why ``part`` is not up to date, as (kind, detail) pairs; empty when it is.

    Kinds: ``none`` (no record), ``missing`` (an output or the record can't be found or read), ``model``,
    ``left out`` and ``included`` (keys), ``extracted`` (a recording's extraction rewritten), ``scores``,
    ``names``, ``inputs`` (another part's output, rewritten), ``settings`` (names) and ``groups`` (keys).
    """
    if not part.record.is_file():
        return [("none", None)]
    try:
        record = read_yaml(str(part.record))
    except Exception:  # noqa: BLE001 -- a record that can't be read records nothing
        record = None
    if not isinstance(record, Mapping) or any(not path.exists() for path in part.outputs):
        return [("missing", None)]
    if part.key == "crowd_movies" and _movies_missing(record, part.outputs[0]):
        return [("missing", None)]
    entries = [item for item in record.get("inputs") or [] if isinstance(item, Mapping)]
    notes = record.get("notes") or {}
    found: list[tuple[str, object]] = []
    then = [str(key) for key in notes.get("sessions") or []]
    gone = [key for key in then if key not in ctx.keys]
    back = [key for key in ctx.keys if key not in then]
    if gone:
        found.append(("left out", gone))
    if back:
        found.append(("included", back))
    kinds = {abspath(ctx.model): "model", abspath(ctx.scores): "scores"}
    kinds.update({abspath(h5): "extracted" for h5 in ctx.extractions})
    if ctx.names_file is not None:
        kinds[abspath(ctx.names_file)] = "names"
    for path in part.inputs:
        entry = _entry_for(entries, ctx.project, path)
        kind = kinds.get(abspath(path), "inputs")
        if entry is None:
            if kind == "extracted" and (gone or back):
                continue  # said as left out or included
            found.append((kind, None))
        elif not path.exists() or not identities.unchanged(entry, path):
            found.append((kind, None))
    if len(entries) > len(part.inputs) and not (gone or back):
        recorded_names = any(_entry_for([item], ctx.project, ctx.folder / NAMES_FILE) for item in entries)
        found.append(("names" if recorded_names else "inputs", None))
    recorded, now = record.get("options") or {}, _as_recorded(part.options)
    changed = sorted(name for name in set(recorded) | set(now)
                     if name not in part.not_compared and recorded.get(name) != now.get(name))
    if changed:
        found.append(("settings", changed))
    if part.uses_groups:
        fitted = {str(key): str(value) for key, value in (notes.get("groups") or {}).items()}
        moved = [key for key in ctx.keys if key in fitted and fitted[key] != ctx.groups[key]]
        if moved:
            found.append(("groups", moved))
    return found


def _movies_missing(record: Mapping, folder: Path) -> bool:
    """Whether a crowd movie the record in ``record`` lists is gone from ``folder`` (deleted by hand): each is found
    by its name in ``folder`` or one of its folders, never by the path the record holds (``_remove_listed``)."""
    listed = Counter(Path(str(name)).name for name in (record.get("outputs") or {}).get("files") or []
                     if str(name).endswith(".mp4"))
    if not listed:
        return False
    found = Counter(movie.name for movie in folder.rglob("*.mp4"))
    return any(found[name] < n for name, n in listed.items())


def _status_text(changes: Sequence[tuple[str, object]]) -> str:
    """W51's out-of-date line for the first change that says most."""
    kinds = {kind: detail for kind, detail in reversed(list(changes))}
    if "model" in kinds:
        return MODEL_AGAIN
    if "left out" in kinds:
        keys = kinds["left out"]
        return LEFT_OUT.format(keys=", ".join(keys), verb=_were(keys))
    if "included" in kinds:
        keys = kinds["included"]
        return INCLUDED.format(keys=", ".join(keys), verb=_were(keys))
    if "groups" in kinds:
        return GROUPS_AGAIN.format(keys=", ".join(kinds["groups"]))
    if "extracted" in kinds:
        return EXTRACTED_AGAIN
    if "scores" in kinds:
        return SCORES_AGAIN
    # ahead of the settings: the dendrogram's "names" setting only says whether there are names to draw
    if "names" in kinds:
        return NAMES_AGAIN
    if "settings" in kinds:
        return SETTINGS_AGAIN.format(names=", ".join(kinds["settings"]))
    return UNFINISHED


def _start(ctx: _Context, part: _Part) -> Record:
    record = start_record("analyze", part.options, part.inputs, project=ctx.project)
    record.note("part", part.key)
    record.note("sessions", list(ctx.keys))
    record.note("syllables", ctx.syllables)
    if part.uses_groups:
        record.note("groups", dict(ctx.groups))
    return record


def _remove_listed(record_file: Path, folder: Path, suffix: str) -> None:
    """Delete the files ending ``suffix`` in ``folder`` that the record in ``record_file`` lists as its outputs.

    Each is found by its name in ``folder``, never by the path the record holds: a copied or moved project's
    records still hold the paths it was analyzed at, and the files there are another project's."""
    try:
        record = read_yaml(str(record_file)) if record_file.is_file() else None
    except Exception:  # noqa: BLE001 -- nothing to go on
        return
    if not isinstance(record, Mapping):
        return
    for name in (record.get("outputs") or {}).get("files") or []:
        if str(name).endswith(suffix):
            (folder / Path(str(name)).name).unlink(missing_ok=True)


def _clear_movies(folder: Path) -> None:
    """Delete the crowd movies an earlier render left in ``folder`` and its folders (``syllable_*.mp4``), so none
    numbered by an earlier model stays beside the new ones."""
    if folder.is_dir():
        for movie in [*folder.glob("syllable_*.mp4"), *folder.glob("*/syllable_*.mp4")]:
            movie.unlink(missing_ok=True)


def _remove_figure(stem: Path) -> None:
    for suffix in (".png", ".pdf", ".yaml"):
        stem.with_name(f"{stem.name}{suffix}").unlink(missing_ok=True)


@contextlib.contextmanager
def _without_library_warnings():
    """Library warnings (pandas, seaborn, numpy's means of nothing) raised while a part is drawn stay out of the
    run's warnings, which are the step's own."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# ------------------------------------------------------------------------------- analyze


def _check_typed(typed: Mapping) -> None:
    unknown = sorted(set(typed) - set(ANALYZE_SETTINGS))
    if unknown:
        raise TypeError(f"Analysis has no setting {', '.join(map(repr, unknown))}. Its settings are: "
                        f"{', '.join(ANALYZE_SETTINGS)}.")


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60} min"
    if seconds >= 60:
        return f"{seconds // 60} min {seconds % 60} s"
    return f"{seconds} s"


def _group_changes_line(ctx: _Context) -> str | None:
    """Today's line naming the recordings whose group changed since the model was fitted; None when none did."""
    moved = [(key, ctx.fitted_groups[ctx.uuids[key]], ctx.groups[key]) for key in ctx.keys
             if ctx.uuids[key] in ctx.fitted_groups and ctx.fitted_groups[ctx.uuids[key]] != ctx.groups[key]]
    if not moved:
        return None
    listed = ", ".join(f"{key} ({then} then, {now} now)" for key, then, now in moved)
    return GROUPS_CHANGED.format(n=len(moved), model=ctx.model, listed=listed)


def analyze(project: Project, *, settings: Mapping | None = None, even_if_out_of_date: bool | None = None,
            reporter: Reporter | None = None) -> AnalysisRun | None:
    """Analysis in ``project`` (module docstring): every part not up to date written into the analysis folder, in
    order. A stop asked for between parts or crowd movies (``checkpoint``) ends the run; the parts written are
    kept, each with its record.

    While Fit model is out of date or running, ``even_if_out_of_date`` decides whether to go ahead with the model
    as it is (None: raise ``EarlierOutOfDate`` before anything is saved; False: nothing is done, and None is
    returned).
    """
    typed = dict(settings or {})
    _check_typed(typed)
    with reporting(reporter):
        check_not_old(project.folder)
        if not going_ahead(earlier_out_of_date(project, "analyze"), even_if_out_of_date):
            return None
        if typed:
            save_settings(project, CrowdMovieOptions, typed)
        if model_file(project) is None:
            raise ExpectedError(NO_MODEL, fix=NO_MODEL_FIX)
        with step_lock(project, "analyze"):
            return _analyze(project)


def _analyze(project: Project) -> AnalysisRun:
    started = time.monotonic()
    out = report.current()
    ctx = _context(project, quiet=False)
    check_inputs("Analysis", {ctx.scores: steps.SCORES_ADVICE})
    crowd = _crowd_options(project)
    line = _group_changes_line(ctx)
    if line:
        out.status(line)
    groups = ctx.group_names
    if len(groups) < 2:
        out.warning(f"{ONE_GROUP.format(group=groups[0])} To fix it: {ONE_GROUP_FIX}")
        _remove_figure(ctx.folder / PLOTS / "share_of_frames")
    if ctx.names_problem:
        out.warning(ctx.names_problem)
    ctx.folder.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    identities = _Identities()
    for part in _parts(ctx, crowd):
        report.checkpoint()
        if not _changes(ctx, part, identities):
            out.status(SKIPPED.format(title=part.title))
            skipped.append(part.key)
            continue
        if part.key == "transition_matrices":
            _remove_listed(part.record, ctx.folder, ".csv")
        if part.key == "crowd_movies":
            _clear_movies(ctx.folder / CROWD_MOVIES)
        with _without_library_warnings():
            part.run(_start(ctx, part))
        identities = _Identities()  # what this part wrote may be the next one's input
        out.status(WROTE.format(title=part.title))
        written.append(part.key)
    seconds = time.monotonic() - started
    out.status(CLOSING.format(recordings=_count(len(ctx.keys), "recording"), groups=_count(len(groups), "group"),
                              syllables=ctx.syllables, duration=_duration(seconds),
                              written=_count(len(written), "result"), skipped=len(skipped), folder=ctx.folder))
    return AnalysisRun(folder=ctx.folder, recordings=list(ctx.keys), groups=groups, syllables=ctx.syllables,
                       written=written, skipped=skipped, seconds=seconds)


# ------------------------------------------------------------------------------- status


def status(project: Project, *, label: Callable[[str], str] | None = None) -> StepStatus:
    """Whether the analysis of the project's model is up to date, and why not (W51).

    Waiting without a model; what ``analyze`` would stop with when the project can't be analyzed as it stands
    (every recording left out, none the model labels); not run yet when no part has a record; out of date when a
    part is (the model fitted again, recordings left out or included, groups changed, recordings extracted or scores
    computed again, syllable names or settings changed, a part or a crowd movie missing); else up to date.
    ``label`` names each recording in the text (its key when None). That Fit model itself is out of date is Fit
    model's status to say.
    """
    return status_by_part(project, label=label).status


def _cant_analyze(error: ExpectedError) -> str:
    """The status for a project that can't be analyzed as it stands: what ``analyze`` would stop with."""
    text = CANT_ANALYZE.format(problem=str(error))
    return text + CANT_ANALYZE_FIX.format(fix=error.fix) if error.fix else text


def _error_text(error: BaseException) -> str:
    detail = str(error).strip()
    return f"{type(error).__name__}: {detail}" if detail else type(error).__name__


def _part_state(changes: Sequence[tuple[str, object]]) -> str:
    if not changes:
        return "current"
    return "none" if list(changes) == [("none", None)] else "stale"


def status_by_part(project: Project, *, label: Callable[[str], str] | None = None) -> AnalysisStatus:
    """``status``, with each part's own state beside it (``AnalysisStatus``), from one reading of the records: what
    the notebook's Analysis step lists under "Computed"."""
    label = label or (lambda key: key)
    if model_file(project) is None:
        return AnalysisStatus(StepStatus("blocked", WAITING), {})
    try:
        ctx = _context(project, quiet=True)
        parts = _parts(ctx, _crowd_options(project))
    except ExpectedError as error:
        return AnalysisStatus(StepStatus("stale", _cant_analyze(error)), {})
    except (OSError, KeyError, ValueError, TypeError, EOFError) as error:
        return AnalysisStatus(StepStatus("stale", UNREADABLE.format(error=_error_text(error))), {})
    identities = _Identities()
    found = {part.key: _changes(ctx, part, identities) for part in parts}
    states = {key: _part_state(changes) for key, changes in found.items()}
    if all(changes == [("none", None)] for changes in found.values()):
        return AnalysisStatus(StepStatus("none", NOT_RUN), states)
    stale = [change for changes in found.values() for change in changes]
    if stale:
        labelled = [(kind, [label(key) for key in detail] if kind in ("left out", "included", "groups") else detail)
                    for kind, detail in stale]
        return AnalysisStatus(StepStatus("stale", _status_text(labelled)), states)
    ended = []
    for part in parts:
        with contextlib.suppress(Exception):
            ended.append(datetime.fromisoformat(str(read_yaml(str(part.record))["ended"])))
    when = time_of_day(max(ended)) if ended else ""
    return AnalysisStatus(StepStatus("current", CURRENT.format(recordings=_count(len(ctx.keys), "recording"),
                                                               groups=_count(len(ctx.group_names), "group"),
                                                               when=when)), states)


# ------------------------------------------------------------------------------- results and figures


def _runs(labels: np.ndarray) -> list[tuple[int, int]]:
    """Each run of one label in ``labels``, as (label, frames), labels below 0 left out."""
    labels = np.asarray(labels)
    labels = labels[labels >= 0]
    if labels.size == 0:
        return []
    change = np.flatnonzero(np.diff(labels)) + 1
    return [(int(part[0]), len(part)) for part in np.split(labels, change)]


def _sem(values: np.ndarray) -> np.ndarray:
    """The standard error of the mean of each column (n - 1 in the standard deviation; 0 for one row)."""
    if len(values) < 2:
        return np.zeros(values.shape[1])
    return values.std(axis=0, ddof=1) / np.sqrt(len(values))


def _results(ctx: _Context) -> dict:
    n, fps = ctx.syllables, ctx.fps
    shares = {group: [] for group in ctx.group_names}
    lengths: dict[int, list[int]] = {s: [] for s in range(n)}
    shown = list(range(min(TRANSITION_CHART, n)))
    place = {s: i for i, s in enumerate(shown)}
    counts = {group: np.zeros((len(shown), len(shown))) for group in ctx.group_names}
    occurring = syllables.occurrences([ctx.labels[ctx.uuids[key]] for key in ctx.keys])
    for key in ctx.keys:
        labels = ctx.labels[ctx.uuids[key]]
        frames = labels[labels >= 0].astype(int)
        share = np.bincount(frames, minlength=max(n, 1))[:n] / max(len(frames), 1)
        shares[ctx.groups[key]].append(share)
        runs = _runs(labels)
        for syllable, length in runs:
            if syllable < n:
                lengths[syllable].append(length)
        sequence = [syllable for syllable, _ in runs]
        for a, b in zip(sequence[:-1], sequence[1:]):
            if a in place and b in place:
                counts[ctx.groups[key]][place[a], place[b]] += 1
    usage = {}
    for group, rows in shares.items():
        values = np.array(rows)
        usage[group] = {"mean": values.mean(axis=0).tolist(), "sem": _sem(values).tolist(), "n": len(rows)}
    transitions = {group: (matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)).tolist()
                   for group, matrix in counts.items()}
    return {
        "groups": ctx.group_names,
        "syllables": list(range(n)),
        "original": ctx.ordering[:n],
        "occurrences": [float(occurring[s] / max(occurring.sum(), 1)) if s < occurring.size else 0.0
                        for s in range(n)],
        "usage": usage,
        "durations": [float(np.median(lengths[s]) / fps) if lengths[s] else 0.0 for s in range(n)],
        "transition_syllables": shown,
        "transitions": transitions,
        "sessions": len(ctx.keys),
        "names": {s: name for s, name in ctx.names.items() if s < n},
        "earlier_names": ctx.earlier_names,
        "fps": fps,
    }


def analysis_results(project: Project) -> dict:
    """What the notebook's Analysis step draws, for the project's model and the groups in ``config.yaml`` now.

    ``groups`` (sorted); ``syllables``, the numbers of those that make up 99% of the times syllables occur
    (``covering``), in the model's numbering, where the one that occurs most is 0, and ``original``, the number the
    fit first gave each one; ``occurrences``, each one's share of the times syllables occur in the recordings
    analyzed; ``usage``, each group's share of frames per syllable over its recordings (``mean``, ``sem``, ``n``
    recordings); ``durations``, each syllable's median length in seconds;
    ``transitions``, each group's transitions among the ``TRANSITION_CHART`` most used
    (``transition_syllables``), each row the share of that syllable's transitions to each other one;
    ``sessions``, how many recordings; ``names``, the syllable names that fit this model; ``earlier_names``, for
    names saved for another fit (left out of ``names``), how many syllables they name (``count``) and when that
    model was fitted (``fitted``, ISO, or None), else None; ``fps``. Empty when there is no model, or none that can
    be read.
    """
    try:
        return _results(_context(project, quiet=True))
    except (ExpectedError, OSError, KeyError, ValueError, TypeError, EOFError):
        return {}


def figure_data(project: Project, part: str) -> dict | None:
    """The numbers the figure of ``part`` (``fingerprints`` or ``dendrogram``) draws, as the run that drew it saved
    them beside it in ``plots/`` (``steps.fingerprint_data``, ``steps.tree_data``); None when there are none, or
    they can't be read. Whether they are up to date is ``status_by_part``'s to say."""
    path = _data_of(analysis_folder(project) / PLOTS / FIGURES[part])
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _plain_axes(axes) -> None:
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def _share_of_frames(results: Mapping, stem: Path, record: Record) -> list[Path]:
    """The share of frames by group chart: the ``GROUP_CHART`` most used syllables, a bar per group with its
    standard error."""
    from matplotlib.figure import Figure

    from moseq2_common.figures import save_figure

    shown = results["syllables"][:GROUP_CHART]
    groups = results["groups"]
    width = 0.8 / max(len(groups), 1)
    figure = Figure(figsize=(max(6, 0.6 * len(shown) * max(len(groups), 1)), 3.5))
    axes = figure.add_subplot()
    x = np.arange(len(shown))
    for i, group in enumerate(groups):
        usage = results["usage"][group]
        axes.bar(x + (i - (len(groups) - 1) / 2) * width, usage["mean"][:len(shown)], width,
                 yerr=usage["sem"][:len(shown)], capsize=2, label=f"{group} ({usage['n']})")
    axes.set_xticks(x, [str(s) for s in shown])
    axes.set_xlabel("Syllable, most used first")
    axes.set_ylabel("Share of frames")
    axes.set_title("How the groups differ: share of frames, mean and standard error", fontsize=10)
    axes.legend(fontsize=8, frameon=False)
    _plain_axes(axes)
    figure.tight_layout()
    return save_figure(figure, stem, record.finish({}))


def _transition_grids(results: Mapping, stem: Path, record: Record) -> list[Path]:
    """One grid per group of the transitions among the ``TRANSITION_CHART`` most used syllables."""
    from matplotlib.figure import Figure

    from moseq2_common.figures import save_figure

    groups, shown = results["groups"], results["transition_syllables"]
    figure = Figure(figsize=(3.6 * len(groups) + 1, 3.6))
    axes = figure.subplots(1, len(groups), squeeze=False)[0]
    for ax, group in zip(axes, groups):
        image = ax.imshow(np.array(results["transitions"][group]), cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(shown)), [str(s) for s in shown], fontsize=7)
        ax.set_yticks(range(len(shown)), [str(s) for s in shown], fontsize=7)
        ax.set_title(group, fontsize=10)
        ax.set_xlabel("To")
        ax.set_ylabel("From")
    figure.colorbar(image, ax=list(axes), shrink=0.8, label="Share of the syllable's transitions")
    return save_figure(figure, stem, record.finish({}))


# ------------------------------------------------------------------------------- crowd movies


def crowd_movie(project: Project, syllable: int) -> Path | None:
    """The crowd movie of ``syllable`` (in the model's numbering) in the analysis folder, or None.

    None when there is none, or when the folder's record says the movies were rendered from another model (fitted
    again since). While the movies are rendering, the folder has no record yet, and a movie is returned as soon
    as it is written.
    """
    folder = analysis_folder(project) / CROWD_MOVIES
    found = sorted(folder.glob(f"syllable_sorted-id-{int(syllable):02d}_*.mp4")) or \
        sorted(folder.glob(f"syllable_{int(syllable):02d}.mp4"))
    if not found:
        return None
    record_file = folder.with_name(f"{CROWD_MOVIES}.yaml")
    if record_file.is_file():
        model = model_file(project)
        try:
            record = read_yaml(str(record_file))
            entries = [item for item in record.get("inputs") or [] if isinstance(item, Mapping)]
        except Exception:  # noqa: BLE001 -- a record that can't be read can't vouch for the movies
            return None
        entry = _entry_for(entries, project, model) if model is not None else None
        if entry is None or not _Identities().unchanged(entry, model):
            return None
    return found[0]
