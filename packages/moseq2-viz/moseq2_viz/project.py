"""Analysis in a project: the project layer.

``analyze(project)`` is the Analysis step, which ``moseq2 analyze`` calls. It
compares the groups: it analyzes the project's model (the current model
``moseq2-project.yaml`` names, ``models/model.p`` as Fit model writes it) for the
included recordings the model labels, those it was fitted to and those Apply
model labelled after, each in the group ``config.yaml`` gives it. With every
recording in one group it summarizes them all together. Everything about a
syllable on its own (its statistics over every recording, its crowd movie) is
Fit model's
(``moseq2_viz.syllable_results``), and syllables are tagged in the Syllable
explorer (``moseq2_viz.explorer.syllable_tags``); Analysis reads both.

Syllables are numbered as the model numbers them, everywhere in it: by how many
times each occurred in the recordings it was fitted to, the one that occurred
most numbered 0 (``moseq2_common.syllables``). Every part, view and export covers
the same syllables as Fit model's results: syllables 0 to n - 1, the n that make
up 99% of the times syllables occur in the recordings the model was fitted to
(``moseq2_common.syllables.shown_syllables``).

It works in parts (``PARTS``), each written with its record beside its main
output into the model's analysis folder (``analysis_folder``:
``models/model/``):

- ``moseq_df`` and ``stats_df``, each as ``.parquet`` and ``.csv`` (the file
  layer's ``steps.make_df``);
- each recording's measures of each syllable (``MEASURES_FILE``): one row per
  recording and syllable, computed for every included recording the model
  labels by the functions Fit model's statistics are computed with
  (``syllable_results.syllable_rows``), so a recording's row is the same in
  both, with its bouts per minute beside them; each recording's mean of every
  measure over the frames the model labels (``RECORDINGS_FILE``); and how many
  times each syllable followed each other one in each recording
  (``TRANSITIONS_FILE``);
- each recording's measures of each syllable tag (``TAG_MEASURES_FILE``): one
  row per recording and tag, computed by the same function from the recording's
  labels with every syllable under the tag relabelled as the tag
  (``syllable_results.tag_rows``), each tag on its own, over the syllables the
  analysis shows; the syllable tags are among what it is made from;
- each group's transition matrix and syllable counts (``.csv``, the group named
  in the file name by ``steps.group_file_names``);
- figures in ``plots/``, each as ``.png`` and ``.pdf`` with its record: the
  fingerprints, with the numbers they draw beside them (``.json``, which the
  notebook's Analysis step draws from, ``figure_data``), the transition
  matrices, and the figures 1.x's plotting commands drew (scalar summary, group
  and per-recording position heatmaps, transition graph, usage plot);
- last, the views (``write_views``), which compare the groups from the
  measures with the view settings in ``config.yaml``'s ``analysis`` section
  (``moseq2_viz.options.AnalysisOptions``): how the groups differ, syllable by
  syllable or tag by tag as ``compare_by`` says, in the measure chosen, each
  group's point and spread estimates over its recordings with the test, post-hoc
  test and correction chosen (``moseq2_viz.group_stats``); the behavioral
  summary, the same over each recording's mean of each measure, corrected across
  pairs only; and each group's transitions, in the order of the communities Fit
  model found among them, every syllable labelled with its tags. Each view's
  figure goes into ``plots/`` (``VIEW_FIGURES``: the comparison's figure is the
  syllables' or the tags', whichever is chosen) and everything behind them,
  syllables and tags alike, into ``exports/analyze/`` (``EXPORTS``, written whole
  by ``moseq2_common.exports.write_exports``).

In order, each part is skipped when the judgement of whether an output is up to
date (``moseq2_common.up_to_date``) finds it so by its record: written from the
same model, scores, extractions, measures and syllable tags, matched by the run
that wrote them or their content and never by file time, for the same
recordings, with the same settings and, for a part that uses the groups, the
same group for each recording. The run says, part by part, what it wrote and
what it skipped. The view settings are the views' alone, so changing one puts
only the views out of date; the notebook's Analysis step writes them again
whenever one changes, and a tag changed in the Syllable explorer puts them out
of date until the analysis runs again.

Before any work it asks, while Fit model is out of date or running, whether to
go ahead with the model as it is (``moseq2_common.project.EarlierOutOfDate``,
answered by ``even_if_out_of_date``, decision 9), and does nothing when told
not to; saves the view settings typed for the run to ``config.yaml``'s
``analysis`` section, once they are found to go together; stops when the project
has no model (W47), when it leaves out every recording, or when the model labels
none of those it includes; and holds the step's lock (``step_lock``). The
recordings ``config.yaml``'s ``exclude`` lists are left out of every part. With
every recording in one group it warns that there are no groups to compare (W48);
when the model gave each group its own transitions, it names the recordings
whose group changed since it was fitted; and it leaves syllable tags saved for
another fit of the model out of the figures, saying so (W50): the saved tags fit
the model when the judgement finds them up to date with it by their record, and
otherwise the tags drawn from the model's data are used. It ends with W49.

Whether the analysis is up to date is the judgement's, which reads the step as
``DECLARED_STEPS`` declares it: each part an output, the views included, and,
when the project can't be analyzed as it stands, waiting with what ``analyze``
would stop with.
``status_by_part`` is the step's status with each part's own state, as the
notebook's Analysis step lists them; ``view_inputs`` and ``views`` are what the
notebook's Analysis step draws, ``figure_data`` the fingerprints' numbers, and
``FIGURES`` names each part's figure in ``plots/``.

The file layer is reached through its modules (``steps.make_df``,
``group_stats.compare``, ``analysis_figures``), never by a name imported from
them.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from os.path import abspath
from pathlib import Path

import numpy as np

from moseq2_common import capture, report, syllables
from moseq2_common.bookkeeping import BookkeepingError, load, resolve_path, session_index, sessions_folder
from moseq2_common.clock import time_of_day
from moseq2_common.errors import ExpectedError, in_sentence, with_list
from moseq2_common.help_pages import APPLY_PAGE
from moseq2_common.options import read_settings, save_settings, setting_fields, unknown_names
from moseq2_common.project import Project, StepStatus, check_not_old, earlier_out_of_date, going_ahead, step_lock
from moseq2_common.records import Record, check_inputs, start_record, unchanged
from moseq2_common.report import Reporter, reporting
from moseq2_common.up_to_date import WAITING_NONE, Input, Judged, Output, Reason, Setting, Step, Walk, Waits, \
    input_entry, walk_for
from moseq2_common.yaml import read_yaml
from moseq2_viz import group_stats, steps
from moseq2_viz.options import (ANALYSIS_STAGE, SYLLABLE_MEASURES, AnalysisOptions, HeatmapOptions,
                                ScalarSummaryOptions, StatsPlotOptions, TransitionGraphOptions)

__all__ = ["DECLARED_STEPS", "EXPORTS", "FIGURES", "MEASURES_FILE", "MODEL_FILE", "PARTS", "PLOTS",
           "RECORDINGS_FILE", "SHARE", "TAG_MEASURES_FILE", "TRANSITIONS_FILE", "VIEW_FIGURES", "AnalysisRun", "AnalysisStatus",
           "ViewInputs", "analysis_folder", "analyze", "covering", "figure_data", "model_file", "status_by_part",
           "view_inputs", "view_settings", "view_tables", "views", "write_views"]

#: Where Fit model writes the project's model, for a project whose ``moseq2-project.yaml`` names none.
MODEL_FILE = "models/model.p"
#: The share of the times syllables occur that the analysis's syllables make up: the set every view shows
#: (``moseq2_common.syllables.shown_syllables``).
SHARE = syllables.SHARE
#: In the analysis folder: the figures.
PLOTS = "plots"
#: In the analysis folder: each recording's measures of each syllable, its mean of each measure, and its
#: transitions (module docstring); the record of all three is ``syllable_measures.yaml``.
MEASURES_FILE = "syllable_measures.csv"
RECORDINGS_FILE = "recording_measures.csv"
TRANSITIONS_FILE = "recording_transitions.csv"
#: In the analysis folder: each recording's measures of each syllable tag (module docstring), its record
#: ``tag_measures.yaml``.
TAG_MEASURES_FILE = "tag_measures.csv"

#: The parts of the analysis, in the order they are written, each as the run names it.
PARTS = {
    "statistics": "the syllable statistics (moseq_df and stats_df)",
    "measures": "each recording's measures of each syllable",
    "tag_measures": "each recording's measures of each tag",
    "transition_matrices": "the transition matrices",
    "fingerprints": "the fingerprints",
    "scalar_summary": "the scalar summary",
    "group_heatmaps": "the group position heatmaps",
    "recording_heatmaps": "the position heatmap of each recording",
    "transition_graph": "the transition graph",
    "usage": "the usage plot",
    "views": "the group comparisons' figures and exports",
}

#: Each part's figure in ``plots/``, by the stem its ``.png``, ``.pdf`` and record share.
FIGURES = {
    "transition_matrices": "transition_matrices",
    "fingerprints": "moseq_fingerprint",
    "scalar_summary": "scalars_summary",
    "group_heatmaps": "group_heat_map",
    "recording_heatmaps": "session_heat_map",
    "transition_graph": "transitions",
    "usage": "syll_stat",
}

#: Each view's figure in ``plots/``, by the stem its ``.png``, ``.pdf`` and record share.
VIEW_FIGURES = {
    "comparison": "group_comparison",
    "tag_comparison": "group_comparison_by_tag",
    "summary": "behavioral_summary",
    "transitions": "transitions_by_group",
}

#: What ``exports/analyze/`` holds, each table by its file's name (``view_tables``).
EXPORTS = {
    "syllable_measures": "each recording's measures of each syllable, with its group and the syllable's tags",
    "group_summary": "each group's point and spread estimates of every measure, for every syllable",
    "group_tests": "every test behind the asterisks, for every measure and syllable",
    "asterisks": "what each number of asterisks means",
    "recording_measures": "each recording's mean of each measure, with its group",
    "behavioral_summary": "each group's point and spread estimates of each recording-wide measure",
    "behavioral_tests": "every test behind the behavioral summary's asterisks",
    "transitions": "how many times each syllable followed each other one in each group, and their shares",
    "transition_order": "each syllable's community among the transitions and its place in their order",
    "tag_measures": "each recording's measures of each tag, with its group and the tag's syllables",
    "tag_group_summary": "each group's point and spread estimates of every measure, for every tag",
    "tag_group_tests": "every test behind the asterisks, for every measure and tag",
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
    """The analysis's status and each part's own (``status_by_part``)."""

    status: StepStatus
    #: Each part a run would write now (``PARTS`` keys, in order): ``current`` (up to date), ``stale`` (out of date)
    #: or ``none`` (not written yet). Empty when there is no model, or the project can't be analyzed as it stands.
    parts: dict[str, str]


# ------------------------------------------------------------------------------- wording

#: W47: no model to analyze.
NO_MODEL = "`moseq2 analyze` analyzes the project's model, and this project has none yet."
NO_MODEL_FIX = "fit one with `moseq2 fit-model` (or the notebook's Fit model step) first."
#: W48: every recording in one group.
ONE_GROUP = ("Every recording is in group {group}, so there are no groups to compare: the analysis summarizes all "
             "the recordings together.")
ONE_GROUP_FIX = ("give the recordings their groups with `moseq2 assign-groups` (or the notebook's Assign groups "
                 "step), then run `moseq2 analyze` again.")
#: W49: the closing line.
CLOSING = ("Analyzed {recordings} in {groups} ({syllables} syllables) in {duration}: {written} written, {skipped} "
           "already up to date. They are in {folder}.")
#: W50: syllable tags saved for another fit.
EARLIER_TAGS = ("The syllable tags in {file} were saved for the model fitted {date} and are left out of the figures, "
                "which show the tags drawn from this model's data. Tag this model's syllables in the notebook's "
                "Syllable explorer (or with `moseq2 syllable-explorer --tags`).")
OTHER_TAGS = ("The syllable tags in {file} were saved for another model and are left out of the figures, which show "
              "the tags drawn from this model's data. Tag this model's syllables in the notebook's Syllable explorer "
              "(or with `moseq2 syllable-explorer --tags`).")
#: The recordings whose group changed since a fit that gave each group its own transitions (said before the
#: analysis).
GROUPS_CHANGED = ("{listed} {are} in a different group now than when {model} was fit. The analysis uses the groups "
                  "in config.yaml.")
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
#: A recording's labels and scores that don't line up, and a recording the scores don't hold (Claude's drafts).
LABELS_MISMATCH = ("The model in {model} has {labels} labels for {key}, and the PC scores in {scores} have {frames} "
                   "frames for it, so its labels can't be matched to its frames.")
LABELS_MISMATCH_FIX = ("label it again with Apply model (`moseq2 apply-model`; the help page "
                       f'"{APPLY_PAGE}" says how to open it in the notebook), or fit the model again on these scores '
                       "(`moseq2 fit-model`).")
NO_SCORES = "The PC scores in {scores} have no frames for {key}, which the model labels."
NO_SCORES_FIX = "compute the scores again (`moseq2 scores-and-changepoints`), then run `moseq2 analyze` again."
#: View settings that don't go together (Claude's draft): the problem as ``group_stats.check_choices`` says it.
SETTINGS_CLASH = ("Analysis's settings (the `analysis` section of {config}, with any typed on the command line "
                  "over it) don't go together. {problem}")
SETTINGS_CLASH_FIX = ("choose settings that go together: in the notebook's Analysis step, or on the command line "
                      "(for instance `moseq2 analyze --spread iqr`, or `--post-hoc none`).")
#: W51: the step's status when up to date.
CURRENT = "Up to date: {recordings} in {groups}, {when}."
#: The reasons particular to Analysis (Claude's drafts, for John): the model or the syllable tags made again since
#: it ran, and a part missing or missing some of its results.
FIT_AGAIN = "Fit model ran again"
TAGS_CHANGED = "the syllable tags changed"
UNFINISHED = "some of the analysis's results are missing"
#: The status when the project can't be analyzed as it stands, saying why, or can't be read (Claude's drafts).
CANT_ANALYZE = "Can't be analyzed. {problem}"
CANT_ANALYZE_FIX = " To fix it: {fix}"
UNREADABLE = ("Can't tell whether it is up to date: reading the project and its model failed ({error}). Run it "
              "(`moseq2 analyze`, or Analyze) to see the whole problem.")
#: What a view says when what it draws from isn't there (Claude's drafts, for John).
NO_COMMUNITIES = ("Fit model's run found no communities among the transitions for this model, so the syllables are "
                  "in number order.")
NO_TAGS = ("None of the syllables shown has a tag, so there is nothing to compare tag by tag. Tag them in the "
           "notebook's Syllable explorer (or with `moseq2 syllable-explorer --tags`), then compute Analysis again.")
TAGS_NOT_MEASURED = ("The tags haven't been measured as they are now. Compute Analysis again (Analyze, or "
                     "`moseq2 analyze`) to compare the groups tag by tag.")


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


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
    #: syllable, its fps, the groups it was fitted in, how it was fitted (``run_parameters``), whether the fit gave
    #: each group its own transitions (``model.util.is_separate_trans``).
    labels: dict[str, np.ndarray]
    ordering: list[int]
    fps: float
    fitted_groups: dict[str, str]
    run: dict
    separate: bool
    #: How many syllables every part and view covers (``shown_syllables`` over the labels it was fitted to).
    syllables: int
    #: The syllable tags to draw (``moseq2_viz.explorer.syllable_tags``, each syllable's joined), each syllable's as
    #: a list, and the file they come from, when there are any.
    tags: dict[int, str]
    tag_lists: dict[int, list[str]]
    tags_file: Path | None
    #: Why tags saved for another fit are not drawn (W50): None when there are none.
    tags_problem: str | None

    @property
    def by_uuid(self) -> dict[str, str]:
        return {self.uuids[key]: self.groups[key] for key in self.keys}

    @property
    def group_names(self) -> list[str]:
        return sorted(set(self.groups.values()))

    @property
    def tag_members(self) -> dict[str, list[int]]:
        """Each tag of the syllables the analysis shows, with those syllables (``tag_members``)."""
        return tag_members(self.tag_lists, self.syllables)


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


@dataclass(frozen=True)
class _Model:
    labels: dict[str, np.ndarray]
    ordering: list[int]
    fps: float
    fitted_groups: dict[str, str]
    run: dict
    separate: bool
    #: How many syllables every view shows: ``shown_syllables`` over the labels of the recordings the model was
    #: fitted to, those Apply model added after (``syllable_results``'s ``applied`` note) left out.
    shown: int


def _load_model(path: Path) -> _Model:
    """The model's labels in its own numbering, by uuid; the number the fit first gave each syllable; the model's
    fps; the group each recording was fitted in; its run parameters; whether it gave each group its own
    transitions; how many syllables every view shows."""
    from moseq2_viz import syllable_results
    from moseq2_viz.model.util import is_separate_trans, model_numbering, parse_model_results

    model = parse_model_results(str(path))
    uuids = [str(uuid) for uuid in model.get("train_list", model["keys"])]
    labels, ordering = model_numbering({**model, "labels": [np.asarray(item) for item in model["labels"]]})
    run = dict(model.get("run_parameters") or {})
    fps = float(run.get("fps") or 30.0)
    fitted = {str(uuid): str(group) for uuid, group in ((model.get("metadata") or {}).get("groups") or {}).items()}
    by_uuid = dict(zip(uuids, labels))
    added = syllable_results._added_uuids(path)
    shown = syllables.shown_syllables([item for uuid, item in by_uuid.items() if uuid not in added])
    return _Model(by_uuid, [int(s) for s in ordering], fps, fitted, run, is_separate_trans(model), shown)


def tag_members(tags: Mapping[int, Sequence[str]], n: int) -> dict[str, list[int]]:
    """Each tag that any of syllables 0 to n - 1 carries in ``tags`` (each syllable's), with the syllables under it in
    number order; the tags in alphabetical order, case aside. A syllable from n on is under no tag."""
    found: dict[str, list[int]] = {}
    for syllable in sorted(int(s) for s in tags):
        if syllable >= n:
            continue
        for tag in tags[syllable]:
            members = found.setdefault(str(tag), [])
            if syllable not in members:
                members.append(syllable)
    return {tag: found[tag] for tag in sorted(found, key=lambda t: (t.casefold(), t))}


def _tags(project: Project) -> tuple[dict[int, str], dict[int, list[str]], Path | None, str | None]:
    """The syllable tags of ``project``'s model (``moseq2_viz.explorer.syllable_tags``), each syllable's joined and
    as a list, and the file they come from; with tags saved for another fit, what to say about them (W50)."""
    from moseq2_viz import explorer

    found = explorer.syllable_tags(project)
    lists = {int(s): list(own) for s, own in found.tags.items() if own}
    tags = {s: explorer.TAG_JOIN.join(own) for s, own in lists.items()}
    problem = None
    if found.earlier:
        fitted = found.earlier.get("fitted")
        problem = (EARLIER_TAGS.format(file=found.file, date=datetime.fromisoformat(str(fitted)).strftime("%Y-%m-%d"))
                   if fitted else OTHER_TAGS.format(file=found.file))
    return tags, lists, (found.source if tags else None), problem


def _context(project: Project, *, quiet: bool) -> _Context:
    """What the analysis of ``project`` reads; W47 without a model."""
    model = model_file(project)
    if model is None:
        raise ExpectedError(NO_MODEL, fix=NO_MODEL_FIX)
    index = _index(project, quiet=quiet)
    if not index["files"] and index.get("excluded"):
        n = len(index["excluded"])
        raise ExpectedError(NOTHING_INCLUDED_ONE if n == 1 else NOTHING_INCLUDED.format(n=n), fix=NOTHING_INCLUDED_FIX)
    loaded = _load_model(model)
    files = [entry for entry in index["files"] if str(entry["uuid"]) in loaded.labels]
    if not files:
        raise ExpectedError(NOTHING_LABELLED.format(n=len(index["files"])), fix=NOTHING_LABELLED_FIX)
    folder = analysis_folder(project)
    tags, lists, tags_file, problem = _tags(project)
    return _Context(
        project=project, folder=folder, model=model, scores=_scores_file(project),
        keys=[entry["key"] for entry in files], uuids={entry["key"]: str(entry["uuid"]) for entry in files},
        groups={entry["key"]: str(entry["group"]) for entry in files},
        extractions=[Path(entry["path"][0]) for entry in files],
        labels=loaded.labels, ordering=loaded.ordering, fps=loaded.fps, fitted_groups=loaded.fitted_groups,
        run=loaded.run, separate=loaded.separate, syllables=loaded.shown, tags=tags, tag_lists=lists,
        tags_file=tags_file, tags_problem=problem)


def view_settings(project: Project, typed: Mapping | None = None) -> AnalysisOptions:
    """The view settings: ``config.yaml``'s ``analysis`` section, with ``typed`` over it."""
    config = read_settings(project.config_file, AnalysisOptions, stage_classes=ANALYSIS_STAGE)
    return AnalysisOptions.resolve(config=config, explicit=dict(typed or {}))


def _check_settings(project: Project, settings: AnalysisOptions, k: int) -> None:
    """Stop, saying why, when the view settings don't go together for ``k`` groups (``group_stats.check_choices``)."""
    problem = group_stats.check_choices(settings.point_estimate, settings.spread, settings.test, settings.post_hoc,
                                        settings.correction, k)
    if problem:
        head, *listed = problem.split("\n")  # the choices there are, when one isn't, last (``with_list``)
        raise ExpectedError(SETTINGS_CLASH.format(config=project.config_file, problem=head),
                            fix=SETTINGS_CLASH_FIX, items=[line.strip() for line in listed])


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

    @property
    def title(self) -> str:
        return PARTS[self.key]


def _figure(stem: Path) -> list[Path]:
    return [stem.with_name(f"{stem.name}.png"), stem.with_name(f"{stem.name}.pdf")]


def _record_of(stem: Path) -> Path:
    return stem.with_name(f"{stem.name}.yaml")


def _data_of(stem: Path) -> Path:
    """The numbers a figure the page draws itself is drawn from (``steps.fingerprints``)."""
    return stem.with_name(f"{stem.name}.json")


def _parts(ctx: _Context) -> list[_Part]:
    """The parts of the analysis for ``ctx``, in order."""
    folder, plots = ctx.folder, ctx.folder / PLOTS
    model, scores, extractions, groups, n = ctx.model, ctx.scores, ctx.extractions, ctx.by_uuid, ctx.syllables
    recordings = [model, *extractions]
    group_names = ctx.group_names
    safe = steps.group_file_names(group_names)
    matrices = [folder / f"{safe[group]}_{steps.TRANSITION_NORMALIZE}_transition_matrix.csv" for group in group_names]
    counts = [folder / f"{safe[group]}_syllable_counts.csv" for group in group_names]
    tables = [folder / f"{stem}.{ext}" for stem in ("moseq_df", "stats_df") for ext in ("parquet", "csv")]
    measured = [folder / name for name in (MEASURES_FILE, RECORDINGS_FILE, TRANSITIONS_FILE)]
    stem = {key: plots / name for key, name in FIGURES.items()}
    return [
        _Part("statistics", folder / "moseq_df.yaml", tables, [model, scores, *extractions], dict(steps.STATISTICS),
              True, lambda record: steps.make_df(model, extractions, scores, folder, groups=groups, record=record)),
        _Part("measures", folder / "syllable_measures.yaml", measured, [model, scores, *extractions],
              {"share": SHARE, "syllables": n}, False, lambda record: _write_measures(ctx, record)),
        _Part("tag_measures", folder / "tag_measures.yaml", [folder / TAG_MEASURES_FILE],
              [model, scores, *extractions, *([ctx.tags_file] if ctx.tags_file is not None else [])],
              {"share": SHARE, "syllables": n}, False, lambda record: _write_tag_measures(ctx, record)),
        _Part("transition_matrices", _record_of(stem["transition_matrices"]),
              [*matrices, *counts, *_figure(stem["transition_matrices"])], recordings,
              {"normalize": steps.TRANSITION_NORMALIZE, "max_syllable": n}, True,
              lambda record: steps.transition_matrices(model, extractions, folder, stem["transition_matrices"],
                                                       max_syllable=n, groups=groups, record=record)),
        _Part("fingerprints", _record_of(stem["fingerprints"]), [*_figure(stem["fingerprints"]),
                                                                 _data_of(stem["fingerprints"])],
              # what the statistics are made from too, so a refit or an extraction puts them out of date with the rest
              [folder / "moseq_df.parquet", folder / "stats_df.parquet", model, scores, *extractions],
              {**steps.FINGERPRINT, "syllables": n}, True,
              lambda record: steps.fingerprints(folder / "moseq_df.parquet", folder / "stats_df.parquet",
                                                stem["fingerprints"], max_syllable=n, record=record)),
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
        _views_part(ctx, view_settings(ctx.project)),
    ]


def _drawn_views(settings: AnalysisOptions) -> tuple[str, ...]:
    """The views whose figures are drawn with ``settings``, the first holding the views' record: the comparison
    syllable by syllable or tag by tag, as ``compare_by`` says, then the behavioral summary and the transitions."""
    return ("tag_comparison" if settings.compare_by == "tags" else "comparison", "summary", "transitions")


def _views_part(ctx: _Context, settings: AnalysisOptions) -> _Part:
    """The views (module docstring) as a part: drawn from the measures parts' tables and what they are made from
    (so a refit or an extraction puts the views out of date with the rest; the model's fit also wrote the
    communities the views read) and the syllable tags, with ``settings``, for the groups now."""
    stems = [ctx.folder / PLOTS / VIEW_FIGURES[view] for view in _drawn_views(settings)]
    inputs = [*(ctx.folder / name for name in (MEASURES_FILE, RECORDINGS_FILE, TRANSITIONS_FILE, TAG_MEASURES_FILE)),
              ctx.model, ctx.scores, *ctx.extractions, *([ctx.tags_file] if ctx.tags_file is not None else [])]
    return _Part("views", _record_of(stems[0]), [file for stem in stems for file in _figure(stem)], inputs,
                 settings.settings(), True, lambda record: _write_views(ctx, settings, record))


def _recordings(ctx: _Context):
    """Each recording analyzed, in order, as (key, uuid, labels, index, measures, fps): the model's labels for it,
    the extraction frame of each label (``scores_idx``, NaN for a dropped frame), each frame's measures and its
    frame rate (``syllable_results.recording_measures``). Stops, saying why, when the scores don't hold a recording
    or its labels don't line up with them."""
    from moseq2_viz import syllable_results

    try:
        indexes = syllable_results._scores_index(ctx.scores, [ctx.uuids[key] for key in ctx.keys])
    except KeyError as error:
        key = next((key for key in ctx.keys if ctx.uuids[key] == str(error.args[0]).strip("'")), ctx.keys[0])
        raise ExpectedError(NO_SCORES.format(scores=ctx.scores, key=key), fix=NO_SCORES_FIX) from None
    for key, extraction in zip(ctx.keys, ctx.extractions):
        report.checkpoint()
        uuid = ctx.uuids[key]
        measures, fps = syllable_results.recording_measures(extraction, ctx.fps)
        labels = np.asarray(ctx.labels[uuid])
        index = indexes[uuid]
        if len(labels) not in (len(index), syllable_results.labelled_rows(ctx.run, len(index))):
            raise ExpectedError(LABELS_MISMATCH.format(model=ctx.model, labels=len(labels), key=key, scores=ctx.scores,
                                                       frames=len(index)), fix=LABELS_MISMATCH_FIX,
                                help_page=APPLY_PAGE)
        yield key, uuid, labels, index[:len(labels)], measures, fps


def _per_minute(rows: list[dict], frames: int, fps: float) -> float:
    """Each of ``rows`` with its ``bouts_per_minute`` over a recording of ``frames`` labelled frames; its minutes."""
    minutes = frames / fps / 60.0
    for row in rows:
        row["bouts_per_minute"] = row["bouts"] / minutes if minutes else math.nan
    return minutes


def _write_tables(ctx: _Context, record: Record, outputs: Mapping) -> None:
    """``outputs`` (file name to table) into the analysis folder, all or none, with ``record`` beside the first."""
    from moseq2_common.records import atomic_output, write_sidecar

    ctx.folder.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        for name, table in outputs.items():
            temporary = stack.enter_context(atomic_output(ctx.folder / name))
            table.to_csv(temporary, index=False)
    write_sidecar(ctx.folder / next(iter(outputs)), record.finish({"files": list(outputs)}))


def _write_measures(ctx: _Context, record: Record) -> None:
    """The measures part (module docstring): for every recording analyzed, its rows of Fit model's statistics
    (``syllable_results.syllable_rows``, over the n syllables every view shows) with its bouts per minute, its mean
    of each measure over the frames the model labels, and its transitions among the n syllables."""
    import pandas as pd

    from moseq2_viz import syllable_results

    n = ctx.syllables
    shown = range(n)
    rows, recordings, transitions, names = [], [], [], {}
    for key, uuid, labels, index, measures, fps in _recordings(ctx):
        names.update(dict.fromkeys(measures))
        found, _, pooled = syllable_results.syllable_rows(key, uuid, labels, index, measures, fps, shown, n)
        minutes = _per_minute(found, pooled["frames"], fps)
        rows += found
        frame = np.where(np.isnan(index), -1, index).astype(int)
        where = frame[(labels >= 0) & (frame >= 0)]
        whole = {"recording": key, "uuid": uuid, "frames": pooled["frames"], "minutes": minutes,
                 "bouts": pooled["bouts"]}
        for column, _, _ in syllable_results.MEASURES:
            values = measures.get(column)
            picked = values[where[where < len(values)]] if values is not None else np.array([])
            picked = picked[np.isfinite(picked)]
            whole[column] = float(picked.mean()) if picked.size else math.nan
        recordings.append(whole)
        counts = syllable_results.transition_counts([labels], n)
        for a, b in zip(*np.nonzero(counts)):
            transitions.append({"recording": key, "uuid": uuid, "from": int(a), "to": int(b),
                                "count": int(counts[a, b])})
    columns = ["recording", "uuid", "syllable", "bouts", "frames", "share_of_bouts", "share_of_frames", "mean_bout_s",
               "median_bout_s", "bouts_per_minute", *names]
    _write_tables(ctx, record, {
        MEASURES_FILE: pd.DataFrame(rows).reindex(columns=columns),
        RECORDINGS_FILE: pd.DataFrame(recordings).reindex(
            columns=["recording", "uuid", "frames", "minutes", "bouts",
                     *(column for column, _, _ in syllable_results.MEASURES)]),
        TRANSITIONS_FILE: pd.DataFrame(transitions, columns=["recording", "uuid", "from", "to", "count"])})


def _write_tag_measures(ctx: _Context, record: Record) -> None:
    """The tag measures part (module docstring): for every recording analyzed, its row for each tag of the
    syllables the analysis shows (``syllable_results.tag_rows``), with its bouts per minute; no rows without tags."""
    import pandas as pd

    from moseq2_viz import syllable_results

    members = ctx.tag_members
    record.note("tags", {tag: list(syllables) for tag, syllables in members.items()})
    rows, names = [], {}
    if members:
        for key, uuid, labels, index, measures, fps in _recordings(ctx):
            names.update(dict.fromkeys(measures))
            found, pooled = syllable_results.tag_rows(key, uuid, labels, index, measures, fps, members)
            _per_minute(found, pooled["frames"], fps)
            rows += found
    columns = ["recording", "uuid", "tag", "syllables", "bouts", "frames", "share_of_bouts", "share_of_frames",
               "mean_bout_s", "median_bout_s", "bouts_per_minute", *names]
    _write_tables(ctx, record, {TAG_MEASURES_FILE: pd.DataFrame(rows).reindex(columns=columns)})


# ------------------------------------------------------------------------------- whether a part is up to date


def _check(ctx: _Context, part: _Part, record: Mapping) -> list[Reason]:
    """What the judgement can't see in ``part``'s record from its inputs alone: an input the record lists that the
    part no longer reads (syllable tags cleared, or a recording's extraction gone from the analysis, which is said
    as the recordings left out)."""
    unfinished = Reason("unfinished", ("unfinished", "analyze"), UNFINISHED, "analyze")
    entries = [item for item in record.get("inputs") or [] if isinstance(item, Mapping)]
    read = {id(input_entry(record, ctx.project, path)) for path in part.inputs}
    extra = [item for item in entries if id(item) not in read]
    if not extra or any(str(key) not in ctx.keys for key in (record.get("notes") or {}).get("sessions") or []):
        return []
    if any(input_entry({"inputs": extra}, ctx.project, path) is not None for path in _tag_files(ctx.project)):
        return [Reason("made again", ("made again", "", TAGS_CHANGED, ()),
                       f"{TAGS_CHANGED} since the analysis ran", "analyze")]
    return [unfinished]


def _tag_files(project: Project) -> list[Path]:
    """Every file the syllable tags can come from: the saved tags, and those drawn from the model's data."""
    from moseq2_viz import explorer, syllable_results
    from moseq2_viz.syllable_files import EXPLORER, results_folder

    return [explorer.tags_file(project), results_folder(project) / EXPLORER / syllable_results.EXPLORER_FILES["tags"]]


#: The options a part takes from the current model (how many syllables cover 99% of its frames): the model is an
#: input of every part that carries them, so a refit that changes them reads as the model fitted again.
FROM_MODEL = ("max_syllable", "syllables")


def _part_output(ctx: _Context, part: _Part, walk: Walk) -> Output:
    """``part`` as the judgement compares it (``moseq2_common.up_to_date``): against the model, the scores, the
    extractions, the syllable tags and the other parts it reads, the recordings it covers, its settings (all but
    those taken from the model, ``FROM_MODEL``) and, when it uses them, the groups."""
    extractions = {abspath(h5): key for key, h5 in zip(ctx.keys, ctx.extractions)}
    tags = abspath(ctx.tags_file) if ctx.tags_file is not None else None
    inputs = []
    for path in part.inputs:
        found = abspath(path)
        if found == abspath(ctx.model):
            inputs.append(Input(path, "fit-model", FIT_AGAIN, gone="the model is gone"))
        elif found == abspath(ctx.scores):
            inputs.append(Input(path, "scores-and-changepoints", "Scores and changepoints ran again",
                                gone="the scores are gone"))
        elif found in extractions:
            key = extractions[found]
            inputs.append(Input(path, "extract", "{keys} {was} extracted again",
                                gone=f"the extraction of {walk.label(key)} is gone", key=key))
        elif found == tags:
            inputs.append(Input(path, "", TAGS_CHANGED))
        else:
            inputs.append(Input(path, "analyze", ""))
    shown = "`analysis.{}`" if part.key == "views" else "`{}`"
    settings = [Setting(name, shown.format(name), value) for name, value in part.options.items()
                if name not in FROM_MODEL]
    return Output(part.outputs[0], "the analysis", "the analysis ran", name=part.key, record_file=part.record,
                  files=part.outputs, inputs=inputs, settings=settings, whose="Analysis's settings",
                  recordings=list(ctx.keys), groups=dict(ctx.groups) if part.uses_groups else None,
                  unfinished=UNFINISHED, check=lambda record: _check(ctx, part, record))


def _outputs(project: Project, walk: Walk) -> list[Output]:
    """Each part of the analysis as the judgement compares it (``_part_output``). Waits when there is no model or
    the project can't be analyzed as it stands (its scores among them), saying what ``analyze`` would stop
    with."""
    if model_file(project) is None:
        raise Waits(WAITING_NONE.format(earlier="Fit model", step="Analysis"))
    try:
        ctx = _context(project, quiet=True)
        check_inputs("Analysis", {ctx.scores: steps.SCORES_ADVICE})
        parts = _parts(ctx)
    except ExpectedError as error:
        raise Waits(_cant_analyze(error)) from None
    except (OSError, KeyError, ValueError, TypeError, EOFError) as error:
        raise Waits(UNREADABLE.format(error=_error_text(error)), stale=True) from None
    return [_part_output(ctx, part, walk) for part in parts]


def _current(project: Project, judged: Judged) -> str:
    """W51's line when every part is up to date: the recordings and groups analyzed, and when it last ran."""
    records = [state.record for state in judged.outputs.values() if isinstance(state.record, Mapping)]
    ended = []
    for record in records:
        with contextlib.suppress(TypeError, ValueError):
            ended.append(datetime.fromisoformat(str(record["ended"])))
    notes = next((record.get("notes") or {} for record in records if (record.get("notes") or {}).get("groups")), {})
    sessions = next(((record.get("notes") or {}).get("sessions") for record in records), None) or []
    groups = set((notes.get("groups") or {}).values()) or {None}
    return CURRENT.format(recordings=_count(len(sessions), "recording"), groups=_count(len(groups), "group"),
                          when=time_of_day(max(ended)) if ended else "")


#: Analysis as the judgement of whether each step's output is up to date reads it (``moseq2_common.up_to_date``).
DECLARED_STEPS = (Step("analyze", ("fit-model",), _outputs, current=_current),)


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


@contextlib.contextmanager
def _without_library_warnings():
    """Library warnings (pandas, seaborn, numpy's means of nothing) raised while a part is drawn stay out of the
    run's warnings, which are the step's own."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# ------------------------------------------------------------------------------- analyze


def _check_typed(typed: Mapping) -> None:
    known = setting_fields(AnalysisOptions)
    unknown = sorted(set(typed) - set(known))
    if unknown:
        raise unknown_names("Analysis", unknown, known=known)


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60} min"
    if seconds >= 60:
        return f"{seconds // 60} min {seconds % 60} s"
    return f"{seconds} s"


def _group_changes_line(ctx: _Context) -> str | None:
    """The line naming the recordings whose group changed since the model was fitted, in order; None when none did,
    or when the fit gave the groups no transitions of their own, so that the groups it was fitted in made no
    difference to it (assigning groups after the fit is the notebook's order)."""
    if not ctx.separate:
        return None
    moved = sorted((key, ctx.fitted_groups[ctx.uuids[key]], ctx.groups[key]) for key in ctx.keys
                   if ctx.uuids[key] in ctx.fitted_groups and ctx.fitted_groups[ctx.uuids[key]] != ctx.groups[key])
    if not moved:
        return None
    listed = [f"{key} ({then} then, {now} now)" for key, then, now in moved]
    said = in_sentence(listed, below="The {n} recordings listed below")
    return with_list(GROUPS_CHANGED.format(listed=said, are="is" if len(moved) == 1 else "are", model=ctx.model),
                     listed)


def analyze(project: Project, *, settings: Mapping | None = None, even_if_out_of_date: bool | None = None,
            reporter: Reporter | None = None) -> AnalysisRun | None:
    """Analysis in ``project`` (module docstring): every part not up to date written into the analysis folder, in
    order, then the views. A stop asked for between parts or recordings (``checkpoint``) ends the run; the parts
    written are kept, each with its record. ``settings`` are view settings (``AnalysisOptions``), saved to
    ``config.yaml`` once they are found to go together with the rest.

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
        if model_file(project) is None:
            raise ExpectedError(NO_MODEL, fix=NO_MODEL_FIX)
        with step_lock(project, "analyze"):
            return _analyze(project, typed)


def _analyze(project: Project, typed: Mapping) -> AnalysisRun:
    started = time.monotonic()
    out = report.current()
    ctx = _context(project, quiet=False)
    check_inputs("Analysis", {ctx.scores: steps.SCORES_ADVICE})
    groups = ctx.group_names
    chosen = view_settings(project, typed)
    _check_settings(project, chosen, len(groups))
    if typed:
        save_settings(project, AnalysisOptions, typed)
    line = _group_changes_line(ctx)
    if line:
        out.status(line)
    if len(groups) < 2:
        out.warning(f"{ONE_GROUP.format(group=groups[0])} To fix it: {ONE_GROUP_FIX}")
    if ctx.tags_problem:
        out.warning(ctx.tags_problem)
    ctx.folder.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    walk = Walk(project)
    for part in _parts(ctx):
        report.checkpoint()
        if walk.output(_part_output(ctx, part, walk), "analyze").state == "current":
            out.status(SKIPPED.format(title=part.title))
            skipped.append(part.key)
            continue
        if part.key == "transition_matrices":
            _remove_listed(part.record, ctx.folder, ".csv")
        with _without_library_warnings():
            part.run(_start(ctx, part))
        walk.forget()  # what this part wrote may be the next one's input
        out.status(WROTE.format(title=part.title))
        written.append(part.key)
    seconds = time.monotonic() - started
    out.status(CLOSING.format(recordings=_count(len(ctx.keys), "recording"), groups=_count(len(groups), "group"),
                              syllables=ctx.syllables, duration=_duration(seconds),
                              written=_count(len(written), "result"), skipped=len(skipped), folder=ctx.folder))
    return AnalysisRun(folder=ctx.folder, recordings=list(ctx.keys), groups=groups, syllables=ctx.syllables,
                       written=written, skipped=skipped, seconds=seconds)


# ------------------------------------------------------------------------------- status


def _cant_analyze(error: ExpectedError) -> str:
    """The status for a project that can't be analyzed as it stands: what ``analyze`` would stop with."""
    text = CANT_ANALYZE.format(problem=str(error))
    return text + CANT_ANALYZE_FIX.format(fix=error.fix) if error.fix else text


def _error_text(error: BaseException) -> str:
    detail = str(error).strip()
    return f"{type(error).__name__}: {detail}" if detail else type(error).__name__


def status_by_part(project: Project, *, label: Callable[[str], str] | None = None) -> AnalysisStatus:
    """Analysis's status (``moseq2_common.up_to_date``), with each part's own state beside it, from one judgement:
    what the notebook's Analysis step lists under "Computed". ``label`` names each recording in the text (its
    session key when None)."""
    walk = walk_for(project, label)
    judged = walk.step("analyze")
    return AnalysisStatus(walk.status("analyze"), {name: state.state for name, state in judged.outputs.items()})


def figure_data(project: Project, part: str) -> dict | None:
    """The numbers the figure of ``part`` (``fingerprints``) draws, as the run that drew it saved them beside it in
    ``plots/`` (``steps.fingerprint_data``); None when there are none, or they can't be read. Whether they are up to
    date is ``status_by_part``'s to say."""
    path = _data_of(analysis_folder(project) / PLOTS / FIGURES[part])
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ------------------------------------------------------------------------------- the views

#: Each per-syllable measure's (column, name, unit, scale): shares are shown as percentages.
_SCALE = {"share_of_frames": 100.0, "share_of_bouts": 100.0}


def _syllable_measures() -> list[dict]:
    return [{"key": key, "name": name, "unit": unit, "scale": _SCALE.get(key, 1.0)}
            for key, name, unit in SYLLABLE_MEASURES]


def _recording_measures() -> list[dict]:
    from moseq2_viz import syllable_results

    return [{"key": key, "name": name, "unit": unit, "scale": 1.0} for key, name, unit in syllable_results.MEASURES]


@dataclass
class ViewInputs:
    """What the views are drawn from (``view_inputs``), read once and kept while the view settings change."""

    project: Project
    #: The groups, sorted, and each one's recordings; the syllables (0 to n - 1) and their tags, joined.
    groups: list[str]
    recordings: dict[str, list[str]]
    syllables: int
    tags: dict[int, str]
    #: Each recording's measures of each syllable, its mean of each measure, and its transitions, each with a
    #: ``group`` column, for the recordings analyzed (pandas DataFrames).
    measures: object
    whole: object
    transitions: object
    #: Each recording's measures of each tag, with a ``group`` column (``TAG_MEASURES_FILE``), and each tag's
    #: syllables, the tags in the order the views show them; None and empty when the tags haven't been measured for
    #: this model.
    tag_measures: object = None
    tag_members: dict = field(default_factory=dict)
    #: Fit model's transitions (``syllable_results.transitions``) for this model, when computed.
    communities: dict | None = None
    #: What a view can't show, and why, by view.
    notes: dict = field(default_factory=dict)
    #: What the analysis read (``_context``), for the views' record.
    context: _Context | None = None


def _made_from(record_file: Path, ctx: _Context) -> bool:
    """Whether the record in ``record_file`` names ``ctx``'s model as it is now."""
    try:
        record = read_yaml(str(record_file)) if record_file.is_file() else None
    except Exception:  # noqa: BLE001 -- a record that can't be read names nothing
        return False
    if not isinstance(record, Mapping):
        return False
    entry = input_entry(record, ctx.project, ctx.model)
    return entry is not None and unchanged(entry, ctx.model)


def _measured_tags(record_file: Path) -> dict | None:
    """The tags, each with its syllables, the tag measures part measured, as its record in ``record_file`` notes
    them; None when it can't be read."""
    try:
        record = read_yaml(str(record_file))
    except Exception:  # noqa: BLE001 -- a record that can't be read notes nothing
        return None
    tags = ((record or {}).get("notes") or {}).get("tags") if isinstance(record, Mapping) else None
    if not isinstance(tags, Mapping):
        return None
    return {str(tag): [int(s) for s in syllables or []] for tag, syllables in tags.items()}


def _inputs_from(ctx: _Context) -> ViewInputs | None:
    """The views' inputs (``ViewInputs``) from what the measures part wrote for ``ctx``'s model; None when it
    hasn't been written for this model."""
    import pandas as pd

    from moseq2_viz import syllable_results

    folder = ctx.folder
    if not _made_from(folder / "syllable_measures.yaml", ctx):
        return None
    try:
        tables = [pd.read_csv(folder / name) for name in (MEASURES_FILE, RECORDINGS_FILE, TRANSITIONS_FILE)]
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None
    tagged = None
    if _made_from(folder / "tag_measures.yaml", ctx) and _measured_tags(folder / "tag_measures.yaml") == {
            tag: list(syllables) for tag, syllables in ctx.tag_members.items()}:
        try:
            tagged = pd.read_csv(folder / TAG_MEASURES_FILE, keep_default_na=False, na_values=[""],
                                 dtype={"tag": str, "syllables": str})
        except (OSError, ValueError, pd.errors.EmptyDataError):
            tagged = None
    group = {key: ctx.groups[key] for key in ctx.keys}
    kept = []
    for table in [*tables, *([tagged] if tagged is not None else [])]:
        table = table[table["recording"].astype(str).isin(group)].copy()
        table["recording"] = table["recording"].astype(str)
        table["group"] = table["recording"].map(group)
        kept.append(table)
    measures, whole, transitions = kept[:3]
    tagged = kept[3] if tagged is not None else None
    members = {}
    if tagged is not None:
        found = {str(tag): [int(s) for s in str(syllables).split()]
                 for tag, syllables in zip(tagged["tag"], tagged["syllables"])}
        members = {tag: found[tag] for tag in sorted(found, key=lambda t: (t.casefold(), t))}
    measures = measures[measures["syllable"] < ctx.syllables]
    analyzed = set(whole["recording"])
    groups = sorted({group[key] for key in ctx.keys if key in analyzed})
    notes = {}
    communities = syllable_results.transitions(ctx.project)
    if communities is None or len(communities["syllables"]) != ctx.syllables:
        communities = None
        notes["transitions"] = NO_COMMUNITIES
    if tagged is None:
        notes["tags"] = TAGS_NOT_MEASURED
    elif not members:
        notes["tags"] = NO_TAGS
    return ViewInputs(project=ctx.project, groups=groups,
                      recordings={g: [key for key in ctx.keys if key in analyzed and group[key] == g] for g in groups},
                      syllables=ctx.syllables, tags={s: own for s, own in ctx.tags.items() if s < ctx.syllables},
                      measures=measures, whole=whole, transitions=transitions, tag_measures=tagged,
                      tag_members=members, communities=communities, notes=notes, context=ctx)


def view_inputs(project: Project) -> ViewInputs | None:
    """What the views of ``project`` are drawn from, for its model and the groups in ``config.yaml`` now; None when
    there is no model, the project can't be read, or the measures part hasn't been written for this model."""
    try:
        return _inputs_from(_context(project, quiet=True))
    except (ExpectedError, OSError, KeyError, ValueError, TypeError, EOFError):
        return None


def _plain(value):
    """``value`` with every NaN or infinity as None and numpy's numbers as Python's, for the page."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    return value


def _long(table, column: str, item: str, scale: float):
    """``table``'s ``column`` as ``group_stats.compare`` reads it: ``item``, ``group``, ``value`` (times
    ``scale``) and ``recording``."""
    out = table[[item, "group", "recording", column]].rename(columns={item: "item", column: "value"}).copy()
    out["value"] = out["value"].astype(float) * scale
    return out


def _described(long, groups: Sequence[str], items: Sequence, settings: AnalysisOptions) -> list[dict]:
    """For each of ``items``: each group's point and spread (``settings``), n, and each recording's value."""
    out = []
    by_item = {item: part for item, part in long.groupby("item", sort=False)}
    for item in items:
        part = by_item.get(item)
        entry = []
        for group in groups:
            mine = part[part["group"] == group] if part is not None else long.iloc[0:0]
            described = group_stats.describe(mine["value"])
            point, low, high = (group_stats.estimate(described, settings.point_estimate, settings.spread)
                                if described["n"] else (math.nan, math.nan, math.nan))
            entry.append({"group": group, "point": point, "low": low, "high": high, "n": described["n"],
                          "values": [[str(r), float(v)] for r, v in zip(mine["recording"], mine["value"])
                                     if math.isfinite(float(v))]})
        out.append({"item": item, "groups": entry})
    return out


def _tests(long, groups: Sequence[str], settings: AnalysisOptions, *, across: bool):
    return group_stats.compare(long, groups, test=settings.test, post_hoc=settings.post_hoc,
                               correction=settings.correction, point=settings.point_estimate, across=across)


def _test_rows(tests, item) -> list[dict]:
    if tests is None or tests.empty:
        return []
    return [{key: value for key, value in row.items() if key != "item"}
            for row in tests[tests["item"] == item].to_dict("records")]


def _transitions_view(inputs: ViewInputs, how: str) -> dict:
    """Each group's transitions among the syllables, in the communities' order (number order without them), as
    ``how`` (``row`` or ``all``) says, with the counts."""
    n = inputs.syllables
    if inputs.communities is not None:
        order = [int(s) for s in inputs.communities["order"]]
        community = [int(c) for c in inputs.communities["community"]]
    else:
        order, community = list(range(n)), [0] * n
    groups = {}
    for group in inputs.groups:
        counts = np.zeros((n, n))
        mine = inputs.transitions[inputs.transitions["group"] == group]
        for a, b, c in zip(mine["from"], mine["to"], mine["count"]):
            if a < n and b < n:
                counts[int(a), int(b)] += c
        if how == "row":
            shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        else:
            shares = counts / max(counts.sum(), 1)
        groups[group] = {"counts": counts[np.ix_(order, order)], "shares": shares[np.ix_(order, order)]}
    return {"order": order, "community": [community[s] for s in order], "how": how, "groups": groups}


def views(inputs: ViewInputs | None, settings: AnalysisOptions) -> dict:
    """What the notebook's Analysis step draws, from ``inputs`` (``view_inputs``) with ``settings``; empty without
    inputs. ``groups`` (``{"name", "n"}`` each, sorted); ``syllables`` (n) and ``tags`` (each syllable's joined,
    by number as text);
    ``measures``, the measures to choose from (``{"key", "name", "unit"}``); ``comparison``, for the measure chosen
    and ``by`` (``syllables`` or ``tags``, ``compare_by``), a row per syllable (``item`` its number) or per tag
    (``item`` the tag, ``syllables`` those under it), each with its groups (``{"group", "point", "low", "high",
    "n", "values"}``, ``values`` each recording's ``[name, value]``) and its tests (``group_stats.compare``'s rows,
    corrected across the rows); ``summary``, the same for each recording-wide measure, its tests corrected across
    pairs only; ``transitions``; ``notes``, what a view can't show and why; ``settings``, the settings drawn. Every
    NaN is None."""
    if inputs is None:
        return {}
    groups = inputs.groups
    chosen = next((m for m in _syllable_measures() if m["key"] == settings.measure), _syllable_measures()[0])
    by_tag = settings.compare_by == "tags"
    if by_tag:
        table, column, items = inputs.tag_measures, "tag", list(inputs.tag_members)
    else:
        table, column, items = inputs.measures, "syllable", list(range(inputs.syllables))
    comparison = []
    if table is not None and items:
        long = _long(table, chosen["key"], column, chosen["scale"])
        tests = _tests(long, groups, settings, across=True) if len(groups) > 1 else None
        for entry in _described(long, groups, items, settings):
            row = {"item": entry["item"], "groups": entry["groups"], "tests": _test_rows(tests, entry["item"])}
            if by_tag:
                row["syllables"] = list(inputs.tag_members[entry["item"]])
            comparison.append(row)
    summary = []
    for measure in _recording_measures():
        if measure["key"] not in inputs.whole.columns:
            continue
        whole = _long(inputs.whole.assign(item=measure["key"]), measure["key"], "item", measure["scale"])
        found = _tests(whole, groups, settings, across=False) if len(groups) > 1 else None
        described = _described(whole, groups, [measure["key"]], settings)[0]
        summary.append({**{k: measure[k] for k in ("key", "name", "unit")}, "groups": described["groups"],
                        "tests": _test_rows(found, measure["key"])})
    return _plain({
        "groups": [{"name": g, "n": len(inputs.recordings[g])} for g in groups],
        "syllables": inputs.syllables,
        "tags": {str(s): own for s, own in inputs.tags.items()},
        "measures": [{k: m[k] for k in ("key", "name", "unit")} for m in _syllable_measures()],
        "comparison": {"by": "tags" if by_tag else "syllables", "measure": chosen["key"], "name": chosen["name"],
                       "unit": chosen["unit"], "rows": comparison},
        "summary": summary,
        "transitions": _transitions_view(inputs, settings.transitions),
        "notes": dict(inputs.notes),
        "settings": settings.settings(),
        "test_name": group_stats.test_name(settings.test, len(groups)) if len(groups) > 1 else "",
    })


# ------------------------------------------------------------------------------- the exports and figures


def _tags_of(inputs: ViewInputs, syllable) -> str:
    return inputs.tags.get(int(syllable), "")


def _group_tables(table, column: str, groups: Sequence[str], settings: AnalysisOptions, beside: str,
                  described_by: Callable[[object], str]):
    """Each group's point and spread estimates of every per-syllable measure, for every ``column`` value of
    ``table`` (a syllable or a tag), and every test behind the asterisks, each row with ``beside`` (the syllable's
    tags, the tag's syllables) as ``described_by`` gives it; in the units the views show (shares as percentages)."""
    import pandas as pd

    summary, tested = [], []
    for measure in _syllable_measures():
        if measure["key"] not in table.columns or table.empty:
            continue
        long = _long(table, measure["key"], column, measure["scale"])
        for item, part in long.groupby("item", sort=column == "syllable"):
            item = int(item) if column == "syllable" else str(item)
            for group in groups:
                described = group_stats.describe(part.loc[part["group"] == group, "value"])
                summary.append({"measure": measure["key"], "measure_name": measure["name"], "unit": measure["unit"],
                                column: item, beside: described_by(item), "group": group, **described})
        if len(groups) > 1 and settings.test != "none":
            found = _tests(long, groups, settings, across=True)
            found.insert(0, "measure", measure["key"])
            found.insert(1, "measure_name", measure["name"])
            found = found.rename(columns={"item": column})
            found.insert(3, beside, [described_by(item) for item in found[column]])
            tested.append(found)
    test_columns = ["measure", "measure_name", column, beside, *group_stats.COLUMNS[1:]]
    return (pd.DataFrame(summary), pd.concat(tested, ignore_index=True) if tested
            else pd.DataFrame(columns=test_columns))


def view_tables(inputs: ViewInputs, settings: AnalysisOptions) -> dict:
    """The tables ``exports/analyze/`` holds (``EXPORTS``), from ``inputs`` with ``settings``: pandas DataFrames,
    every measure's group estimates and tests in the units the views show (shares as percentages), and each
    recording's own numbers as Fit model's statistics hold them (shares from 0 to 1)."""
    import pandas as pd

    groups = inputs.groups
    tables = {}
    measures = inputs.measures.copy()
    measures.insert(1, "group", measures.pop("group"))
    measures.insert(4, "tags", [_tags_of(inputs, s) for s in measures["syllable"]])
    tables["syllable_measures"] = measures.drop(columns=["uuid"])
    tables["group_summary"], tables["group_tests"] = _group_tables(
        inputs.measures, "syllable", groups, settings, "tags", lambda s: _tags_of(inputs, s))
    tables["asterisks"] = pd.DataFrame([{"asterisks": mark, "p_corrected_below": threshold,
                                         "means": f"the corrected p-value (p_corrected) is below {threshold}"}
                                        for threshold, mark in group_stats.STARS])
    whole = inputs.whole.copy()
    whole.insert(1, "group", whole.pop("group"))
    tables["recording_measures"] = whole.drop(columns=["uuid"])
    behavior, behavior_tests = [], []
    for measure in _recording_measures():
        if measure["key"] not in inputs.whole.columns:
            continue
        long = _long(inputs.whole.assign(item=measure["key"]), measure["key"], "item", 1.0)
        for group in groups:
            behavior.append({"measure": measure["key"], "measure_name": measure["name"], "unit": measure["unit"],
                             "group": group, **group_stats.describe(long.loc[long["group"] == group, "value"])})
        if len(groups) > 1 and settings.test != "none":
            found = _tests(long, groups, settings, across=False).rename(columns={"item": "measure"})
            found.insert(1, "measure_name", measure["name"])
            behavior_tests.append(found)
    tables["behavioral_summary"] = pd.DataFrame(behavior)
    tables["behavioral_tests"] = (pd.concat(behavior_tests, ignore_index=True) if behavior_tests
                                  else pd.DataFrame(columns=["measure", "measure_name", *group_stats.COLUMNS[1:]]))
    view = _transitions_view(inputs, settings.transitions)
    order = view["order"]
    rows = []
    for group, matrices in view["groups"].items():
        counts = matrices["counts"]
        row_share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        all_share = counts / max(counts.sum(), 1)
        for i, a in enumerate(order):
            for j, b in enumerate(order):
                rows.append({"group": group, "from_syllable": a, "from_tags": _tags_of(inputs, a), "to_syllable": b,
                             "to_tags": _tags_of(inputs, b), "count": int(counts[i, j]),
                             "share_of_row": float(row_share[i, j]), "share_of_all": float(all_share[i, j])})
    tables["transitions"] = pd.DataFrame(rows)
    tables["transition_order"] = pd.DataFrame({"syllable": order, "tags": [_tags_of(inputs, s) for s in order],
                                               "community": view["community"], "position": range(len(order))})
    tagged = inputs.tag_measures
    if tagged is None:
        tagged = pd.DataFrame(columns=["recording", "uuid", "tag", "syllables", "group"])
    tagged = tagged.copy()
    tagged.insert(1, "group", tagged.pop("group"))
    tables["tag_measures"] = tagged.drop(columns=["uuid"])
    members = {tag: " ".join(map(str, syllables)) for tag, syllables in inputs.tag_members.items()}
    tables["tag_group_summary"], tables["tag_group_tests"] = _group_tables(
        tagged, "tag", groups, settings, "syllables", lambda tag: members.get(str(tag), ""))
    return tables


def write_views(project: Project, settings: AnalysisOptions | None = None, *, inputs: ViewInputs | None = None,
                reporter: Reporter | None = None) -> list[Path]:
    """Write the views (module docstring) with ``settings`` (``view_settings`` when None) from ``inputs``
    (``view_inputs`` when None), outside a run of the analysis: what the notebook's Analysis step does after a view
    setting changes. Each view's figure goes into ``plots/`` with the views' record, and ``exports/analyze/``
    (``view_tables``) is written whole. Nothing is written when there are no inputs. Returns the files written."""
    settings = settings or view_settings(project)
    inputs = inputs if inputs is not None else view_inputs(project)
    if inputs is None or inputs.context is None:
        return []
    ctx = inputs.context
    return _write_views(ctx, settings, _start(ctx, _views_part(ctx, settings)), inputs=inputs, reporter=reporter)


def _write_views(ctx: _Context, settings: AnalysisOptions, record: Record, *, inputs: ViewInputs | None = None,
                 reporter: Reporter | None = None) -> list[Path]:
    """The views' figures with ``record`` and their exports, from ``inputs`` (``_inputs_from(ctx)`` when None)."""
    from moseq2_common.exports import write_exports
    from moseq2_common.figures import save_figure
    from moseq2_viz import analysis_figures

    inputs = inputs if inputs is not None else _inputs_from(ctx)
    if inputs is None:
        return []
    drawn = views(inputs, settings)
    plots = ctx.folder / PLOTS
    draw = {"comparison": analysis_figures.group_comparison, "tag_comparison": analysis_figures.group_comparison,
            "summary": analysis_figures.behavioral_summary, "transitions": analysis_figures.transitions}
    shown = list(reversed(_drawn_views(settings)))
    # the comparison not chosen, syllable by syllable or tag by tag, would be left over from another choice
    for view in {"comparison", "tag_comparison"} - set(shown):
        for suffix in (".png", ".pdf", ".yaml"):
            (plots / f"{VIEW_FIGURES[view]}{suffix}").unlink(missing_ok=True)
    names = [f"{VIEW_FIGURES[view]}{suffix}" for view in shown for suffix in (".png", ".pdf")]
    finished = record.finish({"files": names})
    files = []
    # the comparison, whose file holds the views' record, last: a run stopped before it leaves the views unfinished
    for view in shown:
        files += save_figure(draw[view](drawn), plots / VIEW_FIGURES[view], finished)
    files += write_exports(ctx.project, "analyze", view_tables(inputs, settings), reporter=reporter)
    return files
