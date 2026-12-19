"""Analysis in a project: ``moseq2_viz.project.analyze``, which ``moseq2 analyze`` runs.

For the project's current model and the groups in ``config.yaml``, a run writes
into the model's analysis folder (``models/model/`` for ``models/model.p``):
``moseq_df`` and ``stats_df`` (``.parquet`` and ``.csv``), each recording's
measures of each syllable, each group's transition matrix and syllable counts
(``.csv``), and figures in ``plots/`` (``.png``, ``.pdf``): the fingerprints,
with the numbers they draw beside them (``.json``), the transition matrices, the
scalar summary, the group and per-recording position heatmaps, the transition
graph and the usage plot, then the group comparisons' figures, with the numbers
behind them in ``exports/analyze/``. Each part keeps a record of what it was
made from, and a run computes again only the parts whose record is out of date
with the model, the extractions, the groups, the syllable names or the settings,
saying which it skipped. Every recording in one group is a warning, and the
comparisons summarize all of them; a project with no model stops, saying to fit
one first (W47).

A copy of the analysis bundle's project is analyzed once, by ``moseq2 analyze``
(``conftest.analyzed``). A test that changes a project works on a light copy of
it (``analysis_projects.light_copy``), with the parts' work replaced by a
recorder where what is checked is which parts a run decides to compute. The
file layer's crowd movies (``steps.make_crowd_movies``) are rendered from the
same project.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_projects import analysis_files, light_copy, only_parts
from moseq2_common.yaml import read_yaml, write_config
from reporting import CollectingReporter

def _own(project) -> list[str]:
    """Analysis's own reasons for being out of date (``moseq2_common.up_to_date``), leaving out those of the steps
    before it: the bundle's model was fitted before records, so Fit model reads out of date there."""
    from moseq2_common.up_to_date import judge

    return [reason.text for reason in judge(project, "analyze").own]


#: Each part's record, in the analysis folder.
RECORDS = {
    "statistics": "moseq_df.yaml",
    "measures": "syllable_measures.yaml",
    "tag_measures": "tag_measures.yaml",
    "transition_matrices": "plots/transition_matrices.yaml",
    "fingerprints": "plots/moseq_fingerprint.yaml",
    "scalar_summary": "plots/scalars_summary.yaml",
    "group_heatmaps": "plots/group_heat_map.yaml",
    "recording_heatmaps": "plots/session_heat_map.yaml",
    "transition_graph": "plots/transitions.yaml",
    "usage": "plots/syll_stat.yaml",
    "views": "plots/group_comparison.yaml",
}

#: The figures in ``plots/``, each as ``.png`` and ``.pdf`` with its record; the groups are compared syllable by
#: syllable, as the settings say by default, so the tags' comparison is not drawn.
FIGURES = ("transition_matrices", "moseq_fingerprint", "scalars_summary", "group_heat_map", "session_heat_map",
           "transitions", "syll_stat", "group_comparison", "behavioral_summary", "transitions_by_group")
#: The figures the notebook's page draws itself, each with the numbers it draws beside it (``.json``).
DRAWN = ("moseq_fingerprint",)

#: The parts that compare groups; each recording's measures (not separated by group) don't.
BY_GROUP = ("statistics", "transition_matrices", "fingerprints", "scalar_summary", "group_heatmaps",
            "recording_heatmaps", "transition_graph", "usage", "views")

MOVIE = re.compile(r"syllable_sorted-id-(?P<sorted>\d+)_\(usage\)_original-id-(?P<original>\d+)\.mp4")


def _groups(project_folder) -> dict:
    return dict(read_yaml(str(Path(project_folder) / "config.yaml"))["groups"])


def _set_groups(project_folder, groups) -> None:
    data = read_yaml(str(Path(project_folder) / "config.yaml"))
    data["groups"] = dict(groups)
    write_config(data, str(Path(project_folder) / "config.yaml"))


def test_analyze_writes_every_table_and_figure_with_a_record(analyzed):
    from moseq2_viz.project import PARTS

    folder = analyzed.folder
    groups = sorted(set(_groups(analyzed.project.folder).values()))
    assert groups == ["amph", "saline"]
    for table in ("moseq_df", "stats_df"):
        for suffix in ("parquet", "csv", "yaml"):
            assert (folder / f"{table}.{suffix}").is_file(), (table, suffix)
    for group in groups:
        assert (folder / f"{group}_bigram_transition_matrix.csv").is_file()
        assert (folder / f"{group}_syllable_counts.csv").is_file()
    for stem in FIGURES:
        suffixes = ("json", "pdf", "png", "yaml") if stem in DRAWN else ("pdf", "png", "yaml")
        assert sorted(p.name for p in (folder / "plots").glob(f"{stem}.*")) == [f"{stem}.{s}" for s in suffixes], \
            stem

    assert set(RECORDS) == set(PARTS)
    for part, name in RECORDS.items():
        record = read_yaml(str(folder / name))
        assert record["step"] == "analyze", name
        assert record["notes"]["part"] == part, name
        assert record["notes"]["syllables"] == 47, name
    for name in ("syllable_measures.csv", "recording_measures.csv", "recording_transitions.csv", "tag_measures.csv"):
        assert (folder / name).is_file(), name
    assert not list((folder / "plots").glob("group_comparison_by_tag.*"))
    assert not (folder / "crowd_movies").exists()


def test_a_rerun_skips_what_is_up_to_date_and_says_so(analyzed):
    from moseq2_viz.project import PARTS, SKIPPED, analyze

    folder = analyzed.folder
    records = {name: (folder / name).stat().st_mtime_ns for name in RECORDS.values()}
    reporter = CollectingReporter()

    run = analyze(analyzed.project, even_if_out_of_date=True, reporter=reporter)

    assert run.written == [] and run.skipped == list(PARTS)
    for title in PARTS.values():
        assert SKIPPED.format(title=title) in reporter.statuses, title
    assert reporter.statuses[-1].startswith("Analyzed 20 recordings in 2 groups (47 syllables) in ")
    assert reporter.statuses[-1].endswith(f"0 results written, 11 already up to date. They are in {folder}.")
    assert {name: (folder / name).stat().st_mtime_ns for name in RECORDS.values()} == records
    assert _own(analyzed.project) == []


def test_changing_groups_redoes_only_what_compares_groups(analyzed, tmp_path, monkeypatch):
    from moseq2_viz.project import analyze

    project = light_copy(analyzed.project.folder, tmp_path / "project")
    groups = _groups(project.folder)
    moved = sorted(key for key, group in groups.items() if group == "amph")[0]
    _set_groups(project.folder, {**groups, moved: "saline"})

    assert _own(project) == [f"groups changed since the analysis ran: {moved} amph → saline"]
    ran = only_parts(monkeypatch)
    reporter = CollectingReporter()
    analyze(project, even_if_out_of_date=True, reporter=reporter)

    assert ran == list(BY_GROUP)
    # the bundle's model gave the groups no transitions of their own, so the groups it was fitted in don't matter
    assert not [line for line in reporter.statuses if "in a different group now" in line], reporter.statuses
    assert "Up to date, so not computed again: each recording's measures of each syllable." in reporter.statuses
    # the copy's records name the original's files; the original's are left as they were
    for group in ("amph", "saline"):
        assert (analyzed.folder / f"{group}_bigram_transition_matrix.csv").is_file(), group


def test_values_match_the_1x_notebook_cells(analyzed):
    """``moseq_df``, ``stats_df`` and each group's transition matrix and syllable counts are what the 1.x
    notebook's cells 4, 6, 12 and 13 computed from the same project, number for number."""
    from moseq2_common.bookkeeping import session_index
    from moseq2_viz.model.trans_graph import get_group_trans_mats, get_trans_graph_groups
    from moseq2_viz.model.util import compute_behavioral_statistics, parse_model_results, relabel_by_usage
    from moseq2_viz.scalars.util import scalars_to_dataframe
    from moseq2_viz.util import parse_index

    folder = analyzed.folder
    index = session_index(analyzed.project)
    _, sorted_index = parse_index(index)
    moseq_df = scalars_to_dataframe(sorted_index, model_path=str(analyzed.model))
    stats_df = compute_behavioral_statistics(moseq_df, count="usage", syllable_key="labels (usage sort)",
                                             usage_normalization=True, groupby=["group", "uuid"])
    pd.testing.assert_frame_equal(pd.read_parquet(folder / "moseq_df.parquet"), moseq_df.reset_index(drop=True))
    pd.testing.assert_frame_equal(pd.read_parquet(folder / "stats_df.parquet"), stats_df.reset_index(drop=True))
    assert len(pd.read_csv(folder / "moseq_df.csv")) == len(moseq_df)

    model = parse_model_results(str(analyzed.model))
    model["labels"] = relabel_by_usage(model["labels"], count="usage")[0]
    label_group, _ = get_trans_graph_groups(model, index, str(analyzed.model))
    groups = sorted({group for group in label_group if group is not None})
    matrices, usages = get_group_trans_mats(model["labels"], label_group, groups, 47, normalize="bigram")
    for group, matrix, usage in zip(groups, matrices, usages):
        np.testing.assert_array_equal(np.loadtxt(folder / f"{group}_bigram_transition_matrix.csv", delimiter=","),
                                      matrix)
        np.testing.assert_array_equal(np.loadtxt(folder / f"{group}_syllable_counts.csv", delimiter=","),
                                      np.array(list(usage.items())))


def test_the_analysis_covers_the_syllables_that_occur_most(analysis_project_1_6):
    """The analysis covers syllables 0 to n - 1 in the model's numbering: the n that occur most, which make up 99%
    of the times syllables occur, as 1.5.0's notebook counted (``get_num_syllables_for_coverage``). The bundle's
    model was fitted before fits renumbered their syllables, so it is renumbered as it is read."""
    import joblib

    from moseq2_common.project import Project
    from moseq2_common.syllables import occurrences, original_numbers, usage_order
    from moseq2_viz.model.util import get_num_syllables_for_coverage, parse_model_results
    from moseq2_viz.project import _context, covering, model_file

    project = Project.at(analysis_project_1_6)
    stored = joblib.load(model_file(project))
    model = parse_model_results(str(model_file(project)))
    labels = list(model["labels"])
    counts = occurrences(labels)
    n = covering(labels)

    assert "renumbered" not in stored
    assert original_numbers(model) == usage_order(stored["labels"], len(stored["model_parameters"]["ar_mat"])).tolist()
    assert (np.diff(counts) <= 0).all()
    assert n == 47 == get_num_syllables_for_coverage(labels, n_explained=99)
    assert counts[:n].sum() / counts.sum() >= 0.99 > counts[:n - 1].sum() / counts.sum()

    assert _context(project, quiet=True).syllables == n


class _Watching(CollectingReporter):
    """A reporter that notes the movies in ``folder`` each time a bar advances."""

    def __init__(self, folder):
        super().__init__()
        self.folder, self.seen = Path(folder), []

    def progress(self, label, total=None, *, unit=""):
        bar = super().progress(label, total, unit=unit)
        advance = bar.advance

        def watched(n=1):
            advance(n)
            self.seen.append(sorted(int(MOVIE.fullmatch(p.name)["sorted"]) for p in self.folder.glob("*.mp4")))

        bar.advance = watched
        return bar


def test_crowd_movies_render_most_used_first_one_at_a_time(analysis_project_1_6, tmp_path):
    """With one worker, each movie is written before the next is started, the most used syllable first, and the
    bar advances once per movie. Each movie's name gives its syllable's number and the number the fit first gave
    it, which the model file records."""
    from moseq2_common.report import reporting
    from moseq2_common.syllables import original_numbers
    from moseq2_viz.model.util import parse_model_results
    from moseq2_viz.options import CrowdMovieOptions
    from moseq2_viz.steps import make_crowd_movies

    model, extractions, scores, groups = analysis_files(analysis_project_1_6)
    output = tmp_path / "crowd_movies"
    reporter = _Watching(output)
    with reporting(reporter):
        make_crowd_movies(model, extractions, scores, output, CrowdMovieOptions(processes=1, max_examples=4),
                          groups=groups, syllables=range(3))

    (bar,) = reporter.bars
    assert (bar.label, bar.total, bar.unit, bar.done) == ("Rendering crowd movies", 3, "syllable", 3)
    assert reporter.seen == [[0], [0, 1], [0, 1, 2]]
    ordering = original_numbers(parse_model_results(str(model)))
    originals = {int(m["sorted"]): int(m["original"]) for m in map(MOVIE.fullmatch, (p.name for p in
                                                                                      output.glob("*.mp4")))}
    assert originals == {i: ordering[i] for i in range(3)}


def test_one_group_is_a_warning(analysis_project_1_6, tmp_path, monkeypatch):
    """Every recording in one group: the run says so and goes on, every part computed."""
    from moseq2_viz.project import ONE_GROUP, ONE_GROUP_FIX, PARTS, analyze

    project = light_copy(analysis_project_1_6, tmp_path / "project")
    _set_groups(project.folder, {key: "saline" for key in _groups(project.folder)})
    ran = only_parts(monkeypatch)
    reporter = CollectingReporter()

    run = analyze(project, even_if_out_of_date=True, reporter=reporter)

    assert reporter.warnings == [f"{ONE_GROUP.format(group='saline')} To fix it: {ONE_GROUP_FIX}"]
    assert run.groups == ["saline"]
    assert ran == list(PARTS)


def test_no_model_says_to_fit_first(tmp_path):
    from model_projects import model_project
    from moseq2_common.errors import ExpectedError
    from moseq2_viz.project import NO_MODEL, NO_MODEL_FIX, analyze, status_by_part

    project = model_project(tmp_path / "project")

    with pytest.raises(ExpectedError) as error:
        analyze(project, reporter=CollectingReporter())

    assert str(error.value) == NO_MODEL
    assert error.value.fix == NO_MODEL_FIX
    assert NO_MODEL == "`moseq2 analyze` analyzes the project's model, and this project has none yet."
    assert NO_MODEL_FIX == "fit one with `moseq2 fit-model` (or the notebook's Fit model step) first."
    assert not (Path(project.folder) / "models" / "model").exists()
    assert status_by_part(project).status.text == "Waiting for Fit model, which hasn't been run yet. Run it first."
