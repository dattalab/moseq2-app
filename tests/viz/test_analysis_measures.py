"""Each recording's measures of each syllable, which every group comparison is drawn from.

Analysis's measures part (``moseq2_viz.project``, ``MEASURES_FILE``) computes,
for every included recording the model labels, its rows of the per-syllable
statistics by the function Fit model's statistics are computed with
(``moseq2_viz.syllable_results.syllable_rows``), so a recording the model was
fitted to has the same row in both, with its bouts per minute beside them. A
recording Apply model labelled after the fit is in the model's labels but not in
Fit model's ``statistics.csv``; Analysis computes its rows all the same, and it
takes its place in its group in every comparison and export.

The views read what Fit model's run found for the model: its transitions,
ordered by their communities, the same order for every group, and its groups of
syllables that move alike, cut where the view settings say.

The project is a small synthetic one (``model_projects``), fitted in this
process with the syllables' results after the fit, as ``moseq2 fit-model`` runs
it; only the measures and the views are computed for real.
"""

from __future__ import annotations

import contextlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model_projects import model_project, set_groups, write_scores
from pca_projects import SESSIONS
from reporting import CollectingReporter

from moseq2_common.project import Project

#: The groups of the fitted recordings.
GROUPS = {"xerus/depth.avi": "control", "yak/depth.avi": "control", "zebra/depth.avi": "treated"}
#: The labels given to the recording Apply model labels after the fit: syllable 0 for 50 frames, 1 for 30, 0 for
#: 20, and for the last 100 frames syllable 9, which is beyond the syllables the views show (the fit labels too few
#: frames with it), so it has no row but counts among all the recording's bouts and frames.
NEW_LABELS = np.array([0] * 50 + [1] * 30 + [0] * 20 + [9] * 100, dtype=np.int64)


@contextlib.contextmanager
def _measures_and_views():
    """For the block, ``moseq2_viz.project.analyze`` computes only the measures and the views, for real."""
    from moseq2_viz import project as analysis

    real = analysis._parts
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(analysis, "_parts", lambda ctx: [part for part in real(ctx)
                                                       if part.key in ("measures", "views")])
        yield


def _analyze(project: Project):
    from moseq2_viz.project import analyze

    with _measures_and_views():
        return analyze(project, even_if_out_of_date=True, reporter=CollectingReporter())


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A synthetic project in two groups, fitted with the syllables' results after the fit, and analyzed."""
    from moseq2_model import project as model
    from moseq2_viz.syllable_results import compute

    project = model_project(tmp_path_factory.mktemp("analysis_measures") / "project", groups=GROUPS)
    np.random.seed(0)  # the sampler's seed comes from numpy's global generator: the same fit whatever ran before
    model.fit_model(project, even_if_out_of_date=True, after=compute, reporter=CollectingReporter())
    _analyze(project)
    return project


def _measures(project: Project) -> pd.DataFrame:
    from moseq2_viz.project import MEASURES_FILE, analysis_folder

    return pd.read_csv(analysis_folder(project) / MEASURES_FILE)


def _fit_rows(project: Project) -> pd.DataFrame:
    """Fit model's statistics (``statistics.csv``), one row per recording and syllable."""
    from moseq2_viz.syllable_results import results_folder

    return pd.read_csv(results_folder(project) / "statistics.csv")


def _same_rows(measures: pd.DataFrame, statistics: pd.DataFrame) -> None:
    columns = [column for column in statistics.columns if column in measures.columns]
    assert {"recording", "syllable", "bouts", "frames", "share_of_frames"} <= set(columns), columns
    keys = ["recording", "syllable"]
    pd.testing.assert_frame_equal(measures[columns].sort_values(keys).reset_index(drop=True),
                                  statistics[columns].sort_values(keys).reset_index(drop=True))


def test_a_fitted_recordings_measures_are_its_rows_of_fit_models_statistics(fitted):
    from moseq2_viz.project import RECORDINGS_FILE, analysis_folder, view_inputs

    measures = _measures(fitted)
    statistics = _fit_rows(fitted)

    assert sorted(set(measures["recording"])) == sorted(GROUPS)
    _same_rows(measures, statistics)
    # bouts per minute: the bouts over the minutes the model labels
    whole = pd.read_csv(analysis_folder(fitted) / RECORDINGS_FILE).set_index("recording")
    minutes = measures["recording"].map(whole["minutes"])
    np.testing.assert_allclose(measures["bouts_per_minute"], measures["bouts"] / minutes)
    inputs = view_inputs(fitted)
    assert inputs.recordings == {"control": ["xerus/depth.avi", "yak/depth.avi"], "treated": ["zebra/depth.avi"]}


def test_a_recording_apply_model_labelled_after_the_fit_is_measured_in_its_group(fitted, tmp_path):
    from apply_projects import NEW, add_recordings
    from moseq2_common.records import write_record
    from moseq2_model import project as model
    from moseq2_model.util import save_dict
    from moseq2_viz import syllable_results
    from moseq2_viz.project import view_inputs, view_settings, view_tables

    shutil.copytree(fitted.folder, tmp_path / "project")
    project = Project.at(tmp_path / "project")
    key, _, uuid, _ = NEW[0]
    add_recordings(project, NEW[:1])
    # Scores and changepoints has computed the new recording's scores
    write_scores(Path(project.folder) / "_pca" / "pca_scores.h5", [*(session[2] for session in SESSIONS), uuid])
    set_groups(project, {**GROUPS, key: "treated"})
    new = Path(project.folder) / model.NEW_LABELS_FILE
    save_dict(str(new), {"keys": [uuid], "labels": [NEW_LABELS], "metadata": {"groups": {uuid: "treated"}}})
    write_record(new, {"step": "apply-model", "notes": {"sessions": [key], "uuids": [uuid]}})
    fit = syllable_results._context(project)
    assert 2 <= fit.n <= 9
    model._add_labels(project, fit.model, new)

    _analyze(project)

    measures = _measures(project)
    assert sorted(set(measures["recording"])) == sorted([*GROUPS, key])
    # the fitted recordings' rows are still Fit model's, which leave the new recording out
    statistics = _fit_rows(project)
    assert key not in set(statistics["recording"])
    _same_rows(measures[measures["recording"] != key], statistics)
    # the new recording's, counted by hand from its labels
    rows = measures[measures["recording"] == key].set_index("syllable")
    assert sorted(rows.index) == list(range(fit.n))
    assert rows.loc[[0, 1], "bouts"].tolist() == [2, 1]
    assert rows.loc[[0, 1], "frames"].tolist() == [70, 30]
    # shares of all 200 frames and all 4 bouts, syllable 9's among them
    np.testing.assert_allclose(rows.loc[[0, 1], "share_of_frames"], [0.35, 0.15])
    np.testing.assert_allclose(rows.loc[[0, 1], "share_of_bouts"], [0.5, 0.25])
    np.testing.assert_allclose(rows.loc[[0, 1], "mean_bout_s"], [35 / 30, 30 / 30])
    assert (rows.drop(index=[0, 1])["bouts"] == 0).all()
    # minutes: 200 frames at 30 frames per second
    np.testing.assert_allclose(rows.loc[0, "bouts_per_minute"], 2 / (200 / 30 / 60))

    inputs = view_inputs(project)
    assert inputs.recordings == {"control": ["xerus/depth.avi", "yak/depth.avi"],
                                 "treated": ["zebra/depth.avi", key]}
    exported = view_tables(inputs, view_settings(project))["syllable_measures"]
    assert set(exported.loc[exported["recording"] == key, "group"]) == {"treated"}


def test_the_views_read_fit_models_communities_and_groups(fitted):
    from moseq2_viz import syllable_results
    from moseq2_viz.project import VIEW_FIGURES, analysis_folder, view_inputs, view_settings, view_tables, views

    inputs = view_inputs(fitted)
    settings = view_settings(fitted)
    drawn = views(inputs, settings)
    found = syllable_results.transitions(fitted)
    grouped = syllable_results.groups(fitted)

    # the transitions in the communities' order, one order for every group, each community marked
    assert "transitions" not in drawn["notes"] and grouped is not None
    order = [int(s) for s in found["order"]]
    assert drawn["transitions"]["order"] == order
    assert drawn["transitions"]["community"] == [int(found["community"][s]) for s in order]
    assert sorted(drawn["transitions"]["groups"]) == ["control", "treated"]
    # the syllables that move alike: every syllable Fit model grouped is a leaf, in its group
    alike = drawn["alike"]
    assert sorted(alike["leaves"]) == sorted(int(s) for s in grouped["states"])
    members = dict(zip(grouped["members"]["state"].astype(int), grouped["members"]["group"].astype(str)))
    assert alike["group_of"] == [members[s] for s in alike["leaves"]]
    assert alike["cut"] == pytest.approx(settings.grouping_cut)
    together = np.asarray(alike["together"])
    np.testing.assert_allclose(together, together.T)
    # what the transitions and groups views show is exported, and the syllables that move alike are drawn
    tables = view_tables(inputs, settings)
    assert tables["transition_order"]["syllable"].tolist() == order
    assert sorted(tables["syllable_groups"]["syllable"]) == sorted(alike["leaves"])
    assert (analysis_folder(fitted) / "plots" / f"{VIEW_FIGURES['alike']}.png").is_file()
