"""The syllables' results Fit model's run computes once its model is saved (``moseq2_viz.syllable_results``).

The run that fits the model goes on, in the same run, to each syllable's
statistics and crowd movie, the groups of similar syllables and each group's
movie, over the syllables that make up 99% of the times syllables occur
(``moseq2_common.syllables.shown_syllables``), and counts as finished only once
they are done. Each stage is written with its record beside the model, and is
read back by the functions Name syllables and Analysis draw from. The fit's
progress counts each stage on a bar of its name; a stop during them keeps the
model and the stages done, Fit model reads out of date until they are finished,
and the next run finishes them without fitting again. moseq2-model never imports
moseq2-viz: the app hands the fit the function that computes them.

The fits are of the small synthetic projects of ``model_projects``, in this
process (``moseq2_model.project.fit_model`` with ``after``), as ``moseq2
fit-model`` runs them.
"""

from __future__ import annotations

import ast
import itertools
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model_projects import model_project
from reporting import CollectingReporter

from moseq2_common.errors import ExpectedError, StepStopped
from moseq2_common.project import Project
from moseq2_common.syllables import AFTER_FIT, SHARE, shown_syllables
from moseq2_common.up_to_date import Walk

#: Every file the results are written as, by stage, in the model's syllables folder.
LAYOUT = {
    "statistics": ["bouts.csv", "statistics.csv", "statistics.yaml", "summary.csv", "transition_counts.csv",
                   "transition_order.csv"],
    "crowd_movies": ["crowd_movies.csv", "crowd_movies.yaml"],
    "grouping": ["grouping.yaml", "grouping/alignment.csv", "grouping/groups.csv", "grouping/members.csv",
                 "grouping/similarity.npz", "grouping/sweep.npz", "grouping/sweep_runs.csv",
                 "grouping/sweep_summary.csv", "grouping/usage.csv"],
    "group_movies": ["group_movies.yaml"],
}


class StopAt(CollectingReporter):
    """A reporter whose Stop is pressed when the bar ``label`` opens."""

    def __init__(self, label: str):
        super().__init__()
        self.label = label

    def progress(self, label, total=None, *, unit=""):
        if label == self.label:
            self.request_stop()
        return super().progress(label, total, unit=unit)


def _fit(project: Project, reporter=None):
    from moseq2_model import project as model
    from moseq2_viz.syllable_results import compute

    return model.fit_model(project, even_if_out_of_date=True, after=compute, reporter=reporter or CollectingReporter())


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A synthetic project fitted with the syllables' results after the fit, and what the fit reported."""
    project = model_project(tmp_path_factory.mktemp("syllable_results") / "project")
    reporter = CollectingReporter()
    np.random.seed(0)  # the sampler's seed comes from numpy's global generator: the same fit whatever ran before
    _fit(project, reporter)
    return project, reporter


@pytest.fixture
def copy(fitted, tmp_path):
    """A copy of the fitted project, for a test to change."""
    shutil.copytree(fitted[0].folder, tmp_path / "project")
    return Project.at(tmp_path / "project")


def _labels(project):
    from moseq2_viz.model.util import parse_model_results

    return [np.asarray(item) for item in parse_model_results(str(Path(project.folder) / "models/model.p"))["labels"]]


def _model_run(project) -> dict:
    from moseq2_common.records import run_of

    return run_of(Path(project.folder) / "models" / "model.p")


def _outputs(project) -> dict:
    return {name: state.state for name, state in Walk(project).step("fit-model").outputs.items()}


# ------------------------------------------------------------------------------- what the run writes


def test_the_fit_computes_each_syllables_results_beside_the_model(fitted):
    from moseq2_model.train.util import FIT_BAR
    from moseq2_viz import syllable_results

    project, reporter = fitted
    folder = syllable_results.results_folder(project)
    n = shown_syllables(_labels(project))

    assert folder == Path(project.folder) / "models" / "model" / "syllables"
    written = sorted(str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file())
    for files in LAYOUT.values():
        assert set(files) <= set(written), (files, written)
    assert [bar.label for bar in reporter.bars] == [FIT_BAR, *AFTER_FIT]
    assert all(bar.done == bar.total for bar in reporter.bars)
    assert re.fullmatch(
        rf"Computed each syllable's statistics, crowd movie and group for the {n} syllables that make up 99% of the "
        r"times syllables occur in \d+ s: (\d+ groups? of similar syllables|no syllables similar enough to group)\. "
        rf"They are in {re.escape(str(folder))}\.", reporter.statuses[-1])
    # the run counts as finished only with every stage done: each is up to date by its own record
    assert _outputs(project) == {"": "current", "statistics": "current", "crowd_movies": "current",
                                 "grouping": "current", "group_movies": "current"}
    assert "the syllables' results are unfinished" not in [r.text for r in Walk(project).step("fit-model").own]


def test_statistics_cover_every_recording_and_the_syllables_every_view_shows(fitted):
    from moseq2_model import project as model
    from moseq2_viz import syllable_results

    project, _ = fitted
    labels = _labels(project)
    n = shown_syllables(labels)
    table = syllable_results.statistics(project)
    summary = syllable_results.summary(project)
    bouts = syllable_results.bouts(project)

    assert SHARE == 0.99
    # the same syllables Fit model's results count
    assert model.fit_results(project)["used"] == n
    assert sorted(table["recording"].unique()) == ["xerus/depth.avi", "yak/depth.avi", "zebra/depth.avi"]
    assert sorted(table["syllable"].unique()) == list(range(n)) == summary["syllable"].tolist()
    for column, _, _ in syllable_results.MEASURES:
        assert column in table.columns and column in summary.columns, column
    # every other scalar the extraction has, under its own name
    assert {"centroid_x_px", "velocity_theta", "width_px"} <= set(table.columns)
    # usage: each syllable's share of a recording's bouts, every bout counted
    for key, rows in table.groupby("recording"):
        own = bouts[bouts["recording"] == key]
        for row in rows.itertuples():
            assert row.bouts == int((own["syllable"] == row.syllable).sum())
            assert row.share_of_bouts == pytest.approx(row.bouts / len(own))
    assert bouts.loc[bouts["syllable"] < n, "shown"].all() and not bouts.loc[bouts["syllable"] >= n, "shown"].any()
    assert summary["bouts"].tolist() == [int((bouts["syllable"] == s).sum()) for s in range(n)]
    # speeds per second from the extraction's per-frame velocities
    assert (table["speed_mm_s"].dropna() > 10).all()


def test_transitions_are_ordered_by_their_communities(fitted):
    from moseq2_viz import grouping, syllable_results

    project, _ = fitted
    found = syllable_results.transitions(project)
    n = len(found["syllables"])

    assert found["counts"].shape == (n, n) and found["counts"].sum() > 0
    assert sorted(found["order"].tolist()) == list(range(n))
    community, order = grouping.transition_communities(found["counts"])
    assert community.tolist() == found["community"].tolist() and order.tolist() == found["order"].tolist()
    positions = [found["community"][s] for s in found["order"]]
    assert positions == sorted(positions)


def test_crowd_movies_and_group_movies_play_in_a_browser(fitted):
    import av

    from moseq2_viz import crowd_in_place, syllable_results

    project, _ = fitted
    folder = syllable_results.results_folder(project)
    selection = pd.read_csv(folder / "crowd_movies.csv")
    movies = sorted((folder / "crowd_movies").glob("*.mp4")) + sorted((folder / "group_movies").glob("*.mp4"))

    assert movies
    for movie in movies:
        crowd_in_place.check_browser_mp4(movie)
        with av.open(str(movie)) as container:
            stream = container.streams.video[0]
            assert stream.width % 2 == 0 and stream.height % 2 == 0
    for row in selection.itertuples():
        path = syllable_results.crowd_movie(project, row.syllable)
        assert (path is None) == pd.isna(row.movie), row
        if path is not None:
            assert path.name == f"syllable_{row.syllable:02d}.mp4"


def test_the_groups_are_saved_with_their_cut_and_can_be_cut_again(fitted):
    from moseq2_viz import grouping, syllable_results

    project, _ = fitted
    found = syllable_results.groups(project)
    states = found["states"]

    assert found["tau"] == 0.9 == syllable_results.GROUPING_SETTINGS.tau
    assert syllable_results.GROUPING_SETTINGS == grouping.GroupingSettings(horizon=None, max_starts=1000,
                                                                           k_values=list(range(2, 21)), seeds=50,
                                                                           tau=0.9)
    assert found["coassignment"].shape == found["similarity"].shape == (len(states), len(states))
    assert found["k_values"] == [k for k in range(2, 21) if k < len(states)]
    assert sorted(found["members"]["state"]) == sorted(states.tolist())
    assert len(found["tree"]) == max(0, len(states) - 1)
    loose, _ = syllable_results.regroup(project, 0.0)
    assert len(loose) == 1 and sorted(map(int, loose["states"][0].split())) == sorted(states.tolist())
    pd.testing.assert_frame_equal(syllable_results.regroup(project, found["tau"])[0], found["groups"],
                                  check_dtype=False)


def test_a_group_movie_is_the_runs_own_or_made_on_request(fitted):
    from moseq2_viz import syllable_results

    project, _ = fitted
    found = syllable_results.groups(project)
    folder = syllable_results.results_folder(project) / "group_movies"
    with_movies = [s for s in range(len(found["states"]) + 5) if syllable_results.crowd_movie(project, s)]

    found_groups = []
    for row in found["groups"].itertuples():
        members = [int(s) for s in row.states.split()]
        found_groups.append(members)
        assert syllable_results.group_movie(project, members) == folder / f"{row.group}.mp4"
    # syllables no group of the run's holds exactly (which ones depends on the fit)
    picked = next([a, b] for a, b in itertools.combinations(with_movies, 2) if [a, b] not in found_groups)
    chosen = syllable_results.group_movie(project, picked)
    assert chosen == folder / "chosen" / f"syllables_{picked[0]}-{picked[1]}.mp4" and chosen.is_file()
    assert syllable_results.group_movie(project, [999]) is None


# ------------------------------------------------------------------------------- stopping and finishing


def test_a_stop_while_computing_keeps_the_model_and_the_next_run_finishes_without_fitting(copy):
    from moseq2_model import project as model
    from moseq2_viz import syllable_results

    folder = syllable_results.results_folder(copy)
    shutil.rmtree(folder / "crowd_movies")
    (folder / "crowd_movies.yaml").unlink()
    fitted_run = _model_run(copy)
    assert _outputs(copy)["crowd_movies"] == "none"
    assert "the syllables' results are unfinished" in [r.text for r in Walk(copy).step("fit-model").own]

    stopping = StopAt(AFTER_FIT[1])
    with pytest.raises(StepStopped):
        _fit(copy, stopping)
    run = model.fit_run(copy)

    assert _model_run(copy) == fitted_run
    assert stopping.statuses[0] == model.FINISHING.format(model=Path(copy.folder) / "models" / "model.p")
    assert stopping.statuses[1] == "Up to date, so not computed again: each syllable's statistics."
    assert (run.state, run.stage, run.finishing) == ("stopped", AFTER_FIT[1], True)
    assert model.state_line(run) == (
        f"The fit was stopped while rendering each syllable's crowd movie (0 of {run.total}); the model is kept, "
        "with the syllables' results finished so far.")
    assert _outputs(copy)["crowd_movies"] == "stale"

    finishing = CollectingReporter()
    _fit(copy, finishing)

    assert _model_run(copy) == fitted_run
    assert [bar.label for bar in finishing.bars] == [AFTER_FIT[1], AFTER_FIT[3]]
    assert "Up to date, so not computed again: the groups of similar syllables." in finishing.statuses
    assert set(_outputs(copy).values()) == {"current"}
    assert model.fit_run(copy).state == "done"


def test_a_crowd_movie_already_written_is_kept_when_the_stage_is_finished(copy):
    from moseq2_viz import syllable_results

    folder = syllable_results.results_folder(copy) / "crowd_movies"
    movies = sorted(folder.glob("*.mp4"))
    kept, gone = movies[0], movies[-1]
    written = kept.stat().st_mtime_ns
    gone.unlink()

    _fit(copy)

    assert kept.stat().st_mtime_ns == written and gone.is_file()
    assert set(_outputs(copy).values()) == {"current"}


def test_a_new_fit_makes_the_old_results_out_of_date_until_they_are_computed_again(copy):
    from moseq2_common.records import read_record
    from moseq2_model import project as model

    model_file = Path(copy.folder) / "models" / "model.p"
    model.fit_model(copy, even_if_out_of_date=True, settings={"kappa": 1e5}, reporter=CollectingReporter())

    assert read_record(model_file)["options"]["kappa"] == 1e5
    states = _outputs(copy)
    assert states[""] == "current" and {states[s] for s in states if s} == {"stale"}
    assert "the syllables' results are unfinished" in [r.text for r in Walk(copy).step("fit-model").own]


def test_labels_apply_model_adds_after_the_fit_leave_the_results_as_they_are(copy):
    """Apply model adds the labels of a recording extracted after the fit to the model (``_add_labels``); the
    results stay those of the recordings the model was fitted to, up to date, and a run computes none of them."""
    from apply_projects import NEW, add_recordings
    from moseq2_common.records import write_record
    from moseq2_model import project as model
    from moseq2_model.util import save_dict
    from moseq2_viz import syllable_results
    from moseq2_viz.model.util import parse_model_results
    from moseq2_viz.syllable_files import STAGES

    fitted = syllable_results._context(copy)
    add_recordings(copy, NEW[:1])
    key, _, uuid, _ = NEW[0]
    new = Path(copy.folder) / model.NEW_LABELS_FILE
    save_dict(str(new), {"keys": [uuid], "labels": [np.zeros(200, dtype=np.int64)],
                         "metadata": {"groups": {uuid: "default"}}})
    write_record(new, {"step": "apply-model", "notes": {"sessions": [key], "uuids": [uuid]}})
    model._add_labels(copy, fitted.model, new)

    assert uuid in [str(k) for k in parse_model_results(str(fitted.model))["keys"]]
    after = syllable_results._context(copy)
    assert (after.keys, after.order, after.n) == (fitted.keys, fitted.order, fitted.n)
    assert set(_outputs(copy).values()) == {"current"}
    assert syllable_results.compute(copy, reporter=CollectingReporter()).skipped == list(STAGES)


# ------------------------------------------------------------------------------- the checks the method makes


def test_labels_a_frame_off_are_refused_with_the_model_kept(copy):
    from moseq2_viz import syllable_results

    ctx = syllable_results._context(copy)
    ctx.labels = {uuid: np.roll(labels, 2) for uuid, labels in ctx.labels.items()}

    with pytest.raises(ExpectedError) as found:
        syllable_results._grouping(ctx)

    assert str(found.value) == (f"The model's labels in {ctx.model} match its syllables' dynamics best when each "
                                "label is read 2 frames later, not on the frame it is written for, so similar "
                                "syllables can't be found from them.")
    assert found.value.fix.endswith("the model itself is kept.")
    assert (Path(copy.folder) / "models" / "model.p").is_file()


def test_a_model_whitened_per_recording_is_refused_naming_the_setting(copy):
    from moseq2_viz import syllable_results

    ctx = syllable_results._context(copy)
    ctx.contents["run_parameters"]["whiten"] = "each"

    with pytest.raises(ExpectedError) as found:
        syllable_results._grouping_inputs(ctx)

    assert str(found.value) == syllable_results.WHITENING.format(how="each recording on its own", whiten="each")
    assert found.value.fix == "fit again with `whiten` set to all, the default (`moseq2 fit-model --whiten all`)."


def test_scores_the_model_was_not_fitted_to_are_refused(copy):
    import h5py

    from moseq2_viz import syllable_results

    with h5py.File(Path(copy.folder) / "_pca" / "pca_scores.h5", "a") as f:
        for uuid in f["scores"]:
            f["scores"][uuid][...] = f["scores"][uuid][()] * 2
    ctx = syllable_results._context(copy)

    with pytest.raises(ExpectedError) as found:
        syllable_results._grouping_inputs(ctx)

    assert str(found.value).startswith(f"The PC scores in {ctx.scores} aren't the ones the model in {ctx.model} was "
                                       "fitted to")


def test_a_model_fitted_with_a_validation_split_is_read_over_the_frames_it_labels(copy):
    """A model fitted with ``percent_split`` labels each recording up to its last ``percent_split`` percent and is
    whitened over those frames alone (moseq2-model's ``_training_frames``); its statistics and its grouping read
    the same frames."""
    import h5py

    from moseq2_model.helpers.data import _training_frames
    from moseq2_model.train.util import whiten_all
    from moseq2_viz import syllable_results

    ctx = syllable_results._context(copy)
    run = ctx.contents["run_parameters"]
    run.update(percent_split=20, hold_out=False)
    npcs = int(run["npcs"])
    with h5py.File(ctx.scores, "r") as f:
        scores = {uuid: np.asarray(f["scores"][uuid][()])[:, :npcs] for uuid in ctx.order}
    kept = {uuid: len(x) - int(np.ceil(len(x) * 0.2)) for uuid, x in scores.items()}
    ctx.labels = {uuid: labels[:kept[uuid]] for uuid, labels in ctx.labels.items()}
    _, ctx.contents["whitening_parameters"] = whiten_all(scores, fit_on=_training_frames(scores, ctx.order, run))

    inputs = syllable_results._grouping_inputs(ctx)
    syllable_results._statistics(ctx)

    assert [len(x) for x in inputs.scores] == [kept[uuid] for uuid in ctx.order]
    table = pd.read_csv(ctx.folder / "statistics.csv")
    labelled = {key: int((ctx.labels[ctx.uuids[key]] >= 0).sum()) for key in ctx.keys}
    for key, rows in table.groupby("recording"):
        assert rows["frames"].sum() <= labelled[key]


# ------------------------------------------------------------------------------- the fit's messages


def test_where_a_fit_stands_names_the_stage_of_the_results():
    from datetime import datetime

    from moseq2_model import project as model

    # today, so the status gives the time without the day
    started = datetime.now().astimezone().replace(hour=14, minute=5, second=0, microsecond=0).isoformat()
    running = model.FitRun(state="running", where="notebook", started=started, pid=1, host="h",
                           done=12, total=40, stage=AFTER_FIT[1])
    fitting = model.FitRun(state="running", where="notebook", started=started, pid=1, host="h",
                           done=3, total=10)

    assert model.fit_running_text(running) == ("Model fitted; rendering each syllable's crowd movie: 12 of 40, "
                                               "started 2:05 pm.")
    assert model.fit_running_text(fitting) == "Fitting: round 3 of 10, started 2:05 pm."
    for where, said in (("command line", " on the command line"), ("script", " in a Python script")):
        elsewhere = model.FitRun(state="running", where=where, started=started, pid=1, host="h", done=3, total=10)
        assert model.fit_running_text(elsewhere) == f"Fitting: round 3 of 10, started 2:05 pm{said}."
        assert model.started_elsewhere(elsewhere) == said.strip()
    assert model.where_it_ended(running) == "while rendering each syllable's crowd movie (12 of 40)"
    assert model.where_it_ended(fitting) == "at round 3 of 10"
    assert model.what_is_kept(running) == "the model is kept, with the syllables' results finished so far"
    assert model.what_is_kept(fitting) == "the model from before is kept"
    assert model.state_line(running) == "Computing the syllables' results as process 1 on h."
    died = model._died({**{k: getattr(running, k) for k in ("where", "started", "job_id", "pid", "host", "done",
                                                            "total", "log", "labelling", "stage", "finishing")}},
                       {"exit_code": 1}, None)
    assert str(died) == ("The fit ended while rendering each syllable's crowd movie (12 of 40) without finishing "
                         "(exit code 1).")


def test_moseq2_model_never_imports_moseq2_viz():
    import moseq2_model

    imported = []
    for path in Path(moseq2_model.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            imported += [(path.name, name) for name in names if name.split(".")[0] == "moseq2_viz"]

    assert imported == []


def test_judging_fit_model_imports_nothing_the_computing_needs():
    """Fit model's judgement reads the results through ``moseq2_viz.syllable_files``; the computing's modules (and
    networkx under them) stay unimported, so judging a project stays quick."""
    code = ("import sys; from moseq2_common.up_to_date import _declared; _declared('fit-model'); "
            "print(sorted(m for m in ('moseq2_viz.syllable_results', 'moseq2_viz.grouping', 'networkx') "
            "if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout

    assert out.strip() == "[]"


def test_angular_velocity_takes_each_turn_the_short_way_round():
    from moseq2_viz import syllable_results

    angle = np.array([np.pi - 0.05, -np.pi + 0.05, -np.pi + 0.15])
    measures = syllable_results._measures({"angle": angle}, 30.0, None)

    # 0.1 radians counter-clockwise each frame, across ±180° and after it
    np.testing.assert_allclose(measures["angular_velocity_deg_s"][1:], np.rad2deg([0.1, 0.1]) * 30)
    np.testing.assert_allclose(measures["turning_speed_deg_s"][1:], np.rad2deg([0.1, 0.1]) * 30)
    assert np.isnan(measures["angular_velocity_deg_s"][0])


def test_distance_from_the_arenas_center_is_in_mm_at_the_animals_depth():
    """The pixel distance from the centre of the arena's bounding box, times each frame's mm per pixel (the animal's
    width in mm over its width in pixels), so it doesn't depend on how high the camera hangs."""
    from moseq2_viz import syllable_results

    roi = np.zeros((10, 20), dtype=bool)
    roi[2:8, 4:16] = True  # the box's corner is (4, 2) and its centre (9.5, 4.5)
    scalars = {"centroid_x_px": np.array([5.5, 0.0, 1.0]), "centroid_y_px": np.array([2.5, 0.0, 1.0]),
               "width_mm": np.array([20.0, 30.0, np.nan]), "width_px": np.array([10.0, 10.0, np.nan])}

    measures = syllable_results._measures(scalars, 30.0, roi)

    np.testing.assert_allclose(measures["distance_to_center_mm"][:2], [0.0, np.hypot(5.5, 2.5) * 3.0])
    assert np.isnan(measures["distance_to_center_mm"][2])  # the animal wasn't found
    assert ("distance_to_center_mm", "Distance from the arena's center", "mm") in syllable_results.MEASURES


def test_a_warning_names_every_syllable_it_is_about_once_with_a_long_list_last():
    from moseq2_common.report import reporting
    from moseq2_viz import syllable_results

    reporter = CollectingReporter()
    with reporting(reporter):
        for syllables in ([7], [3, 7], [1, 3, 7, 9], []):
            syllable_results._warn_syllables(syllable_results.LEFT_OUT, syllables, ("is", "are"), nlags=3, horizon=9)

    rest = "no bout that has 3 frames before it and 9 after it, so"
    assert reporter.warnings == [
        f"Syllable 7 has {rest} it is left out of the groups.",
        f"Syllables 3 and 7 have {rest} they are left out of the groups.",
        f"The 4 syllables listed below have {rest} they are left out of the groups.\n  1\n  3\n  7\n  9"]
