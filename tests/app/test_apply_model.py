"""Apply model: labelling recordings added to a project after its model was fitted, with the project's own model.

``moseq2_app.apply`` is the step's project layer, which the notebook's Apply
model step (``apply_model()``) and ``moseq2 apply-model`` both call. It labels
every included recording the model labels nothing of
(``moseq2_model.project.recordings_to_label``), computing the PC scores again
first with the project's PCA when they don't cover them (on a cluster, as Scores
and changepoints' job, which labelling waits for), and adds the labels to
``models/model.p``: its labels, keys and metadata, in the model's numbering,
with the model's record kept as the fit wrote it and the labelling's record as
its note ``applied``. Fit model then reads up to date, fitted to some of the
included recordings and the others labelled with it; Analysis takes the new
recordings in. A recording added later still is labelled the next time, and a
recording left out is not. With no model, or with a PCA other than the one the
model's scores were computed with, it refuses before computing anything, saying
what to do; with nothing new to label it says so and writes nothing. A model
fitted with each group's own transitions labels each recording with its group's.
``moseq2 standalone apply-model`` gives the same labels on the same scores.

The model is fitted once for the module (``apply_projects.fitted_project``:
real Train PCA, Scores and changepoints and a three-round fit on three
synthetic recordings); each test copies it and adds the two recordings
``apply_projects.NEW``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import h5py
import joblib
import numpy as np
import pytest
from click.testing import CliRunner

from apply_projects import CAT, NEW, add_recordings, copied, fitted_project, model_file, pca_machine, scores_file
from pca_projects import SESSIONS, pca_project, set_computing, set_exclude
from reporting import CollectingReporter
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

from moseq2_common.errors import ExpectedError
from moseq2_common.records import read_record, write_record
from moseq2_common.yaml import read_yaml

#: The uuids of the recordings the model was fitted to, and of the two added.
FITTED_UUIDS = [uuid for _, _, uuid, _ in SESSIONS]
NEW_UUIDS = [uuid for _, _, uuid, _ in NEW]
#: A time of day as the status says it (``moseq2_common.clock.time_of_day``), and with ``at``.
CLOCK = r"(\d{4}-\d\d-\d\d at )?(1[0-2]|[1-9]):[0-5]\d [ap]m"
AT = r"(on \d{4}-\d\d-\d\d )?at (1[0-2]|[1-9]):[0-5]\d [ap]m"


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """The project the model was fitted in, before any recording was added."""
    return fitted_project(tmp_path_factory.mktemp("fitted") / "fitted")


@pytest.fixture
def added(fitted, tmp_path):
    """A copy of ``fitted`` with the two recordings ``NEW`` extracted into it."""
    project = copied(fitted, tmp_path / "project")
    add_recordings(project)
    return project


def _labels(project) -> dict:
    """The model's labels, by uuid."""
    contents = joblib.load(model_file(project))
    return {str(uuid): np.asarray(labels) for uuid, labels in zip(contents["keys"], contents["labels"])}


def _apply(project, reporter=None):
    from moseq2_app import apply

    with pca_machine():
        return apply.apply_model(project, reporter=reporter or CollectingReporter())


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        with pca_machine():
            return CliRunner().invoke(_cli(), [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


def _cli():
    from moseq2_app.cli import cli

    return cli


def _said(text: str, output: str) -> bool:
    """Whether ``output`` says ``text``, however the terminal wrapped it."""
    return " ".join(text.split()) in " ".join(output.split())


# ------------------------------------------------------------------------------- labelling


def test_the_new_recordings_are_labelled_into_the_model_and_fit_model_stays_up_to_date(added):
    from moseq2_app import apply
    from moseq2_app.status import step_status
    from moseq2_model import project as model

    before = _labels(added)
    fit_record = read_record(model_file(added))
    assert [item["key"] for item in model.recordings_to_label(added)] == [key for key, *_ in NEW]
    assert apply.status(added).text == "2 included recordings have no labels from the model yet."
    assert step_status(added, "fit-model").state == "stale"
    reporter = CollectingReporter()

    _apply(added, reporter)

    assert reporter.statuses[0] == apply.SCORES_FIRST
    assert model.LABELLING_LINE.format(n=2, s="s") in reporter.statuses
    assert re.fullmatch(rf"Labelled 2 recordings with the model in \d+ s and added their labels to "
                        rf"{re.escape(str(model_file(added)))}; Analysis takes them in when it runs again\.",
                        reporter.statuses[-1])
    labels = _labels(added)
    assert list(labels) == [*FITTED_UUIDS, *NEW_UUIDS]
    for uuid in FITTED_UUIDS:  # the fit's own labels are kept as they were
        np.testing.assert_array_equal(labels[uuid], before[uuid])
    with h5py.File(scores_file(added), "r") as f:
        for uuid in NEW_UUIDS:
            assert len(labels[uuid]) == len(f["scores"][uuid])
    contents = joblib.load(model_file(added))
    assert contents["train_list"] == contents["keys"]
    assert contents["metadata"]["uuids"] == [*FITTED_UUIDS, *NEW_UUIDS]
    assert contents["metadata"]["groups"] == {uuid: "default" for uuid in [*FITTED_UUIDS, *NEW_UUIDS]}

    # the model's record is the fit's, so what was made from the model stays up to date with it
    record = read_record(model_file(added))
    applied = record["notes"].pop("applied")
    assert record == {**fit_record, "notes": {k: v for k, v in fit_record["notes"].items() if k != "applied"}}
    assert (applied["step"], applied["notes"]["sessions"]) == ("apply-model", [key for key, *_ in NEW])
    assert applied["notes"]["fitted_scores"] is True
    assert applied["outputs"] == {"files": [str(model_file(added))]}

    found = step_status(added, "fit-model")
    assert found.state == "current", found.text
    assert re.fullmatch(rf"Up to date: fitted to 3 of the 5 included recordings, {CLOCK}; the other 2 were "
                        rf"labelled with it {AT}\.", found.text), found.text
    assert model.recordings_to_label(added) == []
    assert apply.status(added).state == "current"
    assert re.fullmatch(rf"Up to date: the model labels all 5 included recordings: it was fitted to 3, and labelled "
                        rf"2 more {AT}\.", apply.status(added).text), apply.status(added).text


def test_analysis_takes_the_new_recordings_in(added):
    from moseq2_viz.model.util import parse_model_results
    from moseq2_viz.project import _context, _load_model

    _apply(added)

    loaded = _load_model(model_file(added))
    assert sorted(loaded.labels) == sorted([*FITTED_UUIDS, *NEW_UUIDS])
    assert loaded.ordering == joblib.load(model_file(added))["renumbered"]["original"]
    assert [key for key in _context(added, quiet=True).keys] == [*(key for key, *_ in SESSIONS),
                                                                 *(key for key, *_ in NEW)]
    parsed = parse_model_results(str(model_file(added)), map_uuid_to_keys=True)
    assert sorted(parsed["labels"]) == sorted([*FITTED_UUIDS, *NEW_UUIDS])


def test_the_labels_match_standalone_apply_model(added, tmp_path):
    _apply(added)

    standalone = tmp_path / "standalone" / "labels.p"
    result = _run(["standalone", "apply-model", model_file(added), scores_file(added), "-o", standalone], tmp_path)

    assert result.exit_code == 0, result.output
    theirs = joblib.load(standalone)
    by_uuid = {str(uuid): labels for uuid, labels in zip(theirs["keys"], theirs["labels"])}
    ours = _labels(added)
    for uuid in NEW_UUIDS:
        np.testing.assert_array_equal(ours[uuid], by_uuid[uuid])


def test_a_recording_added_later_is_labelled_the_next_time_and_one_left_out_is_not(added):
    from moseq2_app.status import step_status
    from moseq2_model import project as model

    _apply(added)
    add_recordings(added, [CAT, ("dog/depth.avi", "dog", "uuid-dog", "2021-01-04T10:00:00.000000-05:00")])
    set_exclude(added, ["dog/depth.avi"])

    found = step_status(added, "fit-model")
    assert (found.state, found.text) == ("stale", f"Out of date: the model doesn't cover {CAT[0]} (Analysis leaves it "
                                                  "out until Apply model labels it or the model is fitted again).")
    assert [item["key"] for item in model.recordings_to_label(added)] == [CAT[0]]

    _apply(added)

    # the scores were computed again, so the recordings labelled before are labelled again from them
    assert list(_labels(added)) == [*FITTED_UUIDS, *NEW_UUIDS, "uuid-cat"]
    assert read_record(model_file(added))["notes"]["applied"]["notes"]["sessions"] == [
        *(key for key, *_ in NEW), CAT[0]]
    assert step_status(added, "fit-model").state == "current"
    assert model.recordings_to_label(added) == []


def test_labelling_more_keeps_the_labels_added_before_while_the_scores_are_as_they_were(added):
    """Labels Apply model added from the PC scores as they are now are kept when it labels another recording
    (``_add_labels``): the new labels follow them, every earlier label is unchanged, and the model's record notes
    the recordings labelled before and the new one."""
    from moseq2_model import project as model
    from moseq2_model.util import save_dict

    _apply(added)
    before = _labels(added)
    cat = np.arange(len(before[FITTED_UUIDS[0]])) % 3
    new = Path(added.folder) / model.NEW_LABELS_FILE
    save_dict(str(new), {"keys": ["uuid-cat"], "labels": [cat], "metadata": {"groups": {"uuid-cat": "default"}}})
    write_record(new, {"step": "apply-model",
                       "notes": {"sessions": [CAT[0]], "uuids": ["uuid-cat"], "groups": {CAT[0]: "default"}}})

    model._add_labels(added, model_file(added), new)

    labels = _labels(added)
    assert list(labels) == [*FITTED_UUIDS, *NEW_UUIDS, "uuid-cat"]
    for uuid in [*FITTED_UUIDS, *NEW_UUIDS]:
        np.testing.assert_array_equal(labels[uuid], before[uuid])
    np.testing.assert_array_equal(labels["uuid-cat"], cat)
    notes = read_record(model_file(added))["notes"]["applied"]["notes"]
    assert notes["sessions"] == [*(key for key, *_ in NEW), CAT[0]]
    assert notes["uuids"] == [*NEW_UUIDS, "uuid-cat"]
    assert set(notes["groups"]) == {*(key for key, *_ in NEW), CAT[0]}


def test_nothing_new_to_label_says_so_and_writes_nothing(fitted, tmp_path):
    from moseq2_app import apply
    from moseq2_model import project as model

    project = copied(fitted, tmp_path / "project")
    before = model_file(project).read_bytes()
    assert apply.status(project).text == ("Up to date: the model was fitted to all 3 included recordings, so there is "
                                          "nothing new to label.")
    reporter = CollectingReporter()

    assert _apply(project, reporter) is None

    assert reporter.statuses == [model.NOTHING_TO_LABEL]
    assert model_file(project).read_bytes() == before


def test_each_recording_is_labelled_with_its_groups_transitions(tmp_path, monkeypatch):
    from moseq2_model import steps
    from moseq2_model.options import ApplyOptions
    from moseq2_model.train import backend
    from moseq2_viz.project import _load_model
    from model_projects import set_groups

    project = fitted_project(tmp_path / "project", model={"separate_trans": True},
                             groups=dict(zip((key for key, *_ in SESSIONS), ("A", "B", "A"))))
    fitted = joblib.load(model_file(project))
    assert type(fitted["model"]).__name__ == "CorrectedRobustARHMMSeparateTrans"
    add_recordings(project, (*NEW, CAT))
    set_groups(project, {**dict(zip((key for key, *_ in SESSIONS), ("A", "B", "A"))),
                         NEW[0][0]: "A", NEW[1][0]: "B", CAT[0]: "B"})
    set_exclude(project, [CAT[0]])
    labelled_in = []
    real = backend.JaxARHMM.heldout_viterbi

    def noted(self, data, group_id=None, **kwargs):
        labelled_in.append(group_id)
        return real(self, data, group_id=group_id, **kwargs)

    monkeypatch.setattr(backend.JaxARHMM, "heldout_viterbi", noted)

    _apply(project)

    assert labelled_in == ["A", "B"]
    contents = joblib.load(model_file(project))
    assert contents["keys"] == [*FITTED_UUIDS, *NEW_UUIDS]
    assert contents["metadata"]["groups"] == {"uuid-xerus": "A", "uuid-yak": "B", "uuid-zebra": "A",
                                              "uuid-ant": "A", "uuid-bee": "B"}
    assert contents["renumbered"] == fitted["renumbered"]
    # the same labels as labelling each recording with its group by hand
    by_hand = tmp_path / "by_hand.p"
    steps.apply_model(model_file(project), scores_file(project), by_hand, ApplyOptions(), sessions=NEW_UUIDS,
                      groups={"uuid-ant": "A", "uuid-bee": "B"}, reporter=CollectingReporter())
    ours = _labels(project)
    for uuid, theirs in zip(NEW_UUIDS, joblib.load(by_hand)["labels"]):
        np.testing.assert_array_equal(ours[uuid], theirs)
    loaded = _load_model(model_file(project))
    assert loaded.ordering == fitted["renumbered"]["original"]
    assert loaded.fitted_groups["uuid-ant"] == "A" and loaded.fitted_groups["uuid-bee"] == "B"


# ------------------------------------------------------------------------------- refusals


def test_a_project_with_no_model_waits_and_refuses(tmp_path):
    from moseq2_app import apply
    from moseq2_model import project as model

    project = pca_project(tmp_path / "project")
    assert (apply.status(project).state, apply.status(project).text) == (
        "blocked", "Waiting for Fit model: this project has no model yet.")

    with pytest.raises(ExpectedError) as raised:
        _apply(project)

    assert str(raised.value) == model.NO_MODEL
    assert (raised.value.fix, raised.value.command_line_fix) == ("fit the model first in the Fit model step.",
                                                                 "fit the model first with `moseq2 fit-model`.")
    assert not (Path(project.folder) / "_pca").exists(), "nothing was computed"


def test_a_pca_trained_again_refuses_before_computing_anything(added):
    from moseq2_app import apply

    components = Path(added.folder) / "_pca" / "pca.h5"
    record = read_record(components)
    write_record(components, {**record, "ended": "2030-01-01T10:00:00+00:00"})  # as a later Train PCA leaves it
    scores = scores_file(added).read_bytes()
    model = model_file(added).read_bytes()

    with pytest.raises(ExpectedError) as raised:
        _apply(added)

    assert str(raised.value) == (f"Train PCA ran again after the model was fitted, so the project's PCA, {components}, "
                                 "isn't the one the model's scores were computed with, and the model can't label "
                                 "scores computed with it.")
    assert raised.value.fix == "fit the model again in the Fit model step, which labels every included recording."
    assert raised.value.command_line_fix == ("fit the model again with `moseq2 fit-model`, which labels every "
                                             "included recording.")
    assert (scores_file(added).read_bytes(), model_file(added).read_bytes()) == (scores, model)
    status = apply.status(added)
    assert status.state == "blocked" and status.text.startswith("Can't label new recordings. Train PCA ran again")


def test_a_model_whose_record_notes_no_pca_says_to_fit_again(added):
    from moseq2_model import project as model

    record = read_record(model_file(added))
    record["notes"].pop("scores_from")
    write_record(model_file(added), record)

    with pytest.raises(ExpectedError) as raised:
        _apply(added)

    assert str(raised.value) == model.UNNOTED_MODEL.format(model=model_file(added))
    assert raised.value.fix == model.FIT_AGAIN_FIX


def test_recordings_the_scores_lack_say_both_ways_on(tmp_path, monkeypatch):
    """Recordings to label that the PC scores have nothing for: one or two named in the sentence, more listed after
    the fix; the fix says to compute the scores again or to leave them out."""
    from moseq2_model import project as model

    scores = tmp_path / "pca_scores.h5"
    with h5py.File(scores, "w") as f:
        f.create_group("scores").create_dataset("u0", data=np.zeros((3, 2)))
    monkeypatch.setattr(model, "_scores_file", lambda project: scores)
    recordings = [{"uuid": f"u{i}", "key": f"new_{i}/depth.avi"} for i in range(5)]

    with pytest.raises(ExpectedError) as one:
        model._check_scores_cover(None, recordings[:2], "scores")
    with pytest.raises(ExpectedError) as two:
        model._check_scores_cover(None, recordings[:3], "scores")
    with pytest.raises(ExpectedError) as several:
        model._check_scores_cover(None, recordings, "scores")

    assert str(one.value) == (f"The PC scores in {scores} have none for new_1/depth.avi, which was extracted after the "
                              "scores were computed.")
    assert one.value.fix == ("run Scores and changepoints, then label the new recordings again. To leave it out "
                             "instead, untick it in Setup's recording list.")
    assert one.value.command_line_fix == ("run `moseq2 scores-and-changepoints`, then `moseq2 apply-model` again. To "
                                          "leave it out instead, run `moseq2 setup --exclude RECORDING`.")
    assert two.value.message == (f"The PC scores in {scores} have none for new_1/depth.avi and new_2/depth.avi, "
                                 "which were extracted after the scores were computed.")
    assert "untick them in Setup's recording list" in two.value.fix
    assert several.value.message == (f"The PC scores in {scores} have none for the 4 recordings to label listed below, "
                                     "which were extracted after the scores were computed.")
    assert "untick them in Setup's recording list" in several.value.fix
    assert several.value.command_line_fix.endswith("run `moseq2 setup --exclude RECORDING` for each.")
    assert several.value.items == [f"new_{i}/depth.avi" for i in range(1, 5)]


# ------------------------------------------------------------------------------- the command line


def test_moseq2_apply_model_labels_the_new_recordings_and_then_has_nothing_to_do(added):
    from moseq2_app import apply
    from moseq2_model import project as model

    result = _run(["apply-model"], added.folder)

    assert result.exit_code == 0, result.output
    assert _said(apply.SCORES_FIRST, result.output)
    assert _said("Labelling 2 recordings with the project's model.", result.output)
    assert _said("Labelled 2 recordings with the model in", result.output)
    assert list(_labels(added)) == [*FITTED_UUIDS, *NEW_UUIDS]

    again = _run(["apply-model"], added.folder)
    assert again.exit_code == 0, again.output
    assert _said(model.NOTHING_TO_LABEL, again.output)

    stopped = _run(["apply-model", "--stop"], added.folder)
    assert stopped.exit_code == 0, stopped.output
    assert _said("No labelling or fit is queued or running in this project.", stopped.output)


def test_moseq2_apply_model_on_a_cluster_submits_one_job_and_saves_where_it_runs(added, fake_slurm):  # noqa: F811
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(added, "apply-model", cluster_type="slurm")

    result = _run(["apply-model", "--memory", "24GB"], added.folder)

    assert result.exit_code == 0, result.output
    (job_id,) = fake_slurm.jobs()
    assert _said(f"Submitted labelling as job {job_id}. Run `moseq2 show-status` to see where it stands, `moseq2 "
                 f"apply-model --wait` to follow it, or `moseq2 apply-model --stop` to cancel it.", result.output)
    assert read_yaml(str(added.config_file))["computing"]["apply-model"]["memory"] == "24GB"
    job = read_yaml(str(Path(added.folder) / "models" / "fit-job.yaml"))["job"]
    assert (job["step"], job["labelling"], job["sessions"]) == ("fit-model", True, [key for key, *_ in NEW])
    run = model.fit_run(added)
    assert (run.state, run.labelling, run.total) == ("queued", True, 2)

    stopped = _run(["apply-model", "--stop"], added.folder)

    assert stopped.exit_code == 0, stopped.output
    assert fake_slurm.calls("scancel") == [[job_id]]
    assert _said(f"Stopped labelling (job {job_id}) at recording 0 of 2; the model is kept as it was.",
                 stopped.output)
    assert list(_labels(added)) == FITTED_UUIDS


def test_scores_set_to_run_on_a_cluster_are_computed_by_their_job_before_labelling(added, fake_slurm):  # noqa: F811
    """Scores and changepoints on a cluster is a job: labelling waits for it, then labels from the scores it
    computed."""
    from moseq2_pca.project import pca_run

    set_computing(added, "scores-and-changepoints", cluster_type="slurm")

    _apply(added)

    (args,) = fake_slurm.calls("sbatch")
    assert args[args.index("-J") + 1] == "moseq2-scores-and-changepoints"
    assert pca_run(added, "scores-and-changepoints").state == "done"
    labels = _labels(added)
    assert list(labels) == [*FITTED_UUIDS, *NEW_UUIDS]
    with h5py.File(scores_file(added), "r") as f:
        for uuid in NEW_UUIDS:
            assert len(labels[uuid]) == len(f["scores"][uuid])


def test_a_scores_job_that_fails_stops_labelling_before_it_starts(added, fake_slurm):  # noqa: F811
    set_computing(added, "scores-and-changepoints", cluster_type="slurm", memory="32GB")
    fake_slurm.fail("OUT_OF_MEMORY", "run-job")
    model = model_file(added).read_bytes()

    with pytest.raises(ExpectedError) as raised:
        _apply(added)

    assert (str(raised.value), raised.value.fix) == (
        "The job ran out of its 32 GB of memory.", "raise Memory per job to 40 GB and press Compute again.")
    assert model_file(added).read_bytes() == model


# ------------------------------------------------------------------------------- the notebook's step


def _open(project, monkeypatch):
    import moseq2_app.notebook as notebook

    monkeypatch.chdir(project.folder)
    monkeypatch.setattr("moseq2_pca.util.get_env_cpu_and_mem", lambda: (2e9, 2))
    return notebook.apply_model()


def _until(check, timeout: float = 300.0, what: str = "labelling"):
    import time

    end = time.monotonic() + timeout
    while not check():
        if time.monotonic() > end:
            raise AssertionError(f"{what} never got there")
        time.sleep(0.2)


def test_the_step_lists_the_new_recordings_and_labels_them_apart_from_the_notebook(added, monkeypatch):
    from IPython.core.formatters import DisplayFormatter

    from moseq2_app.notebook.apply import RUNS_APART, WHERE_IT_RUNS
    from moseq2_app.status import step_status

    widget = _open(added, monkeypatch)

    assert DisplayFormatter().format(widget)[0]["text/plain"] == "Run this cell to open Apply model."
    assert widget.phase == "modeling"
    assert widget.status == {"state": "none", "blocked": False,
                             "text": "2 included recordings have no labels from the model yet."}
    assert widget.results == {"to_label": ["ant", "bee"]}
    assert [(s["title"], s["note"], [f["key"] for f in s["fields"]]) for s in widget.sections] == [
        ("Where it runs", RUNS_APART, list(WHERE_IT_RUNS))]

    widget.start(dict(widget.saved))
    run = widget.wait(600)

    assert run["state"] == "finished", widget.problem
    assert list(_labels(added)) == [*FITTED_UUIDS, *NEW_UUIDS]
    assert widget.status["state"] == "current" and widget.status["blocked"] is True
    assert widget.results == {"to_label": []}
    assert step_status(added, "fit-model").state == "current"


def test_stop_cancels_labelling_on_the_cluster_and_keeps_the_model(added, monkeypatch, fake_slurm):  # noqa: F811
    fake_slurm.hold()
    set_computing(added, "apply-model", cluster_type="slurm")
    widget = _open(added, monkeypatch)

    widget.start(dict(widget.saved))
    _until(lambda: widget.run["state"] != "running" or widget.run.get("total"), what="the start")

    assert (widget.run["state"], widget.run["where"], widget.run["labelling"]) == ("running", "the cluster", True)
    assert re.fullmatch(r"Waiting in the cluster's queue since (1[0-2]|[1-9]):[0-5]\d [ap]m\.", widget.status["text"])
    (job_id,) = fake_slurm.jobs()

    widget.stop()

    assert fake_slurm.calls("scancel") == [[job_id]]
    assert widget.run["state"] == "stopped"
    assert re.fullmatch(r"Stopped at (1[0-2]|[1-9]):[0-5]\d [ap]m, at recording 0 of 2\. The model is kept as it "
                        r"was, with no labels added\.", widget.problem["title"])
    assert widget.problem["fix"] == "press Label new recordings to start again."
    assert list(_labels(added)) == FITTED_UUIDS


def test_fit_model_leaves_labelling_to_its_own_step_once_it_has_ended(added, monkeypatch, fake_slurm):  # noqa: F811
    """A Fit model GUI follows labelling while it runs, but labelling that failed is Apply model's to show."""
    from moseq2_app.notebook import apply_model, fit_model

    fake_slurm.hold()
    set_computing(added, "apply-model", cluster_type="slurm")
    _apply(added)
    (job_id,) = fake_slurm.jobs()
    monkeypatch.chdir(added.folder)
    assert fit_model().run["labelling"] is True

    fake_slurm.set(job_id, state="FAILED")

    fit = fit_model()
    assert (fit.run["state"], fit.problem) == ("idle", {})
    apply = apply_model()
    assert apply.run["state"] == "failed" and apply.problem["title"]
