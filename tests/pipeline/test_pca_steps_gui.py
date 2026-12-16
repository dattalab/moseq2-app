"""The notebook's Train PCA and Scores and changepoints steps: ``train_pca()`` and ``scores_and_changepoints()``.

Running either cell only opens its GUI on the project in the notebook's folder:
its status (up to date or not, and why), its results once it has run, where it
runs and more settings. Pressing the button runs the step in the background
through ``moseq2_pca.project``; when it ends, the results and every open GUI's
status follow. "Where it runs" shows what Fit model's does: this computer's
cores, or on the cluster the partition and the job's memory and time. On a
cluster the step is one SLURM job the GUI follows, whichever GUI or command
started it, and Stop cancels it. While it runs the status gives its percent
done, with the time left. Stop keeps the outputs from before and the settings
as typed. Train PCA is out of date once the recordings included change, and
Scores and changepoints waits for it then. Every chart a GUI shows is also
saved in the project with the record of the run that made it, and its numbers
in the step's exports, which the Export button offers.

The cluster tests run against the stand-ins in ``tests/fake_slurm``
(``slurm_fakes``).
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import moseq2_pca.util as util
from pca_projects import SESSIONS, pca_project, set_computing, set_exclude
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

from moseq2_common.clock import time_of_day
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml

@pytest.fixture
def in_folder(monkeypatch):
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    yield os.chdir
    os.chdir(before)


def _open(project, in_folder, step):
    import moseq2_app.notebook as notebook

    in_folder(project.folder)
    return getattr(notebook, step)()


def _trained(project):
    from moseq2_pca.project import train_pca

    return train_pca(project)


def _scored(project):
    from moseq2_pca.project import scores_and_changepoints

    return scores_and_changepoints(project)


def _when(output):
    return time_of_day(read_record(output)["ended"])


def test_train_pca_runs_in_the_background_and_shows_its_results(tmp_path, in_folder):
    project = pca_project(tmp_path / "project")
    widget = _open(project, in_folder, "train_pca")
    assert widget.status["state"] == "none"
    assert widget.results == {}
    assert widget.run["state"] == "idle"

    widget.start(dict(widget.saved))
    assert widget.run["state"] == "running"
    run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    assert widget.problem == {}
    components = Path(project.folder) / "_pca" / "pca.h5"
    assert widget.status == {"state": "current", "blocked": False,
                             "text": f"Up to date: trained on all 3 included recordings, {_when(components)}."}
    results = widget.results
    assert len(results["ratio"]) == len(results["cumulative"]) == 25
    assert results["cumulative"][-1] == pytest.approx(sum(results["ratio"]))
    assert 1 <= results["n_for_90"] <= 25
    assert results["share_at_n"] == pytest.approx(results["cumulative"][results["n_for_90"] - 1])
    assert len(results["components"]) == 10
    assert all(image.startswith("data:image/png;base64,") for image in results["components"])


#: What both GUIs show under "Where it runs", in order: where, this computer's cores, then the cluster job's
#: settings, as Fit model's does.
WHERE_IT_RUNS = ["cluster_type", "cores", "partition", "memory", "wall_time"]
ON_THE_CLUSTER = {"key": "cluster_type", "value": "slurm"}


def _where(widget) -> dict:
    where = widget.sections[0]
    assert where["title"] == "Where it runs"
    return {field["key"]: field for field in where["fields"]}


def test_scores_where_it_runs_shows_the_jobs_partition_memory_and_time(tmp_path, in_folder):
    """On the cluster "Where it runs" shows the job's partition, memory and time, holding the values the command
    line saved (``moseq2 scores-and-changepoints --partition long --memory 48GB``), with no note under it; a
    change on the page is saved when the step runs."""
    project = pca_project(tmp_path / "project")
    set_computing(project, "scores-and-changepoints", partition="long", memory="48GB")

    widget = _open(project, in_folder, "scores_and_changepoints")
    fields = _where(widget)

    assert list(fields) == WHERE_IT_RUNS
    assert "note" not in widget.sections[0]
    assert {key: fields[key]["show_if"] for key in ("partition", "memory", "wall_time")} == \
        dict.fromkeys(("partition", "memory", "wall_time"), ON_THE_CLUSTER)
    assert {key: fields["memory"][key] for key in ("type", "label", "min", "max")} == \
        {"type": "number", "label": "Memory per job", "min": 2, "max": 512}
    assert (widget.saved["partition"], widget.saved["memory"]) == ("long", 48)

    _trained(project)
    widget = _open(project, in_folder, "scores_and_changepoints")
    widget.start({**widget.saved, "partition": "short", "memory": 40})
    run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    saved = read_yaml(str(project.config_file))["computing"]["scores-and-changepoints"]
    assert (saved["partition"], saved["memory"]) == ("short", "40GB")
    assert (widget.saved["partition"], widget.saved["memory"]) == ("short", 40)


def test_train_pca_where_it_runs_asks_64_gb_per_job_by_default(tmp_path, in_folder):
    """Train PCA's job asks for 64 GB by default, Scores and changepoints' for 32 GB: training holds every training
    frame in memory at once."""
    project = pca_project(tmp_path / "project")

    train = _open(project, in_folder, "train_pca")
    scores = _open(project, in_folder, "scores_and_changepoints")

    assert list(_where(train)) == WHERE_IT_RUNS
    assert (train.saved["memory"], scores.saved["memory"]) == (64, 32)


def test_each_cluster_job_may_run_six_hours_by_default(tmp_path, in_folder):
    """Setup's computing blocks give both steps 1.5.0's command-line time per cluster job, which each GUI shows
    under "Where it runs"."""
    from moseq2_common.yaml import read_yaml

    project = pca_project(tmp_path / "project")

    computing = read_yaml(str(Path(project.folder) / "config.yaml"))["computing"]
    assert computing["train-pca"]["wall_time"] == computing["scores-and-changepoints"]["wall_time"] == "6:00:00"
    for step in ("train_pca", "scores_and_changepoints"):
        assert _open(project, in_folder, step).saved["wall_time"] == 6


def test_train_pca_is_out_of_date_once_a_recording_is_left_out(tmp_path, in_folder):
    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    _trained(project)
    set_exclude(project, [SESSIONS[1][0]])

    widget = _open(project, in_folder, "train_pca")

    assert widget.status == {"state": "stale", "blocked": False,
                             "text": "Out of date: the PCA includes yak, which Setup now leaves out."}


def test_scores_go_ahead_when_told_while_train_pca_is_out_of_date(tmp_path, in_folder):
    """Train PCA out of date: Scores and changepoints says why it is out of date too, and its button stays on with
    a note naming what is out of date. Pressed, it asks before any work; Cancel closes the question, and Go ahead
    anyway computes the scores with the components as they are (decision 9)."""
    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    _trained(project)
    _scored(project)
    assert _open(project, in_folder, "scores_and_changepoints").status["state"] == "current"
    set_exclude(project, [SESSIONS[1][0]])
    scores = Path(project.folder) / "_pca" / "pca_scores.h5"
    before = read_record(scores)["ended"]

    widget = _open(project, in_folder, "scores_and_changepoints")

    note = "Train PCA is out of date: the PCA includes yak, which Setup now leaves out."
    assert widget.status == {"state": "stale", "blocked": False, "behind": note,
                             "text": "Out of date: the scores include yak, which Setup now leaves out."}
    widget.start(dict(widget.saved))
    widget.wait(60)
    assert widget.status["question"] == {
        "title": note, "text": "Going ahead uses its results as they are, and what Scores and changepoints makes "
                               "will read out of date, for the same reasons, until Train PCA is brought up to date "
                               "and Scores and changepoints runs again."}
    assert widget.run["state"] == "idle"
    widget._on_msg(widget, {"action": "cancel"}, [])
    assert "question" not in widget.status and widget.run["state"] == "idle"
    assert read_record(scores)["ended"] == before

    widget.start(dict(widget.saved))
    widget.wait(60)
    widget._on_msg(widget, {"action": "go_ahead"}, [])
    run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    assert "question" not in widget.status
    assert read_record(scores)["ended"] != before
    assert read_record(scores)["notes"]["sessions"] == [key for key, *_ in SESSIONS if key != SESSIONS[1][0]]


def test_every_chart_shown_is_saved(tmp_path, in_folder):
    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    _trained(project)
    _scored(project)
    folder = Path(project.folder) / "_pca"

    for stem, made_by in (("pca_components", "pca.h5"), ("pca_scree", "pca.h5"),
                          ("changepoints_dist", "changepoints.h5"), ("changepoints_example", "changepoints.h5")):
        for suffix in (".png", ".pdf"):
            assert (folder / f"{stem}{suffix}").stat().st_size > 0, f"{stem}{suffix}"
        record = read_record(folder / f"{stem}.png")
        assert {key: record[key] for key in ("step", "started", "ended")} == \
            {key: read_record(folder / made_by)[key] for key in ("step", "started", "ended")}, stem


def test_train_again_replaces_without_asking(tmp_path, in_folder):
    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    _trained(project)
    components = Path(project.folder) / "_pca" / "pca.h5"
    first = read_record(components)["started"]
    widget = _open(project, in_folder, "train_pca")
    assert widget.status["state"] == "current"

    widget.start(dict(widget.saved))
    run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    assert widget.problem == {}
    assert read_record(components)["started"] != first
    assert widget.status["state"] == "current"


def test_scores_again_replace_without_asking(tmp_path, in_folder):
    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    _trained(project)
    _scored(project)
    scores = Path(project.folder) / "_pca" / "pca_scores.h5"
    first = read_record(scores)["started"]
    widget = _open(project, in_folder, "scores_and_changepoints")
    assert widget.status["state"] == "current"

    widget.start(dict(widget.saved))
    run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    assert widget.problem == {}
    assert read_record(scores)["started"] != first
    assert widget.status["state"] == "current"


def test_train_pca_is_out_of_date_once_a_recording_is_extracted_again(tmp_path, in_folder):
    from pca_projects import record_extraction, write_extraction

    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    _trained(project)
    key, where, uuid, start = SESSIONS[1]
    extraction = Path(project.folder) / "aggregate_results" / where / "results.h5"
    # written under another name and renamed into place, as extraction writes it, with its record
    os.replace(write_extraction(extraction.with_name("partial.h5"), uuid, where, start, frames=180), extraction)
    record_extraction(project, key, extraction)

    widget = _open(project, in_folder, "train_pca")

    assert (widget.status["state"], widget.status["blocked"]) == ("stale", False)
    assert re.fullmatch(r"Out of date: yak was extracted again since the PCA was trained \((1[0-2]|[1-9]):[0-5]\d "
                        r"[ap]m\)\.", widget.status["text"]), widget.status


def test_train_pca_notes_a_recording_included_again_and_stays_up_to_date(tmp_path, in_folder):
    """Scores and changepoints computes the recording's scores with the PCA as it is, so the PCA needn't be
    trained again; its status says so."""
    project = pca_project(tmp_path / "project", exclude=[SESSIONS[1][0]])
    in_folder(project.folder)
    _trained(project)
    assert _open(project, in_folder, "train_pca").status["state"] == "current"
    set_exclude(project, [])

    widget = _open(project, in_folder, "train_pca")

    components = Path(project.folder) / "_pca" / "pca.h5"
    assert widget.status == {"state": "current", "blocked": False,
                             "text": f"Up to date: trained on 2 of the 3 included recordings, {_when(components)}. "
                                     "The PCA was trained without yak; Scores and changepoints computes its scores "
                                     "with the PCA as it is."}


def _stop_at(monkeypatch, label: str, seen: list | None = None) -> None:
    """Press the GUI's Stop as its run opens the bar ``label``, keeping the status shown then in ``seen``."""
    from moseq2_pca.project import PercentReporter

    opened = PercentReporter.progress

    def progress(self, name, total=None, *, unit=""):
        if name == label:
            widget = self._reporter._widget
            if seen is not None:
                seen.append(dict(widget.status))
            widget.stop()
        return opened(self, name, total, unit=unit)

    monkeypatch.setattr(PercentReporter, "progress", progress)


def test_stop_ends_training_and_keeps_the_pca_from_before_and_the_settings_typed(tmp_path, in_folder, monkeypatch):
    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    _trained(project)
    components = Path(project.folder) / "_pca" / "pca.h5"
    started, config = read_record(components)["started"], read_yaml(str(project.config_file))
    widget = _open(project, in_folder, "train_pca")
    assert widget.saved["rank"] != 5
    seen = []
    _stop_at(monkeypatch, "Reading the extractions", seen)

    widget.start({**widget.saved, "rank": 5})
    run = widget.wait(300)

    when = time_of_day(run["started"])
    assert seen == [{"state": "running", "blocked": False, "progress": 0, "step_times": [],
                     "text": f"Training: 0% done, started {when}."}]
    assert run["state"] == "stopped"
    assert (widget.problem["title"], widget.problem["fix"]) == (
        f"Stopped at {run['finished_at']}. The PCA from before is kept.", "press Train PCA to start again.")
    assert read_record(components)["started"] == started
    assert read_yaml(str(project.config_file))["pca"] == {**config["pca"], "rank": 5}
    # the saved settings the page shows are those typed, so its fields keep them, and the PCA from before reads out of
    # date against them
    assert widget.saved["rank"] == 5
    assert widget.status == {"state": "stale", "blocked": False,
                             "text": f"Out of date: Train PCA's settings changed since the PCA was trained: "
                                     f"Components to compute (`pca.rank`) {config['pca']['rank']} → 5."}


def test_stopping_the_first_training_says_there_was_no_pca(tmp_path, in_folder, monkeypatch):
    project = pca_project(tmp_path / "project")
    widget = _open(project, in_folder, "train_pca")
    _stop_at(monkeypatch, "Reading the extractions")

    widget.start(dict(widget.saved))
    run = widget.wait(300)

    assert run["state"] == "stopped"
    assert widget.problem["title"] == f"Stopped at {run['finished_at']}. There was no PCA before."
    assert widget.status["text"] == "Not run yet."
    assert not (Path(project.folder) / "_pca" / "pca.h5").exists()


def test_the_status_while_running_says_how_far_along(tmp_path, in_folder):
    """A run here: its percent done, with the marks of its latest steps the page estimates the time left from."""
    from moseq2_pca.project import PROGRESS_BAR

    project = pca_project(tmp_path / "project")
    train = _open(project, in_folder, "train_pca")
    scores = _open(project, in_folder, "scores_and_changepoints")

    today = datetime.now().replace(hour=10, minute=5, second=0, microsecond=0).astimezone()
    yesterday = (datetime.now() - timedelta(days=1)).replace(hour=23, minute=50, second=0, microsecond=0).astimezone()
    marks = [[0.0, 0], [12.0, 10], [24.0, 20], [36.0, 30], [48.0, 40]]
    train.run = {"state": "running", "where": "this computer", "started": today.isoformat(),
                 "items": {PROGRESS_BAR: {"state": "running", "done": 40, "total": 100, "step_times": marks}}}
    scores.run = {"state": "running", "where": "this computer", "started": yesterday.isoformat(),
                  "items": {PROGRESS_BAR: {"state": "running", "done": 75, "total": 100, "step_times": []}}}
    train.refresh()
    scores.refresh()

    assert train.status == {"state": "running", "blocked": False, "progress": 40, "step_times": marks,
                            "text": "Training: 40% done, started 10:05 am."}
    # a run going on past midnight gives the day it started
    assert scores.status == {"state": "running", "blocked": False, "progress": 75, "step_times": [],
                             "text": "Computing the scores and changepoints: 75% done, started "
                                     f"{yesterday:%Y-%m-%d} at 11:50 pm."}


def test_stop_while_finding_changepoints_says_the_scores_were_computed(tmp_path, in_folder, monkeypatch):
    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    _trained(project)
    _scored(project)
    folder = Path(project.folder) / "_pca"
    scores_started = read_record(folder / "pca_scores.h5")["started"]
    changepoints_started = read_record(folder / "changepoints.h5")["started"]
    widget = _open(project, in_folder, "scores_and_changepoints")
    _stop_at(monkeypatch, "Setting up calculation")

    widget.start(dict(widget.saved))
    run = widget.wait(300)

    assert run["state"] == "stopped"
    assert (widget.problem["title"], widget.problem["fix"]) == (
        f"Stopped at {run['finished_at']}, after the scores were computed. The changepoints from before are kept.",
        "press Compute to start again.")
    assert read_record(folder / "pca_scores.h5")["started"] != scores_started
    assert read_record(folder / "changepoints.h5")["started"] == changepoints_started


def test_stopping_the_first_scores_says_there_were_none(tmp_path, in_folder, monkeypatch):
    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    _trained(project)
    widget = _open(project, in_folder, "scores_and_changepoints")
    _stop_at(monkeypatch, "Loading Data")

    widget.start(dict(widget.saved))
    run = widget.wait(300)

    assert run["state"] == "stopped"
    assert widget.problem["title"] == f"Stopped at {run['finished_at']}. There were no scores or changepoints before."
    assert not (Path(project.folder) / "_pca" / "pca_scores.h5").exists()


def test_component_images_are_clear_where_the_shape_does_not_change():
    """Each component's image is blue where the mouse is lower than its average shape and red where higher, the
    more opaque the larger the change, and clear where there is none, so it reads on the page's background in
    light and dark."""
    import base64
    import io

    import numpy as np
    from PIL import Image

    from moseq2_pca.project import _component_image

    component = np.zeros((80, 80))
    component[:40, :40] = -2.0
    component[40:, 40:] = 4.0
    component[:40, 40:] = 1.0

    url = _component_image(component.ravel())
    image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))

    assert (image.mode, image.size) == ("RGBA", (96, 96))
    pixels = np.asarray(image)
    assert tuple(pixels[10, 10]) == (0x2a, 0x78, 0xd6, 128)   # lower, half the largest change
    assert tuple(pixels[80, 80]) == (0xe3, 0x49, 0x48, 255)   # higher, the largest change
    assert tuple(pixels[10, 80]) == (0xe3, 0x49, 0x48, 64)    # higher, a quarter of it
    assert pixels[80, 10, 3] == 0                              # no change: clear


# ------------------------------------------------------------------------------- on a cluster


def _progress(project, step, job_id, done, step_times):
    """Write the step's progress file as its job ``job_id`` does at ``done`` percent."""
    import json

    from moseq2_pca.project import PROGRESS_FILE, job_path

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    job_path(project, step, PROGRESS_FILE).write_text(json.dumps(
        {"state": "running", "stage": "", "done": done, "total": 100, "counting": True, "step_times": step_times,
         "updated": now, "message": None, "fix": None, "command_line_fix": None, "help_page": None,
         "job": job_id}))


def test_train_pca_on_the_cluster_is_one_job_the_gui_follows_to_its_end(tmp_path, in_folder, fake_slurm):
    project = pca_project(tmp_path / "project")
    set_computing(project, "train-pca", cluster_type="slurm")
    widget = _open(project, in_folder, "train_pca")
    assert not widget.exportable

    widget.start(dict(widget.saved))
    run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    assert len(fake_slurm.calls("sbatch")) == 1
    assert widget.status["state"] == "current"
    assert widget.results["n_for_90"] >= 1
    # the job wrote the numbers behind the results, which the Export button offers
    assert widget.exportable


def test_a_gui_opened_while_the_job_waits_follows_it_and_stop_cancels_it(tmp_path, in_folder, fake_slurm):
    project = pca_project(tmp_path / "project")
    set_computing(project, "train-pca", cluster_type="slurm")
    fake_slurm.hold()
    in_folder(project.folder)
    submitted = _trained(project)
    when = time_of_day(submitted.started)

    widget = _open(project, in_folder, "train_pca")

    assert (widget.run["state"], widget.run["where"], widget.run["queued"]) == ("running", "the cluster", True)
    assert widget.status == {"state": "running", "blocked": False, "progress": None, "step_times": [],
                             "text": f"Waiting in the cluster's queue since {when}."}

    fake_slurm.set("1001", state="RUNNING")
    _progress(project, "train-pca", "1001", 40, [[0.0, 0], [30.0, 40]])
    widget.poll()

    assert (widget.run["state"], widget.run["queued"]) == ("running", False)
    assert widget.status == {"state": "running", "blocked": False, "progress": 40, "step_times": [[0.0, 0], [30.0, 40]],
                             "text": f"Training: 40% done, started {when} on the cluster."}

    widget.stop()

    assert widget.run["state"] == "stopped"
    assert fake_slurm.calls("scancel") == [["1001"]]
    assert (widget.problem["title"], widget.problem["fix"]) == (
        f"Stopped at {widget.run['finished_at']}. There was no PCA before.", "press Train PCA to start again.")


def test_a_gui_opened_after_the_job_ran_out_of_memory_says_to_raise_it(tmp_path, in_folder, fake_slurm):
    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    _trained(project)
    set_computing(project, "scores-and-changepoints", cluster_type="slurm", memory="32GB")
    fake_slurm.fail("OUT_OF_MEMORY", "run-job")
    _scored(project)
    fake_slurm.wait_for(lambda jobs: jobs["1001"]["state"] == "OUT_OF_MEMORY")

    widget = _open(project, in_folder, "scores_and_changepoints")

    assert widget.run["state"] == "failed"
    assert (widget.problem["title"], widget.problem["fix"]) == (
        "The job ran out of its 32 GB of memory.", "raise Memory per job to 40 GB and press Compute again.")
