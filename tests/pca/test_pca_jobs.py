"""Train PCA and Scores and changepoints on a SLURM cluster: each step is one job, followed as a fit is.

With a step's ``computing`` block set to ``slurm``, ``moseq2_pca.project``
saves the settings typed, checks what it would check before a run here, writes
the job's settings file (``_pca/<step>-job.yaml``) and submits one job running
``moseq2 run-job`` on it, sized by the block's memory, partition and time and
``PCA_JOB_CPUS`` cores. Nothing runs dask here. The submission record
(``_pca/<step>-submitted.yaml``), the job's progress file and SLURM's answer say
where the job stands (``pca_run``), which the status line, ``follow`` and a
second start read; ``stop`` cancels it. In the job, the step runs on the job's
node and writes what a run here writes, its exports included.

The tests run against the stand-ins in ``tests/fake_slurm`` (``slurm_fakes``).
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

import moseq2_pca.util as util
from pca_projects import SESSIONS, pca_project, set_computing
from reporting import CollectingReporter
from slurm_fakes import fake_slurm, job_file_of  # noqa: F401 -- the fixture

from moseq2_common.clock import time_of_day
from moseq2_common.errors import ExpectedError, StepRunning
from moseq2_common.exports import export_files
from moseq2_common.project import LOCK_FOLDER
from moseq2_common.slurm import SubmitError
from moseq2_common.up_to_date import WAITING_QUEUED, step_status
from moseq2_common.yaml import read_yaml
from moseq2_pca import project as pca
from moseq2_pca.options import TrainPCAComputing
from moseq2_pca.pca.util import CHANGEPOINTS_BAR, SCORES_BAR


@pytest.fixture(autouse=True)
def _small_machine(monkeypatch):
    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))


@pytest.fixture
def no_dask_here(monkeypatch):
    """Fail any start of dask in this process: a step submitted to the cluster computes nothing here."""
    from moseq2_pca.helpers import wrappers

    def initialize_dask(**kwargs):
        raise AssertionError(f"dask started here: {kwargs}")

    monkeypatch.setattr(wrappers, "initialize_dask", initialize_dask)


def _on_cluster(tmp_path, step="train-pca", **computing):
    project = pca_project(tmp_path / "project")
    set_computing(project, step, cluster_type="slurm", **computing)
    return project


def _progress(project, step, job_id, done):
    """Write the step's progress file as its job ``job_id`` does at ``done`` percent."""
    from datetime import datetime

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    pca.job_path(project, step, pca.PROGRESS_FILE).write_text(json.dumps(
        {"state": "running", "stage": "", "done": done, "total": 100, "counting": True,
         "step_times": [[0.0, 0], [20.0, done]], "updated": now, "message": None, "fix": None,
         "command_line_fix": None, "help_page": None, "job": job_id}))


def test_train_pca_on_a_cluster_is_one_job_holding_its_settings(tmp_path, fake_slurm, no_dask_here):
    project = _on_cluster(tmp_path)
    fake_slurm.hold()

    run = pca.train_pca(project, settings={"rank": 20})

    assert (run.state, run.job_id, run.done) == ("queued", "1001", 0)
    (args,) = fake_slurm.calls("sbatch")
    default = TrainPCAComputing()
    assert args[args.index("-J") + 1] == "moseq2-train-pca"
    assert args[args.index("-c") + 1] == "8"
    assert f"--mem={default.memory}" in args and default.memory == "64GB"
    assert args[args.index("-p") + 1] == default.partition
    assert args[args.index("-t") + 1] == "6:00:00"
    assert args[args.index("-o") + 1] == str(pca.job_path(project, "train-pca", pca.JOB_LOG))
    # the job runs `moseq2 run-job` on the step's settings file
    record = read_yaml(str(pca.job_path(project, "train-pca", pca.SUBMITTED_FILE)))
    job_file = Path(job_file_of(record["sbatch"]))
    assert job_file == pca.job_path(project, "train-pca", pca.JOB_FILE)
    assert (record["job_id"], record["memory"], record["wall_time"]) == ("1001", "64GB", "6:00:00")
    data = read_yaml(str(job_file))
    assert data["pca"]["rank"] == 20
    job = data["job"]
    assert (job["step"], job["where"], job["computing"]["cluster_type"]) == ("train-pca", "cluster", "slurm")
    assert [key for key, _ in job["sessions"]] == [key for key, *_ in SESSIONS]
    # the settings typed are saved before the job runs, and nothing is trained here
    assert read_yaml(str(project.config_file))["pca"]["rank"] == 20
    assert not pca.components_path(project).exists()


def test_the_job_trains_on_its_node_and_writes_what_a_run_here_writes(tmp_path, fake_slurm):
    project = _on_cluster(tmp_path)
    reporter = CollectingReporter()

    pca.train_pca(project)
    run = pca.follow(project, "train-pca", reporter=reporter, every=0.2)

    assert run.state == "done", fake_slurm.jobs()
    assert reporter.statuses[-1] == "Train PCA finished."
    assert pca.components_path(project).is_file()
    assert pca.recorded_paths(project)["pca_file"] == str(pca.components_path(project))
    assert [path.name for path in export_files(project, "train-pca")] == ["components.csv", "variance.csv"]
    progress = json.loads(pca.job_path(project, "train-pca", pca.PROGRESS_FILE).read_text())
    assert (progress["state"], progress["done"], progress["job"]) == ("finished", 100, "1001")
    assert step_status(project, "train-pca").state == "current"


def test_the_scores_job_scores_with_the_projects_components(tmp_path, fake_slurm):
    project = _on_cluster(tmp_path, "scores-and-changepoints")
    pca.train_pca(project)  # here

    pca.scores_and_changepoints(project)
    run = pca.follow(project, "scores-and-changepoints", every=0.2)

    assert run.state == "done", fake_slurm.jobs()
    (args,) = fake_slurm.calls("sbatch")
    assert "--mem=32GB" in args and args[args.index("-J") + 1] == "moseq2-scores-and-changepoints"
    job = read_yaml(str(pca.job_path(project, "scores-and-changepoints", pca.JOB_FILE)))["job"]
    assert job["components"] == str(pca.components_path(project))
    assert pca.scores_path(project).is_file() and pca.changepoints_path(project).is_file()
    assert [path.name for path in export_files(project, "scores-and-changepoints")] == [
        "changepoints.csv", "example.csv", "recordings.csv"]
    assert step_status(project, "scores-and-changepoints").state == "current"


def test_while_the_job_waits_the_steps_say_so_and_a_second_start_stops(tmp_path, fake_slurm):
    project = _on_cluster(tmp_path)
    fake_slurm.hold()
    run = pca.train_pca(project)
    when = time_of_day(run.started)

    train, scores = step_status(project, "train-pca"), step_status(project, "scores-and-changepoints")

    assert (train.state, train.text) == ("running", f"Waiting in the cluster's queue since {when}.")
    assert (scores.state, scores.text) == ("blocked", WAITING_QUEUED.format(earlier="Train PCA",
                                                                            step="Scores and changepoints"))
    with pytest.raises(StepRunning) as raised:
        pca.train_pca(project)
    assert str(raised.value) == ("Train PCA is already running in this project: it is waiting in the cluster's "
                                 f"queue as job 1001, submitted {time_of_day(run.started, at=True)}.")
    assert raised.value.fix == ("wait for it (`moseq2 train-pca --wait`), or stop it (`moseq2 train-pca --stop`, "
                                "or Stop in the notebook's Train PCA step).")
    assert len(fake_slurm.calls("sbatch")) == 1

    fake_slurm.set("1001", state="RUNNING")
    _progress(project, "train-pca", "1001", 40)

    assert pca.pca_run(project, "train-pca").done == 40
    assert step_status(project, "train-pca").text == f"Training: 40% done, started {when} on the cluster."


def test_stop_cancels_the_job_and_the_next_start_submits_a_new_one(tmp_path, fake_slurm):
    project = _on_cluster(tmp_path)
    fake_slurm.hold()
    pca.train_pca(project)

    stopped = pca.stop(project, "train-pca")

    assert stopped.job_id == "1001"
    assert fake_slurm.calls("scancel") == [["1001"]]
    run = pca.pca_run(project, "train-pca")
    assert run.state == "stopped"
    assert pca.state_line(run) == "Train PCA was stopped at 0%; the PCA from before is kept."
    assert pca.stop(project, "train-pca") is None

    again = pca.train_pca(project)

    assert (again.state, again.job_id) == ("queued", "1002")


@pytest.mark.parametrize("state, computing, message, fix, command_line_fix", [
    ("OUT_OF_MEMORY", {"memory": "32GB"}, "The job ran out of its 32 GB of memory.",
     "raise Memory per job to 40 GB and press Train PCA again.", "run `moseq2 train-pca --memory 40GB`."),
    ("TIMEOUT", {"wall_time": "6:00:00"}, "The job ran out of its 6 hours.",
     "raise Time per job to 12 hours and press Train PCA again.", "run `moseq2 train-pca --wall-time 12:00:00`."),
])
def test_a_job_slurm_ended_says_what_to_raise(tmp_path, fake_slurm, state, computing, message, fix,
                                              command_line_fix):
    project = _on_cluster(tmp_path, **computing)
    fake_slurm.fail(state, "run-job")
    pca.train_pca(project)
    fake_slurm.wait_for(lambda jobs: jobs["1001"]["state"] == state)

    with pytest.raises(ExpectedError) as raised:
        pca.follow(project, "train-pca", every=0.2)

    assert (str(raised.value), raised.value.fix, raised.value.command_line_fix) == (message, fix, command_line_fix)
    assert pca.pca_run(project, "train-pca").state == "failed"


def test_a_refused_job_says_what_sbatch_said_and_keeps_the_settings(tmp_path, fake_slurm):
    project = _on_cluster(tmp_path)
    fake_slurm.fail("REFUSED", "run-job")

    with pytest.raises(SubmitError) as raised:
        pca.train_pca(project, settings={"rank": 20})

    partition = TrainPCAComputing().partition
    assert str(raised.value).startswith("The cluster refused Train PCA's job. sbatch said: ")
    assert raised.value.fix == (f"check that the partition {partition} exists and that this computer can submit "
                                "jobs (`sbatch --version`), then press Train PCA again.")
    assert read_yaml(str(project.config_file))["pca"]["rank"] == 20
    assert pca.pca_run(project, "train-pca") is None


def test_a_lock_a_failed_job_left_on_its_node_does_not_stop_the_next_start(tmp_path, fake_slurm):
    project = _on_cluster(tmp_path)
    fake_slurm.hold()
    pca.train_pca(project)
    # the job started on another node, took the step's lock there and died without letting it go
    lock = Path(project.folder) / LOCK_FOLDER / "train-pca.running"
    lock.parent.mkdir(exist_ok=True)
    lock.write_text(json.dumps({"pid": 1, "host": f"not-{socket.gethostname()}", "started": "2026-01-01T10:00:00",
                                "where": "cluster", "job": "1001"}))
    fake_slurm.set("1001", state="FAILED")

    again = pca.train_pca(project)

    assert (again.state, again.job_id) == ("queued", "1002")
    assert not lock.exists()


def test_the_percent_done_moves_through_each_phase_in_an_equal_share():
    reporter = CollectingReporter()

    with pca.PercentReporter("scores-and-changepoints", reporter) as percent:
        with percent.progress(SCORES_BAR, 4) as scores:
            scores.advance(2)
            assert reporter.bars[0].done == 25
            scores.advance(2)
        assert reporter.bars[0].done == 50
        with percent.progress(CHANGEPOINTS_BAR, 2) as changepoints:
            changepoints.advance(1)
            assert reporter.bars[0].done == 75
        percent.progress("Something else", 3).advance(3)

    bar = reporter.bars[0]
    assert (bar.label, bar.total, bar.done, bar.closed) == (pca.PROGRESS_BAR, 100, 100, True)
    # the percent bar begins before the first phase's own, so a progress file's stage names the phase
    assert [b.label for b in reporter.bars] == [pca.PROGRESS_BAR, SCORES_BAR, CHANGEPOINTS_BAR, "Something else"]
