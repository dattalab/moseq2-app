"""One run of a step at a time in a project.

``moseq2_common.project.step_lock`` holds ``<project>/.moseq2/<step>.running``
for a run's local work. A second start, from another notebook tab or a terminal,
is refused, saying where and when the first started and which process holds it,
and the first run goes on undisturbed. A lock left by a process that has ended
is taken over. A cluster job's lock names its SLURM job, and a run ending
removes the lock only while it still names that run.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime

import pytest

from moseq2_common.errors import StepRunning
from moseq2_common.project import Project, check_not_running, step_lock
from extract_projects import small_project
from reporting import CollectingReporter


class _HeldReporter(CollectingReporter):
    """Holds the run at its first recording until ``release`` is set."""

    def __init__(self):
        super().__init__()
        self.reached, self.release = threading.Event(), threading.Event()

    def status(self, text):
        super().status(text)
        if text.startswith("Extracting ") and not self.reached.is_set():  # "Extracting 1 of 1: <recording>"
            self.reached.set()
            self.release.wait(60)


def test_a_second_start_while_extraction_runs_is_refused_with_who_holds_it(tmp_path, raw_sessions):
    from moseq2_extract import project as extraction

    project = small_project(tmp_path / "project", raw_sessions)
    first = _HeldReporter()
    outcome = {}

    def run():
        try:
            outcome["run"] = extraction.extract(project, reporter=first)
        except BaseException as error:  # noqa: BLE001 -- the test reports it
            outcome["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    assert first.reached.wait(60), first.statuses
    try:
        with pytest.raises(StepRunning) as refused:
            extraction.extract(project, reporter=CollectingReporter())
    finally:
        first.release.set()
        thread.join(120)

    message = str(refused.value)
    assert message.startswith("Extract is already running in this project: it was started at ")
    assert f"(process {os.getpid()} on {socket.gethostname()})" in message
    assert refused.value.fix == "wait for it to finish, or stop it where it was started."
    assert "error" not in outcome, outcome
    assert outcome["run"].extracted == ["saline_example_0/depth.avi"]
    assert (tmp_path / "project" / "aggregate_results" / "saline_example_0" / "results.h5").is_file()
    assert not (tmp_path / "project" / ".moseq2" / "extract.running").exists()


def test_a_lock_left_by_a_dead_process_is_taken_over(tmp_path):
    project = Project.at(tmp_path)
    ended = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    lock = tmp_path / ".moseq2" / "extract.running"
    lock.parent.mkdir()
    lock.write_text(json.dumps({"pid": int(ended.stdout), "host": socket.gethostname(),
                                "started": "2026-11-23T09:00:00-05:00", "where": "command line"}))

    with step_lock(project, "extract", where="notebook"):
        holder = json.loads(lock.read_text())
        assert (holder["pid"], holder["where"]) == (os.getpid(), "notebook")
    assert not lock.exists()


def test_a_lock_on_another_computer_is_never_taken_over(tmp_path):
    project = Project.at(tmp_path)
    lock = tmp_path / ".moseq2" / "extract.running"
    lock.parent.mkdir()
    lock.write_text(json.dumps({"pid": 1, "host": "another-computer", "started": "2026-11-23T09:00:00-05:00",
                                "where": "command line"}))

    with pytest.raises(StepRunning, match=r"on the command line \(process 1 on another-computer\)"):
        with step_lock(project, "extract", where="notebook"):
            pass
    assert lock.exists()


def test_a_lock_on_another_computer_says_when_it_lapses(tmp_path):
    """A run started on another computer may have ended there without removing its lock (a notebook kernel on
    a cluster node whose allocation ended): the fix says when such a lock counts as ended."""
    project = Project.at(tmp_path)
    lock = tmp_path / ".moseq2" / "extract.running"
    lock.parent.mkdir()
    lock.write_text(json.dumps({"pid": 1, "host": "another-computer", "started": "2026-11-23T09:00:00-05:00",
                                "where": "notebook"}))

    with pytest.raises(StepRunning) as refused:
        with step_lock(project, "extract", where="command line"):
            pass

    assert refused.value.fix == ("wait for it to finish, or stop it where it was started. A run that ended there "
                                 "without saying so counts as ended 2 minutes after it last checked in; start it "
                                 "again then.")
    assert lock.exists()


def _other_computers_lock(tmp_path, *, seconds_ago: float):
    lock = tmp_path / ".moseq2" / "extract.running"
    lock.parent.mkdir(exist_ok=True)
    lock.write_text(json.dumps({"pid": 1, "host": "another-computer", "started": "2026-11-23T09:00:00-05:00",
                                "where": "notebook"}))
    when = time.time() - seconds_ago
    os.utime(lock, (when, when))
    return lock


def test_a_lock_from_another_computer_not_refreshed_is_taken_over(tmp_path):
    """Item 18: a notebook reopened on a new node after the old one's kernel was killed is not stuck."""
    from moseq2_common.project import LOCK_STALE_AFTER, lock_holder

    project = Project.at(tmp_path)
    lock = _other_computers_lock(tmp_path, seconds_ago=LOCK_STALE_AFTER + 30)

    assert lock_holder(project, "extract") is None
    with step_lock(project, "extract", where="notebook"):
        assert json.loads(lock.read_text())["host"] == socket.gethostname()
    assert not lock.exists()


def test_a_lock_from_another_computer_refreshed_lately_is_held(tmp_path):
    from moseq2_common.project import LOCK_STALE_AFTER, lock_holder

    project = Project.at(tmp_path)
    lock = _other_computers_lock(tmp_path, seconds_ago=LOCK_STALE_AFTER - 30)

    assert lock_holder(project, "extract")["host"] == "another-computer"
    with pytest.raises(StepRunning):
        with step_lock(project, "extract", where="notebook"):
            pass
    assert lock.exists()


def test_a_running_step_keeps_its_lock_fresh(tmp_path, monkeypatch):
    """A run holding its lock longer than a lock lasts unrefreshed keeps it: the lock is refreshed as it runs."""
    from moseq2_common import project as projects

    monkeypatch.setattr(projects, "LOCK_REFRESH_EVERY", 0.1)
    monkeypatch.setattr(projects, "LOCK_STALE_AFTER", 0.5)
    project = Project.at(tmp_path)
    lock = tmp_path / ".moseq2" / "extract.running"
    with step_lock(project, "extract", where="notebook"):
        time.sleep(1.5)
        assert time.time() - lock.stat().st_mtime < 0.5
        monkeypatch.setattr(socket, "gethostname", lambda: "another-computer")  # as another computer sees it
        assert projects.lock_holder(project, "extract") is not None


def test_a_lock_on_this_computer_needs_no_file_named(tmp_path):
    """A holder on this computer is taken over once its process ends, so its fix names no file."""
    project = Project.at(tmp_path)

    with step_lock(project, "check-extractions", where="notebook"):
        with pytest.raises(StepRunning) as refused:
            with step_lock(project, "check-extractions", where="command line"):
                pass

    assert str(refused.value).startswith("Extraction diagnostics is already running in this project")
    assert refused.value.fix == "wait for it to finish, or stop it where it was started."


def test_a_lock_from_another_day_says_the_day(tmp_path):
    """The time a run started is a 12-hour time, with the date when it was not today."""
    project = Project.at(tmp_path)
    lock = tmp_path / ".moseq2" / "extract.running"
    lock.parent.mkdir()
    started = datetime(2026, 11, 23, 21, 5).astimezone().isoformat(timespec="seconds")
    lock.write_text(json.dumps({"pid": 1, "host": "another-computer", "started": started, "where": "command line"}))

    with pytest.raises(StepRunning) as refused:
        with step_lock(project, "extract", where="notebook"):
            pass

    assert str(refused.value) == ("Extract is already running in this project: it was started on 2026-11-23 at "
                                  "9:05 pm on the command line (process 1 on another-computer).")


def test_a_lock_a_newer_run_took_is_left_to_it(tmp_path):
    """A run whose lock was taken over while it was still ending (a fit Stop cancelled, whose job a newer fit's
    start found ended) leaves the newer run's lock when it ends."""
    project = Project.at(tmp_path)
    lock = tmp_path / ".moseq2" / "fit-model.running"

    with step_lock(project, "fit-model", where="cluster"):
        newer = json.dumps({"pid": 4242, "host": "another-node", "started": "2026-11-23T09:00:00-05:00",
                            "where": "cluster", "job": "1002"})
        lock.write_text(newer)

    assert lock.read_text() == newer


def test_a_cluster_jobs_lock_names_its_job(tmp_path, monkeypatch):
    project = Project.at(tmp_path)
    lock = tmp_path / ".moseq2" / "fit-model.running"
    monkeypatch.setenv("SLURM_JOB_ID", "1001")

    with step_lock(project, "fit-model", where="cluster"):
        assert json.loads(lock.read_text())["job"] == "1001"
    # a run in a SLURM allocation that is not a job of the step (a notebook on a cluster node) names none
    with step_lock(project, "fit-model", where="notebook"):
        assert "job" not in json.loads(lock.read_text())

    assert not lock.exists()


def test_a_run_in_a_notebook_is_named_as_one_whichever_front_end_is_refused(tmp_path):
    """The notebook may be the only one open, so a refusal says the run was started "in a notebook"."""
    project = Project.at(tmp_path)

    with step_lock(project, "check-extractions", where="notebook"):
        with pytest.raises(StepRunning) as refused:
            with step_lock(project, "check-extractions", where="command line"):
                pass

    assert " in a notebook (process " in str(refused.value)


def test_a_step_can_ask_whether_it_is_running_before_its_own_work(tmp_path):
    """``check_not_running`` refuses as ``step_lock`` would, without taking the lock, so a step refuses at once
    rather than after the work it does before taking it; with no run holding the lock it writes nothing."""
    project = Project.at(tmp_path)
    lock = tmp_path / ".moseq2" / "train-pca.running"

    check_not_running(project, "train-pca")
    assert not lock.exists()
    with step_lock(project, "train-pca", where="command line"):
        with pytest.raises(StepRunning) as asked:
            check_not_running(project, "train-pca")
        with pytest.raises(StepRunning) as refused:
            with step_lock(project, "train-pca", where="notebook"):
                pass
    assert str(asked.value) == str(refused.value)
    assert asked.value.fix == refused.value.fix
    assert str(asked.value).startswith("Train PCA is already running in this project: it was started at ")
    check_not_running(project, "train-pca")


def test_a_lock_taken_as_part_of_another_step_names_that_step(tmp_path):
    """Apply model computes the scores first under Scores and changepoints' lock, which names it as ``part_of``,
    so its status tells that run from Scores and changepoints run on its own."""
    from moseq2_common.project import lock_holder, part_of

    project = Project.at(tmp_path)

    with part_of("apply-model"):
        with step_lock(project, "scores-and-changepoints"):
            assert lock_holder(project, "scores-and-changepoints")["part_of"] == "apply-model"
    with step_lock(project, "scores-and-changepoints"):
        assert "part_of" not in lock_holder(project, "scores-and-changepoints")
