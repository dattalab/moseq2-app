"""What a fit leaves behind when it ends without writing a model, and how fits are started without stepping on each
other.

A fit saves the fit settings typed for it into ``config.yaml`` before it runs. A start refused by a check after the
save (W28, W30, the cluster refusing the job) puts them back as they were when the project has a model from
before, so the kept model stays up to date with ``config.yaml``; with no model from before they stay as typed, for
the next try. Where it runs is never put back. A fit that has started keeps the settings typed however it ends:
stopped in the queue or while it runs, failed, or ended outright by SLURM or the system, so the retry its message
gives fits with them. Reading where a fit stands writes nothing.

A Fit model lock left on another computer by a cluster job that ended without removing it is taken over once the
last fit is known to have failed or stopped, and a cluster job's lock says so ("on the cluster", W8). A job Stop
cancelled holds its lock while SLURM still lists it, so a new fit is refused as for one running (W35) until it has
ended; and a cancelled job that ends only after a new fit has started leaves that fit's lock, submission record,
settings and progress as they are. Only a fit
on the cluster asks for GPUs, and a job that finds none says why with its help page, which reaches whoever reads
the fit's state. Two fits started at once take turns at the start, so the second finds the first running (W35)
rather than unsettling it. A fit of every recording in a scores file takes them in the order they were recorded,
so the same scores and seed give the same model whatever uuids the recordings were given. Fit model counts
syllables as Analysis does: its usage chart is how often each syllable occurs, numbered from 0 as the model numbers
them, and its count of syllables is those that make up 99% of the times syllables occur
(``moseq2_common.syllables.covering``).

The cluster tests run against the stand-ins in ``tests/fake_slurm``; the fits are the small projects of
``model_projects``.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pytest

from model_projects import FAST, _poses, model_project, set_section
from pca_projects import set_computing
from reporting import CollectingReporter
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

from moseq2_common.project import earlier_out_of_date
from moseq2_common.yaml import read_yaml, write_yaml

#: What the model from before holds in these tests, where only whether it is kept matters.
KEPT = b"the model from before"
#: When the run started, today, as W8 and W35 say it ("it was started at 2:05 pm").
STARTED = r"it was started at (1[0-2]|[1-9]):[0-5]\d [ap]m"


@pytest.fixture
def project(tmp_path):
    return model_project(tmp_path / "project")


def _models(project) -> Path:
    return Path(project.folder) / "models"


def _kept_model(project) -> Path:
    """A model from before, as a fit that ended earlier left it."""
    path = _models(project) / "model.p"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(KEPT)
    return path


def _section(project, name: str = "model") -> dict:
    return dict(read_yaml(str(project.config_file)).get(name) or {})


def _fit_block(project) -> dict:
    return dict(read_yaml(str(project.config_file))["computing"]["fit-model"])


def _record(project) -> dict:
    return dict(read_yaml(str(_models(project) / "fit-submitted.yaml")))


def _job(project) -> dict:
    return read_yaml(str(_models(project) / "fit-job.yaml"))


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _ended_pid() -> int:
    """The id of a process that has ended."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _write_progress(project, **values) -> None:
    progress = {"state": "running", "stage": "", "done": 0, "total": None, "updated": _now(), "message": None,
                "fix": None, "command_line_fix": None, "help_page": None, "job": None, **values}
    (_models(project) / "fit-progress.json").write_text(json.dumps(progress))


#: What a submission record or a job block held only to put the settings back once a fit had ended.
PUT_BACK_KEYS = {"settings_before", "settings_put_back"}


def _nothing_to_put_back(project) -> None:
    """Neither the submission record nor the job file's block holds anything for putting settings back."""
    assert not PUT_BACK_KEYS & set(_record(project))
    assert not PUT_BACK_KEYS & set(_job(project)["job"])


# ------------------------------------------------------------------------------- the settings after a fit ends


def test_a_job_cancelled_in_the_queue_keeps_the_settings_typed(project, fake_slurm):
    from moseq2_model import project as model

    kept = _kept_model(project)
    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    model.fit_model(project, even_if_out_of_date=True,
                    settings={"num_iter": 70, "target_duration": 0.5, "memory": "32GB"}, reporter=CollectingReporter())

    model.stop(project)

    assert model.fit_run(project).state == "stopped"
    assert (_section(project)["num_iter"], _section(project)["target_duration"]) == (70, 0.5)
    assert _fit_block(project)["memory"] == "32GB"
    assert kept.read_bytes() == KEPT
    _nothing_to_put_back(project)
    # reading where it stands writes nothing: a setting edited by hand afterwards stays
    set_section(project, "model", {"num_iter": 50})
    model.fit_run(project)
    assert _section(project)["num_iter"] == 50


def test_with_no_model_from_before_the_settings_stay_as_typed(project, fake_slurm):
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    model.fit_model(project, even_if_out_of_date=True, settings={"num_iter": 70}, reporter=CollectingReporter())

    model.stop(project)

    assert model.fit_run(project).state == "stopped"
    assert _section(project)["num_iter"] == 70
    _nothing_to_put_back(project)


def test_a_fit_stopped_on_this_computer_keeps_the_settings_typed(project, monkeypatch):
    """Ctrl-C (or the reporter's Stop) during a fit in this process: the model from before is kept and the settings
    typed stay, so `moseq2 fit-model`, as W45 says, starts again with them."""
    from moseq2_model import project as model
    from moseq2_model import steps

    kept = _kept_model(project)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(steps, "fit_model", interrupted)

    with pytest.raises(KeyboardInterrupt):
        model.fit_model(project, even_if_out_of_date=True, settings={"num_iter": 70, "target_duration": 0.5},
                        reporter=CollectingReporter())

    assert model.fit_run(project).state == "stopped"
    assert (_section(project)["num_iter"], _section(project)["target_duration"]) == (70, 0.5)
    assert kept.read_bytes() == KEPT
    assert "stopped" in _record(project)
    _nothing_to_put_back(project)


def test_a_job_slurm_ends_outright_keeps_the_settings_typed_for_the_retry_it_names(project, fake_slurm):
    """A cluster fit killed for memory, which SLURM ends without the job's process saying so: W12's retry, the
    command with more memory, fits with the settings typed for the fit that failed."""
    from moseq2_model import project as model

    kept = _kept_model(project)
    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    first = model.fit_model(project, even_if_out_of_date=True,
                            settings={"num_iter": 70, "target_duration": 0.5, "memory": "16GB"},
                            reporter=CollectingReporter())
    fake_slurm.set(first.job_id, state="OUT_OF_MEMORY", exit_code="0:125")

    run = model.fit_run(project)

    assert run.state == "failed"
    assert str(run.problem) == "The job ran out of its 16 GB of memory."
    assert run.problem.command_line_fix == "run `moseq2 fit-model --memory 24GB`."
    assert (_section(project)["num_iter"], _section(project)["target_duration"]) == (70, 0.5)
    assert kept.read_bytes() == KEPT
    _nothing_to_put_back(project)

    again = model.fit_model(project, even_if_out_of_date=True, settings={"memory": "24GB"},
                            reporter=CollectingReporter())

    assert again.job_id != first.job_id
    job = _job(project)
    assert (job["model"]["num_iter"], job["model"]["target_duration"]) == (70, 0.5)
    assert _fit_block(project)["memory"] == "24GB"


def test_a_fit_that_goes_nan_keeps_the_settings_typed(project, monkeypatch):
    from moseq2_model import project as model
    from moseq2_model.train import util
    from moseq2_model.train.util import FitNaNError

    kept = _kept_model(project)
    rounds = []

    def check_for_nans(state):
        rounds.append(1)
        if len(rounds) == 2:
            return True, [(("params", "Ab"), 4)], ["Ab has 4 NaNs"]
        return False, [], []

    monkeypatch.setattr(util, "check_for_nans", check_for_nans)

    with pytest.raises(FitNaNError):
        model.fit_model(project, even_if_out_of_date=True, settings={"target_duration": 0.5},
                        reporter=CollectingReporter())

    assert _section(project)["target_duration"] == 0.5
    _nothing_to_put_back(project)
    assert kept.read_bytes() == KEPT
    assert model.fit_run(project).state == "failed"


@pytest.mark.parametrize("kept", [True, False], ids=["a model from before", "no model before"])
def test_one_group_refused_after_the_save_puts_the_settings_back(project, kept):
    """W30 for a ``separate_trans`` typed for the fit says so, and says to give it again, since ``config.yaml``
    holds it again only when there was no model from before."""
    from moseq2_common.errors import ExpectedError
    from moseq2_model import project as model

    if kept:
        _kept_model(project)
    before = _section(project)

    with pytest.raises(ExpectedError) as raised:
        model.fit_model(project, even_if_out_of_date=True, settings={"separate_trans": True, "num_iter": 5},
                        reporter=CollectingReporter())

    assert str(raised.value) == ("`separate_trans` is on for this fit, which fits each group its own transitions, "
                                 "and every included recording is in group default.")
    assert raised.value.fix == ("give the recordings their groups with `moseq2 assign-groups` (or the notebook's "
                                "Assign groups step), then fit again with `separate_trans` on.")
    assert raised.value.command_line_fix == ("give the recordings their groups with `moseq2 assign-groups`, then run "
                                             "`moseq2 fit-model --separate-trans` again.")
    section = _section(project)
    if kept:
        assert (section["separate_trans"], section["num_iter"]) == (before["separate_trans"], FAST["num_iter"])
        assert section["separate_trans"] is not True
    else:
        assert (section["separate_trans"], section["num_iter"]) == (True, 5)


def test_no_changepoints_refused_after_the_save_puts_the_settings_back(tmp_path):
    from moseq2_common.errors import ExpectedError
    from moseq2_model import project as model

    project = model_project(tmp_path / "project", changepoints=False)
    _kept_model(project)

    with pytest.raises(ExpectedError, match="PC scores but no changepoints"):
        model.fit_model(project, even_if_out_of_date=True, settings={"num_iter": 5}, reporter=CollectingReporter())

    assert _section(project)["num_iter"] == FAST["num_iter"]


def test_a_refused_job_puts_the_settings_back_and_names_the_gpus(project, fake_slurm):
    from moseq2_common.slurm import SubmitError
    from moseq2_model import project as model

    _kept_model(project)
    fake_slurm.fail("REFUSED", "run-job")
    set_computing(project, "fit-model", cluster_type="slurm")

    with pytest.raises(SubmitError) as raised:
        model.fit_model(project, even_if_out_of_date=True, settings={"num_iter": 5, "gpus": 1},
                        reporter=CollectingReporter())

    assert str(raised.value).startswith("The cluster refused the fit's job. sbatch said: ")
    assert raised.value.fix == ("check that the partition short exists and has GPUs and that this computer can "
                                "submit jobs (`sbatch --version`), then press Fit the model again.")
    # the fit's options went back, so the command line's retry gives them again
    assert raised.value.command_line_fix == ("check that the partition short exists and has GPUs and that this "
                                             "computer can submit jobs (`sbatch --version`), then run `moseq2 "
                                             "fit-model` again with the options you gave it.")
    assert _section(project)["num_iter"] == FAST["num_iter"]
    assert _fit_block(project)["gpus"] == 1
    assert not (_models(project) / "fit-submitted.yaml").exists()


def test_a_fit_killed_while_nothing_waited_for_it_is_about_memory_and_keeps_the_settings_typed(project):
    """A fit's process the system killed after the kernel that started it was restarted: nothing noted its exit
    code, and its progress file still says running. The settings it was started with stay."""
    from moseq2_model import project as model

    _kept_model(project)
    set_section(project, "model", {"num_iter": 70})
    write_yaml({"where": "notebook", "pid": _ended_pid(), "host": socket.gethostname(), "started": _now(),
                "own_session": True, "log": "fit-job.log", "settings_file": "fit-job.yaml", "rounds": 70},
               str(_models(project) / "fit-submitted.yaml"))
    _write_progress(project, done=4, total=70)
    record = _record(project)

    run = model.fit_run(project)

    assert run.state == "failed"
    assert str(run.problem) == ("The fit ended at round 4 of 70 without finishing: this computer stopped it, which "
                                "almost always means it ran out of memory.")
    assert _section(project)["num_iter"] == 70
    assert _record(project) == record


def test_a_process_that_ended_on_its_own_is_not_called_out_of_memory(project):
    from moseq2_model import project as model

    _models(project).mkdir()
    write_yaml({"where": "notebook", "pid": _ended_pid(), "host": socket.gethostname(), "started": _now(),
                "log": "fit-job.log", "settings_file": "fit-job.yaml", "rounds": 70, "exit_code": 1},
               str(_models(project) / "fit-submitted.yaml"))
    _write_progress(project, state="failed", done=4, total=70)

    run = model.fit_run(project)

    assert run.state == "failed"
    assert str(run.problem) == "The fit ended at round 4 of 70 without finishing (exit code 1)."


# ------------------------------------------------------------------------------- the lock and where a fit runs


def _lock(project) -> Path:
    return Path(project.folder) / ".moseq2" / "fit-model.running"


def _left_lock(project, host: str = "another-node", job: str | None = None) -> Path:
    """The Fit model lock a cluster job on ``host`` holds, or left when SLURM ended it outright; naming its SLURM
    ``job`` when given, as a job's lock does."""
    path = _lock(project)
    path.parent.mkdir(exist_ok=True)
    holder = {"pid": 4242, "host": host, "started": _now(), "where": "cluster"}
    if job is not None:
        holder["job"] = job
    path.write_text(json.dumps(holder))
    return path


def test_a_lock_left_by_a_failed_cluster_job_is_taken_over(project, fake_slurm):
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    _models(project).mkdir()
    write_yaml({"where": "cluster", "job_id": "999", "started": _now(), "log": "fit-job.log",
                "settings_file": "fit-job.yaml", "rounds": 3}, str(_models(project) / "fit-submitted.yaml"))
    _write_progress(project, state="failed", message="The job ran out of its 16 GB of memory.", job="999")
    lock = _left_lock(project)
    assert model.fit_run(project).state == "failed"

    run = model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    assert not lock.exists()
    assert run.state == "queued"
    assert len(fake_slurm.calls("sbatch")) == 1


def test_a_lock_on_another_computer_stays_while_nothing_says_the_last_fit_ended(project, fake_slurm):
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    lock = _left_lock(project)

    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    assert json.loads(lock.read_text())["host"] == "another-node"


def test_a_new_fit_waits_while_slurm_still_lists_the_cancelled_job(project, fake_slurm):
    """Stop cancels a job at once and SLURM lists it, COMPLETING, until its process has ended; until then that
    process holds the lock, and a new fit is refused as for one still running."""
    from moseq2_common.errors import StepRunning
    from moseq2_model import project as model

    fake_slurm.hold()
    fake_slurm.slow_cancel()
    set_computing(project, "fit-model", cluster_type="slurm")
    first = model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())
    fake_slurm.set(first.job_id, state="RUNNING")
    lock = _left_lock(project, job=first.job_id)  # the job, running on its node, holds the lock
    model.stop(project)
    assert fake_slurm.jobs()[first.job_id]["state"] == "COMPLETING"
    assert model.fit_run(project).state == "stopped"

    # started as a person would, without going ahead: the job still ending is named before the question the
    # project's out-of-date scores would ask
    assert earlier_out_of_date(project, "fit-model") is not None
    with pytest.raises(StepRunning) as raised:
        model.fit_model(project, reporter=CollectingReporter())
    assert re.fullmatch(rf"A fit is already running in this project: {STARTED} on the cluster \(job "
                        rf"{first.job_id}\) and is at round 0 of {FAST['num_iter']}\.", str(raised.value))
    with pytest.raises(StepRunning):
        model.start(project, even_if_out_of_date=True, reporter=CollectingReporter())
    assert json.loads(lock.read_text())["job"] == first.job_id
    assert len(fake_slurm.calls("sbatch")) == 1

    fake_slurm.set(first.job_id, state="CANCELLED")  # its process has ended
    run = model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    assert run.state == "queued"
    assert not lock.exists()
    assert len(fake_slurm.calls("sbatch")) == 2


def test_a_cancelled_job_ending_after_a_new_fit_started_leaves_that_fit_alone(project, fake_slurm, monkeypatch):
    """A job Stop cancelled whose process ends only once a new fit has started, and that fit's job holds the lock
    and writes its progress: the old job's end writes nothing of the new fit's."""
    from moseq2_model import project as model
    from moseq2_model import steps

    kept = _kept_model(project)
    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    first = model.fit_model(project, even_if_out_of_date=True, settings={"num_iter": 70},
                            reporter=CollectingReporter())
    first_job_file = _models(project) / "first-fit-job.yaml"
    first_job_file.write_text((_models(project) / "fit-job.yaml").read_text())
    fake_slurm.set(first.job_id, state="RUNNING")

    fitting, ending = threading.Event(), threading.Event()

    def fit_until_stopped(*args, **kwargs):
        fitting.set()
        assert ending.wait(120)
        raise KeyboardInterrupt  # how the job's process takes SIGTERM

    monkeypatch.setattr(steps, "fit_model", fit_until_stopped)
    monkeypatch.setenv("SLURM_JOB_ID", first.job_id)
    outcome = []

    def the_first_job():
        try:
            model.run_job(first_job_file, reporter=CollectingReporter())
        except BaseException as error:  # noqa: BLE001 -- the test reads how it ended
            outcome.append(error)

    thread = threading.Thread(target=the_first_job)
    thread.start()
    assert fitting.wait(120)
    assert json.loads(_lock(project).read_text())["job"] == first.job_id
    assert model.fit_run(project).state == "running"
    model.stop(project)

    # a new fit, started while the cancelled job is still ending, and its job begun on another node
    second = model.fit_model(project, even_if_out_of_date=True, settings={"num_iter": 90},
                             reporter=CollectingReporter())
    assert second.job_id != first.job_id
    lock = _left_lock(project, host="node-b", job=second.job_id)
    _write_progress(project, done=3, total=90, job=second.job_id)
    held = (lock.read_text(), _record(project), (_models(project) / "fit-progress.json").read_text())

    ending.set()
    thread.join(120)

    assert [type(error) for error in outcome] == [KeyboardInterrupt]
    assert (lock.read_text(), _record(project), (_models(project) / "fit-progress.json").read_text()) == held
    assert _section(project)["num_iter"] == 90
    assert kept.read_bytes() == KEPT
    run = model.fit_run(project)
    assert (run.state, run.job_id, run.done) == ("queued", second.job_id, 3)


def test_a_cluster_jobs_lock_says_on_the_cluster(project, fake_slurm):
    from moseq2_common.errors import StepRunning
    from moseq2_common.project import step_lock
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())
    job = _job(project)["job"]
    assert (job["where"], job["cores"], job["gpus"]) == ("cluster", None, 0)

    # the job, holding its lock as it runs, and a second run of the same job file meeting it (W8)
    with step_lock(project, "fit-model", where=job["where"]):
        with pytest.raises(StepRunning) as raised:
            model.run_job(_models(project) / "fit-job.yaml", reporter=CollectingReporter())

    assert re.fullmatch(rf"Fit model is already running in this project: {STARTED} on the cluster "
                        rf"\(process \d+ on {re.escape(socket.gethostname())}\)\.", str(raised.value))


def test_a_fit_on_this_computer_asks_for_no_gpus(project, monkeypatch):
    from moseq2_model import project as model
    from moseq2_model import steps

    jobs = []
    monkeypatch.setattr(model, "gpu_devices", lambda: [])
    monkeypatch.setattr(steps, "fit_model", lambda *args, **kwargs: jobs.append(_job(project)["job"]))
    for name in ("_make_current", "_save_figures"):
        monkeypatch.setattr(model, name, lambda *args: None)
    monkeypatch.setattr(model, "closing_line", lambda *args: "")
    set_computing(project, "fit-model", gpus=1)

    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    (job,) = jobs
    assert (job["cluster_type"], job["gpus"]) == ("local", None)
    assert job["where"] != "cluster"


def test_a_job_finding_no_gpu_says_so_with_its_help_page(project, fake_slurm, monkeypatch):
    from moseq2_common.errors import ExpectedError
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    run = model.fit_model(project, even_if_out_of_date=True, settings={"gpus": 1}, reporter=CollectingReporter())
    assert _job(project)["job"]["gpus"] == 1
    monkeypatch.setattr(model, "gpu_devices", lambda: [])
    monkeypatch.setenv("SLURM_JOB_ID", run.job_id)

    # the job itself, on a node with no GPU
    with pytest.raises(ExpectedError) as raised:
        model.run_job(_models(project) / "fit-job.yaml", reporter=CollectingReporter())

    assert str(raised.value) == (f"This fit asked for a GPU, and {socket.gethostname()} has none that model fitting "
                                 "can use.")
    found = model.fit_run(project)
    assert found.state == "failed"
    assert (str(found.problem), found.problem.help_page) == (str(raised.value), "Fitting on a GPU")
    assert found.problem.fix == ("pick a partition with GPUs and check that this environment has JAX's GPU support "
                                 "(`python -m pip install \"jax[cuda12]\"`), or set GPUs to 0 to fit on CPUs "
                                 "(`moseq2 fit-model --gpus 0`).")
    assert not (_models(project) / "model.p").exists()


# ------------------------------------------------------------------------------- starting


def test_two_fits_started_at_once_take_turns(project, fake_slurm, monkeypatch):
    from moseq2_common.errors import StepRunning
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    count = model._count

    def slow_count(*args):  # widens the stretch between finding no fit running and recording this one
        time.sleep(1.0)
        return count(*args)

    monkeypatch.setattr(model, "_count", slow_count)
    outcomes = []

    def start():
        try:
            outcomes.append(model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter()))
        except StepRunning as error:
            outcomes.append(error)

    threads = [threading.Thread(target=start) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)

    refused = [outcome for outcome in outcomes if isinstance(outcome, StepRunning)]
    assert (len(outcomes), len(refused)) == (2, 1)
    assert str(refused[0]).startswith("A fit is already running in this project: ")
    assert len(fake_slurm.calls("sbatch")) == 1
    assert model.fit_run(project).state == "queued"
    assert not (Path(project.folder) / model.STARTING_FILE).exists()


def test_a_start_left_by_an_ended_process_is_taken_over(project, fake_slurm):
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    claim = Path(project.folder) / model.STARTING_FILE
    claim.parent.mkdir(exist_ok=True)
    claim.write_text(json.dumps({"pid": _ended_pid(), "host": socket.gethostname(), "started": _now(),
                                 "where": "notebook"}))

    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())

    assert len(fake_slurm.calls("sbatch")) == 1
    assert not claim.exists()


def test_a_start_that_never_finishes_starting_is_named(project, monkeypatch):
    import os

    from moseq2_common.errors import StepRunning
    from moseq2_model import project as model

    monkeypatch.setattr(model, "STARTING_WAIT", 0.5)
    claim = Path(project.folder) / model.STARTING_FILE
    claim.parent.mkdir(exist_ok=True)
    claim.write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "started": _now(),
                                 "where": "notebook"}))

    # started as a person would, without going ahead: the other start is named before the question the project's
    # out-of-date scores would ask
    assert earlier_out_of_date(project, "fit-model") is not None
    with pytest.raises(StepRunning) as raised:
        model.fit_model(project, reporter=CollectingReporter())

    assert str(raised.value) == (f"Another fit is being started in this project in a notebook (process {os.getpid()} "
                                 f"on {socket.gethostname()}), and it hasn't finished starting after a minute.")
    assert raised.value.fix == ("wait for it, then see where it stands with `moseq2 show-status`. If nothing is "
                                f"starting a fit, delete {claim} and start again.")
    assert claim.exists()


# ------------------------------------------------------------------------------- the fit itself


def _scores_with_metadata(path: Path, recordings) -> Path:
    """A scores file whose recordings, each (uuid, name, start time), hold the scores ``model_projects`` makes for
    their name and the acquisition metadata extraction copies in (``metadata/<uuid>``)."""
    with h5py.File(path, "w") as f:
        for uuid, name, started in recordings:
            scores, _ = _poses(name)
            f[f"scores/{uuid}"] = scores
            f[f"scores_idx/{uuid}"] = np.arange(len(scores), dtype="float32")
            f[f"metadata/{uuid}/SessionName"] = name
            f[f"metadata/{uuid}/StartTime"] = started
    return path


def test_every_recording_is_fitted_in_the_order_it_was_recorded(tmp_path):
    from moseq2_model import steps
    from moseq2_model.options import FitOptions
    from moseq2_model.util import load_dict

    times = ["2026-01-01T10:00:00", "2026-01-01T11:00:00", "2026-01-01T12:00:00"]
    names = ["first", "second", "third"]
    # the same recordings, under uuids that sort the other way round in one file and the same way in the other
    backwards = _scores_with_metadata(tmp_path / "backwards.h5", zip(["u-3", "u-2", "u-1"], names, times))
    forwards = _scores_with_metadata(tmp_path / "forwards.h5", zip(["x-1", "x-2", "x-3"], names, times))
    opts = FitOptions(num_iter=3, max_states=10, robust=False)
    fitted = {}
    for scores in (backwards, forwards):
        np.random.seed(0)
        output = tmp_path / f"{scores.stem}.p"
        steps.fit_model(scores, output, opts, target_frames=12, reporter=CollectingReporter())
        fitted[scores.stem] = load_dict(str(output))

    assert fitted["backwards"]["keys"] == ["u-3", "u-2", "u-1"]
    assert fitted["forwards"]["keys"] == ["x-1", "x-2", "x-3"]
    for mine, theirs in zip(fitted["backwards"]["labels"], fitted["forwards"]["labels"]):
        np.testing.assert_array_equal(mine, theirs)


def test_recordings_that_tie_or_carry_no_metadata_are_ordered_by_their_scores(tmp_path):
    from moseq2_model.steps import _in_recording_order

    names = ["first", "second", "third"]
    orders = []
    for uuids in (["u-3", "u-2", "u-1"], ["x-1", "x-2", "x-3"]):
        data = {uuid: _poses(name)[0] for uuid, name in zip(uuids, names)}
        bare = _in_recording_order(tmp_path / "no_such_scores.h5", dict(reversed(list(data.items()))))
        tied = _scores_with_metadata(tmp_path / f"{uuids[0]}.h5", [(uuid, "one name", "2026-01-01T10:00:00")
                                                                    for uuid in uuids])
        orders.append([[names[uuids.index(uuid)] for uuid in ordered]
                       for ordered in (bare, _in_recording_order(tied, data))])

    assert orders[0] == orders[1]
    assert orders[0][0] == orders[0][1]


def _model_with_labels(project, monkeypatch, labels, renumbered=True):
    """Make the project's model file read as one recording labelled ``labels``, recorded as already in the model's
    numbering (``renumbered``) or, like a model from 1.x, not."""
    import moseq2_model.util
    from moseq2_common.syllables import RENUMBERED

    _kept_model(project)
    contents = {"labels": [labels], "keys": ["uuid-x"], "run_parameters": {"fps": 30.0},
                "model_parameters": {"kappa": 100.0, "max_states": 10}}
    if renumbered:
        contents[RENUMBERED] = {"by": "usage", "original": list(range(10))}
    monkeypatch.setattr(moseq2_model.util, "load_dict", lambda path: dict(contents))


@pytest.mark.parametrize("renumbered, shares", [(True, [0.4, 0.2, 0.4]), (False, [0.4, 0.4, 0.2])],
                         ids=["in the model's numbering", "a model from 1.x"])
def test_usage_counts_occurrences_numbered_from_0_as_the_model_numbers_them(project, monkeypatch, renumbered,
                                                                            shares):
    from moseq2_model import project as model

    # Syllable 2 fills the most frames; 0 and 2 occur twice and 1 once. Labels the model wrote are shown in its
    # numbering as they are; a model from 1.x is renumbered as it is read, 0 and 2 (now 1) first.
    _model_with_labels(project, monkeypatch, np.array([-5, -5, 2, 2, 2, 0, 1, 1, 0, 2]), renumbered)

    usage = model.fit_results(project)["usage"]

    assert usage == [{"syllable": s, "share": pytest.approx(share)} for s, share in enumerate(shares)]


def test_fit_model_counts_the_syllables_analysis_counts(project, monkeypatch):
    from moseq2_common.syllables import covering
    from moseq2_model import project as model
    from moseq2_model import steps

    # Syllable 0 occurs 100 times, a frame each; syllable 1 once, for 1000 frames. 0 alone makes up 99% of the times
    # syllables occur, though 1 fills most of the frames.
    labels = np.concatenate([np.tile([0, -1], 100), np.full(1000, 1)])
    _model_with_labels(project, monkeypatch, labels)

    assert model.fit_results(project)["used"] == covering([labels], 0.99) == 1
    assert steps.used_syllables([labels]) == covering([labels], 0.99)
