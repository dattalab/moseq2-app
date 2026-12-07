"""Where a fit runs, and how it is found again, followed and stopped.

The notebook's Fit model step starts a fit with ``moseq2_model.project.start``,
which runs it in a child process of its own, in a session of its own, so it
keeps running when the notebook that started it is closed. ``fit_run`` finds it
again from the project's files, and ``stop`` ends it; a fit that stops writes
nothing, so the model from before is kept. On a SLURM cluster
(``computing.fit-model.cluster_type: slurm``) a fit is one job, asking for the
cores, memory, time and GPUs of the ``computing.fit-model`` block; running Fit
model again while it is queued or running says where it stands (W35) instead
of submitting another. A fit that asked for a GPU and finds none stops (W36),
and one whose parameters stop being numbers stops at that round (W39).

The cluster tests run against the stand-ins in ``tests/fake_slurm``
(``slurm_fakes``). The child processes run real fits of a small project
(``model_projects``), stopped long before they end.
"""

from __future__ import annotations

import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from model_projects import model_project
from pca_projects import set_computing
from reporting import CollectingReporter
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

#: Rounds for a fit the test stops: far more than it reaches.
LONG = {"num_iter": 1000}

#: What a rerun says to do about a fit that is running (W35).
RUNNING_FIX = ("wait for it (`moseq2 fit-model --wait`), or stop it (`moseq2 fit-model --stop`, or Stop in the "
               "notebook's Fit model step).")


@pytest.fixture
def project(tmp_path):
    return model_project(tmp_path / "project")


def _until(check, timeout: float = 120.0, what: str = "the fit"):
    end = time.monotonic() + timeout
    while True:
        found = check()
        if found:
            return found
        if time.monotonic() > end:
            raise AssertionError(f"{what} never got there")
        time.sleep(0.2)


def _lock(project) -> Path:
    return Path(project.folder) / ".moseq2" / "fit-model.running"


def _ended(pid: int) -> bool:
    from moseq2_common.project import process_running

    return not process_running(pid)


@pytest.fixture
def started(project):
    """Fits ``start`` started in the test, each ended when the test ends."""
    from moseq2_model import project as model

    runs = []
    yield runs
    for _ in runs:
        run = model.fit_run(project)
        if run is not None and run.live:
            model.stop(project)
    for run in runs:
        _until(lambda: _ended(run.pid), what=f"process {run.pid} ending")


@pytest.mark.skipif(os.name == "nt", reason="sessions and process groups are POSIX's")
def test_start_runs_the_fit_in_a_child_that_outlives_its_caller(project, started):
    from moseq2_model import project as model

    caller = subprocess.run(
        [sys.executable, "-c",
         "import sys\n"
         "from moseq2_common.project import Project\n"
         "from moseq2_model.project import start\n"
         f"run = start(Project.at(sys.argv[1]), settings={LONG!r})\n"
         "print(run.pid, run.state)", str(project.folder)],
        capture_output=True, text=True, check=True, cwd=project.folder)
    pid, state = caller.stdout.split()
    run = model.fit_run(project)
    started.append(run)

    assert (int(pid), state) == (run.pid, "running")
    # the caller has ended; the fit runs on, as the leader of a session of its own
    assert run.state == "running"
    assert os.getsid(run.pid) == run.pid != os.getsid(0)
    _until(lambda: _lock(project).is_file(), what="the fit taking its lock")
    assert model.fit_run(project).state == "running"


def test_a_started_fit_is_found_again(project, started, monkeypatch):
    from moseq2_common.errors import StepRunning
    from moseq2_model import project as model

    # started from a script, whatever IPython shell an earlier test in this process left behind
    monkeypatch.setattr(model, "started_from", lambda: "script")
    run = model.start(project, settings=LONG)
    started.append(run)
    found = model.fit_run(project)

    assert (found.state, found.pid, found.host, found.total) == ("running", run.pid, socket.gethostname(), 1000)
    assert found.log == Path(project.folder) / "models" / "fit-job.log"
    with pytest.raises(StepRunning) as raised:
        model.start(project, settings=LONG)
    assert re.fullmatch(
        rf"A fit is already running in this project: it was started at \d\d:\d\d in a Python script "
        rf"\(process {run.pid} on {re.escape(socket.gethostname())}\) and is at round \d+ of 1000\.",
        str(raised.value))
    assert raised.value.fix == RUNNING_FIX


def test_stop_ends_it_and_keeps_the_previous_model(project, started):
    from moseq2_model import project as model

    previous = Path(project.folder) / "models" / "model.p"
    previous.parent.mkdir()
    previous.write_bytes(b"the model from before")
    run = model.start(project, settings=LONG)
    started.append(run)
    _until(lambda: _lock(project).is_file(), what="the fit taking its lock")

    stopped = model.stop(project)

    assert (stopped.pid, stopped.state) == (run.pid, "running")
    _until(lambda: _ended(run.pid), what="the fit ending")
    assert model.fit_run(project).state == "stopped"
    assert previous.read_bytes() == b"the model from before"
    assert not _lock(project).exists()
    assert sorted(p.name for p in previous.parent.iterdir() if "partial" in p.name) == []
    assert model.stop(project) is None


def _fit_job(project):
    from moseq2_common.yaml import read_yaml

    return read_yaml(str(Path(project.folder) / "models" / "fit-job.yaml"))


def test_on_slurm_one_job_is_submitted_with_the_fit_block(project, fake_slurm):
    from moseq2_common.bookkeeping import load
    from moseq2_model import project as model
    from moseq2_model.options import FitOptions

    set_computing(project, "fit-model", cluster_type="slurm")
    reporter = CollectingReporter()

    run = model.fit_model(project, reporter=reporter)

    calls = fake_slurm.calls("sbatch")
    assert len(calls) == 1
    words = calls[0]
    assert words[:words.index("--wrap")] == [
        "--parsable", "-J", "moseq2-fit-model", "-o", str(Path(project.folder) / "models" / "fit-job.log"),
        "-c", "8", "--mem=16GB", "-p", "short", "-t", "1:00:00"]
    job_file = Path(project.folder) / "models" / "fit-job.yaml"
    # the job runs this Python on the job file, as an extraction job does
    assert shlex.split(words[-1].rstrip("; "))[-4:] == ["-m", "moseq2_app", "run-job", str(job_file)]
    assert run.job_id == next(iter(fake_slurm.jobs()))
    job = _fit_job(project)
    assert job["model"] == FitOptions.resolve(config=job["model"]).settings()
    assert job["model"]["num_iter"] == 3
    keys = sorted(load(project).sessions)
    assert job["job"]["project"] == str(Path(project.folder).absolute())
    assert (job["job"]["step"], job["job"]["sessions"], job["job"]["gpus"]) == ("fit-model", keys, 0)
    assert job["job"]["uuids"] == {key: session.uuid for key, session in load(project).sessions.items()}
    assert job["job"]["groups"] == {key: "default" for key in keys}
    assert job["job"]["target_frames"] == pytest.approx(job["job"]["target_duration"] * 30)

    finished = model.follow(project, reporter=reporter, every=0.5)

    assert finished.state == "done"
    assert load(project).models["current"] == "models/model.p"
    assert reporter.statuses[-1].startswith("Fitted the model in ")


def test_a_rerun_while_the_job_runs_submits_nothing(project, fake_slurm):
    from moseq2_common.errors import StepRunning
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    run = model.fit_model(project, reporter=CollectingReporter())

    with pytest.raises(StepRunning) as raised:
        model.fit_model(project, reporter=CollectingReporter())

    assert len(fake_slurm.calls("sbatch")) == 1
    assert re.fullmatch(rf"A fit is already running in this project: it was started at \d\d:\d\d on the cluster "
                        rf"\(job {run.job_id}\) and is at round 0 of 3\.", str(raised.value))
    assert raised.value.fix == RUNNING_FIX

    model.stop(project)

    assert fake_slurm.calls("scancel") == [[run.job_id]]
    assert model.fit_run(project).state == "stopped"


def test_gpus_add_a_gres_request(project, fake_slurm):
    from moseq2_model import project as model

    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")

    model.fit_model(project, settings={"gpus": 1, "memory": "32GB"}, reporter=CollectingReporter())

    words = fake_slurm.calls("sbatch")[0]
    assert words[words.index("-t") + 2:words.index("--wrap")] == ["--gres=gpu:1"]
    assert "--mem=32GB" in words
    assert _fit_job(project)["job"]["gpus"] == 1


def test_a_fit_asking_for_a_gpu_with_none_stops(project, monkeypatch):
    from moseq2_common.errors import ExpectedError
    from moseq2_model import project as model

    monkeypatch.setattr(model, "gpu_devices", lambda: [])

    with pytest.raises(ExpectedError) as raised:
        model.fit_model(project, settings={"gpus": 1}, reporter=CollectingReporter())

    assert str(raised.value) == (f"This fit asked for a GPU, and {socket.gethostname()} has none that model fitting "
                                 "can use.")
    assert raised.value.fix == (
        "pick a partition with GPUs and check that this environment has JAX's GPU support (`python -m pip install "
        "\"jax[cuda12]\"`), or set GPUs to 0 to fit on CPUs (`moseq2 fit-model --gpus 0`).")
    assert raised.value.help_page == "Fitting on a GPU"
    assert not (Path(project.folder) / "models" / "model.p").exists()
    failed = model.fit_run(project)
    assert (failed.state, str(failed.problem)) == ("failed", str(raised.value))


def test_a_fit_that_goes_nan_stops_and_keeps_the_previous_model(project, monkeypatch):
    from moseq2_common.bookkeeping import load
    from moseq2_model import project as model
    from moseq2_model.train import util
    from moseq2_model.train.util import FitNaNError

    previous = Path(project.folder) / "models" / "model.p"
    previous.parent.mkdir()
    previous.write_bytes(b"the model from before")
    rounds = []

    def check_for_nans(state):
        rounds.append(1)
        if len(rounds) == 2:
            return True, [(("params", "Ab"), 4)], ["Ab has 4 NaNs"]
        return False, [], []

    monkeypatch.setattr(util, "check_for_nans", check_for_nans)

    with pytest.raises(FitNaNError) as raised:
        model.fit_model(project, reporter=CollectingReporter())

    assert str(raised.value) == ("The fit stopped at round 2 of 3: the model's movement dynamics (Ab) stopped being "
                                 "numbers (NaN). The model from before is kept.")
    assert raised.value.fix == (
        "run Extraction diagnostics and leave out any recording it flags, then fit again; if it stops at the same "
        "round, please report it at https://github.com/dattalab/moseq2-app/issues with the fit's log, this "
        "command's output.")
    assert len(rounds) == 2
    assert previous.read_bytes() == b"the model from before"
    assert load(project).models["current"] is None
    assert model.fit_run(project).state == "failed"


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity") or len(os.sched_getaffinity(0)) < 2,
                    reason="needs CPU affinity and two cores to choose between")
def test_cores_limit_the_cores_a_local_fit_uses(project, monkeypatch):
    from moseq2_model import project as model
    from moseq2_model import steps

    before = os.sched_getaffinity(0)
    seen = []
    monkeypatch.setattr(steps, "fit_model", lambda *args, **kwargs: seen.append(len(os.sched_getaffinity(0))))
    for name in ("_make_current", "_save_figures"):
        monkeypatch.setattr(model, name, lambda *args: None)
    monkeypatch.setattr(model, "closing_line", lambda *args: "")

    model.fit_model(project, settings={"cores": 1}, reporter=CollectingReporter())
    model.fit_model(project, settings={"cores": None}, reporter=CollectingReporter())

    assert seen == [1, len(before)]
    assert os.sched_getaffinity(0) == before
