"""The notebook's Fit model step: ``from moseq2_app.notebook import fit_model`` then ``fit_model()``.

Running the cell only opens the GUI: its status (up to date or not, and why;
waiting for Scores and changepoints while that is not up to date; or how far a
running fit has got, "Getting ready…" until its first round ends), its results
once there is a model, the target syllable length (the changepoints' median,
or a length set on the page), where it runs and more settings. Its button
saves the settings changed on the page and starts the fit outside the
notebook's kernel (``moseq2_model.project.start``): a child process of its own
on this computer, or a SLURM job, so closing the notebook leaves it running.
The settings it saves reach the fit as the same options typed on the command
line do. The GUI follows the fit's progress file while it shows the fit, a GUI
opened later picks the fit up, and Stop ends it with the model from before
kept and the settings as typed, so that model reads out of date and Analysis
asks whether to go ahead with it. A start the cluster refuses puts the settings
back without touching the page's fields. A fit that dies is a problem panel
saying why and what to do, even when the kernel that started it was restarted
meanwhile.

The local fits run as real child processes on the small projects of
``model_projects`` and are stopped long before they end, except the one whose
results are checked; the cluster runs against ``tests/fake_slurm``.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

import moseq2_pca.util as pca_util
from click.testing import CliRunner

from model_projects import FAST, changepoints_median, model_project, set_section
from pca_projects import SESSIONS, pca_project, set_computing, set_exclude
from reporting import CollectingReporter
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

from moseq2_common.clock import time_of_day
from moseq2_common.yaml import read_yaml, write_yaml

#: Rounds for a fit the test stops: far more than it reaches.
LONG = 1000

#: What "Where it runs" says under its title (W44).
W44 = ("Fitting runs apart from this notebook: closing it or restarting its kernel leaves the fit running, and this "
       "step picks it up again when you run the cell.")
#: Fit model waiting for Scores and changepoints (W43).
WAITING_NONE = "Waiting for Scores and changepoints, which hasn't been run yet. Run it first."
#: A time of day today as the GUI writes it (``moseq2_common.clock.time_of_day``).
CLOCK = r"(1[0-2]|[1-9]):[0-5]\d [ap]m"
#: What the status says while a fit runs, until its first round ends.
GETTING_READY = "Getting ready…"


@pytest.fixture
def in_folder(monkeypatch):
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    monkeypatch.setattr(pca_util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    yield os.chdir
    os.chdir(before)


def _until(check, timeout: float = 120.0, what: str = "the fit"):
    end = time.monotonic() + timeout
    while True:
        found = check()
        if found:
            return found
        if time.monotonic() > end:
            raise AssertionError(f"{what} never got there")
        time.sleep(0.2)


def _running(pid) -> bool:
    from moseq2_common.project import process_running

    return process_running(int(pid))


@pytest.fixture
def fits():
    """Projects whose fit is stopped when the test ends, its process waited for."""
    from moseq2_model import project as model

    projects = []
    yield projects
    for project in projects:
        run = model.fit_run(project)
        if run is not None and run.live:
            with contextlib.suppress(Exception):
                model.stop(project)
        if run is not None and run.pid and run.host == socket.gethostname() and run.pid != os.getpid():
            _until(lambda: not _running(run.pid), what=f"process {run.pid} ending")


def _open(project, in_folder):
    from moseq2_app.notebook import fit_model

    in_folder(project.folder)
    return fit_model()


def _started(widget, timeout: float = 120.0) -> dict:
    """Wait until the fit the widget started is handed over (or the start failed); the run."""
    _until(lambda: widget.run["state"] != "running" or widget.run.get("total"), timeout, "the start")
    assert widget.run["state"] == "running", widget.problem
    return widget.run


def _models(project) -> Path:
    return Path(project.folder) / "models"


def _lock(project) -> Path:
    return Path(project.folder) / ".moseq2" / "fit-model.running"


def _fields(widget) -> dict:
    return {field["key"]: field for section in widget.sections for field in section["fields"]}


def _config(project) -> dict:
    return read_yaml(str(project.config_file))


def _digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_running_the_cell_only_opens_the_gui(tmp_path, in_folder, monkeypatch):
    import IPython.display

    project = model_project(tmp_path / "project")
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    shown = []
    monkeypatch.setattr(IPython.display, "display", lambda *objects, **kwargs: shown.append(objects))
    cell_out, cell_err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", cell_out)
    monkeypatch.setattr(sys, "stderr", cell_err)

    widget = _open(project, in_folder)

    assert (widget.run["state"], widget.problem, widget.results) == ("idle", {}, {})
    assert [(s["title"], [f["key"] for f in s["fields"]]) for s in widget.sections] == [
        ("The model", ["target_duration"]),
        ("Where it runs", ["cluster_type", "cores", "partition", "memory", "wall_time", "gpus"]),
        ("More settings", ["num_iter", "robust"])]
    assert widget.sections[1]["note"] == W44
    assert widget.sections[2]["fold"] is True
    assert widget.phase == "modeling"
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before
    assert (cell_out.getvalue(), cell_err.getvalue(), shown) == ("", "", [])


@pytest.mark.skipif(os.name == "nt", reason="sessions and process groups are POSIX's")
def test_start_saves_the_settings_and_fits_outside_the_kernel(tmp_path, in_folder, fits):
    from moseq2_model import project as model

    project = model_project(tmp_path / "project")
    fits.append(project)
    widget = _open(project, in_folder)

    widget.start({**widget.saved, "num_iter": LONG, "target_duration": 0.5, "memory": 32}, even_if_out_of_date=True)
    run = _started(widget)

    saved = _config(project)
    assert (saved["model"]["num_iter"], saved["model"]["target_duration"]) == (LONG, 0.5)
    assert saved["computing"]["fit-model"]["memory"] == "32GB"
    # the cores were not changed on the page, so none are saved: the fit may use every core
    assert saved["computing"]["fit-model"].get("cores") is None
    fit = model.fit_run(project)
    assert fit.state == "running"
    # a child process of its own, leading a session of its own, so it outlives the kernel
    assert fit.pid != os.getpid()
    assert os.getsid(fit.pid) == fit.pid != os.getsid(0)
    assert read_yaml(str(_models(project) / "fit-job.yaml"))["job"]["target_duration"] == 0.5
    assert (run["where"], run["total"]) == ("this computer", LONG)
    assert widget.status["state"] == "running"
    assert re.fullmatch(rf"{GETTING_READY}|Fitting: round [1-9]\d* of {LONG}, started {CLOCK}\.",
                        widget.status["text"])
    _until(lambda: _lock(project).is_file(), what="the fit taking its lock")


def test_progress_follows_the_fits_progress_file(tmp_path, in_folder):
    """A fit's rounds, and its latest line about syllable length, reach the GUI from the progress file the fit
    rewrites (``ProgressFileReporter``), each time the page asks; until the first round ends the status says it is
    getting ready, and when the file says it finished, so does the GUI."""
    from moseq2_common.report import ProgressFileReporter
    from moseq2_model import project as model
    from moseq2_model.train.util import FIT_BAR

    project = model_project(tmp_path / "project")
    _models(project).mkdir()
    # a fit's process, as a notebook's start leaves it recorded
    stand_in = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    started = datetime.now().astimezone()
    write_yaml({"where": "notebook", "pid": stand_in.pid, "host": socket.gethostname(),
                "started": started.isoformat(timespec="seconds"), "settings_file": "fit-job.yaml",
                "log": "fit-job.log", "rounds": 300}, str(_models(project) / "fit-submitted.yaml"))
    progress = ProgressFileReporter(Path(project.folder) / model.PROGRESS_FILE, bar=FIT_BAR)
    try:
        with progress:
            widget = _open(project, in_folder)
            assert (widget.run["state"], widget.run["done"], widget.run["total"]) == ("running", 0, 300)
            assert widget.status == {"state": "running", "blocked": False, "text": GETTING_READY}
            widget.refresh()
            assert widget.status["text"] == GETTING_READY

            with progress.progress(FIT_BAR, 300, unit="rounds") as bar:
                bar.advance(25)
                line = "Round 25 of 300: syllables last 0.38 s at the median, aiming for 0.40 s."
                progress.status(line)
                progress.write()
                widget.poll()

                assert (widget.run["done"], widget.run["total"], widget.run["stage"]) == (25, 300, line)
                assert widget.status["text"] == f"Fitting: round 25 of 300, started {time_of_day(started)}."
                bar.advance(275)
        widget.poll()

        assert widget.run["state"] == "finished"
        assert widget.status["state"] != "running"
    finally:
        stand_in.kill()
        stand_in.wait()


@pytest.mark.skipif(os.name == "nt", reason="sessions and process groups are POSIX's")
def test_reopening_picks_up_a_running_fit(tmp_path, in_folder, fits):
    from moseq2_model import project as model

    project = model_project(tmp_path / "project")
    fits.append(project)
    first = _open(project, in_folder)
    first.start({**first.saved, "num_iter": LONG}, even_if_out_of_date=True)
    _started(first)

    # the cell run again, as after closing the notebook or restarting its kernel
    again = _open(project, in_folder)

    assert (again.run["state"], again.run["total"], again.run["where"]) == ("running", LONG, "this computer")
    assert again.status["state"] == "running"
    assert again.run is not first.run
    _until(lambda: _lock(project).is_file(), what="the fit taking its lock")

    again.stop()

    assert again.run["state"] == "stopped"
    assert re.fullmatch(rf"Stopped at {CLOCK}, at round \d+ of {LONG}\. There was no model before\.",
                        again.problem["title"])
    # the first GUI finds it stopped the next time the page asks
    first.poll()
    assert first.run["state"] == "stopped"
    assert model.fit_run(project).state == "stopped"
    # a stopped fit is not picked up again
    assert _open(project, in_folder).run["state"] == "idle"


@pytest.mark.skipif(os.name == "nt", reason="sessions and process groups are POSIX's")
def test_stop_keeps_the_previous_model(tmp_path, in_folder, fits):
    from moseq2_model import project as model

    project = model_project(tmp_path / "project")
    fits.append(project)
    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())  # the model from before
    previous = _models(project) / "model.p"
    before = _digest(previous)
    widget = _open(project, in_folder)
    shown_before = widget.results
    assert shown_before["used"] >= 1

    widget.start({**widget.saved, "num_iter": LONG}, even_if_out_of_date=True)
    _started(widget)
    fit = model.fit_run(project)
    _until(lambda: _lock(project).is_file(), what="the fit taking its lock")
    widget.stop()

    assert widget.run["state"] == "stopped"
    assert re.fullmatch(rf"Stopped at {CLOCK}, at round \d+ of {LONG}\. The model from before is "
                        r"kept\.", widget.problem["title"])
    assert widget.problem["fix"] == "press Fit the model to start again."
    _until(lambda: not _running(fit.pid), what="the fit ending")
    assert _digest(previous) == before
    assert not list(_models(project).glob(".*partial*"))
    assert widget.results == shown_before
    assert model.fit_run(project).state == "stopped"


def test_waits_for_scores_and_changepoints_until_there_are_some(tmp_path, in_folder):
    """Fit model waits while there are no scores, its button off; once the scores are out of date, it says it has
    not run, and its button stays on with a note naming what is out of date (decision 9)."""
    from moseq2_app.status import step_status
    from moseq2_common.project import OutOfDateEarlier
    from moseq2_pca.project import scores_and_changepoints, train_pca

    project = pca_project(tmp_path / "project")
    widget = _open(project, in_folder)
    assert widget.status == {"state": "blocked", "text": WAITING_NONE, "blocked": True}

    train_pca(project)
    widget.refresh()
    assert widget.status == {"state": "blocked", "text": WAITING_NONE, "blocked": True}

    scores_and_changepoints(project)
    widget.refresh()
    assert widget.status == {"state": "none", "text": "Not run yet.", "blocked": False}

    # a recording left out puts Train PCA and Scores and changepoints out of date, said once
    key = SESSIONS[0][0]
    set_exclude(project, [key])
    widget.refresh()
    behind = (f"Scores and changepoints is out of date: the scores include {key.split('/')[0]}, which Setup now "
              "leaves out.")
    assert widget.status == {"state": "none", "text": "Not run yet.", "blocked": False, "behind": behind}
    found = step_status(project, "fit-model")
    assert (found.state, found.text) == ("none", "Not run yet.")
    assert found.earlier == OutOfDateEarlier("fit-model", "scores-and-changepoints",
                                             why=f"the scores include {key}, which Setup now leaves out",
                                             run_first=("train-pca", "scores-and-changepoints"))


@pytest.mark.skipif(os.name == "nt", reason="sessions and process groups are POSIX's")
def test_the_target_starts_at_the_changepoints_median(tmp_path, in_folder, fits):
    project = model_project(tmp_path / "project")
    fits.append(project)
    median = changepoints_median([uuid for _, _, uuid, _ in SESSIONS])
    hint = f"From Scores and changepoints: the mouse switches movement about every {median:.1f} s."

    widget = _open(project, in_folder)

    assert widget.saved["target_duration"] == "median"
    target = _fields(widget)["target_duration"]
    assert {key: target[key] for key in ("type", "label", "min", "max", "step", "unit", "hint", "median",
                                         "choices")} == {
        "type": "target", "label": "Target syllable length", "min": 0.1, "max": 2, "step": 0.05, "unit": "seconds",
        "hint": hint, "median": round(median, 2),
        "choices": [{"value": "median", "label": "The changepoints' median"},
                    {"value": "own", "label": "A length you set"}]}

    # left at the median, the target is not saved: the fit aims for the changepoints' median itself
    widget.start({**widget.saved, "num_iter": LONG}, even_if_out_of_date=True)
    _started(widget)
    assert _config(project)["model"].get("target_duration") is None
    job = read_yaml(str(_models(project) / "fit-job.yaml"))["job"]
    assert job["target_duration"] == pytest.approx(median)
    _until(lambda: _lock(project).is_file(), what="the fit taking its lock")
    widget.stop()

    # a target typed before shows as typed, the median still named beside it
    set_section(project, "model", {"target_duration": 0.6})
    widget.refresh()
    assert widget.saved["target_duration"] == 0.6
    assert _fields(widget)["target_duration"]["hint"] == hint


def test_a_fixed_kappa_is_noted_beside_the_target(tmp_path, in_folder):
    project = model_project(tmp_path / "project")
    set_section(project, "model", {"kappa": 1e6})

    target = _fields(_open(project, in_folder))["target_duration"]

    assert target["note"] == (
        f"Kappa stays at 1e+06 for the whole fit, as set in {project.config_file}, so syllable length follows from "
        "it rather than from a target. To aim for a syllable length instead, remove `kappa` from the `model` "
        "section.")
    assert target["note_warn"] is True


def test_results_show_after_the_fit_and_every_chart_is_saved(tmp_path, in_folder):
    from moseq2_common.bookkeeping import load
    from moseq2_model import project as model
    from moseq2_pca.project import scores_and_changepoints, train_pca

    project = pca_project(tmp_path / "project")
    set_section(project, "model", FAST)
    train_pca(project)
    scores_and_changepoints(project)
    widget = _open(project, in_folder)
    assert (widget.status["state"], widget.results) == ("none", {})

    widget.start()
    run = widget.wait(600)

    assert run["state"] == "finished", widget.problem
    assert widget.problem == {}
    ended = datetime.fromisoformat(read_yaml(str(_models(project) / "model.yaml"))["ended"])
    assert widget.status == {"state": "current", "blocked": False,
                             "text": f"Up to date: fitted to all 3 included recordings, {time_of_day(ended)}."}
    results = widget.results
    assert results == {**model.fit_results(project), "strip": results["strip"]}
    assert results["max_states"] == FAST["max_states"]
    assert 1 <= results["used"] <= FAST["max_states"]
    assert (len(results["hist"]), len(results["edges"])) == (20, 21)
    assert results["target"] == pytest.approx(model.target_duration(project))
    assert 1 <= len(results["usage"]) <= 30
    # the strip names its recording as the GUI names recordings, by its folder
    assert results["strip"]["session"] in [folder for _, folder, _, _ in SESSIONS]
    assert load(project).models["current"] == "models/model.p"
    for stem in model.FIGURES:
        for suffix in (".png", ".pdf", ".yaml"):
            assert (_models(project) / f"{stem}{suffix}").is_file(), (stem, suffix)
        assert read_yaml(str(_models(project) / f"{stem}.yaml")) == read_yaml(str(_models(project) / "model.yaml"))


@pytest.mark.skipif(os.name == "nt", reason="SIGKILL is POSIX's")
def test_a_killed_fit_is_a_problem_panel_about_memory(tmp_path, in_folder, fits):
    from moseq2_model import project as model

    project = model_project(tmp_path / "project")
    fits.append(project)
    widget = _open(project, in_folder)
    widget.start({**widget.saved, "num_iter": LONG}, even_if_out_of_date=True)
    _started(widget)
    _until(lambda: _lock(project).is_file(), what="the fit taking its lock")
    pid = model.fit_run(project).pid

    os.kill(pid, signal.SIGKILL)  # as the system ends a process that runs out of memory
    _until(lambda: "exit_code" in read_yaml(str(_models(project) / "fit-submitted.yaml")), what="the exit code")
    widget.poll()

    assert widget.run["state"] == "failed"
    problem = widget.problem
    assert problem["kind"] == "expected"
    assert re.fullmatch(rf"The fit ended at round \d+ of {LONG} without finishing: this computer stopped it, which "
                        r"almost always means it ran out of memory\.", problem["title"])
    assert problem["fix"] == ("fit on the cluster (Where it runs), where a job can ask for more memory, or close "
                              "other notebooks and programs and press Fit the model again.")
    # the cell run again shows why the last fit ended
    again = _open(project, in_folder)
    assert (again.run["state"], again.problem) == ("failed", problem)


def test_the_gpu_switch_reaches_the_job(tmp_path, in_folder, fake_slurm):  # noqa: F811 -- the fixture
    fake_slurm.hold()
    project = model_project(tmp_path / "project")
    set_computing(project, "fit-model", cluster_type="slurm")
    widget = _open(project, in_folder)
    gpus = _fields(widget)["gpus"]
    assert {key: gpus[key] for key in ("type", "label", "min", "max", "show_if")} == {
        "type": "number", "label": "GPUs", "min": 0, "max": 8, "show_if": {"key": "cluster_type", "value": "slurm"}}
    assert widget.saved["gpus"] == 0

    # the time per job's dropdown sends its choice as text, as the page does
    widget.start({**widget.saved, "gpus": 1, "wall_time": "6"}, even_if_out_of_date=True)
    run = _started(widget)

    assert (run["where"], run["queued"]) == ("the cluster", True)
    assert re.fullmatch(rf"Waiting in the cluster's queue since {CLOCK}\.", widget.status["text"])
    (words,) = fake_slurm.calls("sbatch")
    assert "--gres=gpu:1" in words
    assert words[words.index("-t") + 1] == "6:00:00"
    block = _config(project)["computing"]["fit-model"]
    assert (block["gpus"], block["wall_time"]) == (1, "6:00:00")
    assert read_yaml(str(_models(project) / "fit-job.yaml"))["job"]["gpus"] == 1
    job_id = next(iter(fake_slurm.jobs()))

    widget.stop()

    assert fake_slurm.calls("scancel") == [[job_id]]
    assert widget.run["state"] == "stopped"
    assert re.fullmatch(rf"Stopped at {CLOCK}, at round 0 of {FAST['num_iter']}\. There was no model "
                        r"before\.", widget.problem["title"])


def test_a_stop_while_the_start_is_finishing_cancels_the_job(tmp_path, in_folder, fake_slurm,  # noqa: F811
                                                            monkeypatch):
    """Stop pressed once the queued job shows, while the start is still finishing, cancels the job.

    The start shows the fit and takes its last look at Stop, then has every GUI open on the project read it again
    before it has finished. The test holds that stretch open for a second so the Stop always lands in it.
    """
    from moseq2_app.notebook import _state
    from moseq2_model import project as model

    fake_slurm.hold()
    project = model_project(tmp_path / "project")
    set_computing(project, "fit-model", cluster_type="slurm")
    widget = _open(project, in_folder)
    shown = threading.Event()
    changed = _state.changed

    def slow_to_tell_the_other_guis(changed_project):
        if threading.current_thread() is not threading.main_thread() and widget.run.get("total") \
                and not shown.is_set():
            shown.set()
            time.sleep(1.0)
        changed(changed_project)

    monkeypatch.setattr(_state, "changed", slow_to_tell_the_other_guis)
    widget.start(widget.saved, even_if_out_of_date=True)
    assert shown.wait(120), "the start never showed the fit"
    assert (widget.run["state"], widget.run["queued"]) == ("running", True)

    widget.stop()

    (job_id,) = fake_slurm.jobs()
    assert fake_slurm.calls("scancel") == [[job_id]]
    assert widget.run["state"] == "stopped"
    assert model.fit_run(project).state == "stopped"


def _command(args, cwd):
    """``moseq2`` run with ``args`` in the folder ``cwd``, as a person runs it there."""
    from moseq2_app.cli import cli

    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


#: Settings set on the page, as the page sends them, and the same settings as the command's options.
PAGE_AND_OPTIONS = [
    pytest.param({"target_duration": 0.5, "num_iter": 70, "robust": False, "memory": 32, "wall_time": "6",
                  "gpus": 1},
                 ["--target-duration", "0.5", "--num-iter", "70", "--no-robust", "--memory", "32GB",
                  "--wall-time", "6:00:00", "--gpus", "1"], id="a length, rounds, robust off, the job's"),
    pytest.param({"target_duration": "median"}, ["--target-duration", "median"], id="the changepoints' median"),
]


@pytest.mark.parametrize("page, options", PAGE_AND_OPTIONS)
def test_the_page_and_the_command_give_the_fit_the_same_settings(tmp_path, in_folder, fake_slurm,  # noqa: F811
                                                                 page, options):
    fake_slurm.hold()
    projects = {}
    for name in ("page", "command"):
        project = model_project(tmp_path / name)
        set_computing(project, "fit-model", cluster_type="slurm")
        set_section(project, "model", {"target_duration": 0.6})  # a target set before
        projects[name] = project

    widget = _open(projects["page"], in_folder)
    widget.start({**widget.saved, **page}, even_if_out_of_date=True)
    _started(widget)
    typed = _command(["fit-model", "--even-if-out-of-date", *options], projects["command"].folder)

    assert typed.exit_code == 0, typed.output
    configs = {name: _config(project) for name, project in projects.items()}
    jobs = {name: read_yaml(str(_models(project) / "fit-job.yaml")) for name, project in projects.items()}
    assert configs["page"]["model"] == configs["command"]["model"]
    assert configs["page"]["computing"]["fit-model"] == configs["command"]["computing"]["fit-model"]
    assert jobs["page"]["model"] == jobs["command"]["model"]
    assert jobs["page"]["model"]["robust"] is page.get("robust", True)
    assert ({key: value for key, value in jobs["page"]["job"].items() if key not in ("project", "started")}
            == {key: value for key, value in jobs["command"]["job"].items() if key not in ("project", "started")})
    submitted = [[word.replace(str(Path(project.folder).absolute()), "PROJECT") for word in words]
                 for words, project in zip(fake_slurm.calls("sbatch"), projects.values())]
    assert submitted[0] == submitted[1]


def test_a_stopped_fit_keeps_the_settings_typed_and_analysis_asks_about_the_model_from_before(  # noqa: F811
        tmp_path, in_folder, fake_slurm):
    from moseq2_common.project import EarlierOutOfDate, earlier_out_of_date
    from moseq2_model import project as model
    from moseq2_pca.project import scores_and_changepoints, train_pca
    from moseq2_viz import project as analysis

    project = pca_project(tmp_path / "project")
    set_section(project, "model", FAST)
    train_pca(project)
    scores_and_changepoints(project)
    model.fit_model(project, reporter=CollectingReporter())  # the model from before, fitted in this process
    fake_slurm.hold()
    set_computing(project, "fit-model", cluster_type="slurm")
    widget = _open(project, in_folder)
    assert widget.status["state"] == "current"

    widget.start({**widget.saved, "num_iter": 70, "target_duration": 0.5})
    _started(widget)
    assert (_config(project)["model"]["num_iter"], _config(project)["model"]["target_duration"]) == (70, 0.5)
    widget.stop()

    assert widget.run["state"] == "stopped"
    # the saved settings the page shows are those typed, so its fields keep them
    assert (widget.saved["num_iter"], widget.saved["target_duration"]) == (70, 0.5)
    assert (_config(project)["model"]["num_iter"], _config(project)["model"]["target_duration"]) == (70, 0.5)
    changed = (r"Fit model's settings changed since the model was fitted: Target syllable length "
               r"\(`model\.target_duration`\) \S+ → 0\.5, Fitting rounds \(`model\.num_iter`\) 3 → 70")
    assert (widget.status["state"], widget.status["blocked"]) == ("stale", False)
    assert re.fullmatch(rf"Out of date: {changed}\.", widget.status["text"]), widget.status
    # Analysis offers to go ahead with the model from before (decision 9)
    found = earlier_out_of_date(project, "analyze")
    assert re.fullmatch(rf"Fit model is out of date: {changed}\.", found.note), found.note
    with pytest.raises(EarlierOutOfDate):
        analysis.analyze(project)


def test_a_start_the_cluster_refuses_leaves_the_page_as_typed(tmp_path, in_folder, fake_slurm):  # noqa: F811
    """The refusal puts the fit settings back, as the model from before was fitted with them; the saved settings
    the page shows are unchanged, so its fields keep what was typed, and pressing the button again sends it."""
    from moseq2_model import project as model

    project = model_project(tmp_path / "project")
    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())  # the model from before
    fake_slurm.fail("REFUSED", "run-job")
    set_computing(project, "fit-model", cluster_type="slurm")
    widget = _open(project, in_folder)
    saved = dict(widget.saved)

    widget.start({**widget.saved, "num_iter": 70}, even_if_out_of_date=True)
    run = widget.wait(120)

    assert run["state"] == "failed"
    assert widget.problem["title"].startswith("The cluster refused the fit's job. sbatch said: ")
    assert widget.problem["fix"].endswith("then press Fit the model again.")
    assert _config(project)["model"]["num_iter"] == FAST["num_iter"]
    assert widget.saved == saved


def test_a_fit_killed_while_the_kernel_was_gone_is_still_about_memory(tmp_path, in_folder):
    """The kernel that started the fit was restarted, so nothing noted the exit code of the fit's process when
    the system killed it; its progress file still says it was running."""
    project = model_project(tmp_path / "project")
    _models(project).mkdir()
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    write_yaml({"where": "notebook", "pid": ended.pid, "host": socket.gethostname(), "started": now,
                "own_session": True, "log": "fit-job.log", "settings_file": "fit-job.yaml", "rounds": LONG},
               str(_models(project) / "fit-submitted.yaml"))
    (_models(project) / "fit-progress.json").write_text(
        '{"state": "running", "stage": "", "done": 12, "total": %d, "updated": "%s", "message": null, "fix": null, '
        '"command_line_fix": null, "help_page": null, "job": null}' % (LONG, now))

    widget = _open(project, in_folder)

    assert widget.run["state"] == "failed"
    assert widget.problem["title"] == (f"The fit ended at round 12 of {LONG} without finishing: this computer "
                                       "stopped it, which almost always means it ran out of memory.")
    assert widget.problem["fix"] == ("fit on the cluster (Where it runs), where a job can ask for more memory, or "
                                     "close other notebooks and programs and press Fit the model again.")
