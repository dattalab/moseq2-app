"""Going ahead when an earlier step is out of date (decision 9).

Scores and changepoints runs on what Train PCA made, Fit model on Scores and
changepoints, and Analysis on Fit model (``moseq2_app.status.EARLIER``). While
that earlier step has run and is out of date, or is running, the step asks
before any work whether to go ahead with what the earlier step made before, the
same way on every front end: its project layer raises
``moseq2_common.project.EarlierOutOfDate``, which ``even_if_out_of_date``
answers; ``moseq2 <step>`` asks on a terminal, stops without one naming
``--even-if-out-of-date``, and goes ahead when given it; the step's GUI keeps
its button live with a note naming what is out of date, and asks with "Go ahead
anyway" and "Cancel" when it is pressed. Told not to go ahead, the step does
nothing and says it didn't run. While the earlier step has never run, the step
asks nothing: there is nothing to go ahead with. A press of the GUI's button that
only asks leaves the page as it was, and Cancel keeps it so.

The chain of steps is moseq2-app's: a script calling a step's project layer
where moseq2-app is not installed is never asked, and one where an older
moseq2-app is installed, without the chain, stops before any work saying to
update it.

Each step's work is stood in for by a recorder, so a test reads whether the step
ran and what it was told.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

# Importing Fit model's project layer starts JAX, which logs a line; imported here, before any command runs, so the
# line stays out of the commands' output (``tests/commands/test_moseq2_show_status_command.py``).
import moseq2_model.project  # noqa: F401
import moseq2_pca.util as pca_util
from analysis_projects import light_copy
from model_projects import model_project
from pca_projects import SESSIONS, pca_project, set_exclude
from reporting import CollectingReporter

from moseq2_app.cli import cli
from moseq2_common.project import EarlierOutOfDate, OutOfDateEarlier, StepStatus

#: Train PCA out of date in ``scores_project``, as the project layer and the command name the recording.
TRAIN_NOTE = "Train PCA is out of date: yak/depth.avi was left out after it was trained."
#: Scores and changepoints out of date in a ``model_project``, whose scores have no Train PCA behind them.
SCORES_NOTE = "Scores and changepoints is out of date: it waits for Train PCA, which hasn't been run yet."
#: The question a terminal asks after what going ahead means.
ASKED = "Go ahead anyway? [y -> yes, n -> no]"


@pytest.fixture(autouse=True)
def _small_machine(monkeypatch):
    monkeypatch.setattr(pca_util, "get_env_cpu_and_mem", lambda: (2e9, 2))


@pytest.fixture
def in_folder():
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


def _run(args, cwd, **kwargs):
    """``moseq2`` run with ``args`` in the folder ``cwd``, as a person types it there."""
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2", **kwargs)
    finally:
        os.chdir(before)


def _on_a_terminal(monkeypatch, yes: bool) -> None:
    monkeypatch.setattr("moseq2_app.cli.on_a_terminal", lambda: yes)


def _config(project) -> bytes:
    return Path(project.config_file).read_bytes()


# ------------------------------------------------------------------------------- Scores and changepoints


@pytest.fixture
def scores_project(tmp_path):
    """Train PCA run, then a recording left out, so Train PCA is out of date."""
    from moseq2_pca.project import train_pca

    project = pca_project(tmp_path / "project")
    train_pca(project, reporter=CollectingReporter())
    set_exclude(project, [SESSIONS[1][0]])
    return project


@pytest.fixture
def scored(monkeypatch):
    """Scores and changepoints' work, once nothing stops it, stood in for: each run's project, in a list."""
    from moseq2_pca import project as pca

    ran = []

    def scores(project, *args):
        ran.append(project.folder)
        return pca.ScoresResult(scores_file=None, changepoints_file=None)

    monkeypatch.setattr(pca, "_scores", scores)
    return ran


def test_scores_and_changepoints_asks_before_any_work_while_train_pca_is_out_of_date(scores_project, scored):
    from moseq2_pca.project import scores_and_changepoints

    config = _config(scores_project)

    with pytest.raises(EarlierOutOfDate) as asked:
        scores_and_changepoints(scores_project, reporter=CollectingReporter())

    assert asked.value.found == OutOfDateEarlier("scores-and-changepoints", "train-pca",
                                                 why="yak/depth.avi was left out after it was trained",
                                                 run_first=("train-pca",))
    assert str(asked.value) == (
        f"{TRAIN_NOTE} Scores and changepoints goes ahead only when told to. Call it again with "
        "even_if_out_of_date=True to go ahead with what Train PCA made before, or even_if_out_of_date=False to do "
        "nothing.")
    assert (scored, _config(scores_project)) == ([], config)

    reporter = CollectingReporter()
    result = scores_and_changepoints(scores_project, even_if_out_of_date=False, reporter=reporter)
    assert (result.scores_file, result.changepoints_file) == (None, None)
    assert reporter.statuses == [f"Scores and changepoints didn't run. {TRAIN_NOTE}"]
    assert scored == []

    scores_and_changepoints(scores_project, even_if_out_of_date=True, reporter=CollectingReporter())
    assert scored == [scores_project.folder]


def test_scores_with_components_named_ask_nothing(scores_project, scored):
    """Components named for the run are used as named, so nothing asks about the project's own Train PCA."""
    from moseq2_pca.project import components_path, scores_and_changepoints

    scores_and_changepoints(scores_project, components_file=str(components_path(scores_project)),
                            reporter=CollectingReporter())
    assert scored == [scores_project.folder]


def test_moseq2_scores_and_changepoints_asks_and_stops_without_a_terminal(scores_project, scored, monkeypatch):
    refused = _run(["scores-and-changepoints"], scores_project.folder)

    assert refused.exit_code == 1
    assert refused.stderr == (
        f"Error: {TRAIN_NOTE} `moseq2 scores-and-changepoints` goes ahead only when told to.\n"
        "To fix it: run `moseq2 train-pca` first to bring Train PCA up to date, or run `moseq2 "
        "scores-and-changepoints` again with `--even-if-out-of-date` to go ahead with what Train PCA made before.\n")
    assert scored == []

    _on_a_terminal(monkeypatch, True)
    kept = _run(["scores-and-changepoints"], scores_project.folder, input="n\n")

    assert kept.exit_code == 0, kept.output
    assert (f"{TRAIN_NOTE} Going ahead uses its results as they are, and what Scores and changepoints makes will "
            f"be out of date once Train PCA runs again.\n{ASKED}\n") in kept.stderr
    assert f"Scores and changepoints didn't run. {TRAIN_NOTE}\n" in kept.stderr
    assert scored == []

    went = _run(["scores-and-changepoints"], scores_project.folder, input="y\n")

    assert went.exit_code == 0, went.output
    assert scored == [scores_project.folder]

    _on_a_terminal(monkeypatch, False)
    told = _run(["scores-and-changepoints", "--even-if-out-of-date"], scores_project.folder)

    assert told.exit_code == 0, told.output
    assert ASKED not in told.stderr
    assert scored == [scores_project.folder] * 2


# ------------------------------------------------------------------------------- Fit model


@pytest.fixture
def fit_project(tmp_path):
    """A project whose scores have no Train PCA behind them, so Scores and changepoints counts as out of date."""
    return model_project(tmp_path / "project")


@pytest.fixture
def fitted(monkeypatch):
    """Fit model's fit stood in for by one that writes a model file with its record: each fit's model file."""
    from moseq2_common.records import write_record
    from moseq2_model import project as model
    from moseq2_model import steps

    ran = []

    def fit_model(scores_file, output_file, opts, *, record, **kwargs):
        ran.append(str(output_file))
        Path(output_file).write_bytes(b"model")
        write_record(output_file, record.finish({"files": [str(output_file)]}))

    monkeypatch.setattr(steps, "fit_model", fit_model)
    monkeypatch.setattr(model, "_save_figures", lambda *args: None)
    monkeypatch.setattr(model, "closing_line", lambda *args: "")
    return ran


def test_fit_model_asks_before_any_work_while_the_scores_are_out_of_date(fit_project, fitted):
    from moseq2_model import project as model

    config = _config(fit_project)

    with pytest.raises(EarlierOutOfDate) as asked:
        model.fit_model(fit_project, settings={"num_iter": 70}, reporter=CollectingReporter())

    found = asked.value.found
    assert found == OutOfDateEarlier("fit-model", "scores-and-changepoints",
                                     why="it waits for Train PCA, which hasn't been run yet",
                                     run_first=("train-pca", "scores-and-changepoints"))
    assert found.note == SCORES_NOTE
    # nothing saved, and no fit started
    assert (fitted, _config(fit_project), model.fit_run(fit_project)) == ([], config, None)

    reporter = CollectingReporter()
    assert model.fit_model(fit_project, settings={"num_iter": 70}, even_if_out_of_date=False,
                           reporter=reporter) is None
    assert reporter.statuses == [f"Fit model didn't run. {SCORES_NOTE}"]
    assert (fitted, _config(fit_project)) == ([], config)
    # the notebook's start asks the same
    with pytest.raises(EarlierOutOfDate):
        model.start(fit_project, reporter=CollectingReporter())

    model.fit_model(fit_project, even_if_out_of_date=True, reporter=CollectingReporter())
    assert fitted == [str(Path(fit_project.folder) / "models" / "model.p")]


def test_moseq2_fit_model_asks_and_stops_without_a_terminal(fit_project, fitted, monkeypatch):
    config = _config(fit_project)

    refused = _run(["fit-model", "--num-iter", "70"], fit_project.folder)

    assert refused.exit_code == 1
    assert refused.stderr == (
        f"Error: {SCORES_NOTE} `moseq2 fit-model` goes ahead only when told to.\n"
        "To fix it: run `moseq2 train-pca`, then `moseq2 scores-and-changepoints` first to bring Scores and "
        "changepoints up to date, or run `moseq2 fit-model` again with `--even-if-out-of-date` to go ahead with "
        "what Scores and changepoints made before.\n")
    assert (fitted, _config(fit_project)) == ([], config)

    _on_a_terminal(monkeypatch, True)
    kept = _run(["fit-model", "--num-iter", "70"], fit_project.folder, input="n\n")

    assert kept.exit_code == 0, kept.output
    assert (f"{SCORES_NOTE} Going ahead uses its results as they are, and what Fit model makes will be out of date "
            f"once Scores and changepoints runs again.\n{ASKED}\n") in kept.stderr
    assert f"Fit model didn't run. {SCORES_NOTE}\n" in kept.stderr
    assert (fitted, _config(fit_project)) == ([], config)

    went = _run(["fit-model", "--num-iter", "70"], fit_project.folder, input="y\n")

    assert went.exit_code == 0, went.output
    assert len(fitted) == 1

    _on_a_terminal(monkeypatch, False)
    told = _run(["fit-model", "--even-if-out-of-date"], fit_project.folder)

    assert told.exit_code == 0, told.output
    assert ASKED not in told.stderr
    assert len(fitted) == 2


def test_a_step_whose_earlier_step_never_ran_asks_nothing(tmp_path):
    """No scores at all: Fit model asks nothing, and stops as it always has (W28)."""
    from moseq2_app import status
    from moseq2_common.errors import ExpectedError
    from moseq2_model import project as model

    project = model_project(tmp_path / "project", scores=False, changepoints=False)
    assert status.earlier_out_of_date(project, "fit-model") is None

    with pytest.raises(ExpectedError) as stopped:
        model.fit_model(project, reporter=CollectingReporter())

    assert not isinstance(stopped.value, EarlierOutOfDate)
    assert str(stopped.value).startswith("Fit model needs the PC scores and changepoints")


#: A script calling Fit model's project layer, printing the problem it stops on after ``RESULT``.
_FIT_SCRIPT = """
import json, sys
from moseq2_common.errors import ExpectedError
from moseq2_common.project import Project
from moseq2_model import project as model

try:
    model.fit_model(Project.at(sys.argv[1]), settings={"num_iter": 70})
except ExpectedError as error:
    print("RESULT", json.dumps({"kind": type(error).__name__, "text": str(error), "fix": error.fix}))
"""


def test_a_step_beside_an_older_moseq2_app_says_to_update_it(fit_project, tmp_path):
    """moseq2-app 1.5.1 or earlier, which has no chain of steps (``moseq2_app.status``), beside newer MoSeq2 packages:
    Fit model stops before any work, naming the moseq2-app installed and the one it was released with, rather than
    going ahead unasked."""
    from moseq2_common import __version__

    old = tmp_path / "older_moseq2_app"
    (old / "moseq2_app").mkdir(parents=True)
    (old / "moseq2_app" / "__init__.py").write_text("")
    (old / "moseq2_app-1.4.0.dist-info").mkdir()
    (old / "moseq2_app-1.4.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: moseq2-app\nVersion: 1.4.0\n")
    config = _config(fit_project)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(old), os.environ.get("PYTHONPATH")]))}

    ran = subprocess.run([sys.executable, "-c", _FIT_SCRIPT, str(fit_project.folder)], capture_output=True,
                         text=True, env=env, cwd=tmp_path, timeout=600)

    assert ran.returncode == 0, ran.stderr
    (result,) = [line.removeprefix("RESULT ") for line in ran.stdout.splitlines() if line.startswith("RESULT ")]
    assert json.loads(result) == {
        "kind": "ExpectedError",
        "text": f"Fit model checks the steps before it with moseq2-app {__version__}, the version it was released "
                "with, and the moseq2-app installed here is version 1.4.0.",
        "fix": "update moseq2-app, which brings every MoSeq2 package to one version: "
               "`python -m pip install -U moseq2-app`."}
    assert _config(fit_project) == config
    assert not (Path(fit_project.folder) / "models").exists()


def test_a_step_where_moseq2_app_is_not_installed_asks_nothing(fit_project, fitted, monkeypatch):
    """moseq2-model installed without moseq2-app: the chain of steps isn't there, so Fit model never asks, whatever
    the scores' state, and fits."""
    from moseq2_common.project import earlier_out_of_date
    from moseq2_model import project as model

    monkeypatch.setitem(sys.modules, "moseq2_app", None)  # what importing it finds where it is not installed

    assert earlier_out_of_date(fit_project, "fit-model") is None
    model.fit_model(fit_project, settings={"num_iter": 70}, reporter=CollectingReporter())

    assert fitted == [str(Path(fit_project.folder) / "models" / "model.p")]


def test_the_fit_model_gui_keeps_its_button_on_and_asks_before_any_work(fit_project, in_folder, monkeypatch):
    """Pressed, the button starts the run, whose step asks before any work: the run ends with nothing fitted and
    the question open. Cancel closes it; Go ahead anyway starts the fit with the settings the button sent, told to
    go ahead."""
    from moseq2_app.notebook import fit_model
    from moseq2_app.status import WAITING_STALE
    from moseq2_model import project as model

    in_folder(fit_project.folder)
    widget = fit_model()

    assert widget.status == {"state": "blocked", "text": WAITING_STALE, "blocked": False, "behind": SCORES_NOTE}

    widget.start({**widget.saved, "num_iter": 70})
    run = widget.wait(60)

    assert widget.status["question"] == {
        "title": SCORES_NOTE, "text": "Going ahead uses its results as they are, and what Fit model makes will be "
                                      "out of date once Scores and changepoints runs again."}
    assert (run["state"], widget.problem, model.fit_run(fit_project)) == ("idle", {}, None)
    # opened again meanwhile, every GUI reads the project again; the question stays open
    widget.refresh()
    assert widget.status["question"]["title"] == SCORES_NOTE

    widget._on_msg(widget, {"action": "cancel"}, [])
    assert widget.status == {"state": "blocked", "text": WAITING_STALE, "blocked": False, "behind": SCORES_NOTE}
    assert (widget.run["state"], model.fit_run(fit_project)) == ("idle", None)

    widget.start({**widget.saved, "num_iter": 70})
    widget.wait(60)
    started = []
    monkeypatch.setattr(model, "start", lambda project, **kwargs: started.append(kwargs))
    widget._on_msg(widget, {"action": "go_ahead"}, [])
    run = widget.wait(60)

    assert run["state"] == "finished", widget.problem
    assert [(kwargs["settings"], kwargs["even_if_out_of_date"]) for kwargs in started] == [({"num_iter": 70}, True)]
    assert "question" not in widget.status


def test_a_press_that_only_asks_leaves_the_page_as_it_was(fit_project, in_folder, monkeypatch):
    """The problem panel and the lines of the run before stay while the question is open and after Cancel; they
    clear once a run goes ahead."""
    from moseq2_app.notebook import fit_model
    from moseq2_common.errors import ExpectedError
    from moseq2_model import project as model

    in_folder(fit_project.folder)
    widget = fit_model()
    widget.report_problem(ExpectedError("The job ran out of its 16 GB of memory.",
                                        fix="raise Memory per job to 24 GB and press Fit the model again."))
    widget._line("status", "The fit was stopped at round 4 of 70; the model from before is kept.")
    widget.run = {"state": "failed", "items": {}, "finished_at": "2:05 pm"}
    shown = (dict(widget.problem), list(widget.lines), dict(widget.run))

    widget.start({**widget.saved, "num_iter": 70})
    run = widget.wait(60)

    assert widget.status["question"]["title"] == SCORES_NOTE
    assert (widget.problem, widget.lines, run) == shown
    widget._on_msg(widget, {"action": "cancel"}, [])
    assert "question" not in widget.status
    assert (widget.problem, widget.lines, widget.run) == shown

    widget.start({**widget.saved, "num_iter": 70})
    widget.wait(60)
    assert (widget.problem, widget.lines) == shown[:2]
    monkeypatch.setattr(model, "start", lambda project, **kwargs: None)
    widget._on_msg(widget, {"action": "go_ahead"}, [])
    run = widget.wait(60)

    assert run["state"] == "finished", widget.problem
    assert widget.problem == {}
    assert shown[1][0] not in widget.lines


def test_the_gui_stops_on_what_its_step_cannot_go_ahead_with_before_asking(tmp_path, in_folder):
    """A project whose list of recordings cannot be read: Scores and changepoints' button shows the problem, as
    the command line does, rather than asking about Train PCA first."""
    from moseq2_app.notebook import scores_and_changepoints
    from moseq2_pca.project import train_pca

    project = pca_project(tmp_path / "project")
    train_pca(project, reporter=CollectingReporter())
    set_exclude(project, [SESSIONS[1][0]])
    in_folder(project.folder)
    widget = scores_and_changepoints()
    assert widget.status["behind"] == TRAIN_NOTE.replace("yak/depth.avi", "yak")
    Path(project.bookkeeping_file).write_text("- not the sessions\n")

    widget.start(dict(widget.saved))
    run = widget.wait(60)

    assert (run["state"], widget.problem["kind"]) == ("failed", "expected")
    assert "question" not in widget.status


# ------------------------------------------------------------------------------- Analysis


@pytest.fixture
def analysis_project(analysis_project_1_6, tmp_path):
    """A copy of the finished project, whose model was fitted by 1.5.0, before records: Fit model is out of date."""
    return light_copy(analysis_project_1_6, tmp_path / "project")


@pytest.fixture
def analyzed_here(monkeypatch):
    """Analysis' work, once nothing stops it, stood in for: each run's project folder, in a list."""
    from moseq2_viz import project as analysis

    ran = []
    monkeypatch.setattr(analysis, "_analyze", lambda project: ran.append(project.folder))
    return ran


def test_analysis_asks_before_any_work_while_fit_model_is_out_of_date_or_running(analysis_project, analyzed_here,
                                                                               monkeypatch):
    from moseq2_app import status
    from moseq2_viz.project import analyze

    found = status.earlier_out_of_date(analysis_project, "analyze")
    assert (found.step, found.earlier, found.running, found.run_first[-1]) == (
        "analyze", "fit-model", False, "fit-model")
    config = _config(analysis_project)

    with pytest.raises(EarlierOutOfDate) as asked:
        analyze(analysis_project, settings={"max_examples": 3}, reporter=CollectingReporter())

    assert asked.value.found == found
    # the crowd-movie setting typed is not saved
    assert (analyzed_here, _config(analysis_project)) == ([], config)

    reporter = CollectingReporter()
    assert analyze(analysis_project, even_if_out_of_date=False, reporter=reporter) is None
    assert reporter.statuses == [f"Analysis didn't run. {found.note}"]
    analyze(analysis_project, even_if_out_of_date=True, reporter=CollectingReporter())
    assert analyzed_here == [analysis_project.folder]

    # while a fit runs, it asks too, saying so
    monkeypatch.setattr(status, "_fit_status", lambda project, label: StepStatus("running", "Getting ready…"))
    with pytest.raises(EarlierOutOfDate) as asked:
        analyze(analysis_project, reporter=CollectingReporter())
    assert asked.value.found == OutOfDateEarlier("analyze", "fit-model", running=True)
    assert asked.value.found.note == "Fit model is running now."
    # Fit model up to date, it asks nothing
    monkeypatch.setattr(status, "_fit_status", lambda project, label: StepStatus("current", "Up to date."))
    analyze(analysis_project, reporter=CollectingReporter())
    assert analyzed_here == [analysis_project.folder] * 2


def test_moseq2_analyze_asks_and_stops_without_a_terminal(analysis_project, analyzed_here, monkeypatch):
    from moseq2_app import status

    stale = StepStatus("stale", "Out of date: the scores were computed again since it was fitted.")
    monkeypatch.setattr(status, "_fit_status", lambda project, label: stale)
    note = "Fit model is out of date: the scores were computed again since it was fitted."
    commands = ", then ".join(f"`moseq2 {step}`" for step in status._to_run(analysis_project, "fit-model", None))

    refused = _run(["analyze"], analysis_project.folder)

    assert refused.exit_code == 1
    assert refused.stderr == (
        f"Error: {note} `moseq2 analyze` goes ahead only when told to.\n"
        f"To fix it: run {commands} first to bring Fit model up to date, or run `moseq2 analyze` again with "
        "`--even-if-out-of-date` to go ahead with what Fit model made before.\n")
    assert analyzed_here == []

    _on_a_terminal(monkeypatch, True)
    kept = _run(["analyze"], analysis_project.folder, input="n\n")

    assert kept.exit_code == 0, kept.output
    assert (f"{note} Going ahead uses its results as they are, and what Analysis makes will be out of date once "
            f"Fit model runs again.\n{ASKED}\n") in kept.stderr
    assert f"Analysis didn't run. {note}\n" in kept.stderr
    assert analyzed_here == []

    went = _run(["analyze"], analysis_project.folder, input="y\n")

    assert went.exit_code == 0, went.output
    assert analyzed_here == [analysis_project.folder]

    # while a fit runs, without a terminal it says to wait for it
    _on_a_terminal(monkeypatch, False)
    monkeypatch.setattr(status, "_fit_status", lambda project, label: StepStatus("running", "Getting ready…"))
    waiting = _run(["analyze"], analysis_project.folder)

    assert waiting.exit_code == 1
    assert waiting.stderr == (
        "Error: Fit model is running now. `moseq2 analyze` goes ahead only when told to.\n"
        "To fix it: wait for Fit model to finish (`moseq2 show-status` says where it stands), or run `moseq2 "
        "analyze` again with `--even-if-out-of-date` to go ahead with what Fit model made before.\n")

    told = _run(["analyze", "--even-if-out-of-date"], analysis_project.folder)

    assert told.exit_code == 0, told.output
    assert analyzed_here == [analysis_project.folder] * 2


@pytest.mark.parametrize("command", ["scores-and-changepoints", "fit-model", "analyze"])
def test_every_step_that_asks_takes_the_same_option(command):
    from moseq2_app.cli import EVEN_IF_OUT_OF_DATE_HELP

    found = [option for option in cli.get_command(None, command).params if option.name == "even_if_out_of_date"]

    assert [(option.opts, option.is_flag, option.default, option.help) for option in found] == [
        (["--even-if-out-of-date"], True, False, EVEN_IF_OUT_OF_DATE_HELP)]
