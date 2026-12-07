"""Inside a project, a step's data arguments default from the project, and a typed value overrides them.

Run from a project folder (or pointed at one with ``--project-file`` or
``--config-file``), a command whose input is something the project already holds
can be run without naming it:

- ``make-df``, ``make-crowd-movies``, ``plot-transition-graph`` and
  ``plot-stats`` read the project's current model;
- ``get-best-model`` reads the changepoints it names, compares the models in
  ``models/`` and draws ``plots/model_vs_pc_changepoints``, as the notebook does;
- ``moseq2 extract`` extracts the recordings of the project it runs in, or the
  ones named;
- ``moseq2 scores-and-changepoints`` reads the components the project names.

``moseq2 fit-model`` takes no paths: it fits the PC scores
``moseq2-project.yaml`` names into ``models/model.p``, as the notebook does.
``moseq2 standalone clip-scores`` reads no project: it clips the scores file it
is given.

A path typed on the command line is used instead, for that run. Outside a
project the arguments stay required, and the message for one left out says it
can be left out when run from a project folder. Each command runs here with its
step stood in for by a recorder of what it was given.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import pytest
from click.testing import CliRunner

from moseq2_common.yaml import write_yaml

BOOKKEEPING = "moseq2-project.yaml"
SESSION = "cohort/mouse_1/depth.avi"
SCORES = "_pca/pca_scores.h5"
CHANGEPOINTS = "_pca/changepoints.h5"
COMPONENTS = "_pca/pca.h5"
CURRENT = "models/model.p"


@contextmanager
def working_in(folder):
    before = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(before)


def invoke(cli, *args, cwd):
    with working_in(cwd):
        return CliRunner().invoke(cli, [str(arg) for arg in args])


def run(cli, *args, cwd):
    result = invoke(cli, *args, cwd=cwd)
    assert result.exit_code == 0, result.output
    return result


def stops(result):
    assert result.exit_code in (1, 2), result.output
    assert "Traceback" not in result.output
    return " ".join(result.output.split())


@pytest.fixture
def project(tmp_path):
    """A project whose moseq2-project.yaml names PC scores, components, changepoints and a current model."""
    root = tmp_path / "project"
    (root / SESSION).parent.mkdir(parents=True)
    (root / SESSION).write_bytes(b"\0")
    write_yaml({"camera_type": "auto", "extract": {}, "pca": {}, "model": {}, "crowd_movies": {}},
               str(root / "config.yaml"))
    write_yaml({"sessions": {SESSION: {"recording": SESSION, "folder": "aggregate_results/cohort_mouse_1",
                                       "uuid": "u1"}},
                "pca": {"components": COMPONENTS, "scores": SCORES, "changepoints": CHANGEPOINTS},
                "models": {"fitted": [CURRENT], "current": CURRENT, "analysis": {}}, "applied_models": []},
               str(root / BOOKKEEPING))
    for name in (SCORES, CHANGEPOINTS, COMPONENTS, CURRENT):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"\0")
    return root


@pytest.fixture
def typed(tmp_path):
    """Files outside the project, typed on the command line."""
    folder = tmp_path / "typed"
    folder.mkdir()
    for name in ("scores.h5", "model.p", "changepoints.h5", "pca.h5"):
        (folder / name).write_bytes(b"\0")
    (folder / "models").mkdir()
    return folder


@pytest.fixture
def elsewhere(tmp_path):
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    return folder


def _recorder(calls, name):
    def record(*args, **kwargs):
        calls[name] = (args, kwargs)
    return record


def stand_in(monkeypatch, module, *names):
    calls = {}
    for name in names:
        monkeypatch.setattr(module, name, _recorder(calls, name))
    return calls


# ------------------------------------------------------------------ the PC scores


@pytest.fixture
def model(monkeypatch):
    """``moseq2``, with the fit stood in for by a recorder of what it was given, and what a fit does after it
    (making its model the project's, drawing its figures, the closing line) left out."""
    from moseq2_app.cli import cli
    from moseq2_model import project as fit_project
    from moseq2_model import steps

    calls = stand_in(monkeypatch, steps, "fit_model")
    for name in ("_make_current", "_save_figures"):
        monkeypatch.setattr(fit_project, name, lambda *args: None)
    monkeypatch.setattr(fit_project, "closing_line", lambda *args: "")
    return cli, calls


def test_fit_model_fits_the_project_scores_into_models_model_p(project, model):
    cli, calls = model
    run(cli, "fit-model", "--target-duration", "0.4", cwd=project)

    (input_file, dest_file, _), _ = calls["fit_model"]
    assert Path(input_file) == project / SCORES
    assert Path(dest_file) == project / "models" / "model.p"


def test_standalone_clip_scores_clips_the_file_named(project, typed, monkeypatch):
    import moseq2_pca.helpers.wrappers as wrappers
    from moseq2_app.cli import cli

    calls = stand_in(monkeypatch, wrappers, "clip_scores_wrapper")

    run(cli, "standalone", "clip-scores", typed / "scores.h5", "20", cwd=project)
    (pca_file, clip_samples, _), _ = calls["clip_scores_wrapper"]
    assert Path(pca_file) == typed / "scores.h5"
    assert clip_samples == 20


def test_a_project_with_no_scores_yet_says_how_to_make_them(project, model):
    cli, _ = model
    write_yaml({"sessions": {SESSION: {"recording": SESSION, "folder": "aggregate_results/cohort_mouse_1",
                                       "uuid": "u1"}},
                "pca": {}, "models": {"fitted": [], "current": None, "analysis": {}}, "applied_models": []},
               str(project / BOOKKEEPING))

    message = stops(invoke(cli, "fit-model", "--target-duration", "0.4", cwd=project))

    assert "Fit model needs the PC scores and changepoints, and this project has no PC scores yet." in message
    assert "run `moseq2 scores-and-changepoints`" in message


def test_scores_recorded_but_gone_say_how_to_make_them(project, model):
    cli, _ = model
    (project / SCORES).unlink()

    message = stops(invoke(cli, "fit-model", "--target-duration", "0.4", cwd=project))

    assert "this project has no PC scores yet" in message
    assert "run `moseq2 scores-and-changepoints`" in message


# ------------------------------------------------------------------ the current model


@pytest.fixture
def viz(monkeypatch):
    import moseq2_viz.cli as cli

    return cli.cli, stand_in(monkeypatch, cli.steps, "make_df", "make_crowd_movies", "plot_transition_graph",
                             "plot_stats", "get_best_model")


def _model_of(name, args):
    return {"make_df": args[0], "make_crowd_movies": args[1], "plot_transition_graph": args[1],
            "plot_stats": args[1]}[name]


VIZ_MODEL = {"make-df": "make_df", "make-crowd-movies": "make_crowd_movies",
             "plot-transition-graph": "plot_transition_graph", "plot-stats": "plot_stats"}


@pytest.mark.parametrize("command", VIZ_MODEL)
def test_viz_commands_default_to_the_current_model(command, project, typed, viz):
    cli, calls = viz
    run(cli, command, cwd=project)
    args, _ = calls[VIZ_MODEL[command]]
    assert Path(_model_of(VIZ_MODEL[command], args)) == project / CURRENT

    run(cli, command, typed / "model.p", cwd=project)
    args, _ = calls[VIZ_MODEL[command]]
    assert Path(_model_of(VIZ_MODEL[command], args)) == typed / "model.p"


def test_a_project_with_no_current_model_says_how_to_pick_one(project, viz):
    cli, _ = viz
    write_yaml({"sessions": {SESSION: {"recording": SESSION, "folder": "aggregate_results/cohort_mouse_1",
                                       "uuid": "u1"}},
                "pca": {}, "models": {"fitted": [], "current": None, "analysis": {}}, "applied_models": []},
               str(project / BOOKKEEPING))

    message = stops(invoke(cli, "plot-stats", cwd=project))

    assert "MODEL_FIT" in message
    assert "current model" in message
    assert "`moseq2 fit-model`" in message


def test_get_best_model_defaults_to_the_project(project, typed, viz):
    cli, calls = viz
    run(cli, "get-best-model", cwd=project)
    (model_dir, cp_path, output_file, _), _ = calls["get_best_model"]
    assert Path(model_dir) == project / "models"
    assert Path(cp_path) == project / CHANGEPOINTS
    assert Path(output_file) == project / "plots" / "model_vs_pc_changepoints"

    run(cli, "get-best-model", typed / "models", typed / "changepoints.h5", typed / "best", cwd=project)
    (model_dir, cp_path, output_file, _), _ = calls["get_best_model"]
    assert Path(model_dir) == typed / "models"
    assert Path(cp_path) == typed / "changepoints.h5"
    assert Path(output_file) == typed / "best"


# ------------------------------------------------------------------ moseq2 extract


def test_moseq2_extract_works_on_the_project_it_runs_in(project, monkeypatch):
    """With no recording named, the project's plan decides; a recording named is the one extracted."""
    import moseq2_extract.project as extraction
    from moseq2_app.cli import cli

    calls = []

    def extract(project_, *, recordings=None, settings=None, reporter=None):
        calls.append((project_, recordings))
        return extraction.ExtractRun(extracted=[], failed={}, up_to_date=[], jobs={})

    monkeypatch.setattr(extraction, "extract", extract)
    run(cli, "extract", cwd=project)
    (found, recordings), = calls
    assert Path(found.folder).resolve() == project.resolve()
    assert recordings is None

    run(cli, "extract", SESSION, cwd=project)
    assert calls[1][1] == [SESSION]


# ------------------------------------------------------------------ the components


@pytest.fixture
def pca(monkeypatch):
    """``moseq2 scores-and-changepoints`` with its file layer stood in for: the scores and changepoints, recorded,
    and its reading of the extractions, which this project does not hold."""
    from moseq2_app.cli import cli
    from moseq2_pca import steps

    calls = {}

    def apply_pca(*args, **kwargs):
        calls["apply_pca"] = (args, kwargs)
        return steps.ApplyPCAResult(scores_file=Path(args[2]))

    def compute_changepoints(*args, **kwargs):
        calls["compute_changepoints"] = (args, kwargs)
        return steps.ChangepointsResult(changepoints_file=None)

    monkeypatch.setattr(steps, "apply_pca", apply_pca)
    monkeypatch.setattr(steps, "compute_changepoints", compute_changepoints)
    monkeypatch.setattr(steps, "check_extractions", lambda *args: None)
    monkeypatch.setattr(steps, "extraction_inputs", lambda sessions: [])
    return cli, calls


def test_scores_and_changepoints_read_the_project_components(project, pca):
    cli, calls = pca
    run(cli, "scores-and-changepoints", "--overwrite-pca-apply", "true", cwd=project)

    for step in ("apply_pca", "compute_changepoints"):
        args, _ = calls[step]
        assert Path(args[1]) == project / COMPONENTS, step


# ------------------------------------------------------------------ outside a project

OUTSIDE = [
    ("viz", ["plot-stats"], "MODEL_FIT"),
    ("viz", ["get-best-model"], "MODEL_DIR"),
]


@pytest.mark.parametrize("program, args, name", OUTSIDE, ids=[a[0] for _, a, _ in OUTSIDE])
def test_outside_a_project_a_left_out_argument_says_it_can_be_left_out_in_one(program, args, name, elsewhere):
    import importlib

    cli = importlib.import_module(f"moseq2_{program}.cli").cli
    message = stops(invoke(cli, *args, cwd=elsewhere))

    assert name in message
    assert "left out when run from a project folder" in message
    assert list(elsewhere.iterdir()) == []


def test_clip_scores_with_only_the_count_names_the_scores(elsewhere):
    from moseq2_app.cli import cli

    message = stops(invoke(cli, "standalone", "clip-scores", "10", cwd=elsewhere))

    assert "SCORES_FILE" in message


# ------------------------------------------------------------------ smaller fixes


def test_plot_scalar_summary_help_names_the_file_it_writes():
    from moseq2_viz.cli import cli

    result = CliRunner().invoke(cli, ["plot-scalar-summary", "--help"])

    assert "plots/scalars_summary" in " ".join(result.output.split())
