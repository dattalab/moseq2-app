"""Each PCA step is one function in ``moseq2_pca.project``, called by both front ends.

``moseq2 train-pca`` and ``moseq2 scores-and-changepoints`` in a project, and the
notebook's Train PCA and Scores and changepoints GUIs, hand what was typed to
the same project step, which resolves one options object and runs the work;
``moseq2 standalone`` hands its options to the step's file layer in
``moseq2_pca.steps``. A step's file layer also runs from a script, on its
options class's defaults, with no ``config.yaml`` at all.

A ``--config-file`` that does not exist stops a standalone command, naming the
file, before anything is written (1.5.0 created an empty one and ran on
defaults).
"""

from __future__ import annotations

import os

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

import moseq2_pca.util as util
from moseq2_app.cli import cli
from moseq2_common.yaml import read_yaml, write_yaml

#: What the Extract notebook's PCA cell set before training (cell 13, a Kinect v2 project).
NOTEBOOK_PCA_SETTINGS = {"gaussfilter_space": (1.5, 1), "medfilter_space": [0], "medfilter_time": [0]}


@pytest.fixture
def steps():
    import moseq2_pca.steps

    return moseq2_pca.steps


@pytest.fixture
def options():
    import moseq2_pca.options

    return moseq2_pca.options


def _in(folder, work):
    before = os.getcwd()
    os.chdir(folder)
    try:
        return work()
    finally:
        os.chdir(before)


def _project(folder):
    """A project in ``folder`` listing one session, at the defaults, its PCA steps on one core."""
    from moseq2_extract.steps import generate_config

    from configs import write_bookkeeping, write_session_labels

    folder.mkdir(parents=True, exist_ok=True)
    generate_config(str(folder / "config.yaml"), "k2", overwrite=True)
    data = read_yaml(str(folder / "config.yaml"))
    for step in ("train-pca", "scores-and-changepoints"):
        data["computing"][step]["cores"] = 1
    write_yaml(data, str(folder / "config.yaml"))
    write_bookkeeping(folder, ["aggregate_results/s0"])
    write_session_labels(folder, ["aggregate_results/s0"])
    return folder


@pytest.fixture
def called(monkeypatch):
    """Each project step replaced by a recorder of what it was given."""
    import moseq2_pca.project as project_steps

    calls = {"train_pca": [], "scores_and_changepoints": []}

    def train_pca(project, **kwargs):
        calls["train_pca"].append(kwargs)
        return project_steps.steps.TrainPCAResult(components_file=None)

    def scores_and_changepoints(project, **kwargs):
        calls["scores_and_changepoints"].append(kwargs)
        return project_steps.ScoresResult(scores_file=None, changepoints_file=None)

    monkeypatch.setattr(project_steps, "train_pca", train_pca)
    monkeypatch.setattr(project_steps, "scores_and_changepoints", scores_and_changepoints)
    return calls


@pytest.mark.parametrize("command", ["train-pca", "scores-and-changepoints"])
def test_pca_commands_stop_on_a_missing_config_file(tmp_path, command):
    missing = tmp_path / "missing.yaml"
    extraction = tmp_path / "results.h5"
    extraction.write_bytes(b"")
    pca_file = ["--pca-file", extraction] if command == "scores-and-changepoints" else []

    result = _in(tmp_path, lambda: CliRunner().invoke(
        cli, ["standalone", command, str(extraction), *map(str, pca_file), "--config-file", str(missing)]))

    assert result.exit_code == 2
    assert str(missing) in result.output
    assert not missing.exists()


def test_every_pca_command_calls_its_step(tmp_path, called):
    project = _project(tmp_path / "project")

    for command, typed in (("train-pca", ["--rank", "30"]), ("scores-and-changepoints", ["--threshold", "0.4"])):
        result = _in(project, lambda: CliRunner().invoke(cli, [command, *typed], catch_exceptions=False))
        assert result.exit_code == 0, result.output

    assert [kwargs["settings"] for kwargs in called["train_pca"]] == [{"rank": 30}]
    assert [kwargs["settings"] for kwargs in called["scores_and_changepoints"]] == [{"threshold": 0.4}]


def test_the_standalone_commands_call_the_file_layer(tmp_path, monkeypatch, steps, options):
    extraction = tmp_path / "results.h5"
    extraction.write_bytes(b"")
    calls = []

    def record(name, result):
        def step(extractions, *files, **kwargs):
            calls.append((name, extractions, type(files[-1])))
            return result
        return step

    monkeypatch.setattr(steps, "train_pca", record("train_pca", steps.TrainPCAResult(None)))
    monkeypatch.setattr(steps, "apply_pca", record("apply_pca", steps.ApplyPCAResult(tmp_path / "s.h5")))
    monkeypatch.setattr(steps, "compute_changepoints", record("compute_changepoints",
                                                              steps.ChangepointsResult(None)))

    for args in (["train-pca", str(extraction)],
                 ["scores-and-changepoints", str(extraction), "--pca-file", str(extraction)]):
        result = _in(tmp_path, lambda: CliRunner().invoke(cli, ["standalone", *args], catch_exceptions=False))
        assert result.exit_code == 0, result.output

    assert calls == [
        ("train_pca", [str(extraction)], options.TrainPCAOptions),
        ("apply_pca", [str(extraction)], options.ApplyPCAOptions),
        ("compute_changepoints", [str(extraction)], options.ChangepointsOptions)]


def test_the_notebook_steps_call_the_project_steps(tmp_path, called):
    from moseq2_app.notebook import scores_and_changepoints, train_pca

    project = _project(tmp_path / "project")

    for step, changed in ((train_pca, {"rank": 30}), (scores_and_changepoints, {"threshold": 0.4})):
        widget = _in(project, step)
        widget.start({**widget.saved, **changed})
        assert widget.wait(60)["state"] == "finished", widget.problem

    assert [(kwargs["settings"], kwargs["replace_existing"]) for kwargs in called["train_pca"]] == [({"rank": 30},
                                                                                                    True)]
    assert [kwargs["settings"] for kwargs in called["scores_and_changepoints"]] == [{"threshold": 0.4}]


def test_both_front_ends_hand_the_wrapper_the_same_settings(tmp_path, monkeypatch, steps, options):
    from moseq2_app.notebook import train_pca

    received = []

    def record(input_dir, config_data, output_dir, output_file):
        received.append(dict(config_data))
        return config_data

    monkeypatch.setattr(steps, "train_pca_wrapper", record)

    projects = []
    for front_end in ("cli", "notebook"):
        project = _project(tmp_path / front_end)
        data = read_yaml(str(project / "config.yaml"))
        data["pca"].update(NOTEBOOK_PCA_SETTINGS)
        write_yaml(data, str(project / "config.yaml"))
        projects.append(project)

    result = _in(projects[0], lambda: CliRunner().invoke(cli, ["train-pca"], catch_exceptions=False))
    assert result.exit_code == 0, result.output
    widget = _in(projects[1], train_pca)
    widget.start(dict(widget.saved))
    assert widget.wait(60)["state"] == "finished", widget.problem

    command_line, notebook = received
    # each spills into its own project's _pca/
    assert command_line.pop("dask_cache_path") == str(tmp_path / "cli" / "_pca")
    assert notebook.pop("dask_cache_path") == str(tmp_path / "notebook" / "_pca")
    assert command_line == notebook


@pytest.fixture
def extracted(tmp_path):
    """Two small extracted sessions (random 80 x 80 frames, 30 Hz timestamps)."""
    rng = np.random.default_rng(0)
    for i in range(2):
        folder = tmp_path / "aggregate_results" / f"session-{i}"
        folder.mkdir(parents=True)
        with h5py.File(folder / "results_00.h5", "w") as f:
            f["frames"] = rng.integers(0, 60, (200, 80, 80)).astype("uint8")
            f["timestamps"] = np.arange(200) * 33.3
        with h5py.File(folder / "results_00.h5", "a") as f:
            f["metadata/uuid"] = f"uuid-{i}"
    return tmp_path / "aggregate_results"


def test_pca_steps_run_from_a_script_without_a_config_file(tmp_path, extracted, steps, options, monkeypatch):
    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    out = tmp_path / "_pca"
    cache = str(tmp_path / "cache")
    files = [str(extracted / f"session-{i}" / "results_00.h5") for i in range(2)]
    train_on, score_on = options.TrainPCAComputing(cores=1), options.ScoresComputing(cores=1)

    trained = steps.train_pca(files, str(out / "pca.h5"), options.TrainPCAOptions(dask_cache_path=cache),
                              computing=train_on)
    scores = steps.apply_pca(files, str(out / "pca.h5"), str(out / "pca_scores.h5"),
                             options.ApplyPCAOptions(dask_cache_path=cache), computing=score_on)
    changepoints = steps.compute_changepoints(files, str(out / "pca.h5"), str(out / "changepoints.h5"),
                                              options.ChangepointsOptions(dask_cache_path=cache),
                                              scores_file=str(out / "pca_scores.h5"), computing=score_on)

    assert trained.components_file.is_file()
    assert scores.scores_file.is_file()
    assert changepoints.changepoints_file.is_file()
    assert list(tmp_path.rglob("config.yaml")) == []


def test_the_dask_cache_defaults_to_the_projects_pca_folder(tmp_path, monkeypatch, steps):
    """Run from a script in another folder, Dask spills into the project's ``_pca/``, decided when the step runs;
    it used to spill into ``_pca/`` in the folder moseq2-pca was imported in."""
    from moseq2_common.project import Project
    from moseq2_pca.project import train_pca

    received = []
    monkeypatch.setattr(steps, "train_pca_wrapper",
                        lambda input_dir, config_data, *_: received.append(dict(config_data)) or config_data)
    project = _project(tmp_path / "project")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    train_pca(Project.at(project))

    assert received[0]["dask_cache_path"] == str(project / "_pca")
