"""``moseq2 train-pca`` and ``moseq2 scores-and-changepoints`` in a project, and their ``standalone`` forms.

Each step's ``computing`` block in ``config.yaml`` says where it runs, so Train
PCA can run on a cluster while Scores and changepoints runs on this computer;
each block reaches dask as 1.5.0's ``pca`` section did. A step that would replace
an output asks on a terminal, and without one stops saying how to answer
(W21). ``moseq2 standalone`` runs the file layer on the extractions named, on
the command line or in a list, and writes the files named. The Apply
Pre-trained Model notebook computes a project's scores with another project's
components.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from click.testing import CliRunner

import moseq2_pca.util as util
from layers import trap_project
from pca_projects import SESSIONS, extraction_files, pca_project, set_computing, write_extraction

from moseq2_app.cli import cli
from moseq2_common.computing import available_cores
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml
from moseq2_pca import steps

NOTEBOOKS = Path(__file__).resolve().parents[2] / "notebooks"


def _run(args, cwd, **kwargs):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2", **kwargs)
    finally:
        os.chdir(before)


@pytest.fixture(autouse=True)
def _small_machine(monkeypatch):
    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))


class _Stopped(Exception):
    """What the stand-in for ``initialize_dask`` raises for a cluster, before any job would be submitted."""


@pytest.fixture
def dask_calls(monkeypatch):
    """Every call to ``initialize_dask``, by its keyword arguments; a SLURM cluster stops the step there."""
    from moseq2_pca.helpers import wrappers

    calls = []
    real = wrappers.initialize_dask

    def initialize_dask(**kwargs):
        calls.append(kwargs)
        if kwargs.get("cluster_type") == "slurm":
            raise _Stopped("a SLURM cluster would start here")
        return real(**kwargs)

    monkeypatch.setattr(wrappers, "initialize_dask", initialize_dask)
    return calls


def test_train_pca_and_scores_run_in_different_places(tmp_path, dask_calls):
    project = pca_project(tmp_path / "project")
    set_computing(project, "train-pca", cluster_type="slurm", partition="debug-x")

    trained = _run(["train-pca"], project.folder)

    assert trained.exit_code == 3, trained.output
    assert "_Stopped: a SLURM cluster would start here" in trained.stderr
    assert len(dask_calls) == 1
    assert {key: dask_calls[0][key] for key in ("cluster_type", "queue", "nworkers", "cores", "memory",
                                                "wall_time")} == {
        "cluster_type": "slurm", "queue": "debug-x", "nworkers": 8, "cores": 1, "memory": "40GB",
        "wall_time": "06:00:00"}

    set_computing(project, "train-pca", cluster_type="local")
    assert _run(["train-pca"], project.folder).exit_code == 0
    dask_calls.clear()
    scored = _run(["scores-and-changepoints"], project.folder)

    assert scored.exit_code == 0, scored.output
    assert [call["cluster_type"] for call in dask_calls] == ["local", "local"]
    assert [call["nworkers"] for call in dask_calls] == [1, 1]
    for name in ("pca_scores.h5", "changepoints.h5"):
        assert (Path(project.folder) / "_pca" / name).is_file()
    assert read_yaml(str(Path(project.folder) / "moseq2-project.yaml"))["pca"] == {
        "components": "_pca/pca.h5", "scores": "_pca/pca_scores.h5", "changepoints": "_pca/changepoints.h5"}


def test_each_computing_block_reaches_dask_as_before():
    from moseq2_pca.options import ScoresComputing, TrainPCAComputing, dask_settings

    # 1.5.0's notebook cell with its SLURM lines uncommented (nworkers 8, queue short, memory 40GB, cores 1), with
    # 1.5.0's command-line wall_time, 06:00:00
    assert dask_settings(TrainPCAComputing(cluster_type="slurm")) == {
        "cluster_type": "slurm", "queue": "short", "nworkers": 8, "cores": 1, "memory": "40GB",
        "wall_time": "06:00:00"}
    assert dask_settings(ScoresComputing(cluster_type="slurm", partition="long", nworkers=3, memory="8GB",
                                         wall_time="2:30:00")) == {
        "cluster_type": "slurm", "queue": "long", "nworkers": 3, "cores": 1, "memory": "8GB",
        "wall_time": "02:30:00"}
    assert dask_settings(ScoresComputing(cluster_type="slurm", wall_time="auto"))["wall_time"] == "06:00:00"
    # a local dask cluster: one worker per core, one thread each
    assert dask_settings(TrainPCAComputing(cores=3)) == {"cluster_type": "local", "nworkers": 3, "cores": 1,
                                                          "processes": 1}
    assert dask_settings(ScoresComputing())["nworkers"] == available_cores()


def test_moseq2_train_pca_asks_before_replacing_on_a_terminal_and_stops_without_one(tmp_path, monkeypatch):
    project = pca_project(tmp_path / "project")
    components = Path(project.folder) / "_pca" / "pca.h5"
    components.parent.mkdir()
    components.write_bytes(b"an earlier run's components")
    ran = []

    def train(extractions, output_file, opts, **kwargs):
        ran.append(output_file)
        return steps.TrainPCAResult(components_file=None)

    monkeypatch.setattr(steps, "train_pca", train)

    refused = _run(["train-pca"], project.folder)

    assert refused.exit_code == 1
    assert refused.stderr == (
        f"Error: {components} already exists, and `moseq2 train-pca` replaces it only when told to.\n"
        "To fix it: run it again with `--overwrite-pca-train true` to replace it, or move the file aside to keep "
        "it.\n")
    assert ran == []

    monkeypatch.setattr("moseq2_app.cli.on_a_terminal", lambda: True)
    kept = _run(["train-pca"], project.folder, input="n\n")

    assert kept.exit_code == 0, kept.output
    assert f"The file {components} already exists.\nWould you like to overwrite it?" in kept.stderr
    assert ran == []
    assert components.read_bytes() == b"an earlier run's components"

    replaced = _run(["train-pca"], project.folder, input="y\n")

    assert replaced.exit_code == 0, replaced.output
    assert ran == [str(components)]


@pytest.mark.parametrize("command, flag, output, step", [
    ("train-pca", "--overwrite-pca-train", "pca.h5", "train_pca"),
    ("scores-and-changepoints", "--overwrite-pca-apply", "pca_scores.h5", "apply_pca"),
], ids=["train-pca", "scores-and-changepoints"])
def test_the_overwrite_flag_replaces_for_one_run_and_is_not_saved(tmp_path, monkeypatch, command, flag, output,
                                                                    step):
    """``--overwrite-pca-*`` is a one-run switch: it replaces the output this once and is never written to
    config.yaml, so the next run without it stops and asks again (W21) rather than replacing silently."""
    from moseq2_common.options import setting_fields
    from moseq2_pca.options import ApplyPCAOptions, TrainPCAOptions

    project = pca_project(tmp_path / "project")
    folder = Path(project.folder) / "_pca"
    folder.mkdir()
    (folder / "pca.h5").write_bytes(b"an earlier run's components")
    (folder / output).write_bytes(b"an earlier run's output")
    ran = []

    def stand_in(*args, **kwargs):
        ran.append(step)
        return (steps.TrainPCAResult(components_file=None) if step == "train_pca"
                else steps.ApplyPCAResult(scores_file=None))

    monkeypatch.setattr(steps, step, stand_in)
    monkeypatch.setattr("moseq2_pca.project.check_trained_settings", lambda *args: None)
    monkeypatch.setattr(steps, "check_extractions", lambda *args: None)
    before = read_yaml(str(project.config_file))

    replaced = _run([command, flag, "true"], project.folder)

    assert replaced.exit_code == 0, replaced.output
    assert ran == [step]
    assert read_yaml(str(project.config_file)) == before

    again = _run([command], project.folder)

    assert again.exit_code == 1, again.output
    assert f"{folder / output} already exists" in again.stderr
    assert ran == [step]
    assert "overwrite_pca_train" not in setting_fields(TrainPCAOptions)
    assert "overwrite_pca_apply" not in setting_fields(ApplyPCAOptions)


def test_scores_in_a_project_never_trained_say_to_train_first(tmp_path):
    """``moseq2 scores-and-changepoints`` before Train PCA ever ran: the components file it looked for, that it
    does not exist, and that Train PCA writes it."""
    project = pca_project(tmp_path / "project")
    components = Path(project.folder) / "_pca" / "pca.h5"

    result = _run(["scores-and-changepoints"], project.folder)

    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.stderr
    message = " ".join(result.stderr.split())
    assert f"{components}" in message and "does not exist" in message, message
    assert "`moseq2 train-pca`" in message and "Train PCA step" in message, message
    assert not components.parent.exists() or list(components.parent.iterdir()) == []


def _trap_with_extractions(folder):
    files = [str(write_extraction(folder / "recordings" / where / "results.h5", uuid, where, start))
             for _, where, uuid, start in SESSIONS]
    trap = trap_project(folder, sessions={key: f"recordings/{where}" for key, where, *_ in SESSIONS},
                        exclude=[SESSIONS[0][0]])
    return trap, files


def test_standalone_train_pca_takes_a_list_and_writes_the_named_file(tmp_path):
    trap, files = _trap_with_extractions(tmp_path / "trap")
    listed = trap.folder / "extractions.txt"
    listed.write_text("# the extractions\n" + "\n".join(str(Path(f).relative_to(trap.folder)) for f in files[1:])
                      + "\n\n")

    result = _run(["standalone", "train-pca", files[0], "--files-from", listed, "--output-file", "out/components.h5",
                   "--cores", 1], trap.folder)

    assert result.exit_code == 0, result.output
    record = read_record(trap.folder / "out" / "components.h5")
    assert record["notes"]["extractions"] == files
    assert record["project"] is None
    assert trap.unchanged()
    assert not (trap.folder / "_pca").exists()


def test_standalone_scores_and_changepoints_writes_both_files(tmp_path):
    trap, files = _trap_with_extractions(tmp_path / "trap")
    assert _run(["standalone", "train-pca", *files, "--output-file", "out/components.h5", "--cores", 1],
                trap.folder).exit_code == 0

    result = _run(["standalone", "scores-and-changepoints", *files, "--pca-file", "out/components.h5",
                   "--scores-file", "out/scores.h5", "--changepoints-file", "out/changepoints.h5", "--cores", 1],
                  trap.folder)

    assert result.exit_code == 0, result.output
    for name in ("scores.h5", "changepoints.h5"):
        record = read_record(trap.folder / "out" / name)
        assert record["notes"]["extractions"] == files
        assert [item["path"] for item in record["inputs"] if item["path"].endswith("components.h5")] == [
            str(trap.folder / "out" / "components.h5")]
    assert trap.unchanged()


def test_the_apply_notebook_cell_uses_another_projects_components(tmp_path, monkeypatch):
    from moseq2_pca.project import scores_and_changepoints, train_pca

    trained = pca_project(tmp_path / "trained")
    monkeypatch.chdir(trained.folder)
    train_pca(trained)
    components = Path(trained.folder) / "_pca" / "pca.h5"
    new = pca_project(tmp_path / "new", SESSIONS[:2])
    monkeypatch.chdir(new.folder)

    result = scores_and_changepoints(new, components_file=str(components))

    assert result.scores_file == Path(new.folder) / "_pca" / "pca_scores.h5"
    assert result.changepoints_file == Path(new.folder) / "_pca" / "changepoints.h5"
    record = read_record(result.scores_file)
    assert str(components) in [item["path"] for item in record["inputs"]]
    assert [item["path"] for item in record["inputs"] if "uuid" in item] == extraction_files(new, SESSIONS[:2])
    assert not (Path(new.folder) / "_pca" / "pca.h5").exists()

    cells = json.loads((NOTEBOOKS / "[OPTIONAL]MoSeq2-Apply-Pre-Trained-Model-Notebook.ipynb").read_text())["cells"]
    code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    scores_cell = [cell for cell in code if "scores_and_changepoints" in cell]
    assert len(scores_cell) == 1
    assert "from moseq2_pca.project import scores_and_changepoints" in scores_cell[0]
    assert "scores_and_changepoints(project, components_file=component_file)" in scores_cell[0]
