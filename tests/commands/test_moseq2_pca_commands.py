"""``moseq2 train-pca`` and ``moseq2 scores-and-changepoints`` in a project, and their ``standalone`` forms.

Each step's ``computing`` block in ``config.yaml`` says where it runs, so Train
PCA can run on a cluster while Scores and changepoints runs on this computer. On
this computer the block's cores are dask's workers; on a cluster the step is one
job, which the command submits and says how to follow, ``--wait`` follows to its
end and ``--stop`` cancels. A step that would replace an output asks on a
terminal, and without one stops saying how to answer (W21). ``moseq2
standalone`` runs the file layer on this computer, on the extractions named, on
the command line or in a list, and writes the files named. The project layer's
``scores_and_changepoints`` computes a project's scores with another project's
components (R25).

The cluster tests run against the stand-ins in ``tests/fake_slurm``
(``slurm_fakes``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

import moseq2_pca.util as util
from layers import trap_project
from pca_projects import SESSIONS, extraction_files, pca_project, set_computing, write_extraction
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

from moseq2_app.cli import cli
from moseq2_common.computing import available_cores
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml
from moseq2_pca import steps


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


@pytest.fixture
def dask_calls(monkeypatch):
    """Every call to ``initialize_dask`` in this process, by its keyword arguments."""
    from moseq2_pca.helpers import wrappers

    calls = []
    real = wrappers.initialize_dask

    def initialize_dask(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(wrappers, "initialize_dask", initialize_dask)
    return calls


#: What ``moseq2 train-pca`` says after submitting Train PCA as job 1001 (``submitted_line``).
SUBMITTED = ("Submitted Train PCA as job 1001. Run `moseq2 show-status` to see where it stands, "
             "`moseq2 train-pca --wait` to follow it, or `moseq2 train-pca --stop` to cancel it.")


def test_train_pca_and_scores_run_in_different_places(tmp_path, dask_calls, fake_slurm):
    """Train PCA set to the cluster is submitted as one job, and starts no dask here; Scores and changepoints, on
    this computer, runs here with its one core as dask's one worker."""
    project = pca_project(tmp_path / "project")
    assert _run(["train-pca"], project.folder).exit_code == 0
    set_computing(project, "train-pca", cluster_type="slurm", partition="debug-x")
    fake_slurm.hold()
    dask_calls.clear()

    trained = _run(["train-pca", "--overwrite-pca-train", "true"], project.folder)

    assert trained.exit_code == 0, trained.output
    assert SUBMITTED in " ".join(trained.stderr.split())
    assert dask_calls == []
    sbatch, = fake_slurm.calls("sbatch")
    assert [sbatch[sbatch.index(flag) + 1] for flag in ("-c", "-p", "-t")] == ["8", "debug-x", "6:00:00"]
    assert "--mem=64GB" in sbatch

    scored = _run(["scores-and-changepoints", "--even-if-out-of-date"], project.folder)

    assert scored.exit_code == 0, scored.output
    assert [call["cluster_type"] for call in dask_calls] == ["local", "local"]
    assert [call["nworkers"] for call in dask_calls] == [1, 1]
    for name in ("pca_scores.h5", "changepoints.h5"):
        assert (Path(project.folder) / "_pca" / name).is_file()
    assert read_yaml(str(Path(project.folder) / "moseq2-project.yaml"))["pca"] == {
        "components": "_pca/pca.h5", "scores": "_pca/pca_scores.h5", "changepoints": "_pca/changepoints.h5"}


def test_dask_runs_on_the_computer_the_step_runs_on():
    """A dask cluster on this computer, or on a cluster job's node: one worker per core it may use, one thread
    each; a cluster job's own cores when the block names none."""
    from moseq2_pca.options import ScoresComputing, TrainPCAComputing, dask_settings

    assert dask_settings(TrainPCAComputing(cores=3)) == {"cluster_type": "local", "nworkers": 3, "cores": 1}
    assert dask_settings(ScoresComputing(cluster_type="slurm", partition="long", memory="8GB")) == {
        "cluster_type": "local", "nworkers": available_cores(), "cores": 1}


def test_wait_follows_the_job_to_its_end(tmp_path, fake_slurm):
    project = pca_project(tmp_path / "project")
    set_computing(project, "train-pca", cluster_type="slurm")

    result = _run(["train-pca", "--wait"], project.folder)

    assert result.exit_code == 0, result.output
    said = " ".join(result.stderr.split())
    assert "Submitted Train PCA as job 1001." in said
    assert "`moseq2 train-pca --wait` to follow it" not in said
    assert "Training as job 1001." in said and "Train PCA finished." in said
    assert (Path(project.folder) / "_pca" / "pca.h5").is_file()


def test_run_again_while_queued_says_where_the_job_stands_and_stop_cancels_it(tmp_path, fake_slurm):
    project = pca_project(tmp_path / "project")
    set_computing(project, "scores-and-changepoints", cluster_type="slurm")
    assert _run(["train-pca"], project.folder).exit_code == 0
    fake_slurm.hold()
    assert _run(["scores-and-changepoints"], project.folder).exit_code == 0

    again = _run(["scores-and-changepoints"], project.folder)

    assert again.exit_code == 1, again.output
    said = " ".join(again.stderr.split())
    assert "Scores and changepoints is already running in this project: it is waiting in the cluster's queue as " \
           "job 1001, submitted at" in said
    assert "wait for it (`moseq2 scores-and-changepoints --wait`), or stop it (`moseq2 scores-and-changepoints " \
           "--stop`, or Stop in the notebook's Scores and changepoints step)." in said

    stopped = _run(["scores-and-changepoints", "--stop"], project.folder)

    assert stopped.exit_code == 0, stopped.output
    assert "Scores and changepoints was stopped at 0%; whatever it hadn't finished stays as it was." in \
        " ".join(stopped.stderr.split())
    assert fake_slurm.calls("scancel") == [["1001"]]

    nothing = _run(["scores-and-changepoints", "--stop"], project.folder)

    assert nothing.exit_code == 0, nothing.output
    assert "Scores and changepoints has no job queued or running in this project." in nothing.stderr


def test_standalone_forms_run_on_this_computer(tmp_path):
    """The standalone forms take this computer's cores (``--cores``) and none of a cluster job's settings."""
    trap, files = _trap_with_extractions(tmp_path / "trap")

    for command in ("train-pca", "scores-and-changepoints"):
        assert "--cores" in _run(["standalone", command, "--help"], trap.folder).output
        for flag, value in (("--cluster-type", "slurm"), ("--partition", "short"), ("--memory", "16GB"),
                            ("--wall-time", "1:00:00")):
            result = _run(["standalone", command, *files, flag, value], trap.folder)

            assert result.exit_code == 2, result.output
            assert f"No such option '{flag}'" in result.stderr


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


def test_scores_and_changepoints_uses_another_projects_components(tmp_path, monkeypatch):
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
