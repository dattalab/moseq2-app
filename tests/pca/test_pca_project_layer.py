"""PCA's project layer gives each step its project's sessions, files and record.

``moseq2_pca.project`` resolves what a PCA step reads in a project: the
sessions ``moseq2-project.yaml`` lists, less ``exclude``, in the order they were
recorded, and the components the project recorded. It starts the run's record
with the project, so the record describes each input relative to the project
folder, names ``config.yaml`` and notes the sessions used and left out; it hands
both to the file layer and records what the step wrote in ``moseq2-project.yaml``.

An output that already exists with overwrite off is asked about first on a
terminal, before anything else is printed, and the answer goes back to the step
without changing its options, so the record holds the setting as it was
resolved.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import h5py
import pytest
from click.testing import CliRunner

import moseq2_pca.util as util
from pca_projects import record_extractions
from reporting import CollectingReporter

from moseq2_common.project import Project
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml, write_yaml
from moseq2_pca import project as project_steps

#: (session key, folder in aggregate_results/, uuid, start time). The folders sort opposite to the start times.
SESSIONS = (
    ("cohort/zebra/depth.avi", "a_recorded_last", "uuid-late", "2020-01-03T10:00:00.000000-05:00"),
    ("cohort/yak/depth.avi", "b_recorded_second", "uuid-middle", "2020-01-02T10:00:00.000000-05:00"),
    ("cohort/xerus/depth.avi", "c_recorded_first", "uuid-early", "2020-01-01T10:00:00.000000-05:00"),
)
ZEBRA, YAK, XERUS = (key for key, *_ in SESSIONS)
#: The sessions read, in recording order, with ``YAK`` under exclude in config.yaml.
READ = [XERUS, ZEBRA]
READ_FOLDERS = ["c_recorded_first", "a_recorded_last"]

EXCLUDE_LINE = f"Leaving out {YAK}, left out of the project (take it back with `moseq2 setup --include {YAK}`)."


def write_extraction(path: Path, uuid: str, name: str, start: str) -> None:
    from pca_projects import write_extraction as held_poses

    held_poses(path, uuid, name, start)


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A project of the three sessions, listed in folder-name order, with ``YAK`` under exclude in config.yaml;
    both PCA steps run on this computer with one dask worker."""
    from moseq2_extract.project import generate_config

    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    root = tmp_path / "project"
    root.mkdir()
    generate_config(str(root / "config.yaml"), overwrite=True)
    config = read_yaml(str(root / "config.yaml"))
    config["pca"]["dask_cache_path"] = str(tmp_path / "cache")
    for step in ("train-pca", "scores-and-changepoints"):
        config["computing"][step]["cores"] = 1
    config["exclude"] = [YAK]
    write_yaml(config, str(root / "config.yaml"))
    for key, folder, uuid, start in SESSIONS:
        write_extraction(root / "aggregate_results" / folder / "results.h5", uuid, key.split("/")[1], start)
    write_yaml({"sessions": {key: {"recording": key, "folder": f"aggregate_results/{folder}", "uuid": uuid}
                             for key, folder, uuid, _ in SESSIONS},
                "pca": {}, "models": {"fitted": [], "current": None, "analysis": {}}, "applied_models": []},
               str(root / "moseq2-project.yaml"))
    record_extractions(Project.at(root))
    return root


def train(root, reporter=None):
    return project_steps.train_pca(Project.at(root), reporter=reporter)


def recorded(root):
    return read_yaml(str(root / "moseq2-project.yaml"))["pca"]


def extractions(record):
    return [item for item in record["inputs"] if "uuid" in item]


# ------------------------------------------------------------------ in a project


def test_train_pca_in_a_project_reads_the_listed_sessions_and_records_the_components(root):
    reporter = CollectingReporter()

    result = train(root, reporter)

    assert result.components_file == root / "_pca" / "pca.h5"
    assert recorded(root) == {"components": "_pca/pca.h5"}
    record = read_record(root / "_pca" / "pca.h5")
    assert record["project"] == str(root.resolve())
    assert record["inputs"][0]["relative_path"] == "config.yaml"
    assert [item["relative_path"] for item in record["inputs"][1:]] == [
        f"aggregate_results/{folder}/results.h5" for folder in READ_FOLDERS]
    assert [item["uuid"] for item in extractions(record)] == ["uuid-early", "uuid-late"]
    assert record["notes"]["sessions"] == READ
    assert record["notes"]["exclude"] == [YAK]
    assert record["notes"]["computing"]["cores"] == 1
    assert reporter.statuses.count(EXCLUDE_LINE) == 1


def test_scores_and_changepoints_in_a_project_use_the_recorded_components(root):
    train(root)
    shutil.copy(root / "_pca" / "pca.h5", root / "_pca" / "trained.h5")
    write_yaml({**read_yaml(str(root / "moseq2-project.yaml")), "pca": {"components": "_pca/trained.h5"}},
               str(root / "moseq2-project.yaml"))

    result = project_steps.scores_and_changepoints(Project.at(root))

    assert result == project_steps.ScoresResult(scores_file=root / "_pca" / "pca_scores.h5",
                                                 changepoints_file=root / "_pca" / "changepoints.h5")
    assert recorded(root) == {"components": "_pca/trained.h5", "scores": "_pca/pca_scores.h5",
                              "changepoints": "_pca/changepoints.h5"}
    scores = read_record(root / "_pca" / "pca_scores.h5")
    assert [item["relative_path"] for item in scores["inputs"][:2]] == ["config.yaml", "_pca/trained.h5"]
    assert [item["relative_path"] for item in extractions(scores)] == [
        f"aggregate_results/{folder}/results.h5" for folder in READ_FOLDERS]
    assert scores["notes"]["sessions"] == READ
    changepoints = read_record(root / "_pca" / "changepoints.h5")
    assert [item["relative_path"] for item in changepoints["inputs"][:3]] == [
        "config.yaml", "_pca/trained.h5", "_pca/pca_scores.h5"]
    assert changepoints["notes"]["sessions"] == READ
    assert changepoints["notes"]["exclude"] == [YAK]


def test_reading_the_sessions_leaves_other_threads_output_alone(root, monkeypatch, capsys):
    """The lines reading the sessions gives become the step's status lines, and only those: something another
    thread prints meanwhile (a notebook cell run while the step works in the background) reaches that thread's
    own output."""
    import threading

    from moseq2_common import bookkeeping
    from moseq2_common.report import reporting

    read = bookkeeping.session_index

    def session_index(project, **kwargs):
        cell = threading.Thread(target=print, args=("another cell's output",))
        cell.start()
        cell.join()
        return read(project, **kwargs)

    monkeypatch.setattr(project_steps, "session_index", session_index)
    reporter = CollectingReporter()

    with reporting(reporter):
        sessions = project_steps._sessions(Project.at(root))

    assert [key for key, _ in sessions.pairs] == READ
    assert reporter.statuses == [EXCLUDE_LINE]
    assert "another cell's output" in capsys.readouterr().out


# ------------------------------------------------------------------ what a run says last


def test_each_step_says_last_what_it_made_and_what_runs_next(root, monkeypatch):
    """A run started on the command line or in a script names the command that runs next; one started in a
    notebook names the next cell."""
    from moseq2_common import records

    project = Project.at(root)
    trained, scored = CollectingReporter(), CollectingReporter()

    train(root, trained)
    project_steps.scores_and_changepoints(project, reporter=scored)

    results = project_steps.train_pca_results(project)
    share = round(100 * results["share_at_n"])
    components = project_steps.components_path(project)
    assert trained.statuses[-1].startswith("Trained PCA: ")
    assert f" capture {share}% of how the animal's shape changes from frame to frame" in trained.statuses[-1]
    assert trained.statuses[-1].endswith(f"Saved them as {components}. Next: `moseq2 scores-and-changepoints`.")
    median = project_steps.scores_results(project)["median"]
    assert scored.statuses[-1] == (
        f"Computed the scores and changepoints: the animal switches movement every {median:.2f} s at the median, "
        "the syllable length Fit model aims for. Saved them as "
        f"{project_steps.scores_path(project)} and {project_steps.changepoints_path(project)}. "
        "Next: `moseq2 fit-model`.")

    monkeypatch.setattr(records, "_invocation", lambda: ("notebook", None))
    assert project_steps.trained_line(project).endswith(
        f"Saved them as {components}. Next: Scores and changepoints (step 6), the cell below.")
    assert project_steps.scores_line(project).endswith("Next: Fit model (step 7), the cell below.")


def _hold_extract(root):
    """Hold Extract's lock in the project as a run started on the command line on another computer would; the time
    it started, as a message says it."""
    import json
    from datetime import datetime

    from moseq2_common.clock import time_of_day

    started = datetime.now().astimezone()
    lock = root / ".moseq2" / "extract.running"
    lock.parent.mkdir(exist_ok=True)
    lock.write_text(json.dumps({"pid": 1, "host": "another-computer", "started": started.isoformat(),
                                "where": "command line"}))
    return time_of_day(started.isoformat())


def test_an_extraction_unreadable_while_extract_runs_says_to_wait_for_extract(root):
    from moseq2_common.errors import ExpectedError

    (root / "aggregate_results" / "a_recorded_last" / "results.h5").write_bytes(b"half written")
    with pytest.raises(ExpectedError) as unreadable:
        train(root)
    assert "Extract is still running" not in unreadable.value.message

    when = _hold_extract(root)
    for start, button, command in ((train, "Train PCA", "train-pca"),
                                   (lambda root: project_steps.scores_and_changepoints(Project.at(root)),
                                    "Compute", "scores-and-changepoints")):
        with pytest.raises(ExpectedError) as waiting:
            start(root)
        title = "Train PCA" if command == "train-pca" else "Scores and changepoints"
        assert waiting.value.message == (f"{title} reads every included recording's extraction, and Extract is "
                                         f"still running (started {when} on the command line).")
        assert waiting.value.fix == f"wait for it to finish, then press {button} again."
        assert waiting.value.command_line_fix == f"wait for it to finish, then run `moseq2 {command}` again."


# ------------------------------------------------------------------ an output that already exists


@pytest.fixture
def wrapper(monkeypatch):
    """Stand in for train-pca's work: write an empty components file, recording the extractions read."""
    import moseq2_pca.steps as steps

    read = []

    def train_pca_wrapper(sessions, config, output_dir, output_file):
        from moseq2_pca.helpers.data import write_trained_settings
        from moseq2_pca.util import find_extractions

        read.append(find_extractions(sessions)[0])
        path = Path(output_dir) / f"{output_file}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            write_trained_settings(f, config)
        return {**config, "pca_file": str(path)}

    monkeypatch.setattr(steps, "train_pca_wrapper", train_pca_wrapper)
    return read


def train_pca_command_line(*args, cwd, input=None):
    """``moseq2 train-pca`` with ``args``, run from ``cwd`` on a terminal."""
    from moseq2_app.cli import cli

    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, ["train-pca", *[str(arg) for arg in args]], input=input,
                                  catch_exceptions=False)
    finally:
        os.chdir(before)


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.setattr("moseq2_app.cli.on_a_terminal", lambda: True)




def question(path: Path) -> str:
    return f"The file {path} already exists.\nWould you like to overwrite it? [y -> yes, n -> no]\n\n"


def test_answering_yes_replaces_and_records_the_options_as_resolved(root, wrapper, terminal):
    existing = root / "_pca" / "pca.h5"
    existing.parent.mkdir()
    existing.write_bytes(b"an earlier run's components")

    result = train_pca_command_line(cwd=root, input="y\n")

    assert result.exit_code == 0, result.output
    assert result.stderr.startswith(question(existing)), result.stderr
    assert result.stderr.count("already exists") == 1
    assert result.stderr.count(EXCLUDE_LINE) == 1
    assert existing.read_bytes() != b"an earlier run's components"
    record = read_record(existing)
    assert record["options"]["overwrite_pca_train"] is False
    assert record["notes"]["sessions"] == READ


def test_answering_no_keeps_the_existing_components(root, wrapper, terminal):
    existing = root / "_pca" / "pca.h5"
    existing.parent.mkdir()
    existing.write_bytes(b"an earlier run's components")
    bookkeeping = (root / "moseq2-project.yaml").read_bytes()
    config = (root / "config.yaml").read_bytes()

    result = train_pca_command_line("--rank", 12, cwd=root, input="n\n")

    assert result.exit_code == 0, result.output
    assert result.stderr == question(existing)
    assert (root / "config.yaml").read_bytes() == config
    assert existing.read_bytes() == b"an earlier run's components"
    assert (root / "moseq2-project.yaml").read_bytes() == bookkeeping
    assert wrapper == []
