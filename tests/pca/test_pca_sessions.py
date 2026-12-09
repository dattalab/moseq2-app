"""Which sessions the PCA steps read, and in what order.

In a project, Train PCA and Scores and changepoints (``moseq2 train-pca`` and
``moseq2 scores-and-changepoints``, and the notebook's steps) take their
sessions from ``moseq2-project.yaml`` through
``moseq2_common.bookkeeping.session_index``, the list the model and analysis
steps use: the sessions ``config.yaml``'s ``exclude`` lists are left out, and
the rest are listed in the order they were recorded (``StartTime``), then by
name. Outside a project, ``moseq2 standalone`` reads the files named, in the
order named.

The order matters beyond tidiness: the changepoints draw one random projection
per session from numpy's global generator, in listing order, so a listing by
folder name would tie the changepoints to what the folders are called.
"""

from __future__ import annotations

import os

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

import moseq2_pca.util as util
from pca_projects import record_extractions

from moseq2_common.project import Project
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml, write_yaml

#: (session key, folder in aggregate_results/, uuid, start time). The folders sort opposite to the start times.
SESSIONS = (
    ("cohort/zebra/depth.avi", "a_recorded_last", "uuid-late", "2020-01-03T10:00:00.000000-05:00"),
    ("cohort/yak/depth.avi", "b_recorded_second", "uuid-middle", "2020-01-02T10:00:00.000000-05:00"),
    ("cohort/xerus/depth.avi", "c_recorded_first", "uuid-early", "2020-01-01T10:00:00.000000-05:00"),
)
IN_RECORDING_ORDER = ["uuid-early", "uuid-middle", "uuid-late"]


def write_sessions(root):
    """The three sessions' extraction files under ``root``: small random frames, 30 Hz timestamps."""
    rng = np.random.default_rng(0)
    for key, folder, uuid, start in SESSIONS:
        path = root / folder
        path.mkdir(parents=True)
        with h5py.File(path / "results.h5", "w") as f:
            f["frames"] = rng.integers(0, 60, (200, 80, 80)).astype("uint8")
            f["timestamps"] = np.arange(200) * 33.3
            f["metadata/uuid"] = uuid
            f["metadata/acquisition/SessionName"] = key.split("/")[1]
            f["metadata/acquisition/StartTime"] = start


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project of the three sessions, listed in its bookkeeping file in folder-name order."""
    from moseq2_extract.project import generate_config

    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    root = tmp_path / "project"
    root.mkdir()
    generate_config(str(root / "config.yaml"), "k2", overwrite=True)
    config = read_yaml(str(root / "config.yaml"))
    config["pca"].update({"dask_cache_path": str(tmp_path / "cache"), "gaussfilter_space": (1.5, 1),
                          "medfilter_space": [0], "medfilter_time": [0]})
    for step in ("train-pca", "scores-and-changepoints"):
        config["computing"][step]["cores"] = 1
    write_yaml(config, str(root / "config.yaml"))
    write_sessions(root / "aggregate_results")
    write_yaml({"sessions": {key: {"recording": key, "folder": f"aggregate_results/{folder}", "uuid": uuid}
                             for key, folder, uuid, _ in SESSIONS}},
               str(root / "moseq2-project.yaml"))
    record_extractions(Project.at(root))
    return root


def exclude(project, keys):
    config = read_yaml(str(project / "config.yaml"))
    config["exclude"] = list(keys)
    write_yaml(config, str(project / "config.yaml"))


def trained_on(pca_dir):
    """The uuids of the sessions training read, in the order it read them."""
    uuids = {f"{folder}/results.h5": uuid for _, folder, uuid, _ in SESSIONS}
    inputs = [item["path"] for item in read_record(pca_dir / "pca.h5")["inputs"] if "uuid" in item]
    return [next(uuid for tail, uuid in uuids.items() if path.endswith(tail)) for path in inputs]


def keys_in(h5_file, group):
    with h5py.File(h5_file, "r") as f:
        return sorted(f[group].keys())


def _in(folder, work):
    before = os.getcwd()
    os.chdir(folder)
    try:
        return work()
    finally:
        os.chdir(before)


def run_notebook(project):
    """The notebook's two PCA steps, each GUI's button pressed; the status lines they reported."""
    from moseq2_app.notebook import scores_and_changepoints, train_pca

    lines = []
    for step in (train_pca, scores_and_changepoints):
        widget = _in(project, step)
        widget.start(dict(widget.saved))
        run = widget.wait(300)
        assert run["state"] == "finished", widget.problem
        lines += [line["text"] for line in widget.lines if line["kind"] == "status"]
    return "\n".join(lines)


def run_command_line(project):
    """The two PCA commands, in the project; what they printed."""
    from moseq2_app.cli import cli

    output = ""
    for command in ("train-pca", "scores-and-changepoints"):
        result = _in(project, lambda: CliRunner().invoke(cli, [command], catch_exceptions=False))
        assert result.exit_code == 0, result.output
        output += result.stderr
    return output


@pytest.mark.parametrize("run", [run_notebook, run_command_line], ids=["notebook", "cli"])
def test_an_excluded_session_is_left_out_of_pca(project, run):
    exclude(project, ["cohort/yak/depth.avi"])

    output = run(project)

    kept = ["uuid-early", "uuid-late"]
    assert trained_on(project / "_pca") == kept
    assert keys_in(project / "_pca" / "pca_scores.h5", "scores") == kept
    assert keys_in(project / "_pca" / "changepoints.h5", "cps") == kept
    # named once by each of the two steps
    assert output.count("Leaving out the 1 sessions unticked in Setup's recording list: cohort/yak/depth.avi.") == 2


@pytest.mark.parametrize("run", [run_notebook, run_command_line], ids=["notebook", "cli"])
def test_a_project_s_sessions_are_read_in_recording_order(project, run):
    run(project)

    assert trained_on(project / "_pca") == IN_RECORDING_ORDER


def test_a_project_with_every_session_excluded_stops_pca(project):
    from moseq2_common.bookkeeping import BookkeepingError
    from moseq2_common.project import Project
    from moseq2_pca.project import train_pca

    exclude(project, [key for key, *_ in SESSIONS])

    with pytest.raises(BookkeepingError) as error:
        train_pca(Project.at(project))
    assert str(error.value) == (
        f"Every session in {project / 'moseq2-project.yaml'} is listed under exclude in {project / 'config.yaml'}, "
        "so there is nothing for PCA to read. Include at least one recording again in Setup's recording list (or "
        "with `moseq2 setup --include`).")
    assert not (project / "_pca" / "pca.h5").exists()
