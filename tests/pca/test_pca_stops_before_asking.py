"""A PCA step that cannot go ahead stops before it asks whether to overwrite.

In a project, Train PCA and Scores and changepoints decide whether to write over
an output that already exists (with ``overwrite_pca_*`` off) before they print
anything: the command line asks on a terminal, the notebook's button is the
answer. The stops that print nothing come before that question, in the notebook
and on the command line alike: a project whose ``moseq2-project.yaml`` lists no
sessions yet or cannot be read; and, for the scores, components trained with
another value of a setting the ``pca`` section of ``config.yaml`` sets. The
person is not asked a question the step cannot act on, and answering "n" cannot
hide the problem.
"""

from __future__ import annotations

import os

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_common.bookkeeping import BookkeepingError, sessions_folder
from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_yaml
from moseq2_pca.helpers.data import TRAINED_SETTINGS, write_trained_settings

#: What the PCA steps write into the project's ``_pca/``.
OUTPUTS = ("pca.h5", "pca_scores.h5", "changepoints.h5")
#: Each step's command, and its notebook function.
NOTEBOOK = {"train-pca": "train_pca", "scores-and-changepoints": "scores_and_changepoints"}

EARLIER = b"an earlier run's output"

#: (session key, folder in aggregate_results/, uuid, start time)
SESSIONS = (
    ("cohort/a/depth.avi", "cohort_a", "uuid-a", "2020-01-01T10:00:00.000000-05:00"),
    ("cohort/b/depth.avi", "cohort_b", "uuid-b", "2020-01-02T10:00:00.000000-05:00"),
)


def asked(*prompt):
    raise AssertionError("the step asked whether to overwrite an output")


@pytest.fixture
def root(tmp_path):
    """A project folder with its config.yaml and an earlier run's output of every PCA step in ``_pca/``."""
    from moseq2_extract.project import generate_config

    root = tmp_path / "project"
    root.mkdir()
    generate_config(str(root / "config.yaml"), "k2", overwrite=True)
    (root / "_pca").mkdir()
    for name in OUTPUTS:
        (root / "_pca" / name).write_bytes(EARLIER)
    return root


def outputs(root):
    return {name: (root / "_pca" / name).read_bytes() for name in OUTPUTS}


def _in(folder, work):
    before = os.getcwd()
    os.chdir(folder)
    try:
        return work()
    finally:
        os.chdir(before)


def pressed(root, step):
    """The step's GUI opened in ``root`` and its button pressed; the GUI, once its run ended."""
    import moseq2_app.notebook as notebook

    widget = _in(root, getattr(notebook, NOTEBOOK[step]))
    widget.start(dict(widget.saved))
    widget.wait(60)
    return widget


def command_line(root, *args, input=None):
    from moseq2_app.cli import cli

    return _in(root, lambda: CliRunner().invoke(cli, [str(arg) for arg in args], input=input))


# ------------------------------------------------------------------ a project that lists no sessions


def lists_no_sessions(root):
    write_yaml({"sessions": {}}, str(root / "moseq2-project.yaml"))


def cannot_be_read(root):
    (root / "moseq2-project.yaml").write_text("- not the sessions\n- and outputs\n")


def sessions_stop(root) -> str:
    """The message of the project's stop on its sessions, as ``moseq2_common.bookkeeping`` words it."""
    with pytest.raises(BookkeepingError) as raised:
        sessions_folder(Project.at(root))
    return str(raised.value)


@pytest.mark.parametrize("bookkeeping", [lists_no_sessions, cannot_be_read])
@pytest.mark.parametrize("step", list(NOTEBOOK))
def test_the_notebook_stops_on_the_sessions_before_asking(root, monkeypatch, capsys, step, bookkeeping):
    bookkeeping(root)
    expected = sessions_stop(root)
    monkeypatch.setattr("builtins.input", asked)
    capsys.readouterr()

    widget = pressed(root, step)

    assert widget.run["state"] == "failed"
    assert widget.problem["kind"] == "expected"
    assert widget.problem["title"] == expected
    assert capsys.readouterr().out == ""
    assert outputs(root) == {name: EARLIER for name in OUTPUTS}


@pytest.mark.parametrize("bookkeeping", [lists_no_sessions, cannot_be_read])
@pytest.mark.parametrize("step", list(NOTEBOOK))
def test_the_command_line_stops_on_the_sessions_as_before(root, step, bookkeeping):
    bookkeeping(root)
    expected = sessions_stop(root)

    result = command_line(root, step)

    assert result.exit_code == 1, result.output
    assert result.stderr == f"Error: {expected}\n"
    assert outputs(root) == {name: EARLIER for name in OUTPUTS}


# ------------------------------------------------------------------ components trained with other settings


@pytest.fixture
def trained(root):
    """``root`` with two sessions listed and components trained with config.yaml's settings, recorded in
    ``moseq2-project.yaml``; config.yaml's ``max_height`` then set to another value."""
    rng = np.random.default_rng(0)
    for key, folder, uuid, start in SESSIONS:
        path = root / "aggregate_results" / folder
        path.mkdir(parents=True)
        with h5py.File(path / "results.h5", "w") as f:
            f["frames"] = rng.integers(0, 60, (20, 80, 80)).astype("uint8")
            f["timestamps"] = np.arange(20) * 33.3
            f["metadata/uuid"] = uuid
            f["metadata/acquisition/SessionName"] = key.split("/")[1]
            f["metadata/acquisition/StartTime"] = start
    write_yaml({"sessions": {key: {"recording": key, "folder": f"aggregate_results/{folder}", "uuid": uuid}
                             for key, folder, uuid, _ in SESSIONS},
                "pca": {"components": "_pca/pca.h5"}},
               str(root / "moseq2-project.yaml"))
    config = read_yaml(str(root / "config.yaml"))
    (root / "_pca" / "pca.h5").unlink()
    with h5py.File(root / "_pca" / "pca.h5", "w") as f:
        f["components"] = np.zeros((10, 6400))
        write_trained_settings(f, {key: config["pca"][key] for key in TRAINED_SETTINGS})
    assert config["pca"]["max_height"] == 120
    config["pca"]["max_height"] = 100
    write_yaml(config, str(root / "config.yaml"))
    return root


def trained_settings_stop(root) -> str:
    return (f"The PCA components in {root / '_pca' / 'pca.h5'} were trained with max_height 120, but the pca "
            f"section of {root / 'config.yaml'} sets 100. Scores and changepoints must use the trained value: set "
            f"max_height back to 120 in {root / 'config.yaml'}, or train PCA again with these settings.")


def test_the_notebook_stops_on_changed_trained_settings_before_asking(trained, monkeypatch, capsys):
    components = (trained / "_pca" / "pca.h5").read_bytes()
    monkeypatch.setattr("builtins.input", asked)
    capsys.readouterr()

    widget = pressed(trained, "scores-and-changepoints")

    assert widget.run["state"] == "failed"
    assert widget.problem["title"] == trained_settings_stop(trained)
    assert capsys.readouterr().out == ""
    assert (trained / "_pca" / "pca_scores.h5").read_bytes() == EARLIER
    assert (trained / "_pca" / "pca.h5").read_bytes() == components


def test_the_command_line_stops_on_changed_trained_settings_before_asking(trained, monkeypatch):
    monkeypatch.setattr("moseq2_app.commands.pca.on_a_terminal", lambda: True)

    result = command_line(trained, "scores-and-changepoints", input="y\n")

    assert result.exit_code == 1, result.output
    assert result.stderr == f"Error: {trained_settings_stop(trained)}\n"
    assert (trained / "_pca" / "pca_scores.h5").read_bytes() == EARLIER


def test_components_that_cannot_be_read_get_the_input_check_message(trained):
    """The trained-settings check reads the components only once they can be opened; a file that cannot be
    is named by the input check, with what to do about it."""
    (trained / "_pca" / "pca.h5").write_bytes(b"not an HDF5 file")
    (trained / "_pca" / "pca_scores.h5").unlink()

    result = command_line(trained, "scores-and-changepoints")

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), result.exception
    assert result.stderr.startswith(f"Error: apply-pca needs {trained / '_pca' / 'pca.h5'}, which could not be read")
    assert result.stderr.rstrip().endswith("Train PCA again (`moseq2 train-pca`, or the notebook's Train PCA step).")
    assert not (trained / "_pca" / "pca_scores.h5").exists()
