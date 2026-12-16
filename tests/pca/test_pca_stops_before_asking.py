"""A PCA step that cannot go ahead stops before it asks whether to overwrite.

In a project, Train PCA and Scores and changepoints decide whether to write over
an output that already exists (with ``overwrite_pca_*`` off) before they print
anything: the command line asks on a terminal, the notebook's button is the
answer. The stops that print nothing come before that question, in the notebook
and on the command line alike: a project whose ``moseq2-project.yaml`` lists no
sessions yet or cannot be read, and components that cannot be read. The person
is not asked a question the step cannot act on, and answering "n" cannot hide
the problem. The project's components trained with another value of a setting
the ``pca`` section of ``config.yaml`` sets are not a stop: Train PCA is out of
date, and Scores and changepoints asks whether to go ahead with the PCA as
trained (decision 9), before it asks whether to overwrite.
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
    """``root`` with two sessions listed and components trained with config.yaml's settings, with the record of
    that run, recorded in ``moseq2-project.yaml``; config.yaml's ``use_fft``, the setting the components carry, then
    switched on."""
    from moseq2_common.options import setting_fields
    from moseq2_common.records import start_record, write_record
    from moseq2_pca.options import TrainPCAOptions

    rng = np.random.default_rng(0)
    extractions = []
    for key, folder, uuid, start in SESSIONS:
        path = root / "aggregate_results" / folder
        path.mkdir(parents=True)
        with h5py.File(path / "results.h5", "w") as f:
            f["frames"] = rng.integers(0, 60, (20, 80, 80)).astype("uint8")
            f["timestamps"] = np.arange(20) * 33.3
            f["metadata/uuid"] = uuid
            f["metadata/acquisition/SessionName"] = key.split("/")[1]
            f["metadata/acquisition/StartTime"] = start
        extractions.append(path / "results.h5")
    write_yaml({"sessions": {key: {"recording": key, "folder": f"aggregate_results/{folder}", "uuid": uuid}
                             for key, folder, uuid, _ in SESSIONS},
                "pca": {"components": "_pca/pca.h5"}},
               str(root / "moseq2-project.yaml"))
    config = read_yaml(str(root / "config.yaml"))
    components = root / "_pca" / "pca.h5"
    components.unlink()
    with h5py.File(components, "w") as f:
        f["components"] = np.zeros((10, 6400))
        write_trained_settings(f, {key: config["pca"][key] for key in TRAINED_SETTINGS})
    fields = setting_fields(TrainPCAOptions)
    opts = TrainPCAOptions.resolve(config={key: value for key, value in config["pca"].items() if key in fields})
    write_record(components, start_record("train-pca", opts, extractions, project=Project.at(root)).finish(
        {"files": [str(components)]}))
    assert config["pca"]["use_fft"] is False
    config["pca"]["use_fft"] = True
    write_yaml(config, str(root / "config.yaml"))
    return root


#: Why Train PCA is out of date in ``trained``, as the question names it.
TRAINED_AGAIN = "Train PCA's settings changed since the PCA was trained: `pca.use_fft` false → true"


def test_the_notebook_asks_about_changed_trained_settings_before_whether_to_overwrite(trained, monkeypatch,
                                                                                       capsys):
    components = (trained / "_pca" / "pca.h5").read_bytes()
    monkeypatch.setattr("builtins.input", asked)
    capsys.readouterr()

    widget = pressed(trained, "scores-and-changepoints")

    assert widget.run["state"] == "idle"
    assert widget.status["question"]["title"].startswith("Train PCA is out of date: ")
    assert TRAINED_AGAIN in widget.status["question"]["title"]
    assert capsys.readouterr().out == ""
    assert (trained / "_pca" / "pca_scores.h5").read_bytes() == EARLIER
    assert (trained / "_pca" / "pca.h5").read_bytes() == components


def test_the_command_line_says_to_go_ahead_or_train_again_on_changed_trained_settings(trained):
    result = command_line(trained, "scores-and-changepoints")

    assert result.exit_code == 1, result.output
    assert result.stderr.startswith("Error: Train PCA is out of date: "), result.stderr
    assert TRAINED_AGAIN in result.stderr
    assert "`--even-if-out-of-date`" in result.stderr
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
