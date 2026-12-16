"""A step's inputs or settings that are not usable print as a message on the command line, not a traceback.

Every check at the top of a step raises one kind of error
(``moseq2_common.records.StepInputError``): a missing or unreadable input
(``InputError``), a bookkeeping file that lists no sessions or cannot be read
(``BookkeepingError``), PCA components trained with other settings than
``config.yaml``'s (``TrainedSettingsError``), a recording with no frame
timestamps (``TimestampsError``), and an extraction whose frames and timestamps
disagree in number. A command (``ProjectCommand``) prints
its message and exits 1, so the person reads what to do instead of the last line
of a Python traceback.
"""

from __future__ import annotations

import click
import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_common.options import ProjectCommand
from moseq2_common.yaml import write_yaml


def empty_project(root):
    """A project whose bookkeeping file lists no sessions yet."""
    from moseq2_extract.project import generate_config

    if (root / "config.yaml").exists():
        return root
    root.mkdir()
    generate_config(str(root / "config.yaml"), "k2", overwrite=True)
    write_yaml({"sessions": {}}, str(root / "moseq2-project.yaml"))
    return root


def no_sessions(tmp_path):
    from moseq2_common.bookkeeping import sessions_folder
    from moseq2_common.project import Project

    sessions_folder(Project.at(empty_project(tmp_path / "project")))


def untrained_components(tmp_path):
    from moseq2_pca.helpers.data import read_trained_settings

    with h5py.File(tmp_path / "pca.h5", "w") as f:
        f["components"] = np.zeros((10, 6400))
    read_trained_settings(str(tmp_path / "pca.h5"))


def recording_without_timestamps(tmp_path):
    from moseq2_extract.depth.reader import open_recording
    from moseq2_extract.depth.timestamps import find

    from extract_projects import walking_recording

    find(open_recording(walking_recording(tmp_path / "session", "avi", 5, timestamps=False)))


def frames_without_timestamps(tmp_path):
    from moseq2_pca.util import check_frame_counts

    with h5py.File(tmp_path / "results.h5", "w") as f:
        f["frames"] = np.zeros((20, 8, 8), dtype="uint8")
        f["timestamps"] = np.arange(19, dtype="float64")
    check_frame_counts([str(tmp_path / "results.h5")])


@pytest.mark.parametrize("check", [no_sessions, untrained_components, recording_without_timestamps,
                                   frames_without_timestamps])
def test_an_unusable_input_prints_as_a_message(tmp_path, monkeypatch, check):
    from moseq2_common.records import StepInputError

    with pytest.raises(StepInputError) as raised:
        check(tmp_path)
    message = str(raised.value)

    @click.command(cls=ProjectCommand)
    def step():
        check(tmp_path)

    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(step, [])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), result.exception
    assert result.output == f"Error: {message}\n"


def test_train_pca_in_a_project_with_no_sessions_says_what_to_do(tmp_path, monkeypatch):
    """The reviewer's case: ``train-pca`` before any session is listed printed a 26-line traceback."""
    from moseq2_app.cli import cli

    root = empty_project(tmp_path / "project")
    monkeypatch.chdir(root)
    result = CliRunner().invoke(cli, ["train-pca"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), result.exception
    assert result.stderr.startswith("Error: ")
    assert "lists no sessions yet. Extract the recordings first: run `moseq2 extract` in" in result.stderr
