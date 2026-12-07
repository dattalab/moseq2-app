"""A command with nothing to work on stops before any work, saying what it looked for and the ways out.

Run in a folder that is not a project, a step that reads a project's sessions
or extractions finds nothing. It stops before it writes anything (no empty
``_pca/``, no bookkeeping file), with a message naming what it looked for and
where, and the ways out: run it from the project folder, or name the project's
settings (``--config-file``), or pass the input on the command line.

A required argument left out gets the same treatment: instead of click's bare
"Missing argument", the message says what the argument is and where it usually
is in a project.
"""

from __future__ import annotations

import h5py
import pytest
from click.testing import CliRunner


@pytest.fixture
def empty(tmp_path, monkeypatch):
    """An empty folder outside any project, as the working folder."""
    folder = tmp_path / "empty"
    folder.mkdir()
    monkeypatch.chdir(folder)
    return folder


def written(folder):
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*"))


def run(program, args):
    """``args`` given to ``moseq2_<program>``'s command; ``app`` is the ``moseq2`` command."""
    import importlib

    cli = importlib.import_module(f"moseq2_{program}.cli").cli
    return CliRunner().invoke(cli, args)


def stops(result):
    """The command stopped with a message (click's exit codes 1 and 2), not a traceback."""
    assert result.exit_code in (1, 2), result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Traceback" not in result.output
    assert "Missing argument" not in result.output
    return " ".join(result.output.split())


def check(empty, program, args, expected):
    message = stops(run(program, args))
    for text in expected:
        assert text.format(folder=empty) in message, (text, message)
    assert written(empty) == []


# ---------------------------------------------------------------- moseq2

MOSEQ2 = [
    (["extract"], ["`moseq2 extract` runs in a project folder", "{folder} has no config.yaml", "moseq2 setup"]),
    (["standalone", "extract"], ["Name at least one recording", "--files-from"]),
    (["find-roi"], ["RECORDING", "depth recording", "session_1/depth.avi"]),
    (["standalone", "find-roi"], ["Name at least one recording", "--files-from"]),
    (["standalone", "convert-raw-to-avi"], ["INPUT_FILE", "depth.dat"]),
    (["standalone", "copy-slice"], ["INPUT_FILE", "depth recording"]),
    (["standalone", "generate-config"], ["OUTPUT", "settings file", "config.yaml's shape"]),
    (["standalone", "download-flip-classifier"], ["OUTPUT_DIR", "head/tail classifier"]),
    (["print-record"], ["OUTPUT", "aggregate_results", "session key"]),
    (["train-pca"], ["`moseq2 train-pca` runs in a project folder", "{folder} has no config.yaml", "moseq2 setup"]),
    (["scores-and-changepoints"], ["`moseq2 scores-and-changepoints` runs in a project folder",
                                   "{folder} has no config.yaml", "moseq2 setup"]),
    (["standalone", "train-pca"], ["Name at least one extraction", "--files-from"]),
    (["standalone", "scores-and-changepoints"], ["--pca-file"]),
    (["standalone", "clip-scores"], ["SCORES_FILE", "_pca/pca_scores.h5"]),
    (["fit-model"], ["`moseq2 fit-model` runs in a project folder", "{folder} has no config.yaml", "moseq2 setup"]),
    (["standalone", "fit-model"], ["SCORES", "PC scores", "_pca/pca_scores.h5"]),
    (["standalone", "apply-model"], ["MODEL", "models/model.p"]),
    (["standalone", "count-frames"], ["SCORES", "PC scores", "_pca/pca_scores.h5"]),
    (["analyze"], ["`moseq2 analyze` runs in a project folder", "{folder} has no config.yaml", "moseq2 setup"]),
]


@pytest.mark.parametrize("args, expected", MOSEQ2, ids=[" ".join(a) for a, _ in MOSEQ2])
def test_moseq2_commands_with_nothing_to_work_on_say_where_they_looked(empty, args, expected):
    check(empty, "app", args, expected)


def test_standalone_scores_without_components_say_which_option_takes_them(empty):
    import numpy as np

    with h5py.File(empty / "results.h5", "w") as f:
        f["frames"] = np.zeros((10, 80, 80), dtype="uint8")
        f["timestamps"] = np.arange(10) * 33.3
        f["metadata/uuid"] = "uuid-1"

    message = stops(run("app", ["standalone", "scores-and-changepoints", str(empty / "results.h5")]))

    assert "Missing option" not in message
    assert "--pca-file" in message, message
    assert "`moseq2 standalone train-pca`" in message and "pca.h5" in message, message
    assert "_pca/pca.h5" in message and "`moseq2 train-pca`" in message, message
    assert written(empty) == ["results.h5"]


def test_standalone_apply_model_given_a_model_says_what_scores_it_needs(empty):
    (empty / "model.p").write_bytes(b"0")

    message = stops(run("app", ["standalone", "apply-model", str(empty / "model.p")]))

    for text in ("SCORES", "PC scores", "_pca/pca_scores.h5"):
        assert text in message, (text, message)
    assert written(empty) == ["model.p"]


# ---------------------------------------------------------------- in a project that holds nothing yet


@pytest.fixture
def new_project(empty):
    """A project with its config.yaml and nothing else, as the working folder."""
    from moseq2_extract.project import generate_config

    generate_config(str(empty / "config.yaml"), "k2", overwrite=True)
    return empty


def test_train_pca_in_a_project_with_no_sessions_says_to_extract(new_project):
    message = stops(run("app", ["train-pca"]))

    assert "`moseq2 extract`" in message and "Extract step" in message
    assert written(new_project) == ["config.yaml"]


def test_analyze_in_a_project_with_no_model_says_to_fit_one_first(new_project):
    """W47: a project that holds nothing yet has no model to analyze."""
    before = written(new_project)

    message = stops(run("app", ["analyze"]))

    assert "`moseq2 analyze` analyzes the project's model, and this project has none yet." in message
    assert "fit one with `moseq2 fit-model`" in message
    assert written(new_project) == before

