"""Recordings left out of Analysis, and what its status says when it can't analyze.

A recording ``config.yaml``'s ``exclude`` lists (Setup's unticked ones) is left
out of every part: the analysis written after it was left out names none of its
frames. With every recording left out there is nothing to analyze, and both a
run and the status say so and say to include recordings again in Setup, rather
than saying to fit the model. Whatever stops a run, the status says it in place
of a guess that the analysis stopped before it finished, and Analysis waits: it
has nothing to run on.
"""

from __future__ import annotations

import dataclasses
import os

import pandas as pd
import pytest
from click.testing import CliRunner

from analysis_projects import light_copy
from moseq2_app.cli import cli
from moseq2_common.project import StepStatus
from moseq2_common.yaml import read_yaml, write_config


def _status(project) -> StepStatus:
    """Analysis's status, as its GUI and ``moseq2 show-status`` show it."""
    from moseq2_viz.project import status_by_part

    return status_by_part(project).status


def _own(project) -> list[str]:
    """Analysis's own reasons for being out of date, leaving out those of the steps before it."""
    from moseq2_common.up_to_date import judge

    return [reason.text for reason in judge(project, "analyze").own]


def _exclude(project, keys) -> None:
    data = read_yaml(str(project.config_file))
    data["exclude"] = list(keys)
    write_config(data, str(project.config_file))


def _keys(project) -> list[str]:
    from moseq2_common.bookkeeping import session_index

    return [entry["key"] for entry in session_index(project)["files"]]


def test_a_left_out_recording_stays_out(analyzed, tmp_path, monkeypatch):
    """Leaving a recording out puts the analysis out of date, naming it; the statistics then written hold none of
    its frames, their record lists the recordings analyzed without it, and the page's results count one fewer."""
    from moseq2_common.bookkeeping import session_index
    from moseq2_common.up_to_date import input_entry
    from moseq2_viz import project as analysis

    project = light_copy(analyzed.project.folder, tmp_path / "project")
    entry = session_index(project)["files"][0]
    key, uuid = entry["key"], str(entry["uuid"])
    _exclude(project, [key])

    assert _own(project) == [f"the analysis includes {key}, which Setup now leaves out"]
    assert analysis.status_by_part(project).parts == dict.fromkeys(analysis.PARTS, "stale")
    real = analysis._parts
    monkeypatch.setattr(analysis, "_parts",
                        lambda ctx: [part for part in real(ctx) if part.key == "statistics"])

    run = analysis.analyze(project, even_if_out_of_date=True)

    assert key not in run.recordings and len(run.recordings) == 19
    folder = analysis.analysis_folder(project)
    assert uuid not in set(pd.read_parquet(folder / "moseq_df.parquet", columns=["uuid"])["uuid"])
    assert uuid not in set(pd.read_parquet(folder / "stats_df.parquet", columns=["uuid"])["uuid"])
    record = read_yaml(str(folder / "moseq_df.yaml"))
    assert key not in record["notes"]["sessions"] and len(record["notes"]["sessions"]) == 19
    assert input_entry(record, project, entry["path"][0]) is None
    assert analysis.status_by_part(project).parts["statistics"] == "current"
    # the comparisons leave it out too
    assert sum(len(keys) for keys in analysis.view_inputs(project).recordings.values()) == 19


def test_every_recording_left_out_says_to_include_them_in_setup(analysis_project_1_6, tmp_path):
    from moseq2_common.errors import ExpectedError
    from moseq2_viz import project as analysis

    project = light_copy(analysis_project_1_6, tmp_path / "project")
    _exclude(project, _keys(project))

    with pytest.raises(ExpectedError) as error:
        analysis.analyze(project, even_if_out_of_date=True)

    assert str(error.value) == analysis.NOTHING_INCLUDED.format(n=20)
    assert error.value.fix == analysis.NOTHING_INCLUDED_FIX
    assert str(error.value) == "This project leaves out all 20 of its recordings, so there is nothing to analyze."
    assert error.value.fix == ("include the recordings to analyze again in the notebook's Setup step, or with "
                               "`moseq2 setup --include RECORDING` for each one, then run `moseq2 analyze` again.")
    assert _status(project) == StepStatus(
        "blocked", f"Can't be analyzed. {analysis.NOTHING_INCLUDED.format(n=20)} To fix it: "
                   f"{analysis.NOTHING_INCLUDED_FIX}")
    assert analysis.status_by_part(project).parts == {}
    assert analysis.view_inputs(project) is None

    before = os.getcwd()
    os.chdir(project.folder)
    try:
        result = CliRunner().invoke(cli, ["analyze", "--even-if-out-of-date"], prog_name="moseq2")
    finally:
        os.chdir(before)
    assert result.exit_code == 1, result.output
    assert (f"Error: {analysis.NOTHING_INCLUDED.format(n=20)}\nTo fix it: {analysis.NOTHING_INCLUDED_FIX}\n"
            in result.stderr), result.stderr


def test_the_only_recording_left_out_says_so(analysis_project_1_6, tmp_path, monkeypatch):
    from moseq2_common.errors import ExpectedError
    from moseq2_viz import project as analysis

    project = light_copy(analysis_project_1_6, tmp_path / "project")
    keys = _keys(project)
    _exclude(project, keys[:1])
    monkeypatch.setattr(analysis, "_index", lambda project, quiet: {"files": [], "excluded": {keys[0]: "uuid"}})

    with pytest.raises(ExpectedError) as error:
        analysis.analyze(project, even_if_out_of_date=True)

    assert str(error.value) == analysis.NOTHING_INCLUDED_ONE
    assert str(error.value) == "This project leaves out its only recording, so there is nothing to analyze."


def test_the_status_says_what_stops_a_run(analysis_project_1_6, tmp_path, monkeypatch):
    """The model labels none of the recordings included: the status says so, with what to do, as a run would.
    A project whose model can't be read: the status names the error and says to run the step to see it whole."""
    from moseq2_viz import project as analysis

    project = light_copy(analysis_project_1_6, tmp_path / "project")
    real = analysis._load_model

    def others(path):
        loaded = real(path)
        return dataclasses.replace(loaded, labels={f"another-{uuid}": value for uuid, value in loaded.labels.items()})

    monkeypatch.setattr(analysis, "_load_model", others)
    assert _status(project) == StepStatus(
        "blocked", f"Can't be analyzed. {analysis.NOTHING_LABELLED.format(n=20)} To fix it: "
                   f"{analysis.NOTHING_LABELLED_FIX}")

    def unreadable(path):
        raise OSError(f"[Errno 5] Input/output error: '{path}'")

    monkeypatch.setattr(analysis, "_load_model", unreadable)
    found = _status(project)
    assert found.state == "stale"
    text = found.text
    assert text == analysis.UNREADABLE.format(
        error=f"OSError: [Errno 5] Input/output error: '{analysis.model_file(project)}'")
    assert text.startswith("Can't tell whether it is up to date: reading the project and its model failed (OSError: ")
    assert analysis.status_by_part(project).parts == {}
