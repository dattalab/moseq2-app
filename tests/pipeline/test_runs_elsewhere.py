"""A run of a step started elsewhere (on the command line, in a script, or in another kernel), seen from the
step's GUI in the notebook.

While another run holds the step's lock, the GUI's status says since when and where it was started, marked
``elsewhere``; the button is held, labelled for what pressing it would do once that run ends ("Train PCA" while
the step has made nothing); Extract's list counts the recordings still to do as in progress in that run. The page
asks after the run every few seconds (``poll``); once it has ended, the GUI reads the project again, and a start
refused while it ran takes its panel away. The run elsewhere is stood in for by a lock file held on another
computer, which is never taken over.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

import moseq2_pca.util as util
from extract_projects import small_project
from pca_projects import pca_project

from moseq2_common.clock import time_of_day

TWO = ("saline_example_0", "saline_example_1")


@pytest.fixture
def in_folder(monkeypatch):
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    yield os.chdir
    os.chdir(before)


def hold(project, step: str, where: str = "command line") -> tuple[Path, str]:
    """Hold ``step``'s lock in ``project`` as a run started ``where`` on another computer would; the lock file and
    the time its run started, as a status line says it."""
    started = datetime.now().astimezone()
    lock = Path(project.folder) / ".moseq2" / f"{step}.running"
    lock.parent.mkdir(exist_ok=True)
    lock.write_text(json.dumps({"pid": 1, "host": "another-computer", "started": started.isoformat(),
                                "where": where}))
    return lock, time_of_day(started.isoformat())


def test_extract_shows_a_run_elsewhere_and_follows_it_to_its_end(tmp_path, raw_sessions, in_folder):
    from moseq2_app.notebook import extract

    project = small_project(tmp_path / "project", raw_sessions, TWO)
    in_folder(project.folder)
    widget = extract()
    lock, when = hold(project, "extract")

    widget.refresh()
    assert widget.status == {"state": "running", "text": f"Running: started {when} on the command line of another-computer.",
                             "blocked": False, "elsewhere": True}
    assert [(r["plan"], r.get("reason")) for r in widget.recordings] == [
        ("in progress", f"in the run started at {when} on the command line")] * 2

    widget.start()
    run = widget.wait(60)
    assert run["state"] == "failed"
    assert widget.problem["title"].startswith("Extract is already running in this project")

    lock.unlink()
    widget.poll()
    assert widget.status == {}
    assert widget.problem == {}
    assert [r["plan"] for r in widget.recordings] == ["new", "new"]


def test_train_pca_holds_its_first_run_while_one_runs_elsewhere_and_notices_it_end(tmp_path, in_folder):
    from moseq2_app.notebook import train_pca

    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    widget = train_pca()
    lock, when = hold(project, "train-pca")

    widget.refresh()
    assert widget.status == {"state": "running", "text": f"Running: started {when} on the command line of another-computer.",
                             "blocked": False, "made": False, "elsewhere": True}

    # a press is refused at once, before any extraction is read
    widget.start(dict(widget.saved))
    run = widget.wait(60)
    assert run["state"] == "failed"
    assert widget.problem["title"].startswith("Train PCA is already running in this project")

    lock.unlink()
    widget.poll()
    assert widget.status["state"] == "none"
    assert "elsewhere" not in widget.status
    assert widget.problem == {}
    assert widget.run["state"] == "idle"


def test_a_run_in_another_notebook_is_said_to_be_in_a_notebook(tmp_path, in_folder):
    from moseq2_app.notebook import scores_and_changepoints

    project = pca_project(tmp_path / "project")
    in_folder(project.folder)
    widget = scores_and_changepoints()
    _, when = hold(project, "scores-and-changepoints", where="notebook")

    widget.refresh()
    assert widget.status["text"] == f"Running: started {when} in a notebook on another-computer."
    assert widget.status["elsewhere"] is True
