"""Fit model's GUI following a fit: when it last heard, how long is left, and what the footer says.

While the page shows a fit running, each check of where it stands
(``FitWidget.poll``) gives the run ``checked``, the time of that check, which the
status's "Last updated" shows, and ``step_times``, the latest steps of what the
fit counts as its progress file keeps them, from which the page estimates the
time left: the fitting rounds' (saying the syllables' results follow), then each
stage of those results' (``stage_number`` of ``stages``), or labelling's own. A
check that finds only the time moved changes only "Last updated" (``onRunChange``),
so the results and the settings are not rebuilt every few seconds. Apply model,
which follows labelling the same way, shows the same. The footer says the fit
keeps running with the notebook closed, and that running the cell again when
coming back shows where it stands.

The page's functions run under Node.js when it is installed, and are skipped
otherwise.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from model_projects import model_project

from moseq2_common.yaml import write_yaml

STATIC = Path(__file__).resolve().parents[2] / "moseq2_app" / "notebook" / "static"


@pytest.fixture
def in_folder():
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


@pytest.fixture
def stand_in():
    """A process standing in for a fit's, killed when the test ends."""
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    yield process
    process.kill()
    process.wait()


def _submitted(project, pid) -> None:
    folder = Path(project.folder) / "models"
    folder.mkdir(exist_ok=True)
    write_yaml({"where": "notebook", "pid": pid, "host": socket.gethostname(),
                "started": datetime.now().astimezone().isoformat(timespec="seconds"), "settings_file": "fit-job.yaml",
                "log": "fit-job.log", "rounds": 300}, str(folder / "fit-submitted.yaml"))


def test_each_check_of_a_followed_fit_says_when_and_carries_its_latest_steps(tmp_path, in_folder, stand_in,
                                                                             monkeypatch):
    from moseq2_app.notebook import fit as step
    from moseq2_app.notebook import fit_model
    from moseq2_common.report import ProgressFileReporter
    from moseq2_model import project as model
    from moseq2_model.train.util import FIT_BAR

    times = iter(f"2:05:{second:02d} pm" for second in range(60))
    monkeypatch.setattr(step, "checked_now", lambda: next(times))
    project = model_project(tmp_path / "project")
    _submitted(project, stand_in.pid)
    progress = ProgressFileReporter(Path(project.folder) / model.PROGRESS_FILE)
    with progress:
        in_folder(project.folder)
        widget = fit_model()
        assert widget.run["checked"] == "2:05:00 pm"
        assert (widget.run["step_times"], widget.run["stage_number"], widget.run["stages"]) == ([], None, 4)

        with progress.progress(FIT_BAR, 300, unit="rounds") as bar:
            for _ in range(4):
                bar.advance()
            progress.write()
            widget.poll()
            assert widget.run["checked"] == "2:05:01 pm"
            assert [done for _, done in widget.run["step_times"]][-3:] == [2, 3, 4]
            widget.poll()
            assert widget.run["checked"] == "2:05:02 pm", "a check that finds nothing new still moves it"
            bar.advance(296)

        from moseq2_common.syllables import AFTER_FIT

        with progress.progress(AFTER_FIT[1], 31, unit="syllables") as bar:
            bar.advance(2)
            progress.write()
            widget.poll()
            assert (widget.run["after_fit"], widget.run["stage_number"], widget.run["stages"]) == (AFTER_FIT[1], 2, 4)
            assert widget.run["total"] == 31
            assert [done for _, done in widget.run["step_times"]][-1] == 2


# ------------------------------------------------------------------------------- the page, under Node.js


def _node(tmp_path, page: str, body: str):
    """What ``body``, run after ``kit.js``, ``steps.js`` and the step's script ``page`` under Node.js, printed as
    JSON."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    script = "\n".join((STATIC / name).read_text(encoding="utf-8") for name in ("kit.js", "steps.js", page))
    script = script.replace("export default { render };", "")
    path = tmp_path / "check.js"
    path.write_text(script + "\n" + body)
    done = subprocess.run([node, str(path)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_time_left_names_the_rounds_or_the_stage_of_the_results(tmp_path):
    marks = "[[0, 0], [20, 1], [40, 2], [60, 3]]"
    said = _node(tmp_path, "fit.js", f"""
console.log(JSON.stringify([
  fitTimeLeft({{ done: 1, total: 300, step_times: [[0, 0], [20, 1]] }}),
  fitTimeLeft({{ done: 3, total: 300, step_times: {marks} }}),
  fitTimeLeft({{ done: 3, total: 31, step_times: {marks}, stage_number: 2, stages: 4 }}),
  fitTimeLeft({{ done: 3, total: 5, step_times: {marks}, labelling: true }}),
]));
""")

    assert said == [
        "Estimating time left in the fitting rounds; then each syllable's statistics, crowd movie, group and Syllable "
        "explorer measures are computed.",
        "About 1 h 39 min left in the fitting rounds; then each syllable's statistics, crowd movie, group and "
        "Syllable explorer measures are computed.",
        "About 9 min left in this stage (2 of 4).",
        "Less than a minute left.",
    ]


def test_the_footer_says_to_run_the_cell_again_when_coming_back():
    for page, who in (("fit.js", "The fit"), ("apply.js", "Labelling")):
        text = (STATIC / page).read_text(encoding="utf-8")
        assert re.search(r"keeps running if you close the notebook; run this cell again when you come back to see "
                         r"where it stands\.", text), page
        assert "run this cell again to see where it stands" not in text, page
    assert '${run.labelling ? "Labelling" : "The fit"} keeps running' in (STATIC / "fit.js").read_text(encoding="utf-8")


def test_a_followed_fit_and_labelling_rebuild_only_last_updated_when_only_the_time_moved():
    for page in ("fit.js", "apply.js"):
        text = (STATIC / page).read_text(encoding="utf-8")
        assert "onRunChange(model, root, paint)" in text, page
        assert 'model.on(`change:${name}`' in text and '"run"' not in re.search(
            r"for \(const name of (\[[^\]]*\])\) model\.on\(`change:\$\{name\}`", text).group(1), page
        assert "lastUpdated(" in text and "timeLeftText(" in text, page
