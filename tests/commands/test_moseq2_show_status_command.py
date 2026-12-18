"""``moseq2 show-status``: where each step of the project in the working folder stands.

It prints one line per step of the pipeline notebook, in the notebook's order
and numbering, "{n}. {Step}: {status}" (W57). Each status is what the step's GUI
shows: the GUI's own status line for Train PCA, Scores and changepoints, Fit
model and Analysis, and for Setup, Extract and Assign groups what their GUIs
list. Each step's status is judged in one place
(``moseq2_common.up_to_date``); Extraction diagnostics says what its last run
saved while that is up to date. Recordings are named as the GUIs name them. ``--json`` prints the
same as a list of ``{"step", "state", "text"}``. Nothing is computed or written.
Outside a project it says how to start one; in a project made by MoSeq2 1.5.0 it
stops as every command does (``tests/project/test_old_projects.py``).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

# Importing Fit model's project layer starts JAX, which logs a line. The live logging pytest.ini turns on puts
# pytest's own sys.stdout back while it shows a record, so a record logged inside ``CliRunner.invoke`` sends the
# rest of the command's output to pytest rather than to the result: the import happens here, before any command.
import moseq2_model.project  # noqa: F401
import moseq2_pca.util as pca_util
from extract_projects import recorded_extraction, small_project
from pca_projects import SESSIONS, pca_project, set_exclude

from moseq2_app.cli import cli
from moseq2_common.clock import time_of_day
from moseq2_common.project import Project
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml, write_config

#: The fixture's four recordings, by folder, and their session keys.
RECORDINGS = ("amphetamine_example_0", "amphetamine_example_1", "saline_example_0", "saline_example_1")
KEYS = [f"{name}/depth.avi" for name in RECORDINGS]

#: Each step as the command names it, in the notebook's order.
NAMES = ["Setup", "Extract", "Extraction diagnostics", "Train PCA", "Scores and changepoints", "Fit model",
         "Name syllables", "Assign groups", "Analysis"]
#: Each step's number in the notebook's headers: the Extraction preview, step 2, has no line.
NUMBERS = [1, 3, 4, 5, 6, 7, 8, 9, 10]
#: Each step as ``--json`` keys it, in the same order.
STEPS = ["setup", "extract", "check-extractions", "train-pca", "scores-and-changepoints", "fit-model",
         "name-syllables", "assign-groups", "analyze"]

#: What a new project shows: the recordings found, and every later step not run or waiting for the one before.
NEW_PROJECT = [
    "1. Setup: Kinect v2 (detected), no cable; 4 recordings included, none left out.",
    "3. Extract: 4 new.",
    "4. Extraction diagnostics: Waiting for Extract, which hasn't been run yet. Run it first.",
    "5. Train PCA: Waiting for Extract, which hasn't been run yet. Run it first.",
    "6. Scores and changepoints: Waiting for Train PCA, which hasn't been run yet. Run it first.",
    "7. Fit model: Waiting for Scores and changepoints, which hasn't been run yet. Run it first.",
    "8. Name syllables: Waiting for Fit model, which hasn't been run yet. Run it first.",
    "9. Assign groups: every recording is in group default.",
    "10. Analysis: Waiting for Fit model, which hasn't been run yet. Run it first.",
]


@pytest.fixture
def in_folder(monkeypatch):
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    monkeypatch.setattr(pca_util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    yield os.chdir
    os.chdir(before)


def _run(folder, *args):
    """``moseq2 show-status <args>`` run in ``folder``, as typed."""
    before = os.getcwd()
    os.chdir(folder)
    try:
        return CliRunner().invoke(cli, ["show-status", *map(str, args)], prog_name="moseq2")
    finally:
        os.chdir(before)


def _lines(project) -> dict:
    """``moseq2 show-status``'s status of each step in ``project``, by the step's name."""
    result = _run(project.folder)
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert [line.split(": ", 1)[0] for line in lines] == [f"{n}. {name}" for n, name in zip(NUMBERS, NAMES)]
    return {name: line.split(": ", 1)[1] for name, line in zip(NAMES, lines)}


def _json(project) -> dict:
    """``moseq2 show-status --json``'s entries in ``project``, by step."""
    result = _run(project.folder, "--json")
    assert result.exit_code == 0, result.output
    return {entry["step"]: entry for entry in json.loads(result.stdout)}


def _listing(folder: Path) -> dict:
    """Every file under ``folder``, with its bytes and modification time."""
    return {str(path.relative_to(folder)): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in sorted(Path(folder).rglob("*")) if path.is_file()}


def _open(project, in_folder, step):
    import moseq2_app.notebook as notebook

    in_folder(project.folder)
    return getattr(notebook, step)()


def _shown(widget) -> dict:
    """A step GUI's status as ``--json`` gives it."""
    return {"state": widget.status["state"], "text": widget.status["text"]}


def _entry(found: dict) -> dict:
    return {"state": found["state"], "text": found["text"]}


def _set(project, **values) -> None:
    """``values`` written at the top level of ``config.yaml``, as Setup and Assign groups save them."""
    data = read_yaml(str(project.config_file))
    data.update(values)
    write_config(data, str(project.config_file))


def test_a_new_project_shows_each_step_not_run(tmp_path, raw_sessions):
    """A folder of recordings Setup made a project of: the recordings found, and every later step not run yet or
    waiting for the one before it. Nothing in the project is written or touched."""
    project = small_project(tmp_path / "project", raw_sessions, RECORDINGS)
    before = _listing(project.folder)

    result = _run(project.folder)

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == NEW_PROJECT
    assert result.stderr == ""
    assert _listing(project.folder) == before


def test_each_line_is_the_steps_gui_status(tmp_path, raw_sessions, in_folder):
    """A project partway through: one recording left out, one extracted, one to redo, one to extract again, two
    groups. Each line says what that step's GUI shows."""
    project = small_project(tmp_path / "project", raw_sessions, RECORDINGS)
    _set(project, tethered=True, exclude=[KEYS[3]], groups={KEYS[0]: "amph", KEYS[1]: "amph", KEYS[2]: "saline"})
    recorded_extraction(project, KEYS[0])
    recorded_extraction(project, KEYS[1], record=False)
    recorded_extraction(project, KEYS[2]).unlink()

    lines = _lines(project)
    found = _json(project)

    assert lines["Setup"] == "Kinect v2 (detected), cable or implant; 3 recordings included, 1 left out."
    setup = _open(project, in_folder, "setup")
    assert setup.saved == {"tethered": True, "exclude": [KEYS[3]]}
    assert [item["meta"].split(",")[0] for item in setup.sections[0]["fields"][1]["items"]] == ["Kinect v2"] * 4

    assert lines["Extract"] == "1 extracted, 1 new, 1 to redo."
    extract = _open(project, in_folder, "extract")
    assert Counter(row["plan"] for row in extract.recordings) == {"done": 1, "new": 1, "redo": 1}

    waiting = ("Waiting for Extract: 1 recording hasn't finished extracting. To go on without it, untick it in "
               "Setup's recording list (or `moseq2 setup --exclude`).")
    assert lines["Extraction diagnostics"] == waiting
    diagnostics = _open(project, in_folder, "diagnostics")
    assert diagnostics.problem["title"] == (f"Diagnostics compares every included recording, and "
                                            f"{KEYS[2].split('/')[0]} hasn't finished extracting.")  # by its folder

    assert lines["Assign groups"] == "3 recordings in 2 groups (amph 2 and saline 1)."
    groups = _open(project, in_folder, "assign_groups")
    assert [(item["group"], item["count"]) for item in groups.counts] == [("amph", 2), ("saline", 1)]

    for step, gui in (("train-pca", "train_pca"), ("scores-and-changepoints", "scores_and_changepoints"),
                      ("fit-model", "fit_model"), ("analyze", "analysis")):
        assert _shown(_open(project, in_folder, gui)) == _entry(found[step]), step
    assert [lines[name] for name in NAMES[3:6]] + [lines["Analysis"]] == [
        waiting,
        "Waiting for Train PCA, which hasn't been run yet. Run it first.",
        "Waiting for Scores and changepoints, which hasn't been run yet. Run it first.",
        "Waiting for Fit model, which hasn't been run yet. Run it first.",
    ]


def _when(output) -> str:
    return time_of_day(read_record(output)["ended"])


def _pca_done(folder, in_folder):
    """A project of synthetic extractions (``pca_projects``), with Train PCA and Scores and changepoints run."""
    from moseq2_pca.project import scores_and_changepoints, train_pca

    project = pca_project(folder)
    in_folder(project.folder)
    train_pca(project)
    scores_and_changepoints(project)
    return project


def test_the_pca_and_later_lines_name_recordings_as_the_guis_do(tmp_path, in_folder):
    """Train PCA and Scores and changepoints up to date, then a recording left out: each GUI's status and its line
    are the same, the recording named by its folder as the GUIs name it."""
    project = _pca_done(tmp_path / "project", in_folder)
    guis = {"train-pca": "train_pca", "scores-and-changepoints": "scores_and_changepoints", "fit-model": "fit_model",
            "analyze": "analysis"}

    found = _json(project)
    components = Path(project.folder) / "_pca" / "pca.h5"
    assert found["train-pca"]["text"] == f"Up to date: trained on all 3 included recordings, {_when(components)}."
    assert found["scores-and-changepoints"]["state"] == "current"
    assert _entry(found["fit-model"]) == {"state": "none", "text": "Not run yet."}
    for step, gui in guis.items():
        assert _shown(_open(project, in_folder, gui)) == _entry(found[step]), step

    set_exclude(project, [SESSIONS[1][0]])
    found = _json(project)
    left_out = "Out of date: the PCA includes yak, which Setup now leaves out."
    assert _entry(found["train-pca"]) == {"state": "stale", "text": left_out}
    assert _entry(found["scores-and-changepoints"]) == {
        "state": "stale", "text": "Out of date: the scores include yak, which Setup now leaves out."}
    assert _entry(found["fit-model"]) == {"state": "none", "text": "Not run yet."}
    for step, gui in guis.items():
        assert _shown(_open(project, in_folder, gui)) == _entry(found[step]), step
    assert _lines(project)["Train PCA"] == left_out


def test_a_project_copied_with_new_file_times_shows_the_same_status(tmp_path, in_folder):
    """Copied with ``shutil.copytree`` and every file time moved a day on, the project's steps stand where they
    did: nothing is judged by a file's time."""
    project = _pca_done(tmp_path / "project", in_folder)
    before = _lines(project)
    assert before["Train PCA"].startswith("Up to date")

    moved = tmp_path / "moved"
    shutil.copytree(project.folder, moved)
    for folder, _, names in os.walk(moved):
        for name in names:
            path = os.path.join(folder, name)
            stat = os.stat(path)
            os.utime(path, (stat.st_atime + 86400, stat.st_mtime + 86400))

    assert _lines(Project.at(moved)) == before


@pytest.mark.parametrize("labelling", [False, True])
def test_a_running_fit_says_how_far_it_has_got(tmp_path, in_folder, monkeypatch, labelling):
    """While a fit (or labelling new recordings with the project's model) runs, Fit model's line says how far it has
    got, as its GUI does, and Analysis waits for it."""
    from moseq2_model import project as model

    project = pca_project(tmp_path / "project")
    started = datetime.now().astimezone().isoformat()
    total = 3 if labelling else 300
    running = model.FitRun(state="running", where="notebook", started=started, pid=os.getpid(), host="here",
                           done=2, total=total, labelling=labelling)
    monkeypatch.setattr(model, "fit_run", lambda project: running)

    found = _json(project)

    when = time_of_day(started)
    expected = f"Labelling 2 of 3 recordings, started {when}." if labelling else \
        f"Fitting: round 2 of 300, started {when}."
    assert _entry(found["fit-model"]) == {"state": "running", "text": expected}
    assert _entry(found["analyze"]) == {
        "state": "blocked", "text": "Waiting for Fit model, which is running now. Analysis can run once it finishes."}
    assert _shown(_open(project, in_folder, "fit_model")) == _entry(found["fit-model"])
    assert _shown(_open(project, in_folder, "analysis")) == _entry(found["analyze"])


@pytest.mark.parametrize("labelling", [False, True])
def test_a_fit_before_its_first_round_ends_says_it_is_starting(tmp_path, in_folder, monkeypatch, labelling):
    """A fit none of whose rounds has ended says it is getting ready, as its GUI does, never "round 0"; labelling
    counts recordings, so it says how many it has labelled from the first."""
    from moseq2_model import project as model

    project = pca_project(tmp_path / "project")
    running = model.FitRun(state="running", where="notebook", started=datetime.now().astimezone().isoformat(),
                           pid=os.getpid(), host="here", done=0, total=3 if labelling else 300, labelling=labelling)
    monkeypatch.setattr(model, "fit_run", lambda project: running)

    found = _entry(_json(project)["fit-model"])

    assert found["state"] == "running"
    if labelling:
        assert found["text"].startswith("Labelling 0 of 3 recordings, started ")
    else:
        assert found["text"] == "Starting the fit…"
    assert _shown(_open(project, in_folder, "fit_model")) == found


def _save_comparison(project, flagged=(), *, threshold=None) -> None:
    """What a run of Extraction diagnostics saves, written without comparing: each extraction listed with no
    measures, ``flagged`` flagged, a chart, the exports, and the run's record, with ``threshold`` as its mouse
    threshold (the project's when None)."""
    from dataclasses import replace

    from moseq2_app import diagnostics
    from moseq2_common.bookkeeping import relative_path
    from moseq2_common.records import write_sidecar
    from moseq2_common.yaml import write_yaml

    folder = Path(project.folder) / diagnostics.FOLDER
    folder.mkdir(exist_ok=True)
    _, extracted = diagnostics._extractions(project)
    opts = diagnostics._options(project)
    if threshold is not None:
        opts = replace(opts, mouse_threshold=threshold)
    run = diagnostics._start_record(project, opts, list(extracted.values()))
    files = [folder / f"{diagnostics.FIGURE}.png", folder / f"{diagnostics.FIGURE}.pdf"]
    for path in files:
        path.write_bytes(b"a chart")
    exports = diagnostics.export_paths(project, list(extracted))
    for path in exports:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("a table\n", encoding="utf-8")
    files += exports
    listed = folder / diagnostics.FLAGGED_FILE
    write_yaml({"recordings": {key: {} for key in extracted},
                "flagged": {key: {"reasons": ["Looks bigger than in the other recordings"], "clip": None}
                            for key in flagged}}, str(listed))
    write_sidecar(listed, run.finish({"files": [relative_path(project, path) for path in [*files, listed]],
                                      "flagged": list(flagged)}))


def test_extraction_diagnostics_reads_what_it_saved_and_compares_nothing(tmp_path, raw_sessions, monkeypatch):
    """Extraction diagnostics' line is the GUI's lead while what its last run saved is up to date, and otherwise
    says it has not run or why it is out of date; the recordings are never compared."""
    import re

    import h5py

    from moseq2_app import diagnostics
    from moseq2_common.records import write_h5_record

    project = small_project(tmp_path / "project", raw_sessions, RECORDINGS[:2])
    extractions = [recorded_extraction(project, key) for key in KEYS[:2]]
    monkeypatch.setattr(diagnostics, "_check", lambda *args, **kwargs: pytest.fail("the recordings were compared"))

    assert _lines(project)["Extraction diagnostics"] == "Not run yet."

    _save_comparison(project, [KEYS[0]])
    assert _entry(_json(project)["check-extractions"]) == {
        "state": "current", "text": "1 of 2 recordings had the most extreme values: a place to start looking."}
    _save_comparison(project)
    assert _lines(project)["Extraction diagnostics"] == "No recording's values were far from the others'."

    # what a run saved, no longer up to date: run with another mouse threshold, or an extraction made again since
    threshold = diagnostics._options(project).mouse_threshold
    _save_comparison(project, threshold=threshold + 5)
    assert _entry(_json(project)["check-extractions"]) == {
        "state": "stale", "text": "Out of date: Extraction diagnostics' settings changed since the recordings were "
                                  f"compared: `extract.mouse_threshold` {threshold + 5} → {threshold}."}
    _save_comparison(project)
    record = read_record(extractions[0])
    record["ended"] = datetime.now().astimezone().isoformat()
    with h5py.File(extractions[0], "a") as f:
        write_h5_record(f, record)
    found = _entry(_json(project)["check-extractions"])
    assert found["state"] == "stale"
    assert re.fullmatch(rf"Out of date: {RECORDINGS[0]} was extracted again since the recordings were compared "
                        r"\((1[0-2]|[1-9]):[0-5]\d [ap]m\)\.", found["text"]), found


def test_json_has_one_entry_per_step(tmp_path, raw_sessions):
    """``--json`` gives each step, in the notebook's order, as ``{"step", "state", "text"}``: the same text as the
    line, and the state the step's status has."""
    project = small_project(tmp_path / "project", raw_sessions, RECORDINGS)

    result = _run(project.folder, "--json")

    assert result.exit_code == 0, result.output
    entries = json.loads(result.stdout)
    assert [entry["step"] for entry in entries] == STEPS
    assert all(set(entry) == {"step", "state", "text"} for entry in entries)
    assert [entry["state"] for entry in entries] == ["current", "none", "blocked", "blocked", "blocked", "blocked",
                                                     "blocked", "none", "blocked"]
    assert [f"{n}. {name}: {entry['text']}" for n, name, entry in zip(NUMBERS, NAMES, entries)] == NEW_PROJECT


def test_each_step_is_numbered_as_the_notebook_header_numbers_it():
    """Each line's number is the one the pipeline notebook's header gives its step ("Extract, step 3 of 10"), read
    from the notebook itself, so a step added to or moved in the notebook moves the command's numbers with it."""
    from moseq2_app.status import STEPS as SHOWN, step_number

    notebook = json.loads((Path(__file__).parents[2] / "notebooks" / "MoSeq2-Pipeline.ipynb").read_text())
    headers = {}
    for cell in notebook["cells"]:
        text = re.sub(r"<[^>]+>", "|", "".join(cell["source"]))
        found = re.search(r"step (\d+) of \d+\|+\d+\|+([^|]+)\|", text)
        if found:
            headers[found.group(2)] = int(found.group(1))

    numbers = {name: step_number(step) for step, name in SHOWN.items()}
    assert numbers == {name: headers[name] for name in SHOWN.values()}
    assert headers["Extraction preview"] == 2


def test_outside_a_project_it_says_how_to_start_one(tmp_path):
    result = _run(tmp_path)

    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == (f"Error: `moseq2 show-status` runs in a project folder, and {tmp_path} has no "
                             "config.yaml.\nTo fix it: run it from your project folder, or start a project here with "
                             "`moseq2 setup`.\n")


def test_it_is_listed_under_records():
    result = CliRunner().invoke(cli, ["--help"], prog_name="moseq2")

    assert result.exit_code == 0
    records = result.output.index("Records:")
    assert result.output.index("  show-status ", records) < result.output.index("  print-record ", records)
