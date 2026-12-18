"""The notebook's Extract step: ``from moseq2_app.notebook import extract`` then ``extract()``.

Running the cell only opens the GUI. Its button starts extraction in the
background, saving the settings changed on the page first; each recording's row
follows its extraction (initializing until its first frame, then its frames and
the second pass's slabs, with the times of the latest, done once its outputs are
written), beside its length labelled as a recording length,
and the run says when the page last heard from it; the wall time's hint says how
long a cluster job asks for these recordings. A problem is a panel saying what
happened and the fix, or, for a bug, that something unexpected went wrong with
the traceback folded away. Stop ends a local run at the next frame, leaving what
was extracted before as it was, and nothing a run prints reaches the cell.
"This project" shows the output crop and the animals' size class the cached
startup probes decide, as facts. A recording whose animal could not be measured
shows in its row as one that can't be extracted, with the error and its fix,
and is left out of the button's count.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import time
from pathlib import Path

import pytest

from moseq2_common.computing import available_cores
from moseq2_extract.depth.run import MEASURE_STEPS
from moseq2_extract.project import MEASURING
from moseq2_common.project import step_lock
from moseq2_common.yaml import read_yaml, write_config
from moseq2_extract.depth.loop import FIRST_PASS, SECOND_PASS
from extract_projects import cache_probe, small_project

TWO = ("saline_example_0", "saline_example_1")


@pytest.fixture
def in_folder():
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()

    def chdir(folder):
        os.chdir(folder)

    yield chdir
    os.chdir(before)


def _open(project, in_folder):
    from moseq2_app.notebook import extract

    in_folder(project.folder)
    return extract()


def test_running_the_cell_only_opens_the_gui(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))

    widget = _open(project, in_folder)

    assert widget.run["state"] == "idle"
    assert [(r["id"], r["label"], r["plan"]) for r in widget.recordings] == [(f"{n}/depth.avi", n, "new") for n in TWO]
    assert [s["title"] for s in widget.sections] == ["Where it runs"]
    (wall_time,) = [f for s in widget.sections for f in s["fields"] if f["key"] == "wall_time"]
    assert wall_time["hint"] == "About 1 hour for these recordings.", "20 s recordings, five times their length"
    assert widget.problem == {}
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


def test_start_runs_in_the_background_and_saves_the_settings(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO[:1], num_frames=30)
    widget = _open(project, in_folder)

    widget.start({**widget.saved, "partition": "long"})
    assert widget.run["state"] == "running"
    run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    assert run["items"][f"{TWO[0]}/depth.avi"]["state"] == "done", run
    assert read_yaml(str(project.config_file))["computing"]["extract"]["partition"] == "long"
    assert "cores" not in read_yaml(str(project.config_file))["computing"]["extract"] or \
        read_yaml(str(project.config_file))["computing"]["extract"]["cores"] is None
    assert (Path(project.folder) / "aggregate_results" / TWO[0] / "results.h5").is_file()
    assert [r["plan"] for r in widget.recordings] == ["done"]


def test_rows_follow_the_run(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO[:1], num_frames=20)
    widget = _open(project, in_folder)
    seen = []
    widget.observe(lambda change: seen.append(dict(change["new"]["items"].get(f"{TWO[0]}/depth.avi", {}))),
                   names="run")

    widget.start()
    run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    progress = [(item.get("state"), item.get("stage"), item.get("done"), item.get("total")) for item in seen if item]
    # the recording measured first, its sample frames read, then its Stage 1 and its probe
    measuring = [step for step in progress if step[:2] == ("running", MEASURING)]
    assert measuring[0] == ("running", MEASURING, 0, MEASURE_STEPS)
    assert measuring[-1] == ("running", MEASURING, MEASURE_STEPS, MEASURE_STEPS)
    assert progress.index(measuring[-1]) < progress.index(("starting", MEASURING, MEASURE_STEPS, MEASURE_STEPS))
    # the first pass's frames as the step's log writes them, a few times a second, then the second pass a slab of
    # frames at a time: all 20 in one slab here
    first = [done for state, stage, done, total in progress if state == "running" and stage == FIRST_PASS]
    assert first[0] == 0 and first[-1] == 20 and first == sorted(first)
    assert [step for step in progress if step[0] == "running" and step[1] == SECOND_PASS] == [
        ("running", SECOND_PASS, 0, 20), ("running", SECOND_PASS, 20, 20)]
    assert progress[-1] == ("done", SECOND_PASS, 20, 20)


def test_a_recording_reads_initializing_until_its_first_frame_then_keeps_its_frame_times(tmp_path, raw_sessions,
                                                                                       in_folder):
    from moseq2_common.report import KEPT_STEP_TIMES

    project = small_project(tmp_path / "project", raw_sessions, TWO[:1], num_frames=20)
    widget = _open(project, in_folder)
    seen = []
    widget.observe(lambda change: seen.append(dict(change["new"]["items"].get(f"{TWO[0]}/depth.avi", {}))),
                   names="run")

    widget.start()
    run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    seen = [item for item in seen if item]
    states = [item.get("state") for item in seen]
    assert states[0] == "waiting"
    assert "starting" in states
    assert all(item.get("stage") == MEASURING for item in seen[1:states.index("starting")]), \
        "the recording is measured before its extraction starts"
    assert "running" in states[states.index("starting"):]
    assert "waiting" not in states[states.index("starting"):]
    running = [item for item in seen if item.get("state") == "running"]
    first = [item for item in running if item.get("stage") == FIRST_PASS][-1]
    marks = [done for _, done in first["step_times"]]
    assert marks[0] == 0 and marks[-1] == 20 and marks == sorted(marks) and len(marks) <= KEPT_STEP_TIMES
    # the second pass's times count its own frames, from when it began
    assert [done for _, done in running[-1]["step_times"]] == [0, 20]
    assert run["items"][f"{TWO[0]}/depth.avi"]["step_times"] == running[-1]["step_times"]


def test_each_row_gives_its_recording_length_as_one(tmp_path, raw_sessions, in_folder):
    """The length beside a row's bar says it is the recording's, so it is not read as a time left."""
    from moseq2_app.notebook.extract import _length
    from moseq2_extract.project import recording_seconds

    project = small_project(tmp_path / "project", raw_sessions, TWO, num_frames=60)

    widget = _open(project, in_folder)

    assert [r["meta"] for r in widget.recordings] == [
        _length(recording_seconds(Path(project.folder) / r["id"])) for r in widget.recordings]
    assert (_length(1200), _length(1229), _length(20.4)) == (
        "Recording length: 20 min", "Recording length: 20 min", "Recording length: 20 s")


def test_a_run_on_this_computer_says_when_the_page_last_heard_from_it(tmp_path, raw_sessions, in_folder,
                                                                      monkeypatch):
    monkeypatch.setenv("MOSEQ2_STEPS_IN_PROCESS", "1")  # the step's work runs where this test changes it
    import threading

    from moseq2_app.notebook import _widget

    project = small_project(tmp_path / "project", raw_sessions, TWO[:1])
    widget = _open(project, in_folder)
    times = iter(f"9:41:{second:02d} am" for second in range(60))
    monkeypatch.setattr(_widget, "checked_now", lambda: next(times))
    release = threading.Event()
    monkeypatch.setattr("moseq2_extract.project.extract", lambda *args, **kwargs: release.wait(60) and None)

    widget.start()
    assert widget.run["checked"] == "9:41:00 am"
    widget.poll()
    widget.poll()
    assert widget.run["checked"] == "9:41:02 am"
    release.set()
    assert widget.wait(60)["state"] == "finished", widget.problem


def test_an_expected_error_is_a_problem_panel_with_its_fix(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO[:1])
    widget = _open(project, in_folder)

    with step_lock(project, "extract", where="command line"):
        widget.start()
        run = widget.wait(60)

    assert run["state"] == "failed"
    problem = widget.problem
    assert problem["kind"] == "expected"
    assert problem["title"].startswith("Extract is already running in this project: it was started at ")
    assert " on the command line (process " in problem["title"]
    assert problem["fix"] == "wait for it to finish, or stop it where it was started."


def test_a_bug_is_a_panel_with_the_traceback_folded(tmp_path, raw_sessions, in_folder, monkeypatch):
    monkeypatch.setenv("MOSEQ2_STEPS_IN_PROCESS", "1")  # the step's work runs where this test changes it
    project = small_project(tmp_path / "project", raw_sessions, TWO[:1])
    widget = _open(project, in_folder)

    def broken(*args, **kwargs):
        print("printed before the bug")
        raise KeyError("a bug")

    monkeypatch.setattr("moseq2_extract.project.extract", broken)
    widget.start()
    run = widget.wait(60)

    assert run["state"] == "failed"
    problem = widget.problem
    assert (problem["kind"], problem["title"]) == ("bug", "Something unexpected went wrong")
    assert problem["text"] == ("This looks like a bug in MoSeq2, not a problem with your data or settings. Please "
                               "report it at https://github.com/dattalab/moseq2-app/issues and include the details "
                               "below.")
    assert "Traceback (most recent call last)" in problem["details"]
    assert "KeyError: 'a bug'" in problem["details"]
    assert "printed before the bug" in problem["details"]


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_stop_ends_a_local_run_at_the_next_frame(tmp_path, raw_sessions, in_folder, monkeypatch):
    """Stop pressed while the first frame of a redo is extracted: the run stops at that frame, and the recording
    keeps the extraction it had."""
    monkeypatch.setenv("MOSEQ2_STEPS_IN_PROCESS", "1")  # the step's work runs where this test changes it
    from moseq2_extract.depth import loop

    project = small_project(tmp_path / "project", raw_sessions, TWO[:1], num_frames=20)
    widget = _open(project, in_folder)
    widget.start()
    assert widget.wait(300)["state"] == "finished", widget.problem
    h5 = Path(project.folder) / "aggregate_results" / TWO[0] / "results.h5"
    before = _digest(h5)

    data = read_yaml(str(project.config_file))
    data["extract"]["frame_trim"] = [2, 0]
    write_config(data, str(project.config_file))
    widget.refresh()
    assert [r["plan"] for r in widget.recordings] == ["redo"]

    real_checkpoint = loop.checkpoint

    def stop_at_the_first_frame():
        widget.stop()
        time.sleep(1.0)  # the stop reaches the step's log within a second
        real_checkpoint()

    monkeypatch.setattr(loop, "checkpoint", stop_at_the_first_frame)
    widget.start()
    run = widget.wait(300)

    assert run["state"] == "stopped"
    assert widget.problem["title"].startswith("Stopped at ")
    assert widget.problem["title"].endswith(". Recordings that hadn't finished keep what they had before.")
    assert widget.problem["fix"] == "press Extract to finish them."
    assert run["items"][f"{TWO[0]}/depth.avi"]["state"] == "stopped", run
    assert _digest(h5) == before
    assert not list(h5.parent.glob(".*partial*"))
    assert not (h5.parent / ".results.cache.h5").exists()


def test_nothing_a_run_prints_reaches_the_cell(tmp_path, raw_sessions, in_folder, monkeypatch):
    import IPython.display

    project = small_project(tmp_path / "project", raw_sessions, TWO[:1], num_frames=30)
    shown = []
    monkeypatch.setattr(IPython.display, "display", lambda *objects, **kwargs: shown.append(objects))
    cell_out, cell_err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", cell_out)
    monkeypatch.setattr(sys, "stderr", cell_err)

    widget = _open(project, in_folder)
    widget.start()
    run = widget.wait(300)

    assert run["state"] == "finished", widget.problem
    assert (cell_out.getvalue(), cell_err.getvalue()) == ("", "")
    assert shown == []


def test_cores_start_at_every_core_this_computer_may_use(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO[:1])

    widget = _open(project, in_folder)

    assert widget.saved["cores"] == available_cores()
    (cores,) = [f for s in widget.sections for f in s["fields"] if f["key"] == "cores"]
    assert (cores["min"], cores["max"], cores["slider"]) == (1, available_cores(), True)


def test_rows_name_each_recording_by_its_session():
    from moseq2_app.notebook._widget import session_labels

    assert session_labels(["saline_example_0/depth.avi", "cohort1/saline_example_1/depth.avi"]) == {
        "saline_example_0/depth.avi": "saline_example_0", "cohort1/saline_example_1/depth.avi": "saline_example_1"}
    # two folders of one name: the folder above tells them apart
    assert session_labels(["a/mouse/depth.avi", "b/mouse/depth.avi"]) == {
        "a/mouse/depth.avi": "a/mouse", "b/mouse/depth.avi": "b/mouse"}
    # two recordings in one folder keep their files; one in the project folder is its file
    assert session_labels(["day1/one.avi", "day1/two.avi", "depth.dat"]) == {
        "day1/one.avi": "day1/one.avi", "day1/two.avi": "day1/two.avi", "depth.dat": "depth.dat"}


def test_the_gui_help_names_no_command_line_values(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO[:1])

    widget = _open(project, in_folder)

    helps = {f["key"]: f["help"] for s in widget.sections for f in s["fields"]}
    assert helps["cluster_type"] == "Where the work runs: on this computer, or as jobs on a SLURM cluster."
    for key, text in helps.items():
        for value in ("(local)", "(slurm)", "16GB", "4:00:00", "auto"):
            assert value not in text, (key, text)


def _facts(widget):
    return {fact["label"]: fact["value"] for fact in widget.facts}


def test_this_project_shows_the_crop_and_the_animals_as_facts(tmp_path, raw_sessions, in_folder):
    project = small_project(tmp_path / "project", raw_sessions, TWO)

    widget = _open(project, in_folder)
    assert _facts(widget) == {"Crop": "Measured when extraction starts.",
                              "Animal size": "Measured when extraction starts."}
    assert all(fact["help"] for fact in widget.facts)
    assert not any(field["key"] in ("crop_size", "max_height", "use_tracking_model")
                   for section in widget.sections for field in section["fields"])

    cache_probe(project, f"{TWO[0]}/depth.avi", pixel_size_mm=1.25, crop_size_px=80)
    widget.refresh()
    so_far = " (1 of 2 recordings measured so far)"
    assert _facts(widget) == {"Crop": f"80 by 80 pixels at 1.25 mm a pixel, 100 mm across{so_far}",
                              "Animal size": f"Mouse-sized, in the one recording{so_far}"}

    cache_probe(project, f"{TWO[1]}/depth.avi", pixel_size_mm=2.5, crop_size_px=80, grid_scale=0.45)
    widget.refresh()
    assert _facts(widget) == {"Crop": "80 by 80 pixels at 2.50 mm a pixel, 200 mm across",
                              "Animal size": "Mouse-sized in 1 recording, rat-sized in 1 recording"}


def test_a_recording_whose_animal_cannot_be_measured_shows_it_cant_be_extracted(tmp_path, raw_sessions, in_folder):
    """Its row carries the error its startup probe failed with and the fix; the button counts only the recording
    to extract, and "This project" counts it as failed, not as still to measure."""
    from moseq2_app.notebook.extract import FAILING_TITLE
    from moseq2_extract import project as extraction

    project = small_project(tmp_path / "project", raw_sessions, TWO[:1])
    cache_probe(project, f"{TWO[0]}/depth.avi")
    broken = Path(project.folder) / "broken" / "depth.avi"
    broken.parent.mkdir()
    broken.write_bytes(b"not a video")
    extraction.measure_probes(project)
    failed = extraction.probe_failure(project, broken)

    widget = _open(project, in_folder)

    rows = {r["id"]: r for r in widget.recordings}
    assert {key: r["plan"] for key, r in rows.items()} == {"broken/depth.avi": "failing", f"{TWO[0]}/depth.avi": "new"}
    problem = rows["broken/depth.avi"]["problem"]
    assert (problem["title"], problem["text"], problem["fix"]) == (FAILING_TITLE, failed.headline, failed.fix)
    assert rows[f"{TWO[0]}/depth.avi"]["problem"] == {}
    assert widget._items() == [f"{TWO[0]}/depth.avi"]
    assert _facts(widget)["Animal size"] == ("Mouse-sized, in the one recording (1 of 2 recordings measured; "
                                             "measuring 1 failed)")


def test_the_facts_name_one_size_class_over_every_recording():
    from moseq2_app.notebook.extract import project_facts

    facts = {"crop": {"pixel_size_mm": 1.0, "crop_size_px": 80}, "scales": {"mice": 4}, "measured": 4,
             "recordings": 4}
    assert project_facts(facts)[1]["value"] == "Mouse-sized, in all 4 recordings"
    facts = {**facts, "scales": {"rats": 1, "mice": 3}}
    assert project_facts(facts)[1]["value"] == "Mouse-sized in 3 recordings, rat-sized in 1 recording"
    facts = {**facts, "measured": 2, "failed": 1}
    assert project_facts(facts)[0]["value"].endswith(" (2 of 4 recordings measured so far; measuring 1 failed)")
