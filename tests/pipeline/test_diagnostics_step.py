"""The notebook's Extraction diagnostics step: ``from moseq2_app.notebook import diagnostics`` then ``diagnostics()``.

Running the cell compares every extracted recording, as 1.x's QC cell did
(today's outlier test and per-recording tests, ``moseq2_app.roi.validation``),
and opens a GUI showing the recordings that extracted unusually, each with why
in a plain sentence, a 20-second clip and a switch to leave it out, then how
every recording compares. The comparison is saved as a figure, the clips and a
list of what was found under ``_diagnostics/``. Saving the switches writes the
project's ``exclude``, the list Setup's recording checklist shows, and every
open GUI reads it again. ``moseq2 check-extractions`` runs the same check and
prints what it found.

Each test works on a copy of the extracted chain's sessions (``config.yaml``,
``moseq2-project.yaml`` and ``aggregate_results/``), so nothing it writes or
damages reaches the chain.
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

import av
import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_common.bookkeeping import load
from moseq2_common.project import Project, read_exclude
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml
from video import count_frames, index_is_at_the_front, probe

#: The chain's recordings, as their sessions are keyed.
KEYS = ["amphetamine_example_0/depth.avi", "amphetamine_example_1/depth.avi", "saline_example_0/depth.avi",
        "saline_example_1/depth.avi"]
#: Frames of the first recording to make unmeasurable: a tenth of its 600.
UNMEASURABLE = 60


@pytest.fixture
def in_folder():
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


@pytest.fixture
def sessions(tmp_path, extracted):
    """A project holding a copy of the chain's extracted sessions, without the recordings."""
    root = tmp_path / "project"
    root.mkdir()
    for name in ("config.yaml", "moseq2-project.yaml"):
        shutil.copy2(Path(extracted) / name, root / name)
    shutil.copytree(Path(extracted) / "aggregate_results", root / "aggregate_results")
    return Project.at(root)


def session_h5(project: Project, key: str) -> Path:
    return Path(project.folder) / load(project).sessions[key].folder / "results.h5"


def unmeasurable(project: Project, key: str, frames: int = UNMEASURABLE) -> None:
    """Make the first ``frames`` frames of ``key``'s extraction unmeasurable: its scalars NaN, as a frame the
    extraction could not measure is on disk."""
    with h5py.File(session_h5(project, key), "r+") as f:
        for scalar in f["scalars"]:
            values = f[f"scalars/{scalar}"][:]
            values[:frames] = np.nan
            f[f"scalars/{scalar}"][:] = values


def check(project: Project):
    from moseq2_app.diagnostics import check_extractions

    return check_extractions(project)


def flagged(found) -> dict:
    return {f.key: f for f in found.flagged}


def todays_qc(project: Project):
    """What 1.x's QC cell (``validate_extractions``) computed on ``project``: the flags of each session, keyed
    by uuid, after the outlier test and the per-session tests, and the scalar table."""
    from moseq2_app.gui.progress import get_session_paths
    from moseq2_app.roi import validation

    paths = get_session_paths(str(project.folder), extracted=True)
    status = validation.make_session_status_dicts(paths)
    scalars = validation.get_scalar_df(paths)
    status = validation.get_scalar_anomaly_sessions(scalars, status)
    return validation.run_validation_tests(scalars, status), scalars


# ------------------------------------------------------------------ what it finds


def test_flags_what_todays_outlier_test_flags(sessions):
    """The same sessions as 1.x's QC cell, each percentage in its sentence, and each recording's numbers the
    means of its scalars (speed per second, from mm per frame)."""
    from moseq2_app.diagnostics import MEASURES

    unmeasurable(sessions, KEYS[0])
    found = check(sessions)
    status, scalars = todays_qc(sessions)

    uuids = {s.uuid: key for key, s in load(sessions).sessions.items()}
    raised = {uuids[uuid]: flags for uuid, flags in status.items()
              if any(value for name, value in flags.items() if name != "metadata")}
    assert set(flagged(found)) == set(raised)
    assert KEYS[0] in raised
    percentages = {"dropped_frames": "{}% of its frames are missing",
                   "missing": "The mouse isn't found in {}% of its frames",
                   "stationary": "The mouse barely moves in {}% of its frames",
                   "size_anomaly": "The mouse looks very small in {}% of its frames",
                   "corrupted": "{}% of its frames couldn't be measured"}
    for key, flags in raised.items():
        for name, sentence in percentages.items():
            if flags[name]:
                assert sentence.format(round(100 * flags[name])) in flagged(found)[key].reasons, (key, name)
    assert "10% of its frames couldn't be measured" in flagged(found)[KEYS[0]].reasons

    means = scalars.groupby("uuid").mean(numeric_only=True)
    assert sorted(found.values) == KEYS
    for uuid, key in uuids.items():
        for measure in MEASURES:
            expected = means.loc[uuid, measure["key"]] * (30 if measure["per_second"] else 1)
            assert found.values[key][measure["key"]] == pytest.approx(expected, rel=1e-9), (key, measure["key"])


def test_each_reason_is_a_plain_sentence():
    """W24, word for word, in this order."""
    from moseq2_app.diagnostics import reasons

    stands_out = {
        ("area_mm", True): "Looks bigger than in the other recordings",
        ("area_mm", False): "Looks smaller than in the other recordings",
        ("length_mm", True): "Looks longer than in the other recordings",
        ("length_mm", False): "Looks shorter than in the other recordings",
        ("height_ave_mm", True): "Looks taller than in the other recordings",
        ("height_ave_mm", False): "Looks flatter than in the other recordings",
        ("velocity_2d_mm", True): "Moves faster than in the other recordings",
        ("velocity_2d_mm", False): "Moves slower than in the other recordings",
    }
    for (measure, higher), sentence in stands_out.items():
        assert reasons({"scalar_anomaly": True}, standing_out=measure, higher=higher) == [sentence]

    assert reasons({"dropped_frames": 0.12}) == ["12% of its frames are missing"]
    assert reasons({"missing": 0.25}) == ["The mouse isn't found in 25% of its frames"]
    assert reasons({"stationary": 0.5}) == ["The mouse barely moves in 50% of its frames"]
    assert reasons({"size_anomaly": 0.0517}) == ["The mouse looks very small in 5% of its frames"]
    assert reasons({"corrupted": 0.1}) == ["10% of its frames couldn't be measured"]
    assert reasons({}, no_mouse=True) == ["No mouse in its first frames"]
    assert reasons({"scalar_anomaly": False, "dropped_frames": False, "metadata": {}}) == []

    every = {"scalar_anomaly": True, "dropped_frames": 0.06, "missing": 0.07, "stationary": 0.08,
             "size_anomaly": 0.09, "corrupted": 0.11}
    assert reasons(every, standing_out="velocity_2d_mm", higher=False, no_mouse=True) == [
        "Moves slower than in the other recordings", "6% of its frames are missing",
        "The mouse isn't found in 7% of its frames", "The mouse barely moves in 8% of its frames",
        "The mouse looks very small in 9% of its frames", "11% of its frames couldn't be measured",
        "No mouse in its first frames"]
    # a share that rounds to all or nothing still says it is some and not all
    assert reasons({"missing": 0.996}) == ["The mouse isn't found in 99% of its frames"]


def test_a_session_with_no_mouse_is_flagged(sessions):
    """R13: a session whose first frames hold nothing above mouse_threshold stays listed, and diagnostics
    flags it; the threshold is DiagnosticsOptions', read from config.yaml's extract section."""
    with h5py.File(session_h5(sessions, KEYS[2]), "r+") as f:
        f["frames"][:] = 0

    found = check(sessions)

    assert "No mouse in its first frames" in flagged(found)[KEYS[2]].reasons
    assert all("No mouse in its first frames" not in f.reasons for f in found.flagged if f.key != KEYS[2])
    assert KEYS[2] in load(sessions).sessions


def test_unfinished_extractions_say_what_to_do(sessions):
    """W25 before anything is compared or written, naming the included sessions with no extraction; a session
    left out is not waited for."""
    from moseq2_app.diagnostics import check_extractions
    from moseq2_common.errors import ExpectedError
    from moseq2_common.options import save_settings
    from moseq2_extract.options import ProjectOptions

    for key in KEYS[2:]:
        session_h5(sessions, key).unlink()

    with pytest.raises(ExpectedError) as raised:
        check_extractions(sessions)

    assert raised.value.message == (f"Diagnostics compares every recording, and 2 haven't finished extracting: "
                                     f"{KEYS[2]}, {KEYS[3]}.")
    assert raised.value.fix == ("wait for Extract to finish, or run it again for the ones that failed, then run "
                                "this cell again.")
    assert raised.value.command_line_fix == ("wait for `moseq2 extract` to finish, or run it again for the ones that "
                                             "failed, then run `moseq2 check-extractions` again.")
    assert not (Path(sessions.folder) / "_diagnostics").exists()

    save_settings(sessions, ProjectOptions, {"exclude": [KEYS[3]]})
    with pytest.raises(ExpectedError) as raised:
        check_extractions(sessions)
    assert raised.value.message == (f"Diagnostics compares every recording, and 1 hasn't finished extracting: "
                                    f"{KEYS[2]}.")


def test_with_nothing_extracted_w25_names_only_the_recordings_not_left_out(sessions):
    """A recording left out is never waited for, also before any recording has been extracted."""
    from moseq2_app.diagnostics import check_extractions
    from moseq2_common.errors import ExpectedError
    from moseq2_common.options import save_settings
    from moseq2_extract.options import ProjectOptions

    for key in KEYS:
        session_h5(sessions, key).unlink()
    save_settings(sessions, ProjectOptions, {"exclude": [KEYS[3]]})

    with pytest.raises(ExpectedError) as raised:
        check_extractions(sessions)

    assert raised.value.message == (f"Diagnostics compares every recording, and 3 haven't finished extracting: "
                                    f"{KEYS[0]}, {KEYS[1]}, {KEYS[2]}.")


def test_a_run_holds_the_steps_lock(sessions):
    """Two runs at once, in two notebook tabs or a tab and ``moseq2 check-extractions``, would write the same
    files: a run started while another holds the step's lock is refused (W8) before it writes anything."""
    import json

    from moseq2_common.errors import StepRunning

    lock = Path(sessions.folder) / ".moseq2" / "check-extractions.running"
    lock.parent.mkdir()
    lock.write_text(json.dumps({"pid": 1, "host": "another-computer", "started": "2026-11-23T09:00:00-05:00",
                                "where": "notebook"}))

    with pytest.raises(StepRunning) as refused:
        check(sessions)

    assert str(refused.value).startswith("Extraction diagnostics is already running in this project: it was "
                                         "started at ")
    assert not (Path(sessions.folder) / "_diagnostics").exists()
    lock.unlink()
    check(sessions)
    assert not lock.exists()


# ------------------------------------------------------------------ what it saves


def test_a_clip_per_flagged_recording_plays_in_a_browser(sessions):
    """Each flagged recording gets a clip of its extraction's movie that a browser plays: H.264, 4:2:0, the
    index before the frames, even dimensions; 20 seconds from the middle of a longer movie, or the whole movie
    when it is shorter. A clip of a recording not flagged now is removed."""
    from moseq2_common.video import write_frames_preview

    unmeasurable(sessions, KEYS[0])
    unmeasurable(sessions, KEYS[1])
    # 45 s, dark for its first half and bright for its second: its middle 20 s start dark and end bright
    long_movie = session_h5(sessions, KEYS[1]).with_suffix(".mp4")
    frames = np.zeros((45 * 30, 32, 48), np.float32)
    frames[len(frames) // 2:] = 60
    write_frames_preview(str(long_movie), frames, fps=30)
    stale = Path(sessions.folder) / "_diagnostics" / "clips" / "no_longer_flagged.mp4"
    stale.parent.mkdir(parents=True)
    shutil.copy2(long_movie, stale)

    found = check(sessions)

    whole = flagged(found)[KEYS[0]].clip
    cut = flagged(found)[KEYS[1]].clip
    for clip in (whole, cut):
        assert clip.is_file() and clip.parent == stale.parent
        assert probe(clip) == ["h264", "yuv420p"]
        assert index_is_at_the_front(clip)
        width, height = probe(clip, ("width", "height"))
        assert width % 2 == 0 and height % 2 == 0
    assert count_frames(whole) == count_frames(session_h5(sessions, KEYS[0]).with_suffix(".mp4"))
    assert count_frames(cut) == 20 * 30
    with av.open(str(cut)) as container:
        brightness = [float(frame.to_ndarray(format="gray").mean()) for frame in container.decode(video=0)]
    assert brightness[0] < 50 < brightness[-1]
    assert not stale.exists()


def test_the_comparison_chart_is_saved(sessions):
    """R21: the chart the GUI draws is saved as a PNG and a PDF with the run's record beside them, and the list
    of what was found beside it."""
    unmeasurable(sessions, KEYS[0])
    found = check(sessions)

    folder = Path(sessions.folder) / "_diagnostics"
    assert found.figure == [folder / "how_recordings_compare.png", folder / "how_recordings_compare.pdf"]
    assert found.figure[0].read_bytes().startswith(b"\x89PNG")
    assert found.figure[1].read_bytes().startswith(b"%PDF")
    record = read_record(found.figure[0])
    assert record["step"] == "check-extractions"
    assert record["options"] == {"mouse_threshold": 0}
    assert sorted(Path(i["path"]).parent.name for i in record["inputs"]) == sorted(
        Path(load(sessions).sessions[key].folder).name for key in KEYS)

    listed = read_yaml(str(folder / "flagged.yaml"))
    assert listed["flagged"][KEYS[0]]["reasons"] == flagged(found)[KEYS[0]].reasons
    assert listed["flagged"][KEYS[0]]["clip"] == f"_diagnostics/clips/{flagged(found)[KEYS[0]].clip.name}"
    assert sorted(listed["recordings"]) == KEYS
    assert read_record(folder / "flagged.yaml")["step"] == "check-extractions"


# ------------------------------------------------------------------ the GUI


def test_leave_out_saves_exclude_and_updates_setup(tmp_path, extracted, in_folder):
    """The cell opens on the flagged recordings; Save writes the switches to the project's exclude, the list
    Setup's recording checklist shows, and every GUI open on the project reads it again: a second Extraction
    diagnostics GUI shows the recording left out, and the Extract GUI no longer plans it."""
    from moseq2_app.notebook import diagnostics, extract
    from moseq2_extract.options import ProjectOptions

    project = Project.at(tmp_path / "project")
    shutil.copytree(extracted, project.folder, ignore=shutil.ignore_patterns("_pca", "models", "_diagnostics"))
    unmeasurable(project, KEYS[0])
    in_folder(project.folder)
    widget = diagnostics()
    other = diagnostics()
    extraction = extract()

    assert widget.problem == {}
    assert [r["id"] for r in widget.recordings if r["reasons"]] == [f.key for f in check(project).flagged]
    card = next(r for r in widget.recordings if r["id"] == KEYS[0])
    assert card["label"] == "amphetamine_example_0" and card["clip"] is True
    assert KEYS[0] not in widget.left_out and KEYS[0] in [r["id"] for r in extraction.recordings]

    widget._on_msg(widget, {"action": "save", "left_out": [KEYS[0]]}, [])

    assert read_exclude(project) == [KEYS[0]]
    assert ProjectOptions.resolve(read_yaml(str(project.config_file))).exclude == (KEYS[0],)
    assert widget.saved_at.startswith("at ")
    assert widget.left_out == other.left_out == [KEYS[0]]
    assert KEYS[0] not in [r["id"] for r in extraction.recordings]


@pytest.fixture
def comparisons(monkeypatch):
    """How many times the recordings were compared: the calls to the outlier test's scalar table."""
    from moseq2_app.roi import validation

    calls = []
    real = validation.get_scalar_df

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(validation, "get_scalar_df", counted)
    return calls


def test_the_gui_shows_the_saved_result_while_it_is_up_to_date(sessions, in_folder, comparisons):
    """Opening the GUI again, and saving its Leave out switches, which every open GUI then reads, show what the
    last run saved: nothing is compared or written again while the extractions and the threshold are the ones
    it was made from."""
    from moseq2_app.notebook import diagnostics

    unmeasurable(sessions, KEYS[0])
    in_folder(sessions.folder)
    first = diagnostics()
    listed = Path(sessions.folder) / "_diagnostics" / "flagged.yaml"
    saved = read_record(listed)
    assert len(comparisons) == 1

    again = diagnostics()
    again._on_msg(again, {"action": "save", "left_out": [KEYS[0]]}, [])

    assert len(comparisons) == 1
    assert read_record(listed) == saved
    assert again.problem == {} and first.problem == {}
    assert again.recordings == first.recordings
    assert [r["id"] for r in again.recordings if r["reasons"]] == [f.key for f in flagged(check(sessions)).values()]
    assert again.left_out == first.left_out == [KEYS[0]]
    assert again._clips == first._clips and again._clips


def test_the_gui_compares_again_when_the_threshold_or_an_extraction_changed(sessions, in_folder, comparisons):
    """A new mouse_threshold in config.yaml, or a recording extracted again, makes the saved result out of date;
    the GUI then compares the recordings again."""
    from moseq2_app.notebook import diagnostics
    from moseq2_common.records import write_h5_record
    from moseq2_common.yaml import write_config

    in_folder(sessions.folder)
    diagnostics()
    assert len(comparisons) == 1

    data = read_yaml(str(sessions.config_file))
    data["extract"]["mouse_threshold"] = 1000
    write_config(data, str(sessions.config_file))
    widget = diagnostics()

    assert len(comparisons) == 2
    assert all("No mouse in its first frames" in r["reasons"] for r in widget.recordings)

    h5 = session_h5(sessions, KEYS[1])
    record = read_record(h5)
    record["started"] = "2030-01-01T09:00:00-05:00"
    with h5py.File(h5, "a") as f:
        write_h5_record(f, record)
    diagnostics()

    assert len(comparisons) == 3


def test_the_gui_sends_a_flagged_recordings_clip(sessions, in_folder):
    """Watch asks for the clip; the GUI answers with its bytes, so the page plays it from wherever the
    notebook server's files are."""
    from moseq2_app.notebook import diagnostics

    unmeasurable(sessions, KEYS[0])
    in_folder(sessions.folder)
    widget = diagnostics()
    sent = []
    widget.send = lambda content, buffers=None: sent.append((content, buffers))

    widget._on_msg(widget, {"action": "clip", "id": KEYS[0]}, [])

    content, buffers = sent[-1]
    assert content == {"clip": KEYS[0]}
    assert bytes(buffers[0]) == flagged(check(sessions))[KEYS[0]].clip.read_bytes()


def test_unfinished_extractions_are_a_problem_panel(sessions, in_folder):
    from moseq2_app.notebook import diagnostics

    session_h5(sessions, KEYS[3]).unlink()
    in_folder(sessions.folder)
    widget = diagnostics()

    assert widget.problem["kind"] == "expected"
    assert widget.problem["title"].startswith("Diagnostics compares every recording, and 1 hasn't finished")
    assert widget.problem["fix"].endswith("then run this cell again.")
    assert widget.recordings == []


# ------------------------------------------------------------------ the command line


def test_moseq2_check_extractions_prints_the_flagged_recordings_and_where_the_files_are(sessions, in_folder):
    from moseq2_app.cli import cli

    unmeasurable(sessions, KEYS[0])
    in_folder(sessions.folder)
    result = CliRunner().invoke(cli, ["check-extractions"], prog_name="moseq2")

    assert result.exit_code == 0, result.output
    found = check(sessions)
    lines = result.stderr.splitlines()
    n = len(found.flagged)
    assert lines[0] == (f"{n} of 4 recordings extracted unusually. Watch each one's clip and decide whether to leave "
                        "it out; most turn out fine.")
    for item in found.flagged:
        assert f"Warning: {item.key}: {'; '.join(item.reasons)}. Its clip: _diagnostics/clips/{item.clip.name}" \
            in lines
    assert ("How every recording compares: _diagnostics/how_recordings_compare.png (and .pdf). What was found: "
            "_diagnostics/flagged.yaml.") in lines
    assert lines[-1] == ("To leave a recording out of every step after extraction, run "
                         "`moseq2 setup --exclude RECORDING`.")


def test_moseq2_check_extractions_saves_a_typed_mouse_threshold(sessions, in_folder):
    """R15: a setting typed is saved before the run; a threshold above every recording's height flags every
    recording as holding no mouse."""
    from moseq2_app.cli import cli

    in_folder(sessions.folder)
    result = CliRunner().invoke(cli, ["check-extractions", "--mouse-threshold", "1000"], prog_name="moseq2")

    assert result.exit_code == 0, result.output
    assert read_yaml(str(sessions.config_file))["extract"]["mouse_threshold"] == 1000
    assert all(f"Warning: {key}: " in result.stderr and "No mouse in its first frames" in result.stderr
               for key in KEYS)


def test_moseq2_check_extractions_before_extraction_finished_exits_1(sessions, in_folder):
    from moseq2_app.cli import cli

    session_h5(sessions, KEYS[1]).unlink()
    in_folder(sessions.folder)
    result = CliRunner().invoke(cli, ["check-extractions"], prog_name="moseq2")

    assert result.exit_code == 1
    assert result.stderr == (f"Error: Diagnostics compares every recording, and 1 hasn't finished extracting: "
                             f"{KEYS[1]}.\nTo fix it: wait for `moseq2 extract` to finish, or run it again for the "
                             "ones that failed, then run `moseq2 check-extractions` again.\n")


def test_values_are_plain_numbers_the_page_can_draw(sessions, in_folder):
    """A recording with no measurable frame has no mean; the page is sent no NaN, which JSON cannot carry."""
    from moseq2_app.notebook import diagnostics

    unmeasurable(sessions, KEYS[0], frames=600)
    in_folder(sessions.folder)
    widget = diagnostics()

    values = next(r["values"] for r in widget.recordings if r["id"] == KEYS[0])
    assert all(value is None or math.isfinite(value) for value in values.values())
