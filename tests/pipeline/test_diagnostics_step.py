"""The notebook's Extraction diagnostics step: ``from moseq2_app.notebook import diagnostics`` then ``diagnostics()``.

Running the cell compares every extracted recording, as 1.x's QC cell did
(today's outlier test and per-recording tests, ``moseq2_app.validation``),
and opens a GUI showing the recordings worth looking at first, each with why
in a plain sentence, "Show extraction" and a switch between keeping it and
leaving it out; how every recording compares; any recording's measures frame by
frame; and two-panel clips of any stretch, made on request and sent to the page
as bytes. The comparison is saved as a figure, a clip of each flagged recording
and a list of what was found under ``_diagnostics/``, and the numbers behind the
page as the step's exports. Saving the switches writes the project's
``exclude``, the list Setup's recording checklist shows, and every open GUI
reads it again. ``moseq2 check-extractions`` runs the same check and prints what
it found.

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
from moseq2_common.exports import export_files, export_folder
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
    from moseq2_app import validation

    # each session's movie, in its folder in aggregate_results/
    paths = {movie.parent.name: str(movie)
             for movie in sorted((Path(project.folder) / "aggregate_results").glob("*/results.mp4"))}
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
                   "missing": "The animal isn't found in {}% of its frames",
                   "stationary": "The animal barely moves in {}% of its frames",
                   "size_anomaly": "The animal looks very small in {}% of its frames",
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
    assert reasons({"missing": 0.25}) == ["The animal isn't found in 25% of its frames"]
    assert reasons({"stationary": 0.5}) == ["The animal barely moves in 50% of its frames"]
    assert reasons({"size_anomaly": 0.0517}) == ["The animal looks very small in 5% of its frames"]
    assert reasons({"corrupted": 0.1}) == ["10% of its frames couldn't be measured"]
    assert reasons({}, no_mouse=True) == ["No animal in its first frames"]
    assert reasons({"scalar_anomaly": False, "dropped_frames": False, "metadata": {}}) == []

    every = {"scalar_anomaly": True, "dropped_frames": 0.06, "missing": 0.07, "stationary": 0.08,
             "size_anomaly": 0.09, "corrupted": 0.11}
    assert reasons(every, standing_out="velocity_2d_mm", higher=False, no_mouse=True) == [
        "Moves slower than in the other recordings", "6% of its frames are missing",
        "The animal isn't found in 7% of its frames", "The animal barely moves in 8% of its frames",
        "The animal looks very small in 9% of its frames", "11% of its frames couldn't be measured",
        "No animal in its first frames"]
    # a share that rounds to all or nothing still says it is some and not all
    assert reasons({"missing": 0.996}) == ["The animal isn't found in 99% of its frames"]


def test_a_session_with_no_mouse_is_flagged(sessions):
    """R13: a session whose first frames hold nothing above mouse_threshold stays listed, and diagnostics
    flags it; the threshold is DiagnosticsOptions', read from config.yaml's extract section."""
    with h5py.File(session_h5(sessions, KEYS[2]), "r+") as f:
        f["frames"][:] = 0

    found = check(sessions)

    assert "No animal in its first frames" in flagged(found)[KEYS[2]].reasons
    assert all("No animal in its first frames" not in f.reasons for f in found.flagged if f.key != KEYS[2])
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

    assert raised.value.message == (f"Diagnostics compares every included recording, and {KEYS[2]} and {KEYS[3]} "
                                    "haven't finished extracting.")
    assert raised.value.fix == ("wait for Extract to finish, or run it again for any that failed. To leave them out "
                                "instead, untick them in Setup's recording list (step 1). Then run this cell "
                                "again.")
    assert raised.value.command_line_fix == ("wait for `moseq2 extract` to finish, or run it again for any that "
                                             "failed. To leave them out instead, run `moseq2 setup --exclude "
                                             "RECORDING` for each. Then run `moseq2 check-extractions` again.")
    assert raised.value.items == []  # two stay in the sentence
    assert not (Path(sessions.folder) / "_diagnostics").exists()

    save_settings(sessions, ProjectOptions, {"exclude": [KEYS[3]]})
    with pytest.raises(ExpectedError) as raised:
        check_extractions(sessions)
    assert raised.value.message == (f"Diagnostics compares every included recording, and {KEYS[2]} hasn't finished "
                                    "extracting.")
    assert raised.value.fix == ("wait for Extract to finish, or run it again if it failed. To leave the recording "
                                "out instead, untick it in Setup's recording list (step 1). Then run this cell "
                                "again.")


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

    assert raised.value.message == ("Diagnostics compares every included recording, and the 3 listed below haven't "
                                    "finished extracting.")
    assert raised.value.items == KEYS[:3]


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
                                         "started on 2026-11-23 at ")
    assert not (Path(sessions.folder) / "_diagnostics").exists()
    lock.unlink()
    check(sessions)
    assert not lock.exists()


# ------------------------------------------------------------------ what it saves


def test_a_clip_per_flagged_recording_plays_in_a_browser(sessions):
    """Each flagged recording gets a clip of its extraction that a browser plays: H.264, 4:2:0, the index before
    the frames, even dimensions; its movie scaled to 320 pixels high beside the cropped mouse enlarged to 320 square,
    the whole of a recording no longer than 20 seconds. A clip of a recording not flagged now is removed, and a
    clip cut another way is cut again."""
    from moseq2_app.diagnostics import CLIP_GAP, CLIP_HEIGHT

    unmeasurable(sessions, KEYS[0])
    unmeasurable(sessions, KEYS[1])
    clips = Path(sessions.folder) / "_diagnostics" / "clips"
    clips.mkdir(parents=True)
    stale = clips / "no_longer_flagged.mp4"
    shutil.copy2(session_h5(sessions, KEYS[1]).with_suffix(".mp4"), stale)
    cut_before = clips / f"{Path(load(sessions).sessions[KEYS[0]].folder).name}.mp4"
    shutil.copy2(session_h5(sessions, KEYS[0]).with_suffix(".mp4"), cut_before)  # one panel, with no record

    found = check(sessions)

    for key in KEYS[:2]:
        clip = flagged(found)[key].clip
        movie = session_h5(sessions, key).with_suffix(".mp4")
        assert clip.is_file() and clip.parent == clips
        assert probe(clip) == ["h264", "yuv420p"]
        assert index_is_at_the_front(clip)
        movie_width, movie_height = probe(movie, ("width", "height"))
        left = round(movie_width * CLIP_HEIGHT / movie_height / 2) * 2
        assert probe(clip, ("width", "height")) == [left + CLIP_GAP + CLIP_HEIGHT, CLIP_HEIGHT]
        assert count_frames(clip) == count_frames(movie) == 600
        assert read_record(clip)["options"]["panels"] == ["movie", "cropped mouse"]
    assert flagged(found)[KEYS[0]].clip == cut_before
    assert not stale.exists()


def _recording(folder: Path, seconds: int = 45, fps: int = 30) -> Path:
    """An extraction (``results.h5``) and its movie (``results.mp4``) of ``seconds``, the floor bare for the first
    half and a 60 mm block in the second, in the movie and the cropped mouse alike; scalars that make each per-frame
    measure known: area 1000 + frame, speed 2 mm per frame, the heading turning a degree a frame across a half
    turn, a frame dropped at frame 100."""
    from moseq2_common.video import write_frames_preview

    folder.mkdir(parents=True)
    n = seconds * fps
    depth = np.zeros((n, 64, 96), np.float32)
    depth[n // 2:, 16:48, 24:72] = 60
    write_frames_preview(str(folder / "results.mp4"), depth, fps=fps, depth_max=120)
    crops = np.zeros((n, 80, 80), np.uint8)
    crops[n // 2:, 20:60, 10:70] = 60
    times = np.arange(n, dtype=np.float64) * 1000 / fps
    times[100:] += 1000 / fps
    angle = np.radians(170 + np.arange(n) % 360)
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    with h5py.File(folder / "results.h5", "w") as f:
        f["frames"] = crops
        f["timestamps"] = times
        f["metadata/fps"] = float(fps)
        scalars = {"area_mm": 1000 + np.arange(n, dtype=np.float64), "velocity_2d_mm": np.full(n, 2.0),
                   "angle": angle, "height_ave_mm": np.full(n, 30.0)}
        scalars["area_mm"][5] = np.nan
        for name, values in scalars.items():
            f[f"scalars/{name}"] = values
    return folder / "results.h5"


def _panels(clip: Path, left: int):
    """Each frame's brightness in the clip's two panels: the movie's, then the cropped mouse's."""
    from moseq2_app.diagnostics import CLIP_GAP

    with av.open(str(clip)) as container:
        frames = [frame.to_ndarray(format="gray") for frame in container.decode(video=0)]
    return [(float(f[:, :left].mean()), float(f[:, left + CLIP_GAP:].mean())) for f in frames]


def test_a_clip_shows_the_movie_and_the_cropped_mouse_in_step(tmp_path):
    """A clip shows the stretch asked for of both, frame for frame: from the middle of a 45 s recording, 20 s that
    start on the bare floor and end on the block in both panels; from 20 s in, 10 s that change part way; and one
    that is no longer wanted is abandoned and leaves nothing behind."""
    from moseq2_app.diagnostics import ClipStopped, write_clip

    h5 = _recording(tmp_path / "session")
    middle = tmp_path / "middle.mp4"

    assert write_clip(h5, middle) == pytest.approx(12.5)
    assert probe(middle) == ["h264", "yuv420p"] and index_is_at_the_front(middle)
    assert probe(middle, ("width", "height")) == [480 + 4 + 320, 320]
    brightness = _panels(middle, 480)
    assert len(brightness) == 600
    assert brightness[0][0] < brightness[-1][0] - 10 and brightness[0][1] < brightness[-1][1] - 10
    # the block arrives 22.5 s in, frame 300 of a clip from 12.5 s, in both panels at once
    changed = [i for i in range(1, 600) if brightness[i][0] - brightness[i - 1][0] > 5]
    assert changed and abs(changed[0] - 300) <= 1
    assert [i for i in range(1, 600) if brightness[i][1] - brightness[i - 1][1] > 5] == [300]

    later = tmp_path / "later.mp4"
    assert write_clip(h5, later, start=20, seconds=10) == pytest.approx(20)
    assert count_frames(later) == 300
    brightness = _panels(later, 480)
    assert [i for i in range(1, 300) if brightness[i][1] - brightness[i - 1][1] > 5] == [75]

    abandoned = tmp_path / "abandoned.mp4"
    asked = []
    with pytest.raises(ClipStopped):
        write_clip(h5, abandoned, start=0, seconds=10, stop=lambda: asked.append(1) or len(asked) > 20)
    assert not abandoned.exists() and not list(tmp_path.glob(".abandoned*"))


# ------------------------------------------------------------------ the per-frame measures


def test_each_per_frame_measure_is_in_its_unit(tmp_path):
    """The timeline's measures, read from the extraction: speed per second from mm per frame, the turning speed
    the shorter way round, the time between frames in ms, NaN where a frame has none or the extraction lacks the
    scalar."""
    from moseq2_app.diagnostics import FRAME_MEASURES, frame_series

    h5 = _recording(tmp_path / "session", seconds=20)

    area = frame_series(h5, "area_mm")
    assert area.fps == 30 and area.values.dtype == np.float32 and len(area.values) == 600
    assert np.isnan(area.values[5]) and area.values[6] == 1006
    assert np.all(frame_series(h5, "velocity_2d_mm").values == 60)
    turning = frame_series(h5, "turning").values
    assert np.isnan(turning[0]) and np.allclose(turning[1:], 30, atol=1e-3)  # a degree a frame, across a half turn
    gaps = frame_series(h5, "frame_gap").values
    assert np.isnan(gaps[0]) and gaps[100] == pytest.approx(2000 / 30) and gaps[99] == pytest.approx(1000 / 30)
    assert np.all(np.isnan(frame_series(h5, "width_mm").values)) and len(frame_series(h5, "width_mm").values) == 600
    assert [m["key"] for m in FRAME_MEASURES][:4] == ["area_mm", "length_mm", "width_mm", "height_ave_mm"]
    with pytest.raises(ValueError, match="'nose' is not a per-frame measure"):
        frame_series(h5, "nose")


def test_frames_where_the_mouse_was_lost_have_no_value(tmp_path):
    """The extraction stores the area and height of a frame where it lost the animal as 0: the timeline leaves those
    frames out, as the typical range does, and only the time between frames keeps a value there."""
    from moseq2_app.diagnostics import FOUND, frame_series, typical_range

    h5 = _recording(tmp_path / "session", seconds=20)
    found = np.ones(600, bool)
    found[[10, 11, 300]] = False
    with h5py.File(h5, "r+") as f:
        f["scalars/area_mm"][[10, 11, 300]] = 0.0
        f.create_dataset(FOUND, data=found)

    area = frame_series(h5, "area_mm").values
    assert np.isnan(area[[5, 10, 11, 300]]).all() and np.isfinite(np.delete(area, [5, 10, 11, 300])).all()
    assert np.isnan(frame_series(h5, "velocity_2d_mm").values[[10, 11, 300]]).all()
    assert np.isnan(frame_series(h5, "turning").values[[10, 11, 12, 300, 301]]).all()
    assert np.isfinite(frame_series(h5, "frame_gap").values[[10, 11, 300]]).all()
    low, _ = typical_range([h5], "area_mm")
    assert low > 1000


def test_the_typical_range_is_the_middle_90_percent_of_every_frame(tmp_path):
    from moseq2_app.diagnostics import typical_range

    first = _recording(tmp_path / "a", seconds=20)
    second = _recording(tmp_path / "b", seconds=20)
    with h5py.File(second, "r+") as f:
        f["scalars/area_mm"][:] = 5000.0

    every = np.concatenate([1000 + np.delete(np.arange(600.0), 5), np.full(600, 5000.0)])
    assert typical_range([first, second], "area_mm") == pytest.approx(tuple(np.percentile(every, (5, 95))))
    assert typical_range([first], "width_mm") is None


def test_each_reason_points_at_the_measure_it_shows_on():
    """The timeline opens on the measure behind the first flagged recording's first reason."""
    from moseq2_app.diagnostics import measure_behind, reasons

    assert measure_behind("Looks taller than in the other recordings") == "height_ave_mm"
    assert measure_behind("Moves slower than in the other recordings") == "velocity_2d_mm"
    every = {"dropped_frames": 0.06, "missing": 0.07, "stationary": 0.08, "size_anomaly": 0.09, "corrupted": 0.11}
    assert [measure_behind(r) for r in reasons(every, no_mouse=True)] == [
        "frame_gap", "area_mm", "velocity_2d_mm", "area_mm", "area_mm", "height_ave_mm"]
    assert measure_behind("Something else") is None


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


def test_the_exports_hold_the_numbers_behind_the_page(sessions):
    """N23: each recording's means and whether it was flagged, the reasons, each per-frame measure's typical range,
    and every per-frame measure of each recording, as spreadsheet files in exports/check-extractions/."""
    import csv

    from moseq2_app.diagnostics import FRAME_MEASURES, frame_series, typical_range

    unmeasurable(sessions, KEYS[0])
    found = check(sessions)

    folder = export_folder(sessions, "check-extractions")
    labels = {key: Path(load(sessions).sessions[key].folder).name for key in KEYS}
    assert [p.name for p in export_files(sessions, "check-extractions")] == sorted(
        ["recordings.csv", "reasons.csv", "typical ranges.csv", *(f"frames {labels[key]}.csv" for key in KEYS)])

    def rows(name):
        with open(folder / name, encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    recordings = rows("recordings.csv")
    assert list(recordings[0]) == ["recording", "session", "flagged", "Mean animal area (mm²)", "Mean animal length (mm)",
                                   "Mean animal height (mm)", "Mean speed (mm/s)"]
    assert [(r["recording"], r["session"], r["flagged"]) for r in recordings] == [
        (labels[key], key, "yes" if key in flagged(found) else "no") for key in KEYS]
    assert float(recordings[1]["Mean speed (mm/s)"]) == round(found.values[KEYS[1]]["velocity_2d_mm"], 3)
    assert [(r["session"], r["reason"]) for r in rows("reasons.csv")] == [
        (item.key, reason) for item in found.flagged for reason in item.reasons]

    frames = rows(f"frames {labels[KEYS[1]]}.csv")
    assert len(frames) == 600
    assert list(frames[0]) == ["frame", "time (s)", *(f"{m['label']} ({m['unit']})" for m in FRAME_MEASURES)]
    speed = frame_series(session_h5(sessions, KEYS[1]), "velocity_2d_mm").values
    assert float(frames[300]["Speed (mm/s)"]) == pytest.approx(speed[300], abs=1e-3)
    assert frames[300]["time (s)"] == "10.0"
    assert rows(f"frames {labels[KEYS[0]]}.csv")[0]["Animal area (mm²)"] == ""  # a frame with no value

    ranges = {r["measure"]: r for r in rows("typical ranges.csv")}
    low, high = typical_range([session_h5(sessions, key) for key in KEYS], "area_mm")
    assert float(ranges["Animal area"]["5th percentile"]) == round(low, 3)
    assert float(ranges["Animal area"]["95th percentile"]) == round(high, 3)
    assert ranges["Animal area"]["unit"] == "mm²"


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
    assert card["label"] == "amphetamine_example_0" and card["movie"] is True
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
    from moseq2_app import validation

    calls = []
    real = validation.get_scalar_df

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(validation, "get_scalar_df", counted)
    return calls


def test_the_gui_shows_the_saved_result_while_it_is_up_to_date(sessions, in_folder, comparisons):
    """Opening the GUI again, which closes the one opened before, and saving its Leave out switches show what the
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
    assert first.comm is None
    again._on_msg(again, {"action": "save", "left_out": [KEYS[0]]}, [])

    assert len(comparisons) == 1
    assert read_record(listed) == saved
    assert again.problem == {} and first.problem == {}
    assert again.recordings == first.recordings
    assert [r["id"] for r in again.recordings if r["reasons"]] == [f.key for f in flagged(check(sessions)).values()]
    assert again.left_out == [KEYS[0]]
    assert again._h5s == first._h5s and sorted(again._h5s) == KEYS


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
    assert all("No animal in its first frames" in r["reasons"] for r in widget.recordings)

    h5 = session_h5(sessions, KEYS[1])
    record = read_record(h5)
    record["started"] = "2030-01-01T09:00:00-05:00"
    with h5py.File(h5, "a") as f:
        write_h5_record(f, record)
    diagnostics()

    assert len(comparisons) == 3


def test_a_missing_export_makes_the_gui_compare_again(sessions, in_folder, comparisons):
    """The exports are part of what the comparison saved: with one gone, the GUI compares again and writes it."""
    from moseq2_app.notebook import diagnostics

    in_folder(sessions.folder)
    diagnostics()
    reasons_file = export_folder(sessions, "check-extractions") / "reasons.csv"
    reasons_file.unlink()

    widget = diagnostics()

    assert len(comparisons) == 2 and widget.problem == {}
    assert reasons_file.is_file()


def _sent(widget) -> list:
    sent = []
    widget.send = lambda content, buffers=None: sent.append((content, buffers))
    return sent


def test_the_gui_starts_on_the_flagged_recordings(sessions, in_folder):
    """The flagged recordings start followed, the timeline on the measure behind the first one's first reason;
    reading the project again keeps what the person picked."""
    from moseq2_app.diagnostics import measure_behind
    from moseq2_app.notebook import diagnostics

    unmeasurable(sessions, KEYS[0])
    in_folder(sessions.folder)
    widget = diagnostics()

    found = check(sessions)
    assert widget.picked == [item.key for item in found.flagged][:4] and KEYS[0] in widget.picked
    assert widget.measure == measure_behind(found.flagged[0].reasons[0])
    assert widget.span == []
    assert [m["key"] for m in widget.frame_measures][0] == "area_mm"
    assert widget.limits == {"picked": 4, "longest": 30, "clicked": 10, "shown": 20}

    widget.picked, widget.measure = [KEYS[3]], "velocity_2d_mm"
    widget.refresh()
    assert widget.picked == [KEYS[3]] and widget.measure == "velocity_2d_mm"


def test_the_gui_sends_a_recordings_measure_frame_by_frame(sessions, in_folder):
    """Asked for a measure of a recording, the GUI sends every frame's value as float32 bytes, with the band most
    frames of every recording fall in; a recording it doesn't compare is answered as missing."""
    from moseq2_app.diagnostics import frame_series, typical_range
    from moseq2_app.notebook import diagnostics

    in_folder(sessions.folder)
    widget = diagnostics()
    sent = _sent(widget)

    widget._on_msg(widget, {"action": "series", "id": KEYS[1], "measure": "velocity_2d_mm"}, [])

    content, buffers = sent[-1]
    expected = frame_series(session_h5(sessions, KEYS[1]), "velocity_2d_mm")
    band = typical_range([session_h5(sessions, key) for key in KEYS], "velocity_2d_mm")
    assert content == {"series": KEYS[1], "measure": "velocity_2d_mm", "fps": 30.0, "frames": 600,
                       "band": pytest.approx(list(band))}
    values = np.frombuffer(bytes(buffers[0]), "<f4")
    assert len(values) == 600 and np.array_equal(values, expected.values, equal_nan=True)

    widget._on_msg(widget, {"action": "series", "id": "elsewhere/depth.avi", "measure": "area_mm"}, [])
    assert sent[-1] == ({"series": "elsewhere/depth.avi", "measure": "area_mm", "missing": True}, None)
    widget._on_msg(widget, {"action": "series", "id": KEYS[1], "measure": "nose"}, [])
    assert sent[-1][0]["missing"] is True and widget.problem["kind"] == "bug"


def test_show_extraction_follows_the_recording_and_marks_its_middle(sessions, in_folder):
    from moseq2_app.notebook import diagnostics

    in_folder(sessions.folder)
    widget = diagnostics()
    widget.picked = []

    widget._on_msg(widget, {"action": "show", "id": KEYS[2]}, [])

    assert widget.picked == [KEYS[2]]
    assert widget.span == [0.0, 20.0]  # the whole of a 20-second recording
    widget.span = [3.0, 8.0]
    widget._on_msg(widget, {"action": "show", "id": KEYS[1]}, [])
    assert widget.picked == [KEYS[2], KEYS[1]] and widget.span == [3.0, 8.0]
    widget.MOST_PICKED = 2
    widget._on_msg(widget, {"action": "show", "id": KEYS[0]}, [])  # no room: the page says so
    widget._on_msg(widget, {"action": "show", "id": "elsewhere/depth.avi"}, [])
    assert widget.picked == [KEYS[2], KEYS[1]]


def test_the_gui_sends_the_clips_of_a_stretch(sessions, in_folder):
    """Asked for the clips of a stretch, the GUI makes each on a thread of its own and sends its bytes in pieces,
    with the stretch as the page sent it; a stretch longer than 30 seconds is cut to 30; a clip asked for again is
    sent from those kept."""
    from moseq2_app.notebook import diagnostics

    in_folder(sessions.folder)
    widget = diagnostics()
    sent = _sent(widget)
    widget.EXPORT_PIECE = 50_000

    widget._on_msg(widget, {"action": "clips", "start": 2.5, "end": 7.5, "ids": [KEYS[0], KEYS[1], "elsewhere"]}, [])
    assert widget.clips_made(timeout=120)

    for key in KEYS[:2]:
        pieces = [(content, buffers) for content, buffers in sent if content.get("clip") == key]
        assert pieces and all(c["start"] == 2.5 and c["end"] == 7.5 for c, _ in pieces)
        assert [c["part"] for c, _ in pieces] == list(range(pieces[0][0]["parts"]))
        clip = Path(widget.project.folder) / f"clip {len(key)}.mp4"
        clip.write_bytes(b"".join(bytes(b[0]) for _, b in pieces))
        assert probe(clip) == ["h264", "yuv420p"] and count_frames(clip) == 150
    assert not [c for c, _ in sent if c.get("clip") == "elsewhere"]

    before = len(sent)
    widget._on_msg(widget, {"action": "clips", "start": 2.5, "end": 7.5, "ids": [KEYS[0]]}, [])
    assert widget.clips_made(timeout=10) and len(sent) > before

    widget._on_msg(widget, {"action": "clips", "start": 0, "end": 60, "ids": [KEYS[2]]}, [])
    assert widget.clips_made(timeout=120)
    parts = [b for c, b in sent if c.get("clip") == KEYS[2]]
    clip = Path(widget.project.folder) / "long.mp4"
    clip.write_bytes(b"".join(bytes(b[0]) for b in parts))
    assert count_frames(clip) == 600  # the 20 seconds the recording has, within the 30 a stretch may cover


def test_clips_of_a_stretch_no_longer_wanted_are_abandoned():
    """Clips are made newest stretch first: asking for another stretch drops what was left of the one before and
    tells the clip being made to stop."""
    import threading

    from moseq2_app.notebook.diagnostics import _ClipMaker

    started, release, made = threading.Event(), threading.Event(), []

    def send(key, stretch, stop):
        if not made:
            started.set()
            release.wait(10)
        made.append((key, stretch, stop()))

    maker = _ClipMaker(send)
    maker.want(("a",), ["one", "two"])
    assert started.wait(10)
    maker.want(("b",), ["three"])
    release.set()

    assert maker.idle(10)
    assert made == [("one", ("a",), True), ("three", ("b",), False)]


def test_unfinished_extractions_are_a_problem_panel(sessions, in_folder):
    """The panel names the recordings by folder, as the rest of the notebook does; the command line names them by
    path, which ``moseq2 setup --exclude`` takes."""
    from moseq2_app.notebook import diagnostics
    from moseq2_common.options import save_settings
    from moseq2_extract.options import ProjectOptions

    for key in KEYS[1:]:
        session_h5(sessions, key).unlink()
    in_folder(sessions.folder)
    widget = diagnostics()

    assert widget.problem["kind"] == "expected"
    assert widget.problem["title"] == ("Diagnostics compares every included recording, and the 3 listed below "
                                       "haven't finished extracting.")
    assert widget.problem["items"] == ["amphetamine_example_1", "saline_example_0", "saline_example_1"]
    assert "untick them in Setup's recording list (step 1)" in widget.problem["fix"]
    assert widget.recordings == []

    save_settings(sessions, ProjectOptions, {"exclude": KEYS[1:3]})
    widget.refresh()
    assert widget.problem["title"] == ("Diagnostics compares every included recording, and saline_example_1 "
                                       "hasn't finished extracting.")
    assert "untick it in Setup's recording list (step 1)" in widget.problem["fix"]
    assert "items" not in widget.problem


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
    assert lines[0] == (f"It's worth looking over a handful of extractions. These {n} had the most extreme values of "
                        "the 4, so they're a good place to start: watch each one's clip. Most turn out fine."
                        if n > 1 else
                        "It's worth looking over a handful of extractions. This one had the most extreme values of "
                        "the 4, so it's a good place to start: watch its clip. Most turn out fine.")
    for item in found.flagged:
        assert f"Warning: {item.key}: {'; '.join(item.reasons)}. Its clip: _diagnostics/clips/{item.clip.name}" \
            in lines
    assert ("How every recording compares: _diagnostics/how_recordings_compare.png (and .pdf). What was found: "
            "_diagnostics/flagged.yaml. The numbers behind it, as spreadsheet files: exports/check-extractions/.") \
        in lines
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
    assert all(f"Warning: {key}: " in result.stderr and "No animal in its first frames" in result.stderr
               for key in KEYS)


def test_moseq2_check_extractions_before_extraction_finished_exits_1(sessions, in_folder):
    from moseq2_app.cli import cli

    session_h5(sessions, KEYS[1]).unlink()
    in_folder(sessions.folder)
    result = CliRunner().invoke(cli, ["check-extractions"], prog_name="moseq2")

    assert result.exit_code == 1
    assert result.stderr == (f"Error: Diagnostics compares every included recording, and {KEYS[1]} hasn't finished "
                             "extracting.\nTo fix it: wait for `moseq2 extract` to finish, or run it again if it "
                             "failed. To leave the recording out instead, run `moseq2 setup --exclude RECORDING`. "
                             "Then run `moseq2 check-extractions` again.\n")


def test_values_are_plain_numbers_the_page_can_draw(sessions, in_folder):
    """A recording with no measurable frame has no mean; the page is sent no NaN, which JSON cannot carry."""
    from moseq2_app.notebook import diagnostics

    unmeasurable(sessions, KEYS[0], frames=600)
    in_folder(sessions.folder)
    widget = diagnostics()

    values = next(r["values"] for r in widget.recordings if r["id"] == KEYS[0])
    assert all(value is None or math.isfinite(value) for value in values.values())
