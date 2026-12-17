"""Rerunning an extraction skips the recordings already extracted, quietly.

A project's extraction (``moseq2 extract``, the notebook's Extract step) plans
first and leaves out every recording whose extraction is up to date: its
``results.h5`` is in its session folder with the record of an extraction made
with the settings, networks and crop the project resolves now. When that is
every recording, the run extracts nothing, measures nothing (each recording's
probe is cached already) and its summary says so. The checks that guard an
extraction (the frame timestamps, their count) are about a recording that is
about to be extracted, and a finished one is not. A finished session whose
``depth_ts.txt`` is gone is left out like any other. ``extract`` on a finished
recording with ``skip_completed`` says it skips it (``steps.SKIPPED``) and
nothing else.

A recording not yet extracted still gets every check.
"""

from __future__ import annotations

import shutil
import warnings
from dataclasses import replace
from pathlib import Path

import pytest

from moseq2_extract import project as extraction
from moseq2_extract import steps
from moseq2_extract.depth.timestamps import TimestampsError
from moseq2_extract.options import ExtractOptions

from extract_projects import cache_probe, recorded_extraction, small_project, walking_recording
from reporting import CollectingReporter

SESSIONS = ("saline_example_0", "saline_example_1")
NO_TIMESTAMPS = "saline_example_1"


def mark_extracted(session, folder=None):
    """What a finished extraction leaves behind, as far as skipping reads it: its ``results.h5``, in its
    session folder in the project's ``aggregate_results/`` (or in ``folder``)."""
    folder = folder if folder is not None else session.parent / "aggregate_results" / session.name
    folder.mkdir(parents=True)
    (folder / "results.h5").touch()


@pytest.fixture
def extracted_project(tmp_path, raw_sessions, monkeypatch):
    """Two finished sessions, each with its cached probe and the record of its extraction; one has lost its
    depth_ts.txt since."""
    project = small_project(tmp_path / "project", raw_sessions, SESSIONS, num_frames=None)
    for name in SESSIONS:
        cache_probe(project, f"{name}/depth.avi")
    for name in SESSIONS:
        recorded_extraction(project, f"{name}/depth.avi")
    (Path(project.folder) / NO_TIMESTAMPS / "depth_ts.txt").unlink()
    monkeypatch.chdir(project.folder)
    return project


def rerun(project, capsys):
    """Run the project's extraction again; its run, what it reported, and the warnings and output it gave."""
    reporter = CollectingReporter()
    capsys.readouterr()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = extraction.extract(project, reporter=reporter)
    captured = capsys.readouterr()
    return run, reporter, captured.out + captured.err, caught


def test_a_rerun_skips_finished_sessions_with_or_without_timestamps(extracted_project, capsys):
    run, reporter, printed, caught = rerun(extracted_project, capsys)

    assert (run.extracted, run.failed, run.jobs) == ([], {}, {})
    assert run.up_to_date == [f"{name}/depth.avi" for name in SESSIONS]
    assert reporter.statuses == ["Nothing to extract: all 2 recordings are already extracted and up to date."], \
        reporter.statuses
    assert reporter.warnings == []
    assert printed == ""
    assert reporter.bars == []
    assert caught == [], [str(w.message) for w in caught]


# ---------------------------------------------------------------- single recordings


@pytest.fixture
def unextracted(tmp_path, raw_sessions):
    """A copy of one fixture recording that has never been extracted."""
    session = tmp_path / "saline_example_0"
    shutil.copytree(Path(raw_sessions) / "saline_example_0", session)
    return session


OPTIONS = ExtractOptions(skip_completed=True, num_frames=10)


def test_an_unextracted_recording_without_timestamps_still_fails(unextracted):
    (unextracted / "depth_ts.txt").unlink()
    with pytest.raises(TimestampsError, match="No frame timestamps were found"):
        steps.extract(str(unextracted / "depth.avi"), "proc", OPTIONS)
    assert not (unextracted / "proc").exists() or list((unextracted / "proc").iterdir()) == []


def test_an_unfinished_extraction_still_gets_the_frame_count_check(unextracted):
    """An extraction left unfinished (its ``.h5`` under the temporary name) does not count as extracted."""
    (unextracted / "proc").mkdir()
    (unextracted / "proc" / ".results.h5.partial").touch()
    lines = (unextracted / "depth_ts.txt").read_text().splitlines(keepends=True)
    (unextracted / "depth_ts.txt").write_text("".join(lines[:-1]))
    reporter = CollectingReporter()

    result = steps.extract(str(unextracted / "depth.avi"), "proc", OPTIONS, reporter=reporter)

    assert result.h5_file == unextracted / "proc" / "results.h5"
    depth_ts = unextracted / "depth_ts.txt"
    assert reporter.warnings == [
        f"{unextracted / 'depth.avi'} has 600 frames but {depth_ts} holds 599 timestamps, so the last frame after "
        "the last timestamp is left out of the extraction. A recording usually ends this way when the camera stopped "
        "while the timestamp file was being written; the frames before it are extracted as usual."]


def test_a_finished_mkv_is_skipped_quietly(tmp_path, capsys):
    mkv = walking_recording(tmp_path / "azure", "mkv", 20)
    mark_extracted(mkv.parent, mkv.parent / "proc")
    capsys.readouterr()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = steps.extract(str(mkv), "proc", replace(OPTIONS, num_frames=None))

    assert result.h5_file is None
    # with no reporter, status lines go to standard error
    err = capsys.readouterr().err
    assert err == f"Skipping {mkv}: it is extracted already.\n"
    assert caught == [], [str(w.message) for w in caught]
