"""Measuring a project's recordings (the startup probe and Stage 1), and the time a cluster job asks for.

Each recording is measured once and its startup probe and Stage 1 kept in the project under the recording's
fingerprint (``moseq2_extract.project.probe_file``, ``stage1_file``), so a recording replaced by another is
measured again, and a damaged probe file, or one measured by another segmenter than the one installed, is
measured again rather than read; a Stage 1 file from another version is not read. A recording that cannot be measured is left out of the probes; an empty one is not
measured at all, and fails with Extract's input check, which says it is empty. Its error is kept
beside the probes (``probe_failure``), so it is not measured again until the recording, the file beside
it, the segmenter or the package changes: the Extraction preview raises it,
Extract's plan and status line show it as failing, and a run records it as the recording's failure
without extracting or submitting it.

A cluster job asks for ``WALL_TIME_FACTOR`` times its recording's length for its track
(``job_hours``), rounded up to whole hours.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from extract_projects import cache_probe, mouse_probe, recorded_extraction, stand_in_cable_model, walking_recording
from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_config
from moseq2_extract import project as extraction
from moseq2_extract.project import generate_config
from reporting import CollectingReporter
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

KEY = "session/depth.avi"


@pytest.fixture
def project(tmp_path):
    """A project of one short synthetic recording."""
    walking_recording(tmp_path / "session", "avi", 30)
    generate_config(str(tmp_path / "config.yaml"), overwrite=True)
    return Project.at(tmp_path)


def _measurements(monkeypatch):
    """Each recording ``moseq2_extract.depth.run.measure`` measures, as it measures it."""
    from moseq2_extract.depth import run as depth_run

    measured = []
    real = depth_run.measure

    def measure(recording, **kwargs):
        measured.append(str(recording))
        return real(recording, **kwargs)

    monkeypatch.setattr(depth_run, "measure", measure)
    return measured


def _failures(project):
    """The kept failure of each included recording without a probe (``probe_failure``), by key."""
    out = {}
    for key, recording in extraction.included_recordings(project):
        if extraction.cached_probe(project, recording) is None:
            failed = extraction.probe_failure(project, recording)
            if failed is not None:
                out[key] = failed
    return out


# ------------------------------------------------------------------------------- the probe cache


def test_a_probe_is_measured_once_and_read_from_the_cache_after(project, monkeypatch):
    measured = _measurements(monkeypatch)
    first = CollectingReporter()

    probes = extraction.measure_probes(project, reporter=first)

    assert list(probes) == [KEY]
    assert first.statuses == [extraction.MEASURING_LINE.format(key=KEY, k=1, n=1)]
    assert extraction.probe_file(project, Path(project.folder) / KEY).is_file()
    assert extraction.stage1_file(project, Path(project.folder) / KEY).is_file()
    again = CollectingReporter()
    assert extraction.measure_probes(project, reporter=again) == probes
    assert again.statuses == []
    assert measured == [str(Path(project.folder) / KEY)]


def test_a_recording_replaced_by_another_is_measured_again(project, monkeypatch):
    extraction.measure_probes(project)
    walking_recording(Path(project.folder) / "session", "avi", 36)
    measured = _measurements(monkeypatch)

    extraction.measure_probes(project)

    assert measured == [str(Path(project.folder) / KEY)]


def test_a_damaged_cache_file_is_measured_again(project, monkeypatch):
    extraction.measure_probes(project)
    extraction.probe_file(project, Path(project.folder) / KEY).write_text("not: [a probe")
    measured = _measurements(monkeypatch)

    probes = extraction.measure_probes(project)

    assert list(probes) == [KEY]
    assert measured == [str(Path(project.folder) / KEY)]


def test_a_probe_measured_by_another_segmenter_is_measured_again(project, monkeypatch):
    from moseq2_extract.depth import models

    installed = models.MODELS["segmenter"].sha256
    extraction.measure_probes(project)
    path = extraction.probe_file(project, Path(project.folder) / KEY)
    cached = read_yaml(str(path))
    assert cached["segmenter_sha256"] == installed
    write_config({**cached, "segmenter_sha256": "0" * 64}, str(path))
    measured = _measurements(monkeypatch)

    assert extraction.cached_probe(project, Path(project.folder) / KEY) is None
    assert list(extraction.measure_probes(project)) == [KEY]
    assert measured == [str(Path(project.folder) / KEY)]
    assert read_yaml(str(path))["segmenter_sha256"] == installed


def test_two_threads_asking_at_once_measure_a_recording_once(project, monkeypatch):
    import threading

    measured = _measurements(monkeypatch)
    recording = Path(project.folder) / KEY
    probes = []
    threads = [threading.Thread(target=lambda: probes.append(extraction.measure_recording(project, recording)[0]))
               for _ in range(2)]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert measured == [str(recording)]
    assert len(probes) == 2 and probes[0] == probes[1]
    assert sorted(p.name for p in extraction.probe_file(project, recording).parent.iterdir()) == \
        sorted([extraction.probe_file(project, recording).name, extraction.stage1_file(project, recording).name])


BROKEN = "broken/depth.avi"
#: What a recording that is not a video holds: a file with something in it, which the probe can't open.
NOT_A_VIDEO = b"not a video"


def _broken_recording(project) -> Path:
    """An included recording whose probe fails on the recording: a file that is not a video, which can't be
    opened."""
    folder = Path(project.folder) / "broken"
    folder.mkdir(exist_ok=True)
    (folder / "depth.avi").write_bytes(NOT_A_VIDEO)
    (folder / "metadata.json").write_text("{}")
    return folder / "depth.avi"


def test_a_recording_that_cannot_be_measured_is_left_out(project):
    _broken_recording(project)

    assert list(extraction.measure_probes(project)) == [KEY]


def test_a_failed_probe_is_kept_and_not_measured_again(project, monkeypatch):
    from moseq2_extract.depth.reader import RecordingError

    broken = _broken_recording(project)
    measured = _measurements(monkeypatch)
    with pytest.raises(RecordingError) as raised:
        extraction.measure_recording(project, broken)
    first = CollectingReporter()
    extraction.measure_probes(project, reporter=first)
    assert first.statuses == [extraction.MEASURING_LINE.format(key=KEY, k=1, n=1)]
    assert measured == [str(broken), str(Path(project.folder) / KEY)]

    again = CollectingReporter()
    assert list(extraction.measure_probes(project, reporter=again)) == [KEY]
    with pytest.raises(extraction.ProbeFailedError) as kept:
        extraction.measure_recording(project, broken)
    failures = _failures(project)

    assert again.statuses == []
    assert measured == [str(broken), str(Path(project.folder) / KEY)]
    assert list(failures) == [BROKEN]
    for error in (kept.value, failures[BROKEN]):
        assert isinstance(error, extraction.ProbeFailedError) and isinstance(error, ValueError)
        assert (error.message, error.fix) == (raised.value.message, raised.value.fix)
        assert str(broken) in error.message


@pytest.mark.parametrize("change", ["package version", "file beside it", "segmenter"])
def test_a_failed_probe_is_forgotten_when_what_it_read_changes(project, monkeypatch, change):
    """Another version of the package, another ``metadata.json`` beside the recording (a ``.dat``'s frame size) or
    another segmenter may measure the recording: its kept failure no longer holds."""
    from dataclasses import replace

    from moseq2_extract.depth import models

    broken = _broken_recording(project)
    extraction.measure_probes(project)
    assert extraction.probe_failure(project, broken) is not None
    if change == "package version":
        monkeypatch.setattr("moseq2_extract.__version__", "0.0.0")
    elif change == "file beside it":
        (broken.parent / "metadata.json").write_text('{"DepthResolution": [512, 424]}')
    else:
        monkeypatch.setitem(models.MODELS, "segmenter", replace(models.MODELS["segmenter"], sha256="0" * 64))

    assert extraction.probe_failure(project, broken) is None
    assert _failures(project) == {}


def test_a_failed_probe_forgotten_is_measured_again(project, monkeypatch):
    broken = _broken_recording(project)
    extraction.measure_probes(project)
    (broken.parent / "metadata.json").write_text('{"DepthResolution": [512, 424]}')
    measured = _measurements(monkeypatch)

    extraction.measure_probes(project)

    assert measured == [str(broken)]
    assert list(_failures(project)) == [BROKEN]


def test_a_failed_probe_kept_for_a_copy_names_the_copy(project, monkeypatch):
    """Two copies of a recording share a fingerprint, so the second finds the first's failure without being
    measured, and its error names it, not the first."""
    broken = _broken_recording(project)
    other = Path(project.folder) / "broken_too" / "depth.avi"
    other.parent.mkdir()
    other.write_bytes(NOT_A_VIDEO)
    (other.parent / "metadata.json").write_text("{}")
    extraction.measure_probes(project)
    measured = _measurements(monkeypatch)

    failures = _failures(project)

    assert measured == []
    assert sorted(failures) == [BROKEN, "broken_too/depth.avi"]
    assert str(broken) in failures[BROKEN].message and str(other) not in failures[BROKEN].message
    assert str(other) in failures["broken_too/depth.avi"].message
    assert str(broken) not in failures["broken_too/depth.avi"].message


def test_an_empty_recording_fails_with_the_input_check_without_being_measured(project, monkeypatch):
    """An empty file says it is empty, in Extract's words, before the probe opens it: that is its kept failure, so
    Setup lists it and Extract stops at it with that message."""
    from moseq2_common.records import InputError
    from moseq2_extract.steps import RECORDING_ADVICE

    empty = Path(project.folder) / "empty" / "depth.avi"
    empty.parent.mkdir()
    empty.write_bytes(b"")
    measured = _measurements(monkeypatch)

    with pytest.raises(InputError) as raised:
        extraction.measure_recording(project, empty)
    failures = _failures(project)

    assert raised.value.message == f"Extract needs {empty}, which is empty. {RECORDING_ADVICE}"
    assert measured == []
    assert list(failures) == ["empty/depth.avi"]
    assert failures["empty/depth.avi"].message == raised.value.message
    assert list(extraction.measure_probes(project)) == [KEY]
    assert measured == [str(Path(project.folder) / KEY)]


def test_a_recording_that_comes_good_is_measured(project):
    broken = _broken_recording(project)
    extraction.measure_probes(project)
    assert extraction.probe_failure(project, broken) is not None
    walking_recording(broken.parent, "avi", 30)

    assert extraction.probe_failure(project, broken) is None
    assert sorted(extraction.measure_probes(project)) == [BROKEN, KEY]
    assert _failures(project) == {}


def test_a_probe_failing_otherwise_is_not_kept(project, monkeypatch):
    """Only a failure on the recording itself is kept: one the next try may not meet (a model that could not be
    downloaded) is measured again."""
    from moseq2_common.errors import ExpectedError
    from moseq2_extract.depth import run as depth_run

    def offline(recording, **kwargs):
        raise ExpectedError("The segmenter could not be downloaded.")

    monkeypatch.setattr(depth_run, "measure", offline)
    recording = Path(project.folder) / KEY
    with pytest.raises(ExpectedError):
        extraction.measure_recording(project, recording)

    assert extraction.probe_failure(project, recording) is None
    assert _failures(project) == {}


def test_extract_records_a_failed_probe_without_extracting(project, monkeypatch):
    """A recording whose probe failed is the run's failure, with the error's fix in the words the run asks for, and
    nothing extracts it; the others are extracted."""
    from moseq2_extract import steps

    broken = _broken_recording(project)
    extraction.measure_probes(project)
    extracted = []
    monkeypatch.setattr(extraction, "_extract_recording",
                        lambda project, recording, *args: extracted.append(recording))
    reporter = CollectingReporter()

    run = extraction.extract(project, reporter=reporter, command_line=True)

    assert list(run.failed) == [BROKEN] and isinstance(run.failed[BROKEN], extraction.ProbeFailedError)
    assert extracted == [str(Path(project.folder) / KEY)]
    lines = steps.failure_lines(BROKEN, run.failed[BROKEN], broken, command_line=True)
    assert all(line in reporter.statuses for line in lines)


def test_the_plan_shows_a_recording_whose_probe_failed_as_failing(project):
    """Planned with the error it failed with, counted apart in Extract's line; once the recording is fixed it is
    new again."""
    from moseq2_app.status import step_status

    broken = _broken_recording(project)
    assert {p.key: p.plan for p in extraction.plan(project)} == {BROKEN: "new", KEY: "new"}
    extraction.measure_probes(project)

    planned = {p.key: p for p in extraction.plan(project)}
    failed = extraction.probe_failure(project, broken)

    assert {key: p.plan for key, p in planned.items()} == {BROKEN: "failing", KEY: "new"}
    assert (planned[BROKEN].reason, planned[BROKEN].failure.message) == (failed.headline, failed.message)
    assert planned[KEY].failure is None
    assert step_status(project, "extract").text == f"1 new, 1 {extraction.FAILING_COUNT}."

    walking_recording(broken.parent, "avi", 30)
    assert {p.key: p.plan for p in extraction.plan(project)} == {BROKEN: "new", KEY: "new"}
    assert step_status(project, "extract").text == "2 new."


def test_a_recording_whose_probe_failed_is_failing_while_a_run_elsewhere_extracts_the_others(project):
    """A run of Extract another process holds counts every recording still to do as in it, except one whose
    failure is kept: that run stops on it with the same error, so the plan keeps saying why."""
    import json
    from datetime import datetime

    _broken_recording(project)
    extraction.measure_probes(project)
    lock = Path(project.folder) / ".moseq2" / "extract.running"
    lock.parent.mkdir(exist_ok=True)
    lock.write_text(json.dumps({"pid": 1, "host": "another-computer", "where": "command line",
                                "started": datetime.now().astimezone().isoformat()}))

    assert {p.key: p.plan for p in extraction.plan(project)} == {BROKEN: "failing", KEY: "in progress"}


def test_a_failed_probe_is_not_submitted(project, monkeypatch, fake_slurm):
    fake_slurm.hold()
    data = read_yaml(str(project.config_file))
    data["computing"]["extract"].update(cluster_type="slurm")
    write_config(data, str(project.config_file))
    _broken_recording(project)
    extraction.measure_probes(project)
    monkeypatch.setattr(extraction, "recording_seconds", lambda recording: 60.0)

    run = extraction.extract(project, reporter=CollectingReporter())

    assert list(run.failed) == [BROKEN] and list(run.jobs) == [KEY]
    assert len(fake_slurm.calls("sbatch")) == 1


# ------------------------------------------------------------------------------- the crop


def test_a_recording_moved_away_keeps_the_crop_its_probe_asked_for(project):
    """A rat recording extracted and then moved away still decides the project's crop, from the probe its
    extraction's record holds, so the mice stay at the rats' scale."""
    rat = Path(project.folder) / "rat" / "depth.avi"
    walking_recording(rat.parent, "avi", 30)
    cache_probe(project, KEY)
    cache_probe(project, "rat/depth.avi", grid_scale=0.45, pixel_size_mm=4.5)
    assert extraction.project_crop(project) == extraction.Crop(4.5, 80)
    recorded_extraction(project, "rat/depth.avi", options={"probe": {"pixel_size_mm": 4.5, "crop_size_px": 80}})

    shutil.rmtree(rat.parent)

    assert extraction.project_crop(project) == extraction.Crop(4.5, 80)
    assert extraction.project_crop(project, {KEY: mouse_probe()}) == extraction.Crop(4.5, 80)


# ------------------------------------------------------------------------------- the Stage 1 kept


def test_extraction_reads_the_kept_stage1_and_reads_no_sample_frames(project, monkeypatch):
    """Measuring keeps the recording's Stage 1 (its background and arena) beside its probe, and the extraction
    builds on it rather than reading the sample frames again."""
    import numpy as np

    from moseq2_extract.depth import run as depth_run
    from moseq2_extract.depth.reader import Recording

    recording = Path(project.folder) / KEY
    extraction.measure_probes(project)
    probe, stage1 = extraction.measure_recording(project, recording)
    assert stage1 is not None
    built = depth_run.measure(recording)[1]
    np.testing.assert_array_equal(stage1.background.depth_mm, built.background.depth_mm)
    np.testing.assert_array_equal(stage1.arena.mask, built.arena.mask)

    monkeypatch.setattr(Recording, "sample", lambda *a, **k: pytest.fail("the sample frames were read again"))
    segmenter = depth_run.models.session("segmenter", 1)
    prepared = depth_run.prepare(recording, segmenter, probe=probe, stage1=stage1)
    assert prepared.sample_indices is None
    np.testing.assert_array_equal(prepared.raw_stage1.background.depth_mm, built.background.depth_mm)


def test_a_stage1_kept_by_another_version_is_not_read(project, monkeypatch):
    recording = Path(project.folder) / KEY
    extraction.measure_probes(project)
    assert extraction.cached_stage1(project, recording) is not None
    monkeypatch.setattr("moseq2_extract.__version__", "0.0.0")

    assert extraction.cached_stage1(project, recording) is None
    assert extraction.measure_recording(project, recording)[1] is None


def test_measuring_counts_its_frames_then_stage1_then_the_probe(project):
    from moseq2_extract.depth.run import MEASURE_STEPS, SAMPLE_FRAMES

    counted = []
    extraction.measure_recording(project, Path(project.folder) / KEY, advance=counted.append)

    assert sum(counted) == MEASURE_STEPS == SAMPLE_FRAMES + 2
    assert counted[-2:] == [1, 1]


# ------------------------------------------------------------------------------- time on the cluster


@pytest.mark.parametrize("tethered, hours", [(False, 5), (True, 15)], ids=["untethered", "cabled"])
def test_a_job_asks_for_its_tracks_factor_times_the_recordings_length(monkeypatch, tethered, hours):
    monkeypatch.setattr(extraction, "recording_seconds", lambda recording: 3600.0)
    assert extraction.WALL_TIME_FACTOR == {False: 5, True: 15}
    assert extraction.job_hours("an hour.avi", tethered) == hours


def test_a_short_or_unreadable_recording_asks_for_one_hour(monkeypatch):
    monkeypatch.setattr(extraction, "recording_seconds", lambda recording: 20.0)
    assert extraction.job_hours("short.avi", True) == 1

    def unreadable(recording):
        raise OSError("cannot read")

    monkeypatch.setattr(extraction, "recording_seconds", unreadable)
    assert extraction.job_hours("damaged.avi", False) == 1


@pytest.mark.parametrize("tethered, time", [(False, "5:00:00"), (True, "15:00:00")], ids=["untethered", "cabled"])
def test_a_submitted_job_asks_for_its_tracks_time(project, monkeypatch, fake_slurm, tethered, time,
                                                  tmp_path_factory):
    fake_slurm.hold()
    stand_in_cable_model(monkeypatch, tmp_path_factory.mktemp("models"))
    data = read_yaml(str(project.config_file))
    data["tethered"] = tethered
    data["computing"]["extract"].update(cluster_type="slurm")
    write_config(data, str(project.config_file))
    cache_probe(project, KEY)
    monkeypatch.setattr(extraction, "recording_seconds", lambda recording: 3600.0)

    extraction.extract(project, reporter=CollectingReporter())

    (words,) = fake_slurm.calls("sbatch")
    assert words[words.index("-t") + 1] == time
    assert "--mem=16GB" in words
