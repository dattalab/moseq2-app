"""The project's startup probes, the cable suggestion Setup shows, and the time a cluster job asks for.

Each recording's startup probe is measured once and cached in the project under the recording's
fingerprint (``moseq2_extract.project.probe_file``), so a recording replaced by another is measured
again, and a damaged cache file, or one measured by another segmenter than the one installed, is measured
again rather than read. A recording that cannot be measured is left out of the probes, and extracting it
says what is wrong.

``suggest_cable`` reads every probe's cable score: rat-sized recordings are never flagged, half the
mouse recordings or more showing a cable suggests the cabled track, and a few showing one says the
project looks mixed. ``cable_line`` is what Setup shows under Animals, with a second sentence when the
project's setting is not the suggestion, and the cabled track's refusal in its place when the setting is
Cable or implant and recordings show rats.

A cluster job asks for ``WALL_TIME_FACTOR`` times its recording's length for its track
(``job_hours``), rounded up to whole hours.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from extract_projects import cache_probe, mouse_probe, stand_in_cable_model, walking_recording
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
    """Each recording ``moseq2_extract.depth.run.measure_probe`` measures, as it measures it."""
    from moseq2_extract.depth import run as depth_run

    measured = []
    real = depth_run.measure_probe

    def measure(recording, **kwargs):
        measured.append(str(recording))
        return real(recording, **kwargs)

    monkeypatch.setattr(depth_run, "measure_probe", measure)
    return measured


# ------------------------------------------------------------------------------- the probe cache


def test_a_probe_is_measured_once_and_read_from_the_cache_after(project, monkeypatch):
    measured = _measurements(monkeypatch)
    first = CollectingReporter()

    probes = extraction.measure_probes(project, reporter=first)

    assert list(probes) == [KEY]
    assert first.statuses == [extraction.PROBE_LINE.format(key=KEY)]
    assert extraction.probe_file(project, Path(project.folder) / KEY).is_file()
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
    threads = [threading.Thread(target=lambda: probes.append(extraction.recording_probe(project, recording)))
               for _ in range(2)]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert measured == [str(recording)]
    assert len(probes) == 2 and probes[0] == probes[1]
    assert [p.name for p in extraction.probe_file(project, recording).parent.iterdir()] == \
        [extraction.probe_file(project, recording).name]


def test_a_recording_that_cannot_be_measured_is_left_out(project):
    (Path(project.folder) / "empty").mkdir()
    (Path(project.folder) / "empty" / "depth.avi").write_bytes(b"")
    (Path(project.folder) / "empty" / "metadata.json").write_text("{}")

    assert list(extraction.measure_probes(project)) == [KEY]


# ------------------------------------------------------------------------------- the cable suggestion


def _mice(*scores, cable_score_85=0.0):
    return [mouse_probe(cable_score=score, cable_score_85=cable_score_85) for score in scores]


def _rats(n):
    return [mouse_probe(grid_scale=0.45, cable_score=0.9) for _ in range(n)]


@pytest.mark.parametrize("probes, tethered, confidence, message", [
    (_mice(0.0, 0.1, 0.05), False, "moderate",
     "No cable or implant shows in any of the 3 recordings. A thin dark cable can go unseen; pick Cable or implant "
     "if your animals wear one."),
    (_mice(0.6, 0.7, 0.55, cable_score_85=0.3), True, "high", "A cable or implant shows in 3 of the 3 recordings."),
    (_mice(0.3, 0.3, 0.0, 0.0), True, "moderate", "A cable or implant shows in 2 of the 4 recordings."),
    (_mice(0.3, 0.0, 0.0, 0.0, 0.0), False, "mixed",
     "A cable or implant shows in only 1 of the 5 recordings. If some animals wear one and some don't, extract "
     "them in separate projects."),
    (_mice(0.6, 0.6, 0.0, 0.0, 0.0), True, "mixed",
     "A cable or implant shows in only 2 of the 5 recordings. If some animals wear one and some don't, extract "
     "them in separate projects."),
    (_rats(2), False, "not applicable",
     "The recordings show rats, and the cable repair is for mice, so they are extracted without it."),
    (_rats(1) + _mice(0.6, 0.6), False, "mixed species",
     "1 of the 3 recordings show rats and the rest mice. The cable repair is for mice only, so the project is "
     "extracted without it. A project holding rats and mice is cut at the rats' scale."),
], ids=["none", "high", "half", "one of five", "two surely of five", "rats", "rats and mice"])
def test_the_suggestion_reads_every_recordings_cable_score(probes, tethered, confidence, message):
    suggestion = extraction.suggest_cable(probes)

    assert (suggestion.tethered, suggestion.confidence, suggestion.message) == (tethered, confidence, message)
    assert suggestion.n_recordings == len(probes)


def test_no_probe_suggests_nothing():
    assert extraction.suggest_cable([]) is None


def test_setups_line_adds_that_the_setting_decides_when_it_disagrees():
    (suggestion,) = [extraction.suggest_cable(_mice(0.6, 0.6))]
    assert suggestion.line(True) == "A cable or implant shows in 2 of the 2 recordings."
    assert suggestion.line(False) == ("A cable or implant shows in 2 of the 2 recordings. Animals is set to No "
                                      "cable, so the recordings are extracted as that says.")


@pytest.mark.parametrize("probes, who, them", [
    (_rats(2), "The recordings show rats", "them"),
    (_rats(1), "The recording shows a rat", "it"),
    (_rats(1) + _mice(0.6, 0.6), "1 of the 3 recordings shows a rat", "it"),
    (_rats(2) + _mice(0.6), "2 of the 3 recordings show rats", "them"),
], ids=["rats", "one rat", "one rat of three", "two rats of three"])
def test_setups_line_says_the_cabled_track_refuses_rats(probes, who, them):
    suggestion = extraction.suggest_cable(probes)

    assert suggestion.refuses(True) and not suggestion.refuses(False)
    assert suggestion.line(True) == (
        f"{who}, and the cable repair was trained on mice and can't be used on a rat's recording, so with Animals "
        f"set to Cable or implant, extracting {them} stops with an error. Set Animals to No cable to extract {them} "
        "without the cable repair.")
    assert suggestion.line(False) == suggestion.message


def test_mice_are_never_refused():
    assert not extraction.suggest_cable(_mice(0.6, 0.0)).refuses(True)


def test_the_line_from_the_cache_measures_nothing(project, monkeypatch):
    measured = _measurements(monkeypatch)
    assert extraction.cable_line(project, measure=False) is None

    cache_probe(project, KEY, cable_score=0.0)
    assert extraction.cable_line(project, measure=False).startswith("No cable or implant shows in any of the 1 ")
    assert measured == []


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
