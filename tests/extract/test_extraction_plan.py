"""What a run of extraction will do: new recordings, ones to redo and why, ones up to date.

``moseq2_extract.project.plan`` compares each included recording's extraction
record with what the project resolves now: its settings (``config.yaml``), the
networks its track runs on (their SHA-256s), and the project's output crop,
decided from the startup probes the project has cached. A rerun redoes only new
recordings and those whose settings, networks, crop or recording changed; what
extraction measures for itself (the probe, the background) never counts as a
change, a recording moved away after extraction is kept as it is whatever
changes, its probe still deciding the crop, and an extraction carrying no
record is redone, saying why. Planning measures nothing.
The records here are written by the test (``recorded_extraction``) and the
probes by ``cache_probe``: no extraction runs except where a test names a recording
to extract.
"""

from __future__ import annotations

import shutil

from moseq2_common.bookkeeping import load
from moseq2_common.yaml import read_yaml, write_config
from moseq2_extract import project as extraction
from extract_projects import cache_probe as cached
from extract_projects import recorded_extraction, small_project

FOUR = ("amphetamine_example_0", "amphetamine_example_1", "saline_example_0", "saline_example_1")


def _keys(names):
    return [f"{name}/depth.avi" for name in names]


def _plans(project):
    return {p.key: (p.plan, p.reason) for p in extraction.plan(project)}


def test_a_first_run_plans_every_included_recording_as_new(tmp_path, raw_sessions):
    project = small_project(tmp_path / "project", raw_sessions, FOUR)

    assert _plans(project) == {key: ("new", "") for key in _keys(FOUR)}
    assert not (tmp_path / "project" / "aggregate_results").exists()
    assert not (tmp_path / "project" / "moseq2-project.yaml").exists()
    assert not (tmp_path / "project" / ".moseq2").exists(), "planning measures no probe"


def test_a_rerun_redoes_only_new_recordings_and_changed_networks(tmp_path, raw_sessions):
    project = small_project(tmp_path / "project", raw_sessions, FOUR)
    new, retrained, *unchanged = _keys(FOUR)
    for key in unchanged:
        recorded_extraction(project, key)
    recorded_extraction(project, retrained, options={"models": {"segmenter": "0" * 64, "flip": "1" * 64}})

    assert _plans(project) == {new: ("new", ""), retrained: ("redo", "the extraction's networks changed"),
                               **{key: ("done", "") for key in unchanged}}


def test_a_setting_changed_in_the_config_is_named(tmp_path, raw_sessions):
    project = small_project(tmp_path / "project", raw_sessions, FOUR[:2])
    one, two = _keys(FOUR[:2])
    recorded_extraction(project, one)
    recorded_extraction(project, two)
    data = read_yaml(str(project.config_file))
    data["extract"]["num_frames"] = 100
    write_config(data, str(project.config_file))
    plans = {p.key: p for p in extraction.plan(project)}
    assert (plans[one].plan, plans[one].reason) == ("redo", "num_frames changed")

    data["extract"]["frame_trim"] = [30, 0]
    write_config(data, str(project.config_file))
    plans = {p.key: p for p in extraction.plan(project)}
    assert (plans[two].plan, plans[two].reason, plans[two].changed) == ("redo", "2 settings changed",
                                                                        ("frame_trim", "num_frames"))
    assert extraction.redo_line(plans[two]) == (f"{two}: extracted again, because 2 settings changed (frame_trim "
                                                "and num_frames).")

    # more than two are listed last, one per line (walkthrough note N11); a change of track is a change of
    # setting, not of networks
    data["tethered"] = True
    write_config(data, str(project.config_file))
    plans = {p.key: p for p in extraction.plan(project)}
    first, *listed = extraction.redo_line(plans[two]).splitlines()
    assert first == f"{two}: extracted again, because the 3 settings listed below changed."
    assert sorted(listed) == ["  frame_trim", "  num_frames", "  tethered"]


def test_what_extraction_measures_does_not_count_as_changed(tmp_path, raw_sessions):
    project = small_project(tmp_path / "project", raw_sessions, FOUR[:2])
    probed, plain = _keys(FOUR[:2])
    recorded_extraction(project, probed, options={"probe": {"area_mm2": 1234.0}, "background_mode": "quantile",
                                                  "intrinsics_source": "nominal:kinect_v2"})
    recorded_extraction(project, plain)

    assert _plans(project) == {probed: ("done", ""), plain: ("done", "")}


def test_a_change_to_the_project_crop_redoes_every_extracted_recording(tmp_path, raw_sessions):
    """The crop is decided from every included recording's probe: a rat-sized recording added to a mouse project
    moves it to the rats' 4.5 mm pixel, and each recording extracted at 2.0 mm reads redo."""
    project = small_project(tmp_path / "project", raw_sessions, FOUR[:3])
    one, two, added = _keys(FOUR[:3])
    cached(project, one)
    cached(project, two)
    assert extraction.project_crop(project) == extraction.Crop(pixel_size_mm=2.0, crop_size_px=80)
    recorded_extraction(project, one)
    recorded_extraction(project, two)
    assert _plans(project) == {one: ("done", ""), two: ("done", ""), added: ("new", "")}

    cached(project, added, grid_scale=0.45, pixel_size_mm=4.5)

    assert extraction.project_crop(project) == extraction.Crop(pixel_size_mm=4.5, crop_size_px=80)
    plans = {p.key: p for p in extraction.plan(project)}
    assert {key: (p.plan, p.reason, p.changed) for key, p in plans.items()} == {
        one: ("redo", "the project's crop changed", ("pixel_size_mm",)),
        two: ("redo", "the project's crop changed", ("pixel_size_mm",)),
        added: ("new", "", ())}
    assert extraction.redo_line(plans[one]) == f"{one}: extracted again, because the project's crop changed."

    # a recording left out no longer decides the crop
    data = read_yaml(str(project.config_file))
    data["exclude"] = [added]
    write_config(data, str(project.config_file))
    assert extraction.project_crop(project) == extraction.Crop(pixel_size_mm=2.0, crop_size_px=80)
    assert _plans(project) == {one: ("done", ""), two: ("done", "")}


def test_an_extraction_with_no_record_is_redone_and_says_why(tmp_path, raw_sessions):
    project = small_project(tmp_path / "project", raw_sessions, FOUR[:1])
    (key,) = _keys(FOUR[:1])
    recorded_extraction(project, key, record=False)

    (planned,) = extraction.plan(project)
    assert (planned.plan, planned.reason) == ("redo", "no record of how it was made")
    assert extraction.redo_line(planned) == (
        f"{key}: extracted again, because nothing records how its extraction was made (an older MoSeq2, "
        "`moseq2 standalone` or a hand copy made it).")


def test_unticked_recordings_are_left_out(tmp_path, raw_sessions):
    project = small_project(tmp_path / "project", raw_sessions, FOUR)
    data = read_yaml(str(project.config_file))
    data["exclude"] = _keys(FOUR[:2])
    write_config(data, str(project.config_file))

    assert sorted(_plans(project)) == _keys(FOUR[2:])
    assert [key for key, _ in extraction.included_recordings(project)] == _keys(FOUR[2:])


def test_a_recording_deleted_after_extraction_stays_up_to_date(tmp_path, raw_sessions):
    project = small_project(tmp_path / "project", raw_sessions, FOUR[:2])
    kept, moved = _keys(FOUR[:2])
    recorded_extraction(project, kept)
    recorded_extraction(project, moved)
    shutil.rmtree(tmp_path / "project" / FOUR[1])

    assert _plans(project) == {kept: ("done", ""), moved: ("done", extraction.RECORDING_GONE)}
    run = extraction.extract(project)
    assert (run.extracted, run.failed) == ([], {})
    assert sorted(run.up_to_date) == [kept, moved]
    assert moved in load(project).sessions



def test_moving_a_rats_recordings_away_redoes_none_of_the_mice(tmp_path, raw_sessions):
    """A project of mice and a rat is cut at the rat's 4.5 mm pixel. Moving the rat's recording away after it
    was extracted leaves its probe deciding the crop (from its extraction's record), so the mice stay done; a
    changed setting redoes the mice and leaves the rat's extraction as it is, since nothing can redo it."""
    project = small_project(tmp_path / "project", raw_sessions, FOUR[:3])
    *mice, rat = _keys(FOUR[:3])
    for key in mice:
        cached(project, key)
    cached(project, rat, grid_scale=0.45, pixel_size_mm=4.5)
    assert extraction.project_crop(project) == extraction.Crop(pixel_size_mm=4.5, crop_size_px=80)
    for key in mice:
        recorded_extraction(project, key)
    recorded_extraction(project, rat, options={"probe": {"pixel_size_mm": 4.5, "crop_size_px": 80}})

    shutil.rmtree(tmp_path / "project" / FOUR[2])

    assert extraction.project_crop(project) == extraction.Crop(pixel_size_mm=4.5, crop_size_px=80)
    assert _plans(project) == {**{key: ("done", "") for key in mice}, rat: ("done", extraction.RECORDING_GONE)}

    data = read_yaml(str(project.config_file))
    data["extract"]["num_frames"] = 100
    write_config(data, str(project.config_file))
    assert _plans(project) == {**{key: ("redo", "num_frames changed") for key in mice},
                               rat: ("done", extraction.RECORDING_GONE)}


def test_naming_a_recording_extracts_it_even_when_up_to_date(tmp_path, raw_sessions):
    project = small_project(tmp_path / "project", raw_sessions, FOUR[:2], num_frames=20)
    first = extraction.extract(project)
    assert sorted(first.extracted) == _keys(FOUR[:2])
    assert {p.plan for p in extraction.plan(project)} == {"done"}

    (key,) = _keys(FOUR[:1])
    again = extraction.extract(project, recordings=[key])
    assert again.extracted == [key]
    assert again.up_to_date == _keys(FOUR[1:2])
