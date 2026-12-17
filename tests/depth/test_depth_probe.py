"""The startup probe: its rules, its bounds, its file, and what it measures on synthetic animals.

The rules and bounds are checked on hand-made summaries (``probe.decide``, ``probe.bounds``); the
measurements run the segmenter on the synthetic scene (``depth_scenes``) with a mouse, a rat and a
pup walking a circle, an animal sitting still in almost every background sample (in the middle, and
beside the scene's 35 mm block), and an empty arena with and without the block.
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace

import numpy as np
import pytest

import depth_scenes as ds
from moseq2_common.yaml import read_yaml, write_yaml
from moseq2_extract.depth import models
from moseq2_extract.depth.probe import (
    AnimalNotFoundError, AnimalSizeError, ProbeFileError, ScaleSummary, apply_probe, bounds, decide,
    probe_recording, read_probe, write_probe)
from moseq2_extract.depth.segment import segmenter_area_range
from moseq2_extract.depth.stage1 import build_stage1

MOUSE = dict(half_length=18, half_width=9, height=40)
RAT = dict(half_length=49, half_width=22, height=80)
PUP = dict(half_length=8, half_width=4, height=18)


def summary(found=24, area=1500.0, n=24, length=60.0, width=30.0, height=40.0, coverage=1.0, lengths=None,
            cable=(0, 0, 0)):
    s = ScaleSummary(n_frames=n, coverage=coverage)
    s.areas = [area] * found
    s.lengths = list(lengths) if lengths is not None else [length] * found
    s.widths = [width] * found
    s.heights = [height] * found
    s.heights_all = [height] * found
    s.cable_frames, s.cable_low, s.cable_high = cable
    return s


# -- the rules --------------------------------------------------------------------------------------------------------

def test_a_mouse_runs_on_the_mouse_grid_with_its_measured_bounds():
    probe = decide(summary(area=1500.0, height=40.0), summary(found=18, area=1400.0), None, arena_span_mm=420.0)
    assert (probe.grid_scale, probe.pixel_size_mm, probe.crop_size_px) == (1.0, 2.0, 80)
    assert (probe.pup, probe.zoom) == (False, 1.0)
    assert (probe.area_mm2, probe.height_mm, probe.length_mm, probe.width_mm) == (1500.0, 40.0, 60.0, 30.0)
    for key, value in bounds(1500.0, 40.0).items():
        assert getattr(probe, key) == value
    assert (probe.n_frames, probe.n_found, probe.n_found_rat_scale, probe.full_arena_scale) == (24, 24, 18, 1.0)


def test_a_rat_runs_on_the_rat_grid_at_4_5_mm_and_is_never_flagged_for_a_cable():
    probe = decide(summary(area=6000.0, cable=(24, 20, 20)), summary(found=20, area=9000.0, height=80.0), None,
                   arena_span_mm=900.0)
    assert (probe.grid_scale, probe.pixel_size_mm, probe.area_mm2, probe.height_mm) == (0.45, 4.5, 9000.0, 80.0)
    assert (probe.cable_detected, probe.cable_score, probe.cable_confidence) == (False, 0.0, "not applicable")
    assert probe.full_arena_scale == 0.45


def test_a_rat_from_2800_mm2_needs_the_corroboration():
    corroborated = decide(summary(area=2000.0), summary(found=20, area=3000.0), None, arena_span_mm=420.0)
    assert corroborated.grid_scale == 0.45
    small_grid = decide(summary(area=2900.0, coverage=0.8), summary(found=20, area=3000.0), None,
                        arena_span_mm=600.0)
    assert small_grid.grid_scale == 0.45
    alone = decide(summary(area=2900.0), summary(found=20, area=3000.0), None, arena_span_mm=420.0)
    assert (alone.grid_scale, alone.area_mm2) == (1.0, 2900.0)


def test_a_pup_from_the_zoomed_probe_is_zoomed_by_its_size():
    probe = decide(summary(found=6, area=400.0), summary(found=0), summary(found=20, area=300.0, height=18.0),
                   arena_span_mm=420.0)
    assert (probe.pup, probe.grid_scale, probe.area_mm2, probe.n_found_zoomed) == (True, 1.0, 300.0, 20)
    assert probe.zoom == 2.0
    larger = decide(summary(found=6, area=400.0), summary(found=0), summary(found=20, area=600.0), arena_span_mm=420.0)
    assert larger.zoom == pytest.approx(math.sqrt(1500.0 / 600.0))
    assert probe.full_arena_scale == 1.0


def test_a_small_animal_the_mouse_grid_finds_is_a_pup():
    probe = decide(summary(area=450.0, height=20.0), summary(found=0), None, arena_span_mm=420.0)
    assert (probe.pup, probe.area_mm2) == (True, 450.0)
    assert probe.zoom == pytest.approx(math.sqrt(1500.0 / 450.0))
    assert probe.min_area_mm2 == 67.5


def test_a_long_animal_gets_the_4_5_mm_crop():
    lengths = [100.0] * 20 + [150.0] * 4
    probe = decide(summary(lengths=lengths), summary(found=18), None, arena_span_mm=420.0)
    assert probe.length_p95_mm > 135.0
    assert (probe.grid_scale, probe.pixel_size_mm) == (1.0, 4.5)


def test_a_mouse_in_an_arena_wider_than_the_grid_runs_the_full_pass_smaller():
    probe = decide(summary(coverage=0.9), summary(found=18), None, arena_span_mm=600.0)
    assert (probe.grid_scale, probe.full_arena_scale, probe.arena_coverage) == (1.0, 0.8, 0.9)
    huge = decide(summary(coverage=0.5), summary(found=18), None, arena_span_mm=2000.0)
    assert huge.full_arena_scale == 0.45


@pytest.mark.parametrize("low, high, detected, confidence", [
    (12, 6, True, "high"), (6, 2, True, "moderate"), (3, 0, False, "low"), (0, 0, False, "moderate")])
def test_the_cable_score_and_its_confidence(low, high, detected, confidence):
    probe = decide(summary(cable=(20, low, high)), summary(found=18), None, arena_span_mm=420.0)
    assert probe.cable_score == low / 20 and probe.cable_score_85 == high / 20
    assert (probe.cable_detected, probe.cable_confidence) == (detected, confidence)
    assert probe.cable_score_combined == pytest.approx(0.65 * low / 20 + 0.35 * high / 20)


def test_no_animal_in_a_fifth_of_the_frames_names_the_recording():
    with pytest.raises(AnimalNotFoundError) as caught:
        decide(summary(found=4), summary(found=2), summary(found=3), arena_span_mm=420.0,
               recording="/data/session1/depth.avi")
    text = str(caught.value)
    assert "/data/session1/depth.avi" in text
    assert "in 4 of them at the mouse grid, in 2 at the rat grid, and zoomed for a pup in 3" in text
    assert "at least 20%" in text
    assert caught.value.fix.startswith("check that the recording shows the animal")


def test_a_mouse_sized_animal_the_mouse_grid_finds_in_a_fifth_of_the_frames_is_a_mouse():
    """17 of 24 frames (71%) at the mouse grid, 14 (58%) at the rat grid, 1,400 mm²: no main rule fits."""
    probe = decide(summary(found=17, area=1400.0), summary(found=14, area=1300.0), None, arena_span_mm=420.0)
    assert (probe.grid_scale, probe.pixel_size_mm, probe.pup, probe.zoom) == (1.0, 2.0, False, 1.0)
    assert (probe.area_mm2, probe.n_found, probe.n_found_rat_scale) == (1400.0, 17, 14)
    assert probe.found_fraction == pytest.approx(17 / 24)
    few = decide(summary(found=5, area=600.0), summary(found=0), None, arena_span_mm=420.0)
    assert (few.pup, few.area_mm2, few.found_fraction) == (False, 600.0, pytest.approx(5 / 24))


def test_a_small_animal_the_mouse_grid_finds_in_a_fifth_of_the_frames_is_a_pup_measured_zoomed():
    calls = []

    def run_zoomed():
        calls.append(1)
        return summary(found=20, area=300.0, height=18.0)

    probe = decide(summary(found=17, area=450.0), summary(found=14, area=420.0), None, arena_span_mm=420.0,
                   run_zoomed=run_zoomed)
    assert len(calls) == 1
    assert (probe.pup, probe.grid_scale, probe.area_mm2, probe.height_mm, probe.zoom) == (True, 1.0, 300.0, 18.0, 2.0)
    assert (probe.n_found_zoomed, probe.found_fraction) == (20, pytest.approx(20 / 24))

    def never():
        raise AssertionError("the zoomed probe already ran")

    ran = decide(summary(found=17, area=450.0), summary(found=8), summary(found=10, area=280.0), arena_span_mm=420.0,
                 run_zoomed=never)
    assert (ran.pup, ran.area_mm2, ran.n_found_zoomed, ran.found_fraction) == (True, 280.0, 10, pytest.approx(10 / 24))
    unseen = decide(summary(found=17, area=450.0), summary(found=14, area=420.0), None, arena_span_mm=420.0,
                    run_zoomed=lambda: summary(found=2, area=300.0))
    assert (unseen.pup, unseen.area_mm2, unseen.n_found_zoomed) == (True, 450.0, 2)
    assert unseen.found_fraction == pytest.approx(17 / 24)
    assert unseen.zoom == pytest.approx(math.sqrt(1500.0 / 450.0))


def test_an_animal_the_mouse_grid_barely_finds_raises_with_what_was_found():
    with pytest.raises(AnimalSizeError) as caught:
        decide(summary(found=3, area=1400.0), summary(found=10, area=1300.0), None, arena_span_mm=420.0,
               recording="/data/session2/depth.avi")
    text = str(caught.value)
    assert "/data/session2/depth.avi" in text
    assert "in 3 at the mouse grid (median 1,400 mm²) and in 10 at the rat grid (median 1,300 mm²)." in text
    assert "at least 20% of the frames at the mouse grid" in text
    assert "report the recording" in caught.value.fix
    with pytest.raises(AnimalSizeError, match="in 0 at the mouse grid and in 10 at the rat grid"):
        decide(summary(found=0), summary(found=10, area=1300.0), None, arena_span_mm=420.0)


# -- the bounds -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("area, height, expected", [
    (1500.0, 40.0, (150, 200, 225, 5250, 3300, 90, 150)),
    (4500.0, 58.0, (200, 260, 675, 15750, 9900, 127.6, 150)),
    (10500.0, 98.0, (260, 320, 800, 30000, 23100, 195, 150)),
    (270.0, 20.0, (150, 200, 40.5, 3500, 594, 90, 40.5)),
])
def test_the_bounds_follow_the_area_and_height(area, height, expected):
    found = bounds(area, height)
    names = ("height_clip_mm", "ceiling_mm", "min_area_mm2", "max_area_mm2", "max_reference_area_mm2",
             "max_reference_height_mm", "min_seed_area_mm2")
    assert [found[n] for n in names] == pytest.approx(list(expected))


def test_the_segmenter_keeps_blobs_from_half_the_smallest_area_to_1_35_times_the_largest():
    probe = decide(summary(), summary(found=18), None, arena_span_mm=420.0)
    assert segmenter_area_range(probe) == (112.5, 1.35 * 5250.0)
    assert segmenter_area_range(replace(probe, min_area_mm2=40.0))[0] == 40.0


# -- the file ---------------------------------------------------------------------------------------------------------

@pytest.fixture
def probe():
    return decide(summary(cable=(20, 6, 2)), summary(found=18), None, arena_span_mm=420.0, burn_in=True)


def test_the_probe_reads_back_as_written(probe, tmp_path):
    path = tmp_path / "probe.yaml"
    write_probe(probe, path)
    assert read_probe(path) == probe
    assert path.stat().st_size < 2000


@pytest.mark.parametrize("change, said", [
    (lambda d: d.pop("area_mm2"), "lacks area_mm2"),
    (lambda d: d.update(colour="brown"), "has colour, which this version does not use"),
    (lambda d: d.update(area_mm2="large"), "holds 'large' for area_mm2, which is not a float"),
    (lambda d: d.update(pup="yes"), "holds 'yes' for pup, and true or false was expected"),
])
def test_a_probe_file_from_elsewhere_says_what_is_wrong_and_to_delete_it(probe, tmp_path, change, said):
    data = asdict(probe)
    change(data)
    path = tmp_path / "probe.yaml"
    write_yaml(data, str(path))
    with pytest.raises(ProbeFileError) as caught:
        read_probe(path)
    assert str(path) in str(caught.value) and said in str(caught.value)
    assert caught.value.fix == "delete it; the next extraction of the recording probes it again."


@pytest.mark.parametrize("recorded", ["0" * 64, None], ids=["another-segmenter", "none-recorded"])
def test_a_probe_measured_by_another_segmenter_is_refused(probe, tmp_path, recorded):
    path = tmp_path / "probe.yaml"
    data = asdict(probe)
    if recorded is not None:
        data["segmenter_sha256"] = recorded
    write_yaml(data, str(path))
    with pytest.raises(ProbeFileError) as caught:
        read_probe(path)
    installed = models.MODELS["segmenter"].sha256
    assert f"The saved probe {path} was measured by another segmenter than the one installed: it records " \
           f"{recorded or 'none'}, and the installed segmenter's SHA-256 is {installed}." == caught.value.message
    assert caught.value.fix == "delete it; the next extraction of the recording probes it again."
    write_probe(probe, tmp_path / "written.yaml")
    assert read_yaml(str(tmp_path / "written.yaml"))["segmenter_sha256"] == installed


def test_an_unreadable_probe_file_says_so(tmp_path):
    path = tmp_path / "probe.yaml"
    path.write_text("area_mm2: [1, 2\n")
    with pytest.raises(ProbeFileError, match="cannot be read"):
        read_probe(path)
    path.write_text("- 1\n- 2\n")
    with pytest.raises(ProbeFileError, match="does not hold a probe's values"):
        read_probe(path)
    assert read_yaml(str(path)) == [1, 2]


# -- measuring synthetic animals ------------------------------------------------------------------------------------

def walking(animal, n=60, radius=60.0, still=0.0, still_at=(ds.CX + 20, ds.CY - 10), scene=None, seed=0):
    scene = scene or ds.Scene()
    rng = np.random.default_rng(seed)
    frames = np.empty((n, ds.HEIGHT, ds.WIDTH), dtype=np.uint16)
    n_still = int(round(still * n))
    for i in range(n):
        if i < n_still:
            a = ds.Animal(*still_at, angle=0.3, **animal)
        else:
            t = 2 * np.pi * i / n
            a = ds.Animal(ds.CX + radius * np.cos(t), ds.CY + radius * np.sin(t), angle=t + np.pi / 2, **animal)
        frames[i] = scene.frame([a], rng=rng)
    return frames


@pytest.fixture(scope="module")
def session():
    return models.session("segmenter", 1)


def measure(samples, session, name="synthetic"):
    stage1 = build_stage1(samples, ds.intrinsics(), name)
    return stage1, probe_recording(samples, stage1, session, name)


def test_a_synthetic_mouse_is_a_mouse(session):
    _, probe = measure(walking(MOUSE), session)
    assert (probe.grid_scale, probe.pixel_size_mm, probe.pup, probe.burn_in) == (1.0, 2.0, False, False)
    assert probe.n_found >= 22
    assert 900.0 < probe.area_mm2 < 1700.0
    assert 30.0 < probe.height_mm < 45.0


def test_a_synthetic_rat_is_a_rat(session):
    _, probe = measure(walking(RAT, radius=30.0), session)
    assert (probe.grid_scale, probe.pixel_size_mm, probe.pup) == (0.45, 4.5, False)
    assert probe.area_mm2 > 3600.0 and probe.n_found_rat_scale >= 12
    assert probe.cable_confidence == "not applicable"


def test_a_synthetic_pup_is_found_by_the_zoomed_probe_beside_a_static_block(session):
    stage1, probe = measure(walking(PUP), session)
    assert np.any(stage1.arena.static_object_mask)
    assert (probe.pup, probe.grid_scale, probe.burn_in) == (True, 1.0, False)
    assert probe.n_found_zoomed >= 20
    assert 100.0 < probe.area_mm2 < 300.0 and 12.0 < probe.height_mm < 24.0
    assert probe.zoom == 2.0


def test_an_animal_still_in_almost_every_sample_switches_to_the_floor_plane_over_its_spot(session):
    stage1, probe = measure(walking(MOUSE, still=0.95), session)
    assert probe.burn_in
    moved = apply_probe(stage1, probe)
    assert (stage1.background_mode, moved.background_mode) == ("quantile", "plane_over_burn_in")
    assert moved.roi3d.min_seed_area_mm2 == probe.min_seed_area_mm2
    assert 900.0 < probe.area_mm2 < 1700.0


def test_an_animal_still_beside_the_block_is_measured_and_the_block_stays_in_the_background(session):
    still_at = (ds.CX + 12, ds.CY + 30)
    stage1, probe = measure(walking(MOUSE, still=0.95, still_at=still_at), session)
    bx, by, br, _ = ds.Scene().block
    rows, cols = np.mgrid[0:ds.HEIGHT, 0:ds.WIDTH]
    block = np.hypot(rows - by, cols - bx) < br
    body = ds.Animal(*still_at, angle=0.3, **MOUSE).heights(rows, cols) > 20.0
    assert stage1.burnt_in_patch[body].all() and not stage1.burnt_in_patch[block].any()
    assert stage1.arena.static_object_mask[block].all()

    assert probe.burn_in and not probe.pup
    assert 900.0 < probe.area_mm2 < 1700.0 and probe.length_mm > 50.0 and 30.0 < probe.height_mm < 45.0
    moved = apply_probe(stage1, probe)
    assert moved.background_mode == "plane_over_burn_in"
    np.testing.assert_array_equal(moved.effective_background_mm[block], stage1.background.depth_mm[block])
    np.testing.assert_allclose(moved.effective_background_mm[body], stage1.arena.floor_plane_mm[body], atol=1e-3)


@pytest.mark.parametrize("block", [(300.0, 250.0, 0.0, 0.0), (300.0, 250.0, 10.0, 35.0)],
                         ids=["bare floor", "with the 35 mm block"])
def test_an_empty_arena_raises_that_no_animal_was_found(session, block):
    scene = ds.Scene(block=block)
    samples = np.stack([scene.frame([], rng=np.random.default_rng(i)) for i in range(30)])
    stage1 = build_stage1(samples, ds.intrinsics(), "empty session")
    assert np.any(stage1.arena.static_object_mask) == (block[3] > 0.0)
    assert not np.any(stage1.burnt_in_patch)
    with pytest.raises(AnimalNotFoundError, match="No animal was found in empty session"):
        probe_recording(samples, stage1, session, "empty session")


def test_apply_probe_keeps_the_background_without_burn_in(session):
    stage1, probe = measure(walking(MOUSE), session)
    applied = apply_probe(stage1, probe)
    assert applied.background_mode == "quantile"
    assert applied.height_background_mm is stage1.height_background_mm
    assert applied.roi3d.min_seed_area_mm2 == probe.min_seed_area_mm2 == 150.0
