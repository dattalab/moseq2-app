"""Stage 1 on a synthetic arena: the background, the arena, the grid, the floor drift and the heights.

The scene (``depth_scenes.Scene``) is a tilted floor with an opaque wall on one side and a clear one
on the other, a block standing on the floor, and an animal walking or sitting still. Each test
states what a person sees when Stage 1 gets that part right: an animal that sat still keeps its
height, the block is not an animal, a rearing animal's head past the wall is kept while a
reflection on the wall is not, and a warming camera's drift does not change anyone's height.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from depth_scenes import CX, CY, Animal, Scene, intrinsics
from moseq2_extract.depth import background as background_module
from moseq2_extract.depth.background import compute_background, nan_quantiles, valid_fraction
from moseq2_extract.depth.drift import FloorDrift
from moseq2_extract.depth.geometry import ArenaNotFoundError, detect_arena
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.heights import segmenter_heights, working_heights
from moseq2_extract.depth.intrinsics import DepthUnitsError
from moseq2_extract.depth.roi3d import exterior_pixels, with_min_seed_area
from moseq2_extract.depth.stage1 import (
    build_stage1, effective_background, use_floor_plane_over_burn_in)

SCENE = Scene()


@pytest.fixture(scope="module")
def samples():
    return SCENE.samples(n=60)


@pytest.fixture(scope="module")
def stage1(samples):
    return build_stage1(samples, intrinsics(), "the synthetic recording")


def _pairs(ys, xs):
    return set(zip(np.asarray(ys).tolist(), np.asarray(xs).tolist()))


# -- background ---------------------------------------------------------------------------------------------------


def test_the_background_is_the_empty_arena(stage1):
    inside = SCENE.arena_mask()
    error = np.abs(stage1.background.depth_mm - SCENE.bare())[inside]
    assert np.percentile(error, 99) < 2.0
    assert 1.2 < float(stage1.background.noise_sd_mm) < 1.8
    assert stage1.background.n_samples == 60


def test_an_animal_still_for_most_of_the_samples_stays_out_of_the_background():
    """Where the animal stands more than the 12 mm band above the floor, its samples are a cluster of their
    own and the floor's is kept; within the band (the rim of its body) the two are one cluster."""
    still = Animal(CX, CY, angle=0.3)
    height = still.heights(SCENE.rows, SCENE.cols)
    found = compute_background(SCENE.samples(n=60, still_fraction=0.7))
    error = np.abs(found.depth_mm - SCENE.bare())
    assert error[height > 15].max() < 4.0
    assert error[height > 0].max() < 13.0


def test_the_background_is_the_same_however_many_rows_are_processed_at_once(samples, monkeypatch):
    whole = compute_background(samples)
    monkeypatch.setattr(background_module, "_SLAB_SAMPLES", samples.shape[0] * samples.shape[2] * 7)
    assert len(background_module._row_bands(samples)) > 50
    slabbed = compute_background(samples)
    np.testing.assert_array_equal(slabbed.depth_mm, whole.depth_mm)
    assert slabbed.noise_sd_mm == whole.noise_sd_mm


def test_quantiles_match_numpy_and_ignore_missing_samples():
    rng = np.random.default_rng(5)
    stack = rng.normal(600, 20, (31, 6, 7)).astype(np.float32)
    stack[rng.random(stack.shape) < 0.3] = np.nan
    stack[:, 0, 0] = np.nan
    found = nan_quantiles(stack, (0.15, 0.5, 0.85))
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        expected = np.nanquantile(stack.astype(np.float64), (0.15, 0.5, 0.85), axis=0)
    for got, want in zip(found, expected):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-3)
        assert np.isnan(got[0, 0])


def test_the_clear_wall_never_holds_a_depth(samples):
    held = valid_fraction(samples)
    r, rows = SCENE.r, SCENE.rows
    assert held[(r > SCENE.radius + 2) & (r < SCENE.radius + SCENE.wall - 2) & (rows < CY - 5)].max() == 0.0
    assert held[SCENE.arena_mask()].min() == 1.0


# -- arena --------------------------------------------------------------------------------------------------------


def test_the_arena_is_found_with_its_floor_and_tilt(stage1):
    arena, truth = stage1.arena, SCENE.arena_mask()
    assert (arena.mask & truth).sum() / (arena.mask | truth).sum() > 0.95
    assert np.abs(arena.floor_plane_mm - SCENE.plane())[truth].max() < 0.5
    assert arena.floor_depth_mm == pytest.approx(670.0, abs=1.0)
    pixel = 670.0 / 365.5
    assert arena.tilt_mm_per_m == pytest.approx(1000 * np.hypot(0.04, 0.03) / pixel, rel=0.03)
    assert arena.area_cm2 == pytest.approx(truth.sum() * pixel**2 / 100, rel=0.05)
    assert arena.segmentation_mask[arena.mask].all() and arena.segmentation_mask.sum() > arena.mask.sum()


def test_the_block_on_the_floor_is_a_static_object(stage1):
    bx, by, br, _ = SCENE.block
    block = np.hypot(SCENE.rows - by, SCENE.cols - bx) < br
    found = stage1.arena.static_object_mask
    assert found[block].mean() > 0.9 and found[~block].sum() < 20


def test_the_same_samples_always_give_the_same_stage1(samples, stage1):
    again = build_stage1(samples, intrinsics(), "the synthetic recording")
    np.testing.assert_array_equal(again.arena.mask, stage1.arena.mask)
    np.testing.assert_array_equal(again.arena.floor_plane_mm, stage1.arena.floor_plane_mm)
    np.testing.assert_array_equal(again.height_background_mm, stage1.height_background_mm)


def test_a_view_with_no_floor_stops_naming_the_recording():
    cols = np.arange(512, dtype=np.float64)[None, :]
    steep = np.broadcast_to(400.0 + 3.0 * cols, (424, 512)).astype(np.float32)
    with pytest.raises(ArenaNotFoundError) as raised:
        detect_arena(steep, intrinsics(), "/data/rec/depth.avi")
    assert "/data/rec/depth.avi" in raised.value.message and "200 cm²" in raised.value.message
    assert "github.com/dattalab/moseq2-app/issues" in raised.value.fix


def test_depths_that_are_not_millimeters_stop_stage1(samples):
    with pytest.raises(DepthUnitsError, match="/data/rec/depth.avi"):
        build_stage1((samples // 10).astype(np.uint16), intrinsics(), "/data/rec/depth.avi")


# -- grid ---------------------------------------------------------------------------------------------------------


def test_the_grid_centres_the_arena_at_two_millimeters_a_pixel(stage1):
    grid = build_arena_grid(stage1.arena, stage1.intrinsics)
    assert grid.fits and grid.size == 256 and grid.effective_mm_per_px == 2.0
    ys, xs = np.nonzero(stage1.arena.mask)
    centre = np.array([0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max()), 1.0])
    assert grid.raw_to_grid @ centre == pytest.approx([127.5, 127.5], abs=1e-3)
    assert grid.raw_to_grid[0, 0] == pytest.approx((670.0 / 365.5) / 2.0, rel=0.01)
    back = grid.grid_to_raw @ np.array([127.5, 127.5, 1.0])
    assert back == pytest.approx(centre[:2], abs=1e-3)
    assert grid.wall_channel[128, 128] == 1.0 and grid.wall_channel[0, 0] == -0.5
    assert grid.wall_channel.min() == -0.5 and grid.wall_channel.max() == 1.0


def test_the_rat_grid_spans_more_of_the_floor(stage1):
    mouse = build_arena_grid(stage1.arena, stage1.intrinsics)
    rat = build_arena_grid(stage1.arena, stage1.intrinsics, scale=0.45)
    assert rat.effective_mm_per_px == pytest.approx(2.0 / 0.45)
    assert rat.raw_to_grid[0, 0] == pytest.approx(mouse.raw_to_grid[0, 0] * 0.45)
    assert (rat.wall_channel > 0).sum() < (mouse.wall_channel > 0).sum()


def test_an_arena_larger_than_the_grid_does_not_fit(stage1):
    big = np.zeros_like(stage1.arena.mask)
    big[SCENE.r < 160] = True
    grid = build_arena_grid(replace(stage1.arena, mask=big), stage1.intrinsics)
    assert not grid.fits and grid.arena_size_mm[0] > 512
    assert build_arena_grid(replace(stage1.arena, mask=big), stage1.intrinsics, scale=0.45).fits


# -- floor drift --------------------------------------------------------------------------------------------------


def _drifting(drift, seed=3):
    return SCENE.frame([Animal(CX, CY)], drift=drift, rng=np.random.default_rng(seed))


def test_each_frame_is_measured_against_its_own_floor(stage1):
    tracker = FloorDrift.from_stage1(stage1)
    assert 300 < tracker.n_pixels < 1000
    assert tracker.update(_drifting(6.0)) == pytest.approx(6.0, abs=0.3)
    assert tracker.update(_drifting(10.0, seed=4)) == pytest.approx(10.0, abs=0.3)
    assert tracker.drift_mm == pytest.approx(6.0 + 0.1 * 4.0, abs=0.3)


def test_a_frame_wide_flicker_is_removed_from_the_heights(stage1):
    """Every pixel of each frame moves by a shared random amount (about 1 mm SD, as on the flickering cameras); the
    animal's height, measured against each frame's offset, comes out as it stands."""
    rng = np.random.default_rng(40)
    flicker = rng.normal(0.0, 1.0, 40)
    walker = Animal(CX + 15, CY + 5, height=40.0)
    body = walker.heights(SCENE.rows, SCENE.cols) > 35
    tracker = FloorDrift.from_stage1(stage1)
    errors, offsets = [], []
    for k, shift in enumerate(flicker):
        frame = SCENE.frame([walker], drift=3.0 + shift, rng=np.random.default_rng(100 + k))
        offset = tracker.update(frame, exclude_box=(CX - 50, CY - 40, CX + 80, CY + 50))
        offsets.append(offset)
        heights = segmenter_heights(frame, stage1, offset).mm
        errors.append(float(np.median(heights[body] - walker.heights(SCENE.rows, SCENE.cols)[body])))
    assert np.std(np.asarray(offsets) - (3.0 + flicker)) < 0.6
    assert np.std(errors) < 0.6 and np.std(flicker) > 0.8


def test_a_frame_without_flicker_keeps_its_heights(stage1):
    tracker = FloorDrift.from_stage1(stage1)
    walker = Animal(CX + 15, CY + 5, height=40.0)
    offsets = [tracker.update(SCENE.frame([walker], drift=5.0, rng=np.random.default_rng(200 + k)))
               for k in range(10)]
    assert np.abs(np.asarray(offsets) - 5.0).max() < 0.5


def test_a_jump_beyond_the_guard_is_ignored(stage1):
    tracker = FloorDrift.from_stage1(stage1)
    tracker.update(_drifting(6.0))
    before = tracker.drift_mm
    assert tracker.update(_drifting(55.0, seed=5)) == before


def test_a_frame_with_too_few_floor_pixels_falls_back_to_the_running_average(stage1):
    tracker = FloorDrift.from_stage1(stage1)
    for k, drift in enumerate((6.0, 7.0, 5.0, 6.5)):
        tracker.update(_drifting(drift, seed=k))
    before = tracker.drift_mm
    assert tracker.update(_drifting(12.0), exclude_box=(0, 0, 511, 423)) == before
    assert tracker.update(np.zeros((424, 512), np.uint16)) == before
    assert abs(before - 6.5) < 1.0


def test_the_animal_does_not_pull_the_drift(stage1):
    tracker = FloorDrift.from_stage1(stage1)
    big = Animal(CX, CY, half_length=60.0, half_width=40.0, height=30.0)
    frame = SCENE.frame([big], drift=4.0, rng=np.random.default_rng(6))
    assert tracker.update(frame) == pytest.approx(4.0, abs=0.3)


# -- heights ------------------------------------------------------------------------------------------------------


def test_an_animal_stands_its_height_above_the_floor(stage1):
    walker = Animal(CX + 20, CY - 10, height=40.0)
    heights = segmenter_heights(SCENE.frame([walker]), stage1, 0.0)
    body = walker.heights(SCENE.rows, SCENE.cols)
    peak = heights.mm[body > 39]
    assert peak.size > 20 and np.median(peak) == pytest.approx(40.0, abs=1.5) and np.abs(peak - 40.0).max() < 9.0
    floor = SCENE.arena_mask() & (body == 0) & ~stage1.arena.static_object_mask
    assert np.abs(heights.mm[floor]).max() < 8.0
    assert heights.mm.dtype == np.float32 and heights.valid.dtype == np.uint8


def test_a_pixel_deeper_than_the_floor_is_negative_not_wrapped(stage1):
    hole = (np.hypot(SCENE.rows - CY, SCENE.cols - (CX - 40)) < 4)
    frame = SCENE.frame(blobs=[(hole, SCENE.bare() + 30.0)], noise=False)
    heights = segmenter_heights(frame, stage1, 0.0)
    assert heights.mm[hole] == pytest.approx(np.full(hole.sum(), -30.0), abs=2.0)


def test_the_drift_is_taken_out_of_every_height(stage1):
    walker = Animal(CX, CY + 30, height=40.0)
    rng = np.random.default_rng(7)
    still = segmenter_heights(SCENE.frame([walker], rng=rng), stage1, 0.0).mm
    rng = np.random.default_rng(7)
    drifted = SCENE.frame([walker], drift=9.0, rng=rng)
    corrected = segmenter_heights(drifted, stage1, 9.0).mm
    uncorrected = segmenter_heights(drifted, stage1, 0.0).mm
    inside = SCENE.arena_mask()
    assert np.abs(corrected - still)[inside].max() < 1.01
    assert np.median((uncorrected - still)[inside]) == pytest.approx(-9.0, abs=1.0)


def test_heights_over_a_window_match_the_whole_frame(stage1):
    walker = Animal(CX + 30, CY + 20)
    frame = SCENE.frame([walker])
    whole = segmenter_heights(frame, stage1, 2.0)
    out = (np.empty((96, 96), np.float32), np.empty((96, 96), np.uint8))
    y0, x0 = int(CY + 20) - 48, int(CX + 30) - 48
    window = segmenter_heights(frame, stage1, 2.0, y0, x0, y0 + 96, x0 + 96, out=out)
    assert window.mm is out[0] and window.valid is out[1] and (window.y0, window.x0) == (y0, x0)
    np.testing.assert_array_equal(window.mm, whole.mm[y0:y0 + 96, x0:x0 + 96])


def test_the_block_is_no_height_against_the_background(stage1):
    bx, by, br, bh = SCENE.block
    block = np.hypot(SCENE.rows - by, SCENE.cols - bx) < br - 2
    frame = SCENE.frame([Animal(CX - 40, CY)])
    quantile = segmenter_heights(frame, stage1, 0.0).mm
    assert np.abs(quantile[block]).max() < 6.0


def test_an_animal_burnt_into_the_background_gets_its_height_back_against_the_plane():
    still = Animal(CX, CY, angle=0.3)
    burnt = build_stage1(SCENE.samples(n=40, still_fraction=0.95), intrinsics(), "burnt")
    body = still.heights(SCENE.rows, SCENE.cols) > 35
    frame = SCENE.frame([still])
    assert np.median(segmenter_heights(frame, burnt, 0.0).mm[body]) < 10.0
    plane = use_floor_plane_over_burn_in(burnt)
    assert plane.background_mode == "plane_over_burn_in"
    assert np.median(segmenter_heights(frame, plane, 0.0).mm[body]) > 35.0
    assert effective_background(burnt.background.depth_mm, burnt.arena, "quantile") is burnt.background.depth_mm
    with pytest.raises(ValueError):
        effective_background(burnt.background.depth_mm, burnt.arena, "median")


def test_only_the_burnt_in_animal_gets_the_floor_plane_and_the_block_keeps_its_background():
    still = Animal(CX, CY, angle=0.3)
    samples = SCENE.samples(n=40, still_fraction=0.95)
    burnt = build_stage1(samples, intrinsics(), "burnt")
    bx, by, br, _ = SCENE.block
    block = np.hypot(SCENE.rows - by, SCENE.cols - bx) < br - 2
    body = still.heights(SCENE.rows, SCENE.cols)
    assert burnt.burnt_in_patch[body > 20].all() and not burnt.burnt_in_patch[block].any()

    patched = use_floor_plane_over_burn_in(burnt)
    assert patched.background_mode == "plane_over_burn_in"
    heights = segmenter_heights(SCENE.frame([still]), patched, 0.0).mm
    assert np.median(heights[body > 35]) > 35.0
    assert np.abs(heights[block]).max() < 6.0
    outside = ~burnt.burnt_in_patch
    np.testing.assert_array_equal(patched.effective_background_mm[outside], burnt.background.depth_mm[outside])
    built = build_stage1(samples, intrinsics(), "burnt", background_mode="plane_over_burn_in")
    np.testing.assert_array_equal(built.effective_background_mm, patched.effective_background_mm)


def test_a_block_that_never_moves_and_an_animal_that_never_left_are_no_burnt_in_patch(stage1):
    assert np.any(stage1.arena.static_object_mask) and not np.any(stage1.burnt_in_patch)
    never_left = build_stage1(SCENE.samples(n=40, still_fraction=1.0), intrinsics(), "never left")
    assert np.any(never_left.arena.static_object_mask) and not np.any(never_left.burnt_in_patch)
    with pytest.raises(ValueError, match="needs the burnt-in patch"):
        effective_background(stage1.background.depth_mm, stage1.arena, "plane_over_burn_in")


def test_a_rearing_head_past_the_clear_wall_is_kept_with_its_height(stage1):
    rear = SCENE.rearing_animal()
    frame = SCENE.frame([rear])
    truth = rear.heights(SCENE.rows, SCENE.cols)
    past = (truth > 0) & ~stage1.arena.mask
    heights = segmenter_heights(frame, stage1, 0.0)
    found = _pairs(heights.exterior_y, heights.exterior_x)
    assert past.sum() > 50 and found == _pairs(*np.nonzero(past))
    ys, xs = heights.exterior_y, heights.exterior_x
    assert np.all(heights.valid[ys, xs] == 1)
    assert np.abs(heights.mm[ys, xs] - truth[ys, xs]).max() < 6.0


def test_a_rearing_head_over_the_opaque_wall_is_kept_in_part(stage1):
    rear = SCENE.rearing_animal(angle=np.pi / 2)
    truth = rear.heights(SCENE.rows, SCENE.cols) > 0
    ys, xs = exterior_pixels(SCENE.frame([rear]), 0.0, stage1.roi3d)
    assert xs.size > 30 and truth[ys, xs].all()


def test_a_steep_rear_against_the_opaque_wall_keeps_its_head(stage1):
    """Against an opaque wall, only the haunches (43 mm) sit 16 mm or more inside the arena; the chest rises to
    95 mm within 16 mm of the wall and the head (105-115 mm) is past it. The head's cap comes from the whole
    body, so the head is kept, while a taller artefact on the wall beyond it (140 then 160 mm) is not."""
    sd = stage1.roi3d.signed_dist_mm
    lateral = SCENE.r * (np.arctan2(SCENE.rows - CY, SCENE.cols - CX) - np.pi / 2)
    heights = np.zeros(sd.shape)
    across = np.abs(lateral) < 11
    heights[across & (sd >= 16) & (sd < 80)] = 43.0
    chest = across & (sd >= 0) & (sd < 16)
    heights[chest] = 95.0 - 35.0 * sd[chest] / 16.0
    narrow = np.abs(lateral) < 9
    head = narrow & (sd >= -8) & (sd < 0)
    heights[head] = 105.0 - 10.0 * sd[head] / 8.0
    artefact = narrow & (sd >= -18) & (sd < -8)
    heights[artefact] = np.where(sd[artefact] >= -12, 140.0, 160.0)
    frame = SCENE.frame(blobs=[(heights > 0, SCENE.plane() - heights)], rng=np.random.default_rng(31))
    found = _pairs(*exterior_pixels(frame, 0.0, stage1.roi3d))
    assert len(found & _pairs(*np.nonzero(head))) >= 0.8 * head.sum()
    assert not found & _pairs(*np.nonzero(artefact))


def test_a_reflection_on_the_wall_is_not_part_of_the_animal(stage1):
    blob, depth = SCENE.detached_blob()
    frame = SCENE.frame([Animal(CX, CY)], blobs=[(blob, depth)])
    heights = segmenter_heights(frame, stage1, 0.0)
    outside = blob & ~stage1.arena.mask
    assert outside.sum() > 50
    assert heights.exterior_x.size == 0 and np.all(heights.mm[outside] == 0)


def test_a_large_drift_reaches_the_same_head(stage1):
    rear = SCENE.rearing_animal()
    still = _pairs(*exterior_pixels(SCENE.frame([rear], rng=np.random.default_rng(8)), 0.0, stage1.roi3d))
    for drift in (30.0, 60.0):
        frame = SCENE.frame([rear], drift=drift, rng=np.random.default_rng(8))
        assert _pairs(*exterior_pixels(frame, drift, stage1.roi3d)) == still


def test_a_seed_smaller_than_the_animal_size_allows_keeps_nothing(stage1):
    frame = SCENE.frame([SCENE.rearing_animal()])
    ys, xs = exterior_pixels(frame, 0.0, with_min_seed_area(stage1.roi3d, 1e6))
    assert xs.size == 0


def test_the_band_outside_the_arena_reaches_about_120_mm(stage1):
    band = stage1.roi3d.outer_band
    assert not (band & stage1.arena.mask).any()
    pixel = 670.0 / 365.5
    reach = SCENE.r[band].max() - SCENE.radius
    assert reach * pixel == pytest.approx(120.0, abs=6.0)


# -- working heights ----------------------------------------------------------------------------------------------


def _working(stage1, frame, ceiling=120.0, clip=150.0, exterior=None):
    return working_heights(frame, stage1.height_background_mm, stage1.height_background_valid,
                           stage1.arena.segmentation_mask, stage1.arena.dist_to_wall_mm, 0.0,
                           clip_mm=clip, ceiling_mm=ceiling, mm_per_px=stage1.arena.mm_per_px, exterior=exterior)


def test_a_head_above_the_ceiling_stays_and_a_cable_is_dropped(stage1):
    plane = SCENE.plane()
    body = np.hypot(SCENE.rows - CY, SCENE.cols - CX) < 14
    head = np.hypot(SCENE.rows - CY, SCENE.cols - CX) < 5
    cable = np.hypot(SCENE.rows - CY, SCENE.cols - (CX + 45)) < 3
    frame = SCENE.frame(blobs=[(body, plane - 70.0), (head, plane - 130.0), (cable, plane - 130.0)])
    working, valid, rejected = _working(stage1, frame)
    assert rejected[cable].all() and np.all(working[cable] == 0)
    assert not rejected[head].any() and np.all(working[head] == 120.0)
    ring = body & ~head
    assert np.abs(working[ring] - 70.0).max() < 6.0
    assert valid[SCENE.arena_mask()].all()


def test_working_heights_are_clipped_to_the_height_clip(stage1):
    body = np.hypot(SCENE.rows - CY, SCENE.cols - CX) < 14
    frame = SCENE.frame(blobs=[(body, SCENE.plane() - 90.0)])
    working, _, rejected = _working(stage1, frame, ceiling=200.0, clip=60.0)
    assert working.max() == 60.0 and not rejected.any() and working.min() == 0.0
