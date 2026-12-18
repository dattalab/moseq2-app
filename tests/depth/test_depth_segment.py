"""Segmentation, hole filling and crops, on the synthetic scene (``depth_scenes``) and hand-made patches.

The segmenter runs for real on a mouse-sized animal, a pup on the tiled zoomed canvas, and a mouse
in an arena treated as wider than the grid. Hole filling and crops are checked on small arrays.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

import depth_scenes as ds
from moseq2_extract.depth import models
from moseq2_extract.depth.crop import crop_heights, crop_matrix, crop_probability
from moseq2_extract.depth.holes import Patch, fill_holes, hole_kernels, repair_dips, trench_cap
from moseq2_extract.depth.probe import apply_probe, probe_recording
from moseq2_extract.depth.segment import Segmenter, physical_moments
from moseq2_extract.depth.stage1 import build_stage1


@pytest.fixture(scope="module")
def session():
    return models.session("segmenter", 1)


@pytest.fixture(scope="module")
def scene_and_probe(session):
    scene = ds.Scene()
    samples = scene.samples(n=60)
    stage1 = build_stage1(samples, ds.intrinsics(), "synthetic")
    probe = probe_recording(samples, stage1, session, "synthetic")
    return scene, apply_probe(stage1, probe), probe


def mm_area(animal, z_mm):
    """The animal's whole footprint in mm² at depth ``z_mm``; the segmenter leaves out the rim under about
    10 mm, so it measures 70 to 95% of it."""
    mm_per_px = z_mm / ds.FX
    return math.pi * animal.half_length * animal.half_width * mm_per_px * mm_per_px


# -- passes on the arena grid ----------------------------------------------------------------------------------------

def test_the_full_pass_finds_and_measures_the_animal(scene_and_probe, session):
    scene, stage1, probe = scene_and_probe
    animal = ds.Animal(ds.CX + 40, ds.CY - 20, angle=0.5)
    found = Segmenter(stage1, probe, session).full_pass(scene.frame([animal]), 0.0)
    assert found.full_arena and found.n_blobs == 1 and len(found.candidates) == 1
    c = found.candidates[0]
    assert abs(c.x_px - animal.x) < 1.5 and abs(c.y_px - animal.y) < 1.5
    assert 0.70 < c.area_mm2 / mm_area(animal, c.z_mouse_mm) < 0.95
    assert 30.0 < c.height_p90_mm < 42.0 and c.height_max_mm <= 42.0
    assert c.length_mm > 1.8 * c.width_mm
    assert abs(math.remainder(c.angle_rad - 0.5, math.pi)) < 0.1
    assert c.mean_probability > 0.9 and c.max_probability > 0.99
    x0, y0, x1, y1 = c.bbox_px
    assert x0 < c.x_px < x1 and y0 < c.y_px < y1
    u0, v0, u1, v1 = c.box
    assert c.mask.shape == (v1 - v0, u1 - u0)
    ax, tx, ay, ty = found.raw_to_logits
    assert found.logits[int(round(ay * c.y_px + ty)), int(round(ax * c.x_px + tx))] > 0.0


def test_the_local_window_finds_the_same_animal(scene_and_probe, session):
    scene, stage1, probe = scene_and_probe
    animal = ds.Animal(ds.CX - 30, ds.CY + 25, angle=-0.3)
    frame = scene.frame([animal])
    segmenter = Segmenter(stage1, probe, session)
    assert segmenter.local_on_grid
    full = segmenter.full_pass(frame, 0.0).candidates[0]
    local = segmenter.local_pass(frame, 0.0, animal.x + 6, animal.y - 4)
    assert not local.full_arena and local.window != (0, 0)
    c = local.candidates[0]
    assert abs(c.x_px - full.x_px) < 0.5 and abs(c.y_px - full.y_px) < 0.5
    assert c.area_mm2 == pytest.approx(full.area_mm2, rel=0.05)
    assert local.logits.shape == (segmenter.window, segmenter.window)


def test_a_window_away_from_the_animal_finds_nothing(scene_and_probe, session):
    scene, stage1, probe = scene_and_probe
    frame = scene.frame([ds.Animal(ds.CX + 60, ds.CY)])
    empty = Segmenter(stage1, probe, session).local_pass(frame, 0.0, ds.CX - 70, ds.CY - 60)
    assert empty.candidates == []


def test_blobs_outside_the_probe_area_range_are_dropped(scene_and_probe, session):
    scene, stage1, probe = scene_and_probe
    frame = scene.frame([ds.Animal(ds.CX, ds.CY)])
    too_small = replace(probe, max_area_mm2=500.0)
    found = Segmenter(stage1, too_small, session).full_pass(frame, 0.0)
    assert found.n_blobs == 1 and found.candidates == []


def test_two_passes_on_one_frame_are_identical(scene_and_probe, session):
    scene, stage1, probe = scene_and_probe
    frame = scene.frame([ds.Animal(ds.CX + 10, ds.CY + 10)], rng=np.random.default_rng(5))
    first = Segmenter(stage1, probe, session).full_pass(frame, 3.0)
    second = Segmenter(stage1, probe, session).full_pass(frame, 3.0)
    np.testing.assert_array_equal(first.logits, second.logits)
    assert first.candidates[0].x_px == second.candidates[0].x_px


# -- pups and wide arenas -------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pup(scene_and_probe):
    _, stage1, probe = scene_and_probe
    return replace(probe, pup=True, zoom=2.0, area_mm2=170.0, height_mm=18.0, min_area_mm2=40.0,
                   max_area_mm2=3500.0, min_seed_area_mm2=40.0)


def test_the_pup_canvas_is_tiled_and_every_pixel_has_one_tile(scene_and_probe, session, pup):
    _, stage1, _ = scene_and_probe
    segmenter = Segmenter(stage1, pup, session)
    canvas = segmenter.canvas
    assert not segmenter.local_on_grid
    assert canvas.frame.effective_mm_per_px == 1.0 and len(canvas.tiles) >= 4
    count = np.zeros(canvas.shape, dtype=int)
    for _, r0, r1, c0, c1, tr, tc in canvas.pieces:
        count[r0:r1, c0:c1] += 1
        assert 0 <= tr and tr + (r1 - r0) <= 256 and 0 <= tc and tc + (c1 - c0) <= 256
    assert np.all(count == 1)
    assert segmenter.local_effective_mm_per_px == 1.0


def test_a_pup_is_found_on_the_tiled_canvas_and_in_its_window(scene_and_probe, session, pup):
    scene, stage1, _ = scene_and_probe
    animal = ds.Animal(ds.CX - 30, ds.CY - 20, angle=1.0, half_length=8, half_width=4, height=18)
    frame = scene.frame([animal])
    segmenter = Segmenter(stage1, pup, session)
    full = segmenter.full_pass(frame, 0.0)
    assert len(full.candidates) >= 1
    c = full.candidates[0]
    assert abs(c.x_px - animal.x) < 1.0 and abs(c.y_px - animal.y) < 1.0
    assert 0.5 < c.area_mm2 / mm_area(animal, c.z_mouse_mm) < 0.95
    local = segmenter.local_pass(frame, 0.0, animal.x + 3, animal.y + 3)
    assert local.window == (0, 0)
    near = min(local.candidates, key=lambda k: math.hypot(k.x_px - animal.x, k.y_px - animal.y))
    assert abs(near.x_px - c.x_px) < 1.0 and abs(near.y_px - c.y_px) < 1.0


def test_a_wide_arena_runs_the_full_pass_smaller_and_the_window_at_2_mm(scene_and_probe, session):
    scene, stage1, probe = scene_and_probe
    wide = replace(probe, full_arena_scale=0.6)
    animal = ds.Animal(ds.CX - 45, ds.CY - 15, angle=0.2)
    frame = scene.frame([animal])
    segmenter = Segmenter(stage1, wide, session)
    assert not segmenter.local_on_grid
    assert segmenter.canvas.frame.effective_mm_per_px == pytest.approx(2.0 / 0.6)
    full = segmenter.full_pass(frame, 0.0).candidates[0]
    local = segmenter.local_pass(frame, 0.0, animal.x, animal.y).candidates[0]
    assert abs(full.x_px - animal.x) < 2.0 and abs(local.x_px - animal.x) < 1.0
    standard = Segmenter(stage1, probe, session).full_pass(frame, 0.0).candidates[0]
    assert local.area_mm2 == pytest.approx(standard.area_mm2, rel=0.08)
    assert full.area_mm2 == pytest.approx(standard.area_mm2, rel=0.2)


# -- moments ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("angle", [0.0, math.pi / 6, -1.2])
def test_the_moments_of_an_ellipse_are_its_axes(angle):
    rows, cols = np.mgrid[-60:61, -60:61].astype(np.float64)
    along = cols * math.cos(angle) + rows * math.sin(angle)
    across = -cols * math.sin(angle) + rows * math.cos(angle)
    ys, xs = np.nonzero((along / 40.0) ** 2 + (across / 15.0) ** 2 <= 1.0)
    cx, cy, length, width, found = physical_moments(ys, xs, np.ones(xs.size), 0.5, 0.5)
    assert (cx, cy) == pytest.approx((60.0, 60.0), abs=0.05)
    assert length == pytest.approx(40.0, rel=0.02) and width == pytest.approx(15.0, rel=0.03)
    assert abs(math.remainder(found - angle, math.pi)) < 0.01


# -- hole filling -----------------------------------------------------------------------------------------------------

BACKGROUND_MM = 600.0


def patch_case(seed=0):
    """A 60 by 60 patch: a 40 mm disk of animal on a floor, a few pixels with no depth."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:60, 0:60]
    disk = np.hypot(rows - 30, cols - 30) < 15
    heights = np.where(disk, 40.0 + rng.normal(0, 1.0, disk.shape), 0.0).astype(np.float32)
    valid = np.ones(disk.shape, dtype=bool)
    valid[28:31, 28:31] = False
    valid[30, 18] = False
    valid[rng.random(disk.shape) < 0.02] = False
    heights[~valid] = 0.0
    background = np.full(disk.shape, BACKGROUND_MM, dtype=np.float32)
    return disk, heights, valid, background


def neighbour(heights_mm, background):
    return np.clip(np.round(background - heights_mm), 0, 65535).astype(np.uint16)


def test_the_fill_never_paints_a_pixel_that_held_a_depth():
    disk, heights, valid, background = patch_case()
    region = np.ones(disk.shape, dtype=bool)
    kernels = hole_kernels(1.833)
    for previous, following in ((None, None), (neighbour(np.full(disk.shape, 45.0), background),
                                               neighbour(np.full(disk.shape, 47.0), background))):
        out, out_valid, filled = fill_holes(heights, valid, np.zeros_like(valid), region, np.ones_like(valid),
                                            background, 0.0, previous, following, clip_mm=150.0, ceiling_mm=200.0,
                                            kernels=kernels)
        np.testing.assert_array_equal(out[valid], heights[valid])
        assert not np.any(filled & valid)
        assert np.all(out_valid[valid])
        assert np.all(filled[28:31, 28:31])


def test_the_fill_takes_agreeing_neighbours_and_interpolates_the_rest():
    disk, heights, valid, background = patch_case()
    region = np.ones(disk.shape, dtype=bool)
    before = np.full(disk.shape, 40.0)
    after = np.full(disk.shape, 44.0)
    after[30, 18] = 90.0
    out, _, filled = fill_holes(heights, valid, np.zeros_like(valid), region, np.ones_like(valid), background, 0.0,
                                neighbour(before, background), neighbour(after, background), clip_mm=150.0,
                                ceiling_mm=200.0, kernels=hole_kernels(1.833))
    assert out[29, 29] == pytest.approx(42.0)
    assert filled[30, 18] and out[30, 18] != pytest.approx(65.0)
    assert 35.0 < out[30, 18] < 45.0


def test_nothing_missing_is_nothing_filled():
    disk, heights, valid, background = patch_case()
    valid[:] = True
    out, _, filled = fill_holes(heights, valid, np.zeros_like(valid), np.ones_like(valid), np.ones_like(valid),
                                background, 0.0, None, None, clip_mm=150.0, ceiling_mm=200.0,
                                kernels=hole_kernels(1.833))
    assert filled is None and out is heights


def test_the_trench_cap_and_kernels():
    assert (trench_cap(150.0), trench_cap(260.0)) == (105.0, 182.0)
    assert trench_cap(100.0) == 95.0
    k = hole_kernels(1.833)
    assert k.close.shape == (9, 9) and k.pad == 14
    assert (k.sigma1, k.sigma2) == pytest.approx((6.0 / 1.833, 2.5 * 6.0 / 1.833))
    assert hole_kernels(4.5).pad == 12


def test_dips_are_repaired_only_inside_the_mask():
    disk, heights, _, _ = patch_case()
    heights = np.where(disk, 40.0, 3.0).astype(np.float32)
    heights[30, 30] = 4.0
    out = repair_dips(heights, disk)
    assert out[30, 30] == pytest.approx(40.0)
    np.testing.assert_array_equal(out[~disk], heights[~disk])
    np.testing.assert_array_equal(out[disk & (heights >= 10.0)], heights[disk & (heights >= 10.0)])
    assert repair_dips(np.where(disk, 40.0, 0.0).astype(np.float32), disk) is not None


# -- crops ------------------------------------------------------------------------------------------------------------

def test_the_crop_centre_lands_on_the_centroid_at_the_animal_depth():
    intr = ds.intrinsics()
    m = crop_matrix(200.5, 150.25, 0.0, 600.0, intr, 80, 2.0)
    centre = m @ np.array([39.5, 39.5, 1.0])
    assert centre == pytest.approx([200.5, 150.25], abs=1e-4)
    sx, sy = intr.mm_per_px(600.0)
    assert (m[0, 0], m[1, 1]) == pytest.approx((2.0 / sx, 2.0 / sy), rel=1e-6)
    assert m[0, 1] == 0.0 and m[1, 0] == 0.0


def test_the_crop_cuts_the_masked_heights_unrotated():
    intr = ds.intrinsics()
    rows, cols = np.mgrid[0:80, 0:80]
    mask = (np.abs(rows - 40) < 6) & (np.abs(cols - 40) < 15)
    heights = np.where(mask, 30.0, 99.0).astype(np.float32)
    filled = np.zeros_like(mask)
    filled[40, 40] = True
    patch = Patch(y0=100, x0=200, heights=heights, mask=mask, valid=np.ones_like(mask), filled=filled,
                  filled_fraction=1.0 / mask.sum(), valid_fraction=1.0, outline=heights)
    z = 670.0
    mm_px = z / ds.FX
    candidate = type("C", (), {"x_px": 240.0, "y_px": 140.0, "z_mouse_mm": z})()
    crop, crop_mask, crop_filled = crop_heights(patch, candidate, intr, 80, mm_px)
    assert crop.dtype == np.float32 and crop.shape == (80, 80)
    ys, xs = np.nonzero(crop_mask)
    assert xs.max() - xs.min() > 2 * (ys.max() - ys.min())
    assert np.all(crop[~crop_mask] == 0.0) and np.all(crop[crop_mask] <= 30.0 + 1e-4)
    assert 1 <= crop_filled.sum() <= 4 and not np.any(crop_filled & ~crop_mask)
    assert abs(xs.mean() - 39.5) < 1.0 and abs(ys.mean() - 39.5) < 1.0


def test_the_probability_crop_reads_the_logits_and_is_nil_beyond_them():
    intr = ds.intrinsics()
    logits = np.full((96, 96), 2.0, dtype=np.float32)
    candidate = type("C", (), {"x_px": 100.0, "y_px": 100.0, "z_mouse_mm": 600.0})()
    sx, _ = intr.mm_per_px(670.0)
    ax = sx / 2.0
    inside = crop_probability(logits, (ax, 48.0 - ax * 100.0, ax, 48.0 - ax * 100.0), candidate, intr, 80, 1.0)
    assert np.allclose(inside[30:50, 30:50], 1.0 / (1.0 + math.exp(-2.0)), atol=1e-6)
    beyond = crop_probability(logits, (ax, 48.0 - ax * 300.0, ax, 48.0 - ax * 300.0), candidate, intr, 80, 2.0)
    assert float(beyond.max()) < 1e-12
