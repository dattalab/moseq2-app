"""The wall's curved foot: an animal in front of it is measured from the floor plane, on both tracks.

Where a wall curves into the floor, the curve's lowest 25 mm lies inside the arena, so an animal standing in
front of it was measured from the curve rather than the floor and stepped down by the curve's height where
it crossed the arena's outline (``heights``, "The wall's curved foot").

``heights.wall_fillet``, ``heights.restore_fillet`` and the temporal hole fill are checked on hand-made
arrays. ``FilletScene`` is ``depth_scenes.Scene`` with its opaque wall curving into the floor over the
arena's last 10 pixels (about 18 mm), up to 24 mm; ``REAR`` is an animal rearing against it
(``Scene.rearing_animal`` on the opaque side). Each track's crop is cut with Stage 1 as built and with the
curve left out (``depth_scenes.without_fillet``) and compared with the animal's true heights: the step at the
outline is gone, an empty curve gains nothing past the floor's noise, the open floor and a static block on it
keep their heights, and, on a walk to the wall tracked by the segmenter, nothing but the crops' heights moves,
and only near the wall.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion

from cable_scenes import probe as cable_probe
from depth_scenes import CX, CY, Animal, Scene, intrinsics, without_fillet
from moseq2_extract.depth import models, track
from moseq2_extract.depth.cable.frame import cabled_frame, decode_flags
from moseq2_extract.depth.cable.refiner import WINDOW, Refined, window_origin
from moseq2_extract.depth.cable.select import Selection
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.heights import (FILLET_RAMP_MIN_MM, FILLET_RIM_MM, measured_heights, restore_fillet,
                                          wall_fillet, working_heights)
from moseq2_extract.depth.holes import animal_patch, fill_holes, hole_kernels
from moseq2_extract.depth.probe import apply_probe, probe_recording
from moseq2_extract.depth.roi3d import exterior_pixels
from moseq2_extract.depth.stage1 import build_stage1
from moseq2_extract.depth.types import Candidate


@dataclass
class FilletScene(Scene):
    """``Scene`` whose opaque wall curves into the floor: over the arena's last ``curve_px`` pixels the floor
    rises as the square of the distance, to ``curve_mm`` at the arena's edge, and the wall rises from there."""

    curve_px: float = 10.0
    curve_mm: float = 24.0

    def curve(self):
        """The curve's height above the floor plane at every pixel inside the arena, mm (0 off it)."""
        t = np.clip((self.r - (self.radius - self.curve_px)) / self.curve_px, 0.0, 1.0)
        return np.where((self.rows >= CY) & (self.r < self.radius), self.curve_mm * t ** 2, 0.0)

    def bare(self):
        depth = super().bare() - self.curve()
        wall = (self.rows >= CY) & (self.r >= self.radius) & (self.r < self.radius + self.wall)
        lifted = self.plane() - np.maximum(self.curve_mm, self.rim_height * (self.r - self.radius) / self.wall)
        depth[wall] = lifted[wall]
        return depth


CURVED = FilletScene()
REAR = CURVED.rearing_animal(angle=np.pi / 2)
CLIP_MM, CEILING_MM = 250.0, 280.0


@pytest.fixture(scope="module")
def curved():
    return build_stage1(CURVED.samples(n=60), intrinsics(), "the curved-wall recording")


def _candidate(animal, scene):
    """The ``Candidate`` holding exactly ``animal``'s pixels, on a grid that is the image itself."""
    body = animal.heights(scene.rows, scene.cols) > 0
    ys, xs = np.nonzero(body)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return Candidate(x_px=float(animal.x), y_px=float(animal.y), x_mm=0.0, y_mm=0.0, z_mouse_mm=600.0,
                     area_mm2=0.0, length_mm=0.0, width_mm=0.0, angle_rad=float(animal.angle), height_mean_mm=0.0,
                     height_p90_mm=0.0, height_max_mm=0.0, dist_to_wall_mm=0.0, valid_fraction=1.0,
                     mean_probability=1.0, max_probability=1.0, bbox_px=(x0, y0, x1, y1), box=(x0, y0, x1, y1),
                     mask=body[y0:y1, x0:x1], grid_to_raw=(1.0, 0.0, 1.0, 0.0))


def _patch(stage1, raw, candidate):
    x0, y0, x1, y1 = candidate.bbox_px
    exterior = exterior_pixels(raw, 0.0, stage1.roi3d, y0 - 40, x0 - 40, y1 + 40, x1 + 40)
    return animal_patch(raw, None, None, stage1, 0.0, candidate, exterior, clip_mm=CLIP_MM, ceiling_mm=CEILING_MM,
                        kernels=hole_kernels(stage1.arena.mm_per_px))


def _window(patch):
    rows, cols = patch.heights.shape
    return slice(patch.y0, patch.y0 + rows), slice(patch.x0, patch.x0 + cols)


# -- the tables and the ramp, on hand-made arrays ---------------------------------------------------------------------

def test_the_curve_is_measured_only_on_an_opaque_wall_inside_the_arenas_rim_and_outside_static_objects():
    """Columns, 10 mm from the wall unless given: flat floor; 0.4 mm and 0.6 mm above the plane; 12 mm of curve;
    24 mm at 25 mm from the wall; 30 mm; a 31 mm block against the wall; a static object; 24 mm at 30, 35 and
    40 mm from the wall (half, then none); a transparent wall inside the arena (taken as the floor plane),
    outside it (kept), on a static object (taken as the floor plane), 40 mm from the wall (kept), and over an
    unusable floor plane (kept)."""
    n = 16
    floor = np.full((1, n), 700.0, np.float32)
    floor[0, 15] = 50.0
    above = np.array([[0.0, 0.4, 0.6, 12.0, 24.0, 30.0, 31.0, 24.0, 24.0, 24.0, 24.0,
                       24.0, 24.0, 24.0, 24.0, 24.0]], np.float32)
    background = floor - above
    distance = np.full((1, n), 10.0, np.float32)
    distance[0, [4, 8, 9, 10, 14]] = [25.0, 30.0, 35.0, 40.0, 40.0]
    arena = np.ones((1, n), bool)
    arena[0, 12] = False
    distance[0, 12] = 0.0
    static = np.zeros((1, n), bool)
    static[0, [7, 13]] = True
    wall = np.ones((1, n), bool)
    wall[0, 11:] = False
    crop_background, fillet, ramp_start = wall_fillet(background, floor, arena, distance, static, wall, 1.5)
    curve = (floor - background)[0]
    expected = np.zeros(n, np.float32)
    expected[[2, 3, 4, 5]] = curve[[2, 3, 4, 5]]
    expected[8] = 0.5 * curve[8]
    np.testing.assert_allclose(fillet[0], expected, rtol=1e-6)
    assert np.all(fillet[0][expected == 0] == 0.0)
    kept = background.copy()
    kept[0, [11, 13]] = floor[0, [11, 13]]
    np.testing.assert_array_equal(crop_background, kept)
    assert crop_background.dtype == fillet.dtype == np.float32
    assert ramp_start == FILLET_RAMP_MIN_MM == 6.0
    assert wall_fillet(background, floor, arena, distance, static, wall, 5.0)[2] == 10.0


def test_the_curve_is_added_back_along_a_ramp_from_the_floors_noise():
    """Up to the ramp's start nothing is added; 10 mm past it, the whole curve; on flat floor nothing, to the bit."""
    heights = np.array([-3.0, 0.0, 6.0, 11.0, 16.0, 40.0, 100.0], np.float32)
    restore_fillet(heights, np.full(7, 20.0, np.float32), 6.0)
    np.testing.assert_allclose(heights, [-3.0, 0.0, 6.0, 21.0, 36.0, 60.0, 120.0], atol=1e-5)
    flat = np.random.default_rng(0).normal(30.0, 40.0, (40, 40)).astype(np.float32)
    kept = flat.copy()
    restore_fillet(flat, np.zeros_like(flat), 6.0)
    np.testing.assert_array_equal(flat, kept)


def test_the_temporal_fill_measures_the_neighbouring_frames_in_front_of_the_curve_too():
    """A pixel with no depth on a 20 mm curve, under an animal 80 mm above the floor in the frames either side,
    is filled with 80 mm, as its neighbours are measured; without the curve, with 60 mm."""
    background = np.full((7, 7), 680.0, np.float32)
    fillet = np.full((7, 7), 20.0, np.float32)
    animal = np.full((7, 7), 620, np.uint16)
    raw = animal.copy()
    raw[3, 3] = 0
    usable = np.ones((7, 7), bool)
    kernels = hole_kernels(2.0)

    def fill(curve):
        work, valid, rejected = working_heights(raw, background, usable, usable, np.full((7, 7), 100.0, np.float32),
                                                0.0, clip_mm=CLIP_MM, ceiling_mm=CEILING_MM, mm_per_px=2.0,
                                                fillet_mm=curve, fillet_ramp_start_mm=6.0)
        return fill_holes(work, valid, rejected, usable, usable, background, 0.0, animal, animal, clip_mm=CLIP_MM,
                          ceiling_mm=CEILING_MM, kernels=kernels, fillet_mm=curve, fillet_ramp_start_mm=6.0)

    heights, _, filled = fill(fillet)
    assert filled[3, 3] and filled.sum() == 1
    np.testing.assert_allclose(heights, 80.0)
    heights, _, filled = fill(None)
    assert filled[3, 3] and heights[3, 3] == pytest.approx(60.0)


def test_measured_heights_are_zero_where_the_depth_is_missing():
    background = np.full((3, 3), 700.0, np.float32)
    raw = np.full((3, 3), 650, np.uint16)
    raw[1, 1] = 0
    usable = np.ones((3, 3), bool)
    usable[0, 0] = False
    heights, valid = measured_heights(raw, background, usable, 5.0, np.full((3, 3), 10.0, np.float32), 6.0)
    assert not valid[1, 1] and not valid[0, 0] and heights[1, 1] == heights[0, 0] == 0.0
    assert heights[2, 2] == pytest.approx(65.0)


# -- the curved-wall scene ---------------------------------------------------------------------------------------------

def test_the_curve_is_found_where_the_wall_curves_and_nowhere_past_the_rim(curved):
    """The curve, about 18 mm deep, lies inside the rim, where it is found at its own height; past 35 mm from the
    wall nothing is, though the background's whole-millimetre depths sit up to 1.5 mm off the fitted plane
    there."""
    truth = CURVED.curve()
    band = (truth > 2.0) & curved.arena.mask & ~curved.arena.static_object_mask
    assert band.sum() > 200
    assert float(curved.arena.dist_to_wall_mm[band].max()) < 25.0
    on = curved.fillet_mm > 0
    assert on[band].mean() > 0.95
    np.testing.assert_allclose(curved.fillet_mm[band & on], truth[band & on], atol=2.0)
    open_floor = curved.arena.mask & (curved.arena.dist_to_wall_mm >= FILLET_RIM_MM)
    assert float((curved.arena.floor_plane_mm - curved.height_background_mm)[open_floor].max()) > 0.5
    assert not np.any(curved.fillet_mm[open_floor])
    np.testing.assert_array_equal(curved.crop_background_mm, curved.height_background_mm)


def test_a_rearing_animal_keeps_its_height_where_it_crosses_the_arenas_outline(curved):
    """Measured from the curve, the animal in front of it stood lower by the curve's height and stepped up by
    about 24 mm where it crossed the outline; measured from the floor plane in front of it, it stands at its own
    height on both sides."""
    raw = CURVED.frame([REAR], rng=np.random.default_rng(3))
    candidate = _candidate(REAR, CURVED)
    new = _patch(curved, raw, candidate)
    old = _patch(without_fillet(curved), raw, candidate)
    np.testing.assert_array_equal(new.mask, old.mask)
    np.testing.assert_array_equal(new.valid, old.valid)
    window = _window(new)
    truth = REAR.heights(CURVED.rows, CURVED.cols)[window]
    curve = curved.fillet_mm[window]
    front = new.mask & new.valid & (curve > 3.0) & (truth - curve >= 20.0)
    assert front.sum() >= 20
    assert float(np.median((truth - old.heights)[front])) > 8.0
    assert float(np.max(np.abs(new.heights - truth)[front])) <= 5.0

    inside = curved.arena.mask[window]
    edge_in = new.mask & new.valid & inside & ~binary_erosion(inside, iterations=2)
    edge_out = new.mask & new.valid & ~inside & binary_dilation(inside, iterations=2)
    assert edge_in.sum() >= 5 and edge_out.sum() >= 5

    def step(heights):
        error = heights - truth
        return float(np.median(error[edge_out]) - np.median(error[edge_in]))

    assert step(old.heights) > 15.0
    assert abs(step(new.heights)) <= 3.0


def test_an_empty_curve_gains_nothing_past_the_floors_noise():
    """On the bare curve, with floor noise of 3 mm: nothing is added where a pixel measures at or below the ramp's
    start, at most a tenth of the curve per mm past it, and the curve's 95th percentile rises by under 1 mm,
    where measuring it from the floor plane would raise it by the curve's height."""
    scene = FilletScene(noise_sd=3.0)
    stage1 = build_stage1(scene.samples(n=60), intrinsics(), "the noisy curved-wall recording")
    raw = scene.frame([], rng=np.random.default_rng(4))
    ramp = stage1.fillet_ramp_start_mm
    new, valid = measured_heights(raw, stage1.crop_background_mm, stage1.height_background_valid, 0.0,
                                  stage1.fillet_mm, ramp)
    old, _ = measured_heights(raw, stage1.crop_background_mm, stage1.height_background_valid, 0.0)
    on = valid & (stage1.fillet_mm > 10.0)
    assert on.sum() > 100
    added, measured, curve = (new - old)[on], old[on], stage1.fillet_mm[on]
    assert np.all(added[measured <= ramp] == 0.0)
    assert np.all(added <= np.clip((measured - ramp) / 10.0, 0.0, 1.0) * curve + 1e-4)
    assert np.percentile(np.clip(new[on], 0, None), 95) - np.percentile(np.clip(old[on], 0, None), 95) < 1.0
    assert np.percentile(old[on] + curve, 95) > 15.0


def test_a_static_block_on_the_open_floor_keeps_its_heights(curved):
    """The scene's 35 mm block is a static object on the open floor, past the rim: no curve on it or around it,
    and an animal standing over it is measured exactly as before."""
    bx, by, br, _ = CURVED.block
    static = curved.arena.static_object_mask & (np.hypot(CURVED.rows - by, CURVED.cols - bx) < br + 2.0)
    assert static.sum() > 50
    assert float(curved.arena.dist_to_wall_mm[static].min()) > FILLET_RIM_MM
    assert not np.any(curved.fillet_mm[static])
    animal = Animal(bx + 6.0, by, half_length=18.0, half_width=10.0, height=55.0)
    raw = CURVED.frame([animal], rng=np.random.default_rng(5))
    candidate = _candidate(animal, CURVED)
    new = _patch(curved, raw, candidate)
    old = _patch(without_fillet(curved), raw, candidate)
    assert np.any(static[_window(new)] & new.mask)
    np.testing.assert_array_equal(new.mask, old.mask)
    np.testing.assert_array_equal(new.heights, old.heights)


# -- the untethered track: only the crops' heights move ---------------------------------------------------------------

def _walk_to_the_wall():
    """40 frames at 30 a second: a walk round the centre for the tracker's start, then straight to the opaque wall,
    rising into a rear against it over the last ten."""
    frames, animals = [], []
    for k in range(40):
        if k < 24:
            a = 0.065 * k
            animal = Animal(CX + 45 * math.cos(a), CY + 45 * math.sin(a), angle=a + math.pi / 2)
        else:
            t = (k - 24) / 15.0
            centre = 45.0 + t * (CURVED.radius - 16.0 - 45.0)
            rise = 95.0 * max(0.0, (k - 30) / 9.0)
            animal = Animal(CX, CY + centre, angle=math.pi / 2, half_length=26.0, half_width=11.0,
                            height=40.0 + 5.0 * t, rise=rise)
        animals.append(animal)
        frames.append(CURVED.frame([animal], rng=np.random.default_rng(200 + k)))
    return np.stack(frames), np.arange(40) * (1000.0 / 30.0), animals


@pytest.fixture(scope="module")
def walked():
    session = models.session("segmenter", 1)
    samples = CURVED.samples(n=60)
    stage1 = build_stage1(samples, intrinsics(), "the curved-wall recording")
    probe = probe_recording(samples, stage1, session, "the curved-wall recording")
    stage1 = apply_probe(stage1, probe)
    frames, times, _ = _walk_to_the_wall()
    runs = []
    for measured_from in (stage1, without_fillet(stage1)):
        tracker = track.AnimalTracker(measured_from, probe, session)
        results = []
        for item in track.with_neighbours(enumerate(frames), times):
            results += tracker.push(*item)
        results += tracker.finish()
        runs.append(results)
    return stage1, runs


def _same(a, b, name):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=name)
    elif isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return
    else:
        assert a == b, name


def test_on_a_walk_to_the_wall_only_the_crops_heights_move(walked):
    """Every frame's animal (the candidate and every one of its measurements), mask, centroid, axis, passes,
    drift, hole fill and probability are the same with the curve and without; the crop's heights (and the
    outline heights the soft outline reads) move; the crop's only on the animal and only up. Against the wall they move by up to the curve's height; on the walk round the
    centre, past the rim, not at all."""
    stage1, (new, old) = walked
    assert len(new) == len(old) == 40
    moved_by = []
    for a, b in zip(new, old):
        for f in fields(a):
            if f.name in ("crop_mm", "outline_mm"):
                continue
            if f.name == "candidate":
                assert (a.candidate is None) == (b.candidate is None)
                if a.candidate is not None:
                    for g in fields(a.candidate):
                        _same(getattr(a.candidate, g.name), getattr(b.candidate, g.name), f"{a.index} {g.name}")
                continue
            _same(getattr(a, f.name), getattr(b, f.name), f"{a.index} {f.name}")
        moved = a.crop_mm != b.crop_mm
        assert not np.any(moved & ~a.mask)
        assert np.all(a.crop_mm >= b.crop_mm)
        moved_by.append(float(np.max(a.crop_mm - b.crop_mm)))
    assert not any(r.lost for r in new)
    assert max(moved_by[:24]) == 0.0
    assert max(moved_by[30:]) > 10.0 and max(moved_by) <= CURVED.curve_mm + 1.0


# -- the cabled track ---------------------------------------------------------------------------------------------------

def _cabled_scene(grid, animal, seed=6):
    """``(raw, refined, selection)`` for ``animal`` with no cable, the cable model's output drawn from its geometry."""
    raw = CURVED.frame([animal], rng=np.random.default_rng(seed))
    centre = grid.raw_to_grid.astype(np.float64) @ np.array([animal.x, animal.y, 1.0])
    origin = window_origin((float(centre[0]), float(centre[1])))
    v, u = np.mgrid[0:WINDOW, 0:WINDOW].astype(np.float64)
    g = grid.grid_to_raw.astype(np.float64)
    cols = g[0, 0] * (u + origin[0]) + g[0, 1] * (v + origin[1]) + g[0, 2]
    rows = g[1, 0] * (u + origin[0]) + g[1, 1] * (v + origin[1]) + g[1, 2]
    truth = animal.heights(rows, cols).astype(np.float32)
    body = truth > 0
    refined = Refined(index=3, origin=origin, body_logits=np.where(body, 3.0, -4.0).astype(np.float32),
                      cable=np.zeros(body.shape, bool), prior_logits=truth / np.float32(50.0), height_mm=truth,
                      valid=np.ones(body.shape, bool))
    return raw, refined, Selection(mask=body, centre=None, probability=0.95, n_blobs=1)


def test_the_cabled_crop_keeps_its_animal_and_measures_it_from_the_floor_in_front_of_the_curve(curved):
    grid = build_arena_grid(curved.arena, curved.intrinsics)
    raw, refined, selection = _cabled_scene(grid, REAR)
    new = cabled_frame(refined, selection, raw, 0.0, curved, grid, cable_probe())
    old = cabled_frame(refined, selection, raw, 0.0, without_fillet(curved), grid, cable_probe())
    assert new.found
    for name in ("centroid_px", "centroid_mm", "z_mouse_mm", "axis_rad", "length_mm", "width_mm", "elongation",
                 "area_mm2", "body_px", "cable_px", "cable_fraction", "exterior_touch"):
        assert getattr(new, name) == getattr(old, name), name
    np.testing.assert_array_equal(new.flags, old.flags)
    body = decode_flags(new.flags)[0]
    for after, before in ((new.heights, old.heights), (new.prior_heights, old.prior_heights)):
        moved = after != before
        assert np.any(moved) and not np.any(moved & ~body)
        assert np.all(after >= before)
        assert float(np.max(after - before)) > 15.0
    assert new.max_height_mm >= old.max_height_mm and new.height_p90_mm >= old.height_p90_mm
