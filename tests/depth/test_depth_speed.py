"""The per-frame steps written for speed give the same numbers, to the bit, as their straightforward forms.

Each step below computes only what can reach its output: the head and tail crop builds its channels over
the box the warps read and runs the dip fill over the mask's box; the 3D arena test looks a window
up in the band's integral image and reads a full-arena window from the band's pixel list; the animal's
patch skips the hole fill when no pixel of its mask is missing; the heading model works in place on
Python scalars; the local segmenter pass packs into buffers it keeps. ``previous_forms`` holds the
whole-array forms they are checked against, on synthetic scenes (``depth_scenes``) chosen to reach every
branch: windows clipped at each image edge, specular dips at the edge of an arena running past the image,
holes filled from the neighbouring frames and from around, the cable's mask and height prior, a head rearing
past the clear wall, drifts beyond the 3D test's integer bounds, and gaps that widen and reset the
heading model.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

import depth_scenes as ds
import previous_forms
from depth_scenes import CX, CY, HEIGHT, WIDTH, Animal, Scene, intrinsics
from moseq2_extract.depth import models, roi3d, track
from moseq2_extract.depth.crop import crop_heights
from moseq2_extract.depth.heading import flip, hmm
from moseq2_extract.depth.probe import apply_probe, probe_recording
from moseq2_extract.depth.segment import LocalScratch, Segmenter, pack_grid_window
from moseq2_extract.depth.stage1 import build_stage1

SCENE = Scene()


@pytest.fixture(scope="module")
def stage1():
    return build_stage1(SCENE.samples(n=60), intrinsics(), "the synthetic recording")


# -- the head and tail crop -------------------------------------------------------------------------------------------

def _dipped(raw, animal, rng, n=3):
    """``raw`` with ``n`` 3x3 specular dips inside the animal's body: depths at the floor's."""
    heights = animal.heights(SCENE.rows, SCENE.cols)
    ys, xs = np.nonzero(heights > 15.0)
    if ys.size == 0:
        return raw
    out = raw.copy()
    plane = SCENE.plane()
    for k in rng.choice(ys.size, size=min(n, ys.size), replace=False):
        y, x = ys[k], xs[k]
        block = (slice(max(0, y - 1), y + 2), slice(max(0, x - 1), x + 2))
        out[block] = np.round(plane[block]).astype(np.uint16)
    return out


def _holed(raw, animal, rng):
    """``raw`` with a disc of the animal's depth missing and a few scattered pixels gone."""
    out = raw.copy()
    r = rng.uniform(2.0, 5.0)
    out[np.hypot(SCENE.rows - animal.y, SCENE.cols - animal.x) < r] = 0
    out[rng.integers(0, HEIGHT, 40), rng.integers(0, WIDTH, 40)] = 0
    return out


def _case(rng, cropper, x, y):
    """One frame, its neighbours and a mask for a crop at about ``(x, y)``: the animal's body, together with an
    ellipse elsewhere in the window, so the mask's box runs well past the body and over the floor."""
    animal = Animal(x, y, angle=rng.uniform(-math.pi, math.pi), half_length=rng.uniform(18.0, 30.0),
                    half_width=rng.uniform(8.0, 13.0), height=rng.uniform(25.0, 60.0), rise=rng.uniform(0.0, 40.0))
    drift = float(rng.uniform(-8.0, 8.0))
    raw = _dipped(_holed(SCENE.frame([animal], drift=drift, rng=rng), animal, rng), animal, rng)
    previous = SCENE.frame([replace(animal, x=x - 1.0)], drift=drift, rng=rng)
    following = SCENE.frame([replace(animal, x=x + 1.0)], drift=drift, rng=rng)
    centroid = (x + rng.uniform(-3.0, 3.0), y + rng.uniform(-3.0, 3.0))
    y0, x0, y1, x1 = cropper.window(centroid)
    mask = animal.heights(SCENE.rows, SCENE.cols)[y0:y1, x0:x1] > 2.0
    rows, cols = np.mgrid[0:y1 - y0, 0:x1 - x0]
    ey, ex = rng.uniform(0, y1 - y0), rng.uniform(0, x1 - x0)
    mask |= ((rows - ey) / rng.uniform(4, 15)) ** 2 + ((cols - ex) / rng.uniform(4, 15)) ** 2 < 1.0
    return raw, previous, following, centroid, drift, mask, animal


def _both(cropper, raw, centroid, angle, z, drift, mask, **kwargs):
    new = cropper.raw_channels(raw, centroid, angle, z, drift, mask, **kwargs).copy()
    old = previous_forms.raw_channels(cropper, raw, centroid, angle, z, drift, mask, **kwargs)
    return new, old


@pytest.mark.parametrize("seed", range(6))
def test_the_crop_built_over_the_box_the_warps_read_is_the_whole_window_crop(stage1, seed):
    """Animals anywhere on the image, at any angle and drift, with and without neighbours, a cable, and the 3D
    test run on the window or handed in."""
    rng = np.random.default_rng(seed)
    cropper = flip.FlipCropper(stage1, rng.uniform(40.0, 80.0), 40.0, rng.uniform(80.0, 160.0))
    for trial in range(12):
        x, y = rng.uniform(0, WIDTH - 1), rng.uniform(0, HEIGHT - 1)
        if trial % 3 == 0:  # mostly where the arena is
            x, y = CX + rng.uniform(-110, 110), CY + rng.uniform(-110, 110)
        raw, previous, following, centroid, drift, mask, _ = _case(rng, cropper, x, y)
        kwargs = {}
        if trial % 2:
            kwargs.update(previous=previous, following=following)
        if trial % 4 == 1:
            stripe = np.zeros(mask.shape, dtype=bool)
            stripe[:, int(rng.integers(0, mask.shape[1])):][:, :3] = True
            kwargs.update(cable_mask=stripe, cable_height_mm=rng.uniform(0, 30, mask.shape).astype(np.float32))
        if trial % 3 == 2:
            kwargs.update(exterior=roi3d.exterior_pixels(raw, drift, stage1.roi3d))
        angle = rng.uniform(-math.pi, math.pi)
        z = SCENE.floor_depth - rng.uniform(15.0, 90.0)
        new, old = _both(cropper, raw, centroid, angle, z, drift, mask, **kwargs)
        np.testing.assert_array_equal(new, old, err_msg=f"seed {seed}, trial {trial}, centroid {centroid}")


@pytest.mark.parametrize("centroid", [(2.4, 3.6), (509.7, 421.2), (510.2, 200.0), (256.0, 1.5), (300.0, 422.4),
                                      (0.0, 212.0)], ids=["top-left", "bottom-right", "right", "top", "bottom",
                                                          "left"])
def test_a_window_clipped_at_the_image_edge_gives_the_same_crop(stage1, centroid):
    rng = np.random.default_rng(17)
    cropper = flip.FlipCropper(stage1, 58.0, 40.0, 150.0)
    y0, x0, y1, x1 = cropper.window(centroid)
    assert y0 == 0 or x0 == 0 or y1 == HEIGHT or x1 == WIDTH
    raw, previous, following, _, drift, mask, _ = _case(rng, cropper, *centroid)
    mask = np.ones((y1 - y0, x1 - x0), dtype=bool)  # every pixel of the window, to its clipped edge
    for angle in (0.0, 0.9, -2.4):
        new, old = _both(cropper, raw, centroid, angle, SCENE.floor_depth - 30.0, drift, mask, previous=previous,
                         following=following)
        np.testing.assert_array_equal(new, old)


@pytest.fixture(scope="module")
def wide():
    """An arena running past the image's right edge, as a rat's often does."""
    scene = Scene(radius=262.0)
    return scene, build_stage1(scene.samples(n=60), intrinsics(), "the wide arena")


def test_dips_at_the_image_edge_of_an_arena_running_past_it_get_the_same_fill(wide):
    """There a crop reads the window's last columns, which OpenCV's filter sums apart from its vectors, so the dip
    fill's box must split each row where the whole window does (its left edge on a multiple of 32 pixels); a box
    without that alignment changes about a third of these crops in the last bit."""
    scene, stage1 = wide
    assert stage1.arena.mask[int(CY), WIDTH - 1]
    cropper = flip.FlipCropper(stage1, 58.0, 40.0, 150.0)
    rng = np.random.default_rng(0)
    plane = scene.plane()
    for trial in range(60):
        x, y = WIDTH - rng.uniform(5.0, 40.0), CY + rng.uniform(-60.0, 60.0)
        animal = Animal(x, y, angle=rng.uniform(-math.pi, math.pi), half_length=rng.uniform(18.0, 30.0),
                        half_width=rng.uniform(8.0, 13.0), height=rng.uniform(25.0, 60.0))
        raw = scene.frame([animal], rng=rng)
        heights = animal.heights(scene.rows, scene.cols)
        ys, xs = np.nonzero(heights > 8.0)
        dips = rng.choice(ys.size, size=min(12, ys.size), replace=False)
        raw[ys[dips], xs[dips]] = np.round(plane[ys[dips], xs[dips]]).astype(np.uint16)
        centroid = (x + rng.uniform(-2.0, 2.0), y + rng.uniform(-2.0, 2.0))
        y0, x0, y1, x1 = cropper.window(centroid)
        assert x1 == WIDTH
        mask = heights[y0:y1, x0:x1] > 1.0
        new, old = _both(cropper, raw, centroid, rng.uniform(-math.pi, math.pi), scene.floor_depth - 30.0, 0.0, mask)
        np.testing.assert_array_equal(new, old, err_msg=f"trial {trial}, centroid {centroid}")


def test_a_head_rearing_past_the_clear_wall_gets_the_same_crop(stage1):
    rear = SCENE.rearing_animal()
    raw = SCENE.frame([rear], rng=np.random.default_rng(11))
    cropper = flip.FlipCropper(stage1, 58.0, 45.0, 150.0)
    centroid = (rear.x, rear.y)
    y0, x0, y1, x1 = cropper.window(centroid)
    mask = rear.heights(SCENE.rows, SCENE.cols)[y0:y1, x0:x1] > 2.0
    accepted = roi3d.exterior_pixels(raw, 0.0, stage1.roi3d)
    assert accepted[0].size > 0
    for exterior in (None, accepted, (np.zeros(0, np.int32), np.zeros(0, np.int32))):
        new, old = _both(cropper, raw, centroid, rear.angle, SCENE.floor_depth - 60.0, 0.0, mask, exterior=exterior)
        np.testing.assert_array_equal(new, old)


def test_an_empty_mask_and_a_mask_without_dips_give_the_same_crop(stage1):
    cropper = flip.FlipCropper(stage1, 58.0, 40.0, 150.0)
    animal = Animal(CX, CY, angle=0.3)
    raw = SCENE.frame([animal], noise=False)
    centroid = (CX, CY)
    y0, x0, y1, x1 = cropper.window(centroid)
    for mask in (np.zeros((y1 - y0, x1 - x0), dtype=bool),
                 animal.heights(SCENE.rows, SCENE.cols)[y0:y1, x0:x1] > 15.0):
        new, old = _both(cropper, raw, centroid, 0.3, SCENE.floor_depth - 30.0, 0.0, mask)
        np.testing.assert_array_equal(new, old)


def test_the_cropper_leaves_its_buffers_empty_between_frames(stage1):
    """Every buffer the channels are scattered into holds zero again after a crop, so one frame's pixels never
    reach the next frame's warps."""
    rng = np.random.default_rng(29)
    cropper = flip.FlipCropper(stage1, 58.0, 40.0, 150.0)
    raw, previous, following, centroid, drift, mask, _ = _case(rng, cropper, CX + 20, CY - 10)
    cropper.raw_channels(raw, centroid, 1.1, SCENE.floor_depth - 30.0, drift, mask, previous=previous,
                         following=following)
    for buffer in (cropper._stack, cropper._silhouette):
        assert not buffer.any()


# -- the 3D arena test's band lookups ---------------------------------------------------------------------------------

def _dense(roi):
    """The same arena without its integral image and pixel list: every window read pixel by pixel."""
    return replace(roi, band_count=None, band_ys=None, band_xs=None, band_lo_u16=None, band_hi_u16=None)


def test_the_band_lookups_find_the_same_pixels_in_the_same_order(stage1):
    roi = stage1.roi3d
    dense = _dense(roi)
    frames = {
        "rearing": SCENE.frame([SCENE.rearing_animal()], rng=np.random.default_rng(11)),
        "reflection": SCENE.frame([Animal(CX, CY)], blobs=[SCENE.detached_blob()], rng=np.random.default_rng(12)),
        "walking": SCENE.frame([Animal(CX + 30, CY + 20, angle=1.0)], rng=np.random.default_rng(13)),
    }
    band_y, band_x = np.nonzero(roi.outer_band)
    by, bx = int(band_y[len(band_y) // 2]), int(band_x[len(band_x) // 2])
    windows = {
        "the whole image": (0, 0, None, None),
        "inside the arena": (int(CY) - 20, int(CX) - 20, int(CY) + 20, int(CX) + 20),
        "across the band": (by - 30, bx - 30, by + 30, bx + 30),
        "most of the image": (20, 30, HEIGHT - 10, WIDTH - 40),
        "past the image's corner": (-15, -15, 60, 60),
        "empty": (100, 100, 100, 140),
    }
    seen = 0
    for name, raw in frames.items():
        for drift in (0.0, 7.5, -12.0, 60.0):
            for where, window in windows.items():
                fast = roi3d.exterior_pixels(raw, drift, roi, *window)
                slow = roi3d.exterior_pixels(raw, drift, dense, *window)
                for a, b in zip(fast, slow):
                    assert a.dtype == b.dtype, (name, drift, where)
                    np.testing.assert_array_equal(a, b, err_msg=f"{name}, drift {drift}, {where}")
                seen += fast[0].size
    assert seen > 0, "the scenes put pixels past the arena outline"


def test_each_band_lookup_is_the_one_a_window_takes(stage1):
    roi = stage1.roi3d
    raw = SCENE.frame([SCENE.rearing_animal()], rng=np.random.default_rng(11))
    # The integral image says a window inside the arena holds no band pixel, and one across the band does.
    assert not roi3d._has_band(roi, int(CY) - 20, int(CX) - 20, int(CY) + 20, int(CX) + 20)
    band_y, band_x = np.nonzero(roi.outer_band)
    by, bx = int(band_y[0]), int(band_x[0])
    assert roi3d._has_band(roi, by, bx, by + 1, bx + 1)
    assert roi3d._has_band(roi, 0, 0, HEIGHT, WIDTH)
    # The full image reads the band's pixel list; a window around a stretch of the band reads its pixels.
    assert roi3d._rough_band(raw, roi, 0, 0, HEIGHT, WIDTH) is not None
    assert roi3d._rough_band(raw, roi, by - 5, bx - 5, by + 5, bx + 5) is None
    assert roi3d._rough_band(raw, _dense(roi), 0, 0, HEIGHT, WIDTH) is None


def test_the_band_lookups_hold_what_the_band_holds(stage1):
    roi = stage1.roi3d
    band = roi.outer_band
    assert roi.band_count.shape == (band.shape[0] + 1, band.shape[1] + 1)
    assert int(roi.band_count[-1, -1]) == int(np.count_nonzero(band))
    ys, xs = np.nonzero(band)
    np.testing.assert_array_equal(roi.band_ys, ys)
    np.testing.assert_array_equal(roi.band_xs, xs)
    np.testing.assert_array_equal(roi.band_lo_u16, roi.z_lo_u16[ys, xs])
    np.testing.assert_array_equal(roi.band_hi_u16, roi.z_hi_u16[ys, xs])


# -- the animal's patch -----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tracked():
    session = models.session("segmenter", 1)
    samples = SCENE.samples(n=60)
    stage1 = build_stage1(samples, ds.intrinsics(), "synthetic")
    probe = probe_recording(samples, stage1, session, "synthetic")
    return session, apply_probe(stage1, probe), probe


def test_skipping_the_hole_fill_when_no_mask_pixel_is_missing_changes_nothing_extracted(tracked, monkeypatch):
    """On the tracking walk, whose frames 10, 12, 14 and 30 to 33 have a hole in the animal: every frame's
    masked heights, filled pixels, fractions and crop are the ones the fill on every patch gives."""
    session, stage1, probe = tracked
    _, frames, times = ds.tracking_frames()
    real = track.animal_patch
    opened = []

    def both(raw, previous, following, stage1_, drift, candidate, exterior, **kwargs):
        patch = real(raw, previous, following, stage1_, drift, candidate, exterior, **kwargs)
        every = previous_forms.animal_patch(raw, previous, following, stage1_, drift, candidate, exterior, **kwargs)
        opened.append(patch.filled is not None)
        np.testing.assert_array_equal(patch.mask, every.mask)
        np.testing.assert_array_equal(patch.valid, every.valid)
        np.testing.assert_array_equal(np.where(patch.mask, patch.heights, 0.0),
                                      np.where(every.mask, every.heights, 0.0))
        assert (patch.filled_fraction, patch.valid_fraction) == (every.filled_fraction, every.valid_fraction)
        np.testing.assert_array_equal(patch.outline, every.outline)
        for a, b in zip(crop_heights(patch, candidate, stage1_.intrinsics, 80, 1.5),
                        crop_heights(every, candidate, stage1_.intrinsics, 80, 1.5)):
            np.testing.assert_array_equal(a, b)
        return patch

    monkeypatch.setattr(track, "animal_patch", both)
    tracker = track.AnimalTracker(stage1, probe, session)
    for item in track.with_neighbours(enumerate(frames[:40]), times[:40]):
        tracker.push(*item)
    tracker.finish()
    assert any(opened) and not all(opened), "the walk has frames with and without a missing mask pixel"


# -- the heading model ------------------------------------------------------------------------------------------------

def _heading_inputs(n, seed=5):
    rng = np.random.default_rng(seed)
    axis = np.cumsum(rng.normal(0.0, 0.05, n)) % np.pi
    axis[rng.random(n) < 0.02] = np.nan
    p = np.clip(rng.beta(2.0, 1.0, n), 0.0, 1.0).astype(np.float32)
    e = hmm.elongation(rng.uniform(60.0, 90.0, n), rng.uniform(20.0, 50.0, n))
    times = np.arange(n) * (1000.0 / 30.0)
    times[n // 3:] += 2.5 * 1000.0 / 30.0  # a gap that widens the turn
    times[2 * n // 3:] += 12.0 * 1000.0 / 30.0  # a gap that resets it
    return axis, p, e, hmm.frame_intervals(times)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_heading_model_in_place_gives_the_same_headings(monkeypatch, dtype):
    """Over two slabs of frames, with frames without an axis and both kinds of gap."""
    axis, p, e, intervals = _heading_inputs(hmm.SLAB + 300)
    calibration = models.flip_calibration()
    new = hmm.heading_hmm(axis, p, e, intervals, 1000.0 / 30.0, calibration, dtype=dtype)
    monkeypatch.setattr(hmm, "_forward_backward", previous_forms.forward_backward)
    old = hmm.heading_hmm(axis, p, e, intervals, 1000.0 / 30.0, calibration, dtype=dtype)
    np.testing.assert_array_equal(new.heading, old.heading)
    np.testing.assert_array_equal(new.confidence, old.confidence)
    np.testing.assert_array_equal(new.flips, old.flips)
    assert new.log_likelihood == old.log_likelihood


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_likelihood_slab_in_place_is_the_same(dtype):
    rng = np.random.default_rng(8)
    n = hmm.SLAB + 50
    theta = rng.uniform(0.0, np.pi, n)
    valid = rng.random(n) > 0.1
    kappa = rng.uniform(0.5, 30.0, n)
    eps = rng.uniform(0.01, 0.3, n)
    vote = rng.normal(0.0, 2.0, n)
    emissions = hmm._Emissions(theta, valid, kappa, eps, vote, dtype)
    for s0 in emissions.slabs():
        (L_new, shift_new), (L_old, shift_old) = emissions.slab(s0), previous_forms.slab(emissions, s0)
        assert L_new.dtype == L_old.dtype == dtype
        np.testing.assert_array_equal(L_new, L_old)
        np.testing.assert_array_equal(shift_new, shift_old)


# -- the local segmenter pass -----------------------------------------------------------------------------------------

def test_the_local_window_packed_into_kept_buffers_is_the_same(tracked):
    session, stage1, probe = tracked
    segmenter = Segmenter(stage1, probe, session)
    assert segmenter.local_on_grid and segmenter._scratch is not None
    canvas, size = segmenter.canvas, segmenter.window
    gh, gw = canvas.shape
    rng = np.random.default_rng(31)
    raw = SCENE.frame([SCENE.rearing_animal(), Animal(CX, CY)], rng=rng)
    scratch = LocalScratch.for_canvas(canvas, size)
    centres = [(gw / 2, gh / 2), (2.0, 3.0), (gw - 1.0, gh - 2.0), (-20.0, gh / 2), (gw + 30.0, -40.0)]
    centres += [(rng.uniform(0, gw), rng.uniform(0, gh)) for _ in range(10)]
    for cu, cv in centres:
        for drift in (0.0, -6.0):
            kept = np.empty((3, size, size), dtype=np.float32)
            fresh = np.empty((3, size, size), dtype=np.float32)
            a = pack_grid_window(raw, stage1, drift, canvas, cu, cv, kept, scratch)
            b = pack_grid_window(raw, stage1, drift, canvas, cu, cv, fresh)
            assert a[:2] == b[:2]
            np.testing.assert_array_equal(a[2], b[2])
            np.testing.assert_array_equal(a[3], b[3])
            np.testing.assert_array_equal(kept, fresh, err_msg=f"centre {(cu, cv)}, drift {drift}")
