"""The animal is the blob the cable model's body logits put it in, and its silhouette measures true.

Every scene is a 128-pixel window of body probability with disks for blobs, handed to selection as
logits. A disk is a *dead hole* when its depth is missing, as where a dark object or a shadow returns
nothing: it is never taken for the animal at the start, and it is kept only while the animal tracked
into it has nowhere else to be. Selection on the logits is checked against selection on the
probability over the whole window (``cable_previous_forms``), to the bit.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cable_previous_forms import select_on_probability, sigmoid
from moseq2_extract.depth.cable.select import (GATE_PX, ReferenceArea, logit, select_component,
                                               silhouette_moments)

W = 128
ROWS, COLS = np.mgrid[0:W, 0:W]


def _disk(x, y, r):
    return np.hypot(COLS - x, ROWS - y) <= r


class Window:
    """A window to put blobs in: ``add`` paints a disk with a probability, whether its depth is valid, its
    height and whether it is on a static object."""

    def __init__(self):
        self.probability = np.full((W, W), 0.02, np.float32)
        self.valid = np.ones((W, W), bool)
        self.height = np.zeros((W, W), np.float32)
        self.static = np.zeros((W, W), bool)

    def add(self, x, y, r, p=0.9, valid=True, height=30.0, static=False):
        disk = _disk(x, y, r)
        self.probability[disk] = p
        self.valid[disk] = valid
        self.height[disk] = height if valid else 0.0
        self.static[disk] = static
        return disk

    @property
    def logits(self):
        return np.log(self.probability / (1.0 - self.probability)).astype(np.float32)

    def select(self, previous=None, reference=None):
        return select_component(self.logits, previous, reference, allow=np.ones((W, W), bool),
                                height_mm=self.height, valid=self.valid, static=self.static)


def test_at_the_start_a_dead_hole_is_never_the_animal_however_strong():
    scene = Window()
    scene.add(30, 30, 14, p=0.99, valid=False)
    animal = scene.add(90, 90, 10, p=0.7)
    chosen = scene.select()
    np.testing.assert_array_equal(chosen.mask, animal)
    assert chosen.centre == pytest.approx((90.0, 90.0))
    assert chosen.n_blobs == 2


def test_a_blob_on_a_static_object_with_little_depth_is_a_dead_hole():
    scene = Window()
    scene.add(30, 30, 14, p=0.99, valid=False, static=True)
    scene.valid[_disk(30, 30, 14) & (ROWS < 22)] = True
    animal = scene.add(90, 90, 10, p=0.7)
    np.testing.assert_array_equal(scene.select().mask, animal)


def test_at_the_start_with_only_a_dead_hole_there_is_no_animal():
    scene = Window()
    scene.add(30, 30, 14, p=0.99, valid=False)
    chosen = scene.select()
    assert not chosen.mask.any() and chosen.centre is None and chosen.probability == 0.0
    assert chosen.n_blobs == 1


def test_the_tracked_animal_is_kept_over_a_stronger_blob_past_the_gate():
    scene = Window()
    near = scene.add(76, 64, 10, p=0.6)
    scene.add(64, 64 + GATE_PX + 14, 10, p=0.99)
    np.testing.assert_array_equal(scene.select(previous=(64.0, 64.0)).mask, near)


def test_with_nothing_inside_the_gate_the_best_blob_is_taken():
    scene = Window()
    scene.add(10, 10, 8, p=0.6)
    best = scene.add(118, 118, 9, p=0.95)
    np.testing.assert_array_equal(scene.select(previous=(64.0, 64.0)).mask, best)


def test_an_animal_tracked_into_a_shadow_is_kept_while_it_is_the_only_blob():
    scene = Window()
    shadowed = scene.add(70, 64, 10, p=0.8, valid=False)
    np.testing.assert_array_equal(scene.select(previous=(64.0, 64.0)).mask, shadowed)


def test_a_dead_hole_past_the_gate_is_not_followed():
    scene = Window()
    scene.add(64, 64 + GATE_PX + 8, 10, p=0.95, valid=False)
    chosen = scene.select(previous=(64.0, 64.0))
    assert not chosen.mask.any() and chosen.centre == (64.0, 64.0)


def test_of_two_blobs_as_near_the_one_the_size_of_the_animal_is_taken():
    scene = Window()
    small = scene.add(64 - 20, 64, 8, p=0.9)
    scene.add(64 + 20, 64, 16, p=0.9)
    reference = float(small.sum())
    np.testing.assert_array_equal(scene.select(previous=(64.0, 64.0), reference=reference).mask, small)


def test_blobs_outside_the_area_range_are_not_counted():
    scene = Window()
    scene.add(20, 20, 3, p=0.95)
    animal = scene.add(80, 80, 12, p=0.9)
    chosen = scene.select()
    assert chosen.n_blobs == 1
    np.testing.assert_array_equal(chosen.mask, animal)
    huge = Window()
    huge.probability[:, :] = 0.9
    assert huge.select().n_blobs == 0 and not huge.select().mask.any()


def test_an_empty_window_has_no_animal_and_keeps_the_last_position():
    chosen = Window().select(previous=(50.0, 60.0))
    assert not chosen.mask.any() and chosen.centre == (50.0, 60.0) and chosen.n_blobs == 0


def test_a_pixel_is_body_exactly_where_its_logit_reaches_the_threshold():
    assert logit(0.5) == 0.0
    assert logit(0.45) == pytest.approx(math.log(0.45 / 0.55))
    logits = np.full((W, W), -3.0, np.float32)
    logits[40:60, 40:60] = 0.0
    logits[40:60, 60:61] = np.nextafter(np.float32(0.0), np.float32(-1.0))
    chosen = select_component(logits, None, None, allow=np.ones((W, W), bool), height_mm=np.full((W, W), 30.0,
                              np.float32), valid=np.ones((W, W), bool), static=np.zeros((W, W), bool))
    assert chosen.mask.sum() == 400 and not chosen.mask[:, 60].any()


def test_the_blobs_probability_is_read_off_its_own_logits():
    scene = Window()
    animal = scene.add(64, 64, 10, p=0.8)
    scene.probability[animal & (COLS < 60)] = 0.97
    chosen = scene.select()
    p = sigmoid(scene.logits)[animal]
    assert chosen.probability == float(p.mean()) and chosen.max_probability == float(p.max())
    assert chosen.max_probability == pytest.approx(0.97)


def _random_scene(rng):
    scene = Window()
    for _ in range(int(rng.integers(1, 6))):
        scene.add(float(rng.uniform(8, 120)), float(rng.uniform(8, 120)), float(rng.uniform(3, 18)),
                  p=float(rng.uniform(0.3, 0.999)), valid=bool(rng.random() > 0.2),
                  height=float(rng.uniform(2.0, 60.0)), static=bool(rng.random() > 0.8))
    noise = rng.normal(0.0, 0.08, (W, W)).astype(np.float32)
    scene.probability = np.clip(scene.probability + noise, 1e-4, 1 - 1e-4).astype(np.float32)
    scene.height = np.where(scene.valid, scene.height + rng.normal(0, 2, (W, W)), 0.0).astype(np.float32)
    return scene


@pytest.mark.parametrize("seed", range(40))
def test_selection_on_logits_matches_selection_on_the_probability_to_the_bit(seed):
    rng = np.random.default_rng(seed)
    scene = _random_scene(rng)
    logits = scene.logits
    previous = None if seed % 3 == 0 else (float(rng.uniform(20, 108)), float(rng.uniform(20, 108)))
    reference = None if seed % 4 == 0 else float(rng.uniform(100, 900))
    allow = np.ones((W, W), bool)
    allow[:, :int(rng.integers(0, 20))] = False
    kwargs = dict(allow=allow, height_mm=scene.height, valid=scene.valid, static=scene.static)
    new = select_component(logits, previous, reference, **kwargs)
    old = select_on_probability(sigmoid(logits), previous, reference, **kwargs)
    np.testing.assert_array_equal(new.mask, old.mask)
    assert new.centre == old.centre and new.n_blobs == old.n_blobs
    assert new.probability == old.probability
    if new.mask.any():
        assert new.max_probability == old.max_probability


# -- the reference area ---------------------------------------------------------------------------------------------


def test_the_reference_is_set_on_the_twentieth_area_and_every_tenth_after():
    reference = ReferenceArea()
    for k in range(1, 20):
        reference.update(400 + k, 0.9)
        assert reference.value is None
    reference.update(420, 0.9)
    assert reference.value == float(np.median(np.arange(401, 421)))
    set_at_20 = reference.value
    for k in range(21, 30):
        reference.update(1000, 0.9)
        assert reference.value == set_at_20
    reference.update(1000, 0.9)
    assert reference.value == float(np.median(np.r_[np.arange(401, 421), np.full(10, 1000)]))


def test_only_confident_blobs_of_a_mouses_size_count():
    reference = ReferenceArea()
    for _ in range(30):
        reference.update(500, 0.72)
        reference.update(1800, 0.95)
    assert reference.value is None and reference.state()["added"] == 0


def test_the_reference_is_the_median_of_the_last_400_and_holds_between_updates():
    reference = ReferenceArea()
    for k in range(420):
        reference.update(k, 0.9)
    assert reference.value == float(np.median(np.arange(20, 420)))
    held = reference.value
    for k in range(420, 429):
        reference.update(1700, 0.9)
        assert reference.value == held


def test_a_resumed_reference_continues_exactly():
    rng = np.random.default_rng(3)
    areas = rng.integers(300, 900, 80)
    first = ReferenceArea()
    for a in areas[:37]:
        first.update(int(a), 0.9)
    resumed = ReferenceArea.from_state(first.state())
    for a in areas[37:]:
        first.update(int(a), 0.9)
        resumed.update(int(a), 0.9)
        assert resumed.value == first.value
    assert resumed.state() == first.state()


# -- the silhouette -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [0.0, 0.5, -1.2, math.pi / 2])
def test_an_ellipse_measures_its_length_width_and_axis(angle):
    along = (COLS - 60.3) * math.cos(angle) + (ROWS - 66.8) * math.sin(angle)
    across = -(COLS - 60.3) * math.sin(angle) + (ROWS - 66.8) * math.cos(angle)
    mask = (along / 30.0) ** 2 + (across / 12.0) ** 2 <= 1.0
    x, y, length, width, axis, elongation = silhouette_moments(mask)
    assert (x, y) == pytest.approx((60.3, 66.8), abs=0.2)
    assert length == pytest.approx(60.0, rel=0.02) and width == pytest.approx(24.0, rel=0.03)
    assert elongation == pytest.approx(0.4, rel=0.04)
    turn = (axis - angle + math.pi / 2) % math.pi - math.pi / 2
    assert abs(turn) < 0.01


def test_every_pixel_counts_the_same():
    mask = np.zeros((W, W), bool)
    mask[50:60, 40:80] = True
    x, y, length, width, axis, _ = silhouette_moments(mask)
    assert (x, y) == (59.5, 54.5)
    assert length == pytest.approx(4.0 * math.sqrt((40 ** 2 - 1) / 12.0))
    assert width == pytest.approx(4.0 * math.sqrt((10 ** 2 - 1) / 12.0))
    assert axis == 0.0


def test_a_blob_too_small_to_measure_is_all_nan():
    mask = np.zeros((W, W), bool)
    mask[5, 5:14] = True
    assert all(math.isnan(v) for v in silhouette_moments(mask))
