"""Head and tail, the heading model and the smoother, on synthetic animals and sequences.

Each test states what a person sees when the step is right: the axis follows the body and stays
continuous, the head and tail network answers the opposite way for a crop turned round, the heading
model follows the network where it is sure and the body where it is not, recovers after the camera
drops frames, and leaves frames without an animal empty, and the smoothed trajectory removes jitter
without lagging behind a turning, walking animal.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from depth_scenes import CX, CY, Animal, Scene, intrinsics
from moseq2_extract.depth import model_contract, models
from moseq2_extract.depth.heading import axis, flip, hmm, smooth
from moseq2_extract.depth.stage1 import build_stage1

SCENE = Scene()
TWO_PI = 2.0 * math.pi


def angle_diff(a, b):
    return np.abs(np.angle(np.exp(1j * (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))))


# -- the body axis ------------------------------------------------------------------------------------------------


def _ellipse_pixels(angle, half_length=20.0, half_width=8.0):
    rows, cols = np.mgrid[-40:41, -40:41].astype(np.float64)
    along = cols * math.cos(angle) + rows * math.sin(angle)
    across = -cols * math.sin(angle) + rows * math.cos(angle)
    inside = (along / half_length) ** 2 + (across / half_width) ** 2 <= 1.0
    ys, xs = np.nonzero(inside)
    return ys + 60, xs + 160


@pytest.mark.parametrize("angle", [0.0, 0.4, -1.2, math.pi / 2])
def test_the_axis_follows_the_body(angle):
    ys, xs = _ellipse_pixels(angle)
    fit = axis.body_axis(ys, xs, None, 2.0, 2.0)
    assert angle_diff(2 * fit.angle_rad, 2 * angle) < 0.02
    assert -math.pi / 2 < fit.angle_rad <= math.pi / 2
    assert fit.length_mm == pytest.approx(80.0, rel=0.05) and fit.width_mm == pytest.approx(32.0, rel=0.08)
    assert (fit.x, fit.y) == pytest.approx((200.0, 100.0), abs=0.05)


def test_a_tall_spike_does_not_torque_the_untethered_axis():
    """A cable or a leap standing far above the back, off the axis, pulls a height-weighted axis round; the
    5-40 mm clip leaves it on the body."""
    ys, xs = _ellipse_pixels(0.0)
    heights = np.full(ys.shape, 40.0, dtype=np.float32)
    spike = (xs > 210) & (ys < 97)
    assert np.count_nonzero(spike) > 10
    heights[spike] = 250.0
    valid = np.ones(ys.shape, dtype=bool)
    probability = np.full(ys.shape, 0.9, dtype=np.float32)
    clipped = axis.body_axis(ys, xs, axis.untethered_weights(heights, valid, probability, 40.0), 2.0, 2.0)
    raw = axis.body_axis(ys, xs, heights * probability, 2.0, 2.0)
    assert abs(clipped.angle_rad) < 0.01 < abs(raw.angle_rad)


def test_untethered_weights_clip_heights_and_fill_missing_pixels():
    heights = np.array([0.0, 3.0, 20.0, 90.0, 0.0], dtype=np.float32)
    valid = np.array([True, True, True, True, False])
    probability = np.array([1.0, 0.5, 1.0, 1.0, 0.5], dtype=np.float32)
    w = axis.untethered_weights(heights, valid, probability, 60.0)
    np.testing.assert_array_equal(w, np.array([5.0, 2.5, 20.0, 40.0, 20.0], dtype=np.float32))
    assert w.dtype == np.float32


def test_the_axis_stays_continuous_and_damps_round_frames():
    tracker = axis.AxisContinuity()
    assert tracker.step(0.1, 60.0, 20.0) == pytest.approx(0.1)
    # The fit says -pi/2 + 0.05; the previous axis is 0.1, so the continuous axis is the other sign of it.
    assert tracker.step(1.5, 60.0, 20.0) == pytest.approx(1.5)
    assert tracker.step(-math.pi / 2 + 0.05, 60.0, 20.0) == pytest.approx(math.pi / 2 + 0.05)
    # A circle: the axis does not move at all; half way to round, it moves half as far.
    before = tracker.previous
    assert tracker.step(before + 0.4, 30.0, 30.0) == pytest.approx(before)
    assert tracker.step(before + 0.4, 1.075 * 30.0, 30.0) == pytest.approx(before + 0.2)
    tracker.reset()
    assert tracker.step(2.0, 60.0, 20.0) == pytest.approx(2.0 - math.pi)


# -- the flip crop --------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stage1():
    return build_stage1(SCENE.samples(n=60), intrinsics(), "the synthetic recording")


def _scene_frame(animal, seed=3):
    return SCENE.frame([animal], rng=np.random.default_rng(seed))


def _animal_mask(cropper, animal, centroid):
    y0, x0, y1, x1 = cropper.window(centroid)
    return animal.heights(SCENE.rows, SCENE.cols)[y0:y1, x0:x1] > 2.0


def _crop(cropper, animal, angle, **kwargs):
    raw = _scene_frame(animal)
    centroid = (animal.x, animal.y)
    mask = _animal_mask(cropper, animal, centroid)
    return cropper.crop(raw, centroid, angle, SCENE.floor_depth - 30.0, 0.0, mask, **kwargs).copy()


def test_the_crop_is_centred_on_the_animal_and_turned_along_its_axis(stage1):
    cropper = flip.FlipCropper(stage1, 58.0, 40.0, 150.0)
    animal = Animal(CX + 20, CY - 10, angle=0.7)
    channels = cropper.raw_channels(_scene_frame(animal), (animal.x, animal.y), 0.7, SCENE.floor_depth - 30.0, 0.0,
                                    _animal_mask(cropper, animal, (animal.x, animal.y)))
    silhouette = channels[2] > 0
    rows, cols = np.nonzero(silhouette)
    # 64 pixels span 3.2 x 58 mm, so the 52 mm body is about 18 pixels long and lies along the rows' axis.
    assert np.mean(rows) == pytest.approx(31.5, abs=1.0) and np.mean(cols) == pytest.approx(31.5, abs=1.0)
    assert np.ptp(cols) > 2 * np.ptp(rows)
    assert channels[0][silhouette].max() == pytest.approx(40.0, abs=4.0)
    assert np.all(channels[0][~silhouette] == 0.0)
    # The unmasked height keeps the animal and the floor around it; the wall distance grows inward.
    assert channels[1][silhouette].max() > 30.0
    assert channels[3].min() > 0.0


def test_the_network_input_is_normalized_by_body_size():
    raw = np.zeros((5, 64, 64), dtype=np.float32)
    raw[0], raw[1], raw[2], raw[3], raw[4] = 80.0, 300.0, 1.0, 43.5, -30.0
    out = flip.normalize(raw, 58.0, 40.0)
    assert out.shape == (5, model_contract.FLIP_OUT_SIZE, model_contract.FLIP_OUT_SIZE) and out.dtype == np.float32
    np.testing.assert_allclose(out[:, 10, 10], [1.0, 2.5, 1.0, 1.0 - 43.5 / 87.0, -0.25], rtol=1e-6)
    # Small animals: the divisors have floors of 12 mm and 20 mm. The floor channel is dropped near the wall
    # (wall proximity over 0.98) unless the silhouette is set.
    raw[2], raw[3] = 0.0, 0.0
    small = flip.normalize(raw, 10.0, 5.0)
    assert small[0, 0, 0] == 2.0 and small[1, 0, 0] == 2.5
    assert small[3, 0, 0] == pytest.approx(1.0) and small[4, 0, 0] == 0.0


def test_the_cropper_takes_the_probes_size_and_the_lower_of_its_clip_and_ceiling(stage1):
    probe = SimpleNamespace(length_mm=61.0, height_mm=37.0, height_clip_mm=150.0, ceiling_mm=120.0)
    cropper = flip.FlipCropper.from_probe(stage1, probe)
    assert (cropper.length_mm, cropper.height_mm, cropper.clip_mm) == (61.0, 37.0, 120.0)
    assert cropper.crop_mm == pytest.approx(3.2 * 61.0) and cropper.pixel_mm == pytest.approx(3.2 * 61.0 / 64)
    # A tiny animal still gets a crop at least 3.2 x 25 mm across.
    assert flip.FlipCropper(stage1, 12.0, 8.0, 150.0).crop_mm == pytest.approx(80.0)


def test_the_window_is_clipped_at_the_image_edge(stage1):
    cropper = flip.FlipCropper(stage1, 58.0, 40.0, 150.0)
    y0, x0, y1, x1 = cropper.window((3.4, 420.6))
    assert (y0, x0) == (421 - cropper.half_px, 0) and (y1, x1) == (424, 3 + cropper.half_px + 1)
    assert cropper.half_px == math.ceil(3.2 * 58.0 / stage1.arena.mm_per_px * 0.78) + 10


def test_a_masked_pixel_without_depth_takes_its_neighbouring_frames_height(stage1):
    cropper = flip.FlipCropper(stage1, 58.0, 40.0, 150.0)
    animal = Animal(CX, CY, angle=0.0, half_length=26.0, half_width=12.0, height=40.0)
    raw = _scene_frame(animal)
    hole = (np.abs(SCENE.rows - CY) <= 2) & (np.abs(SCENE.cols - CX) <= 2)
    holed = raw.copy()
    holed[hole] = 0
    centroid = (CX, CY)
    mask = _animal_mask(cropper, animal, centroid)
    args = (centroid, 0.0, SCENE.floor_depth - 30.0, 0.0, mask)
    filled = cropper.raw_channels(holed, *args, previous=raw, following=raw).copy()
    whole = cropper.raw_channels(raw, *args).copy()
    np.testing.assert_allclose(filled[0], whole[0], atol=1e-4)


def test_the_cable_is_suppressed_in_both_height_channels(stage1):
    cropper = flip.FlipCropper(stage1, 58.0, 40.0, 150.0)
    animal = Animal(CX, CY, angle=0.0)
    raw = _scene_frame(animal)
    centroid = (CX, CY)
    window = cropper.window(centroid)
    y0, x0, y1, x1 = window
    mask = _animal_mask(cropper, animal, centroid)
    cable = np.zeros(mask.shape, dtype=bool)
    rows = np.arange(y0, y1)[:, None]
    cable[np.broadcast_to(np.abs(rows - CY) <= 1, mask.shape)] = True
    prior = np.full(mask.shape, 7.0, dtype=np.float32)
    args = (centroid, 0.0, SCENE.floor_depth - 30.0, 0.0, mask)
    plain = cropper.raw_channels(raw, *args).copy()
    cabled = cropper.raw_channels(raw, *args, cable_mask=cable, cable_height_mm=prior).copy()
    on_body = plain[2] > 0
    row = 31  # the crop's middle rows lie on the cable
    body_cols = np.nonzero(on_body[row])[0]
    assert body_cols.size > 4
    assert np.allclose(cabled[0][row, body_cols[2:-2]], 7.0, atol=0.5)
    assert np.allclose(cabled[1][row, body_cols[2:-2]], 7.0, atol=0.5)
    off_body = ~on_body[row]
    off_body[:4] = off_body[-4:] = False
    assert np.all(cabled[1][row, off_body] <= plain[1][row, off_body] + 1e-4)
    np.testing.assert_array_equal(cabled[2], plain[2])


def test_a_rearing_head_past_the_arena_outline_stays_in_the_crop(stage1):
    """The 3D arena test keeps a head beyond the clear wall; without it, the mask loses every pixel outside the
    2D outline."""
    rear = SCENE.rearing_animal()
    raw = SCENE.frame([rear], rng=np.random.default_rng(11))
    cropper = flip.FlipCropper(stage1, 58.0, 45.0, 150.0)
    centroid = (rear.x, rear.y)
    mask = _animal_mask(cropper, rear, centroid)
    args = (centroid, rear.angle, SCENE.floor_depth - 60.0, 0.0, mask)
    tested = cropper.raw_channels(raw, *args).copy()
    untested = cropper.raw_channels(raw, *args, exterior=(np.zeros(0, np.int32), np.zeros(0, np.int32))).copy()
    assert np.count_nonzero(tested[2]) > np.count_nonzero(untested[2])


# -- the flip network -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def network():
    return flip.FlipNetwork(threads=1)


def test_the_network_answers_the_opposite_way_for_a_crop_turned_round(network):
    rng = np.random.default_rng(0)
    crops = np.empty((40, 5, 48, 48), dtype=np.float32)
    crops[:, 0] = rng.uniform(0.0, 2.0, (40, 48, 48))
    crops[:, 1] = rng.uniform(0.0, 2.5, (40, 48, 48))
    crops[:, 2] = rng.uniform(0.0, 1.0, (40, 48, 48)) > 0.5
    crops[:, 3] = rng.uniform(0.0, 1.5, (40, 48, 48))
    crops[:, 4] = rng.uniform(-0.25, 2.5, (40, 48, 48))
    logits = network.logits(crops)
    turned = network.logits(np.ascontiguousarray(crops[:, :, ::-1, ::-1]))
    np.testing.assert_allclose(turned, -logits, atol=1e-5)
    p = flip.head_probability(logits)
    np.testing.assert_allclose(flip.head_probability(turned), 1.0 - p, atol=1e-6)


def test_the_head_and_tail_answer_reverses_with_the_crop_angle(stage1, network):
    """Cropping at the axis plus 180 degrees turns the crop round, so the probability flips through the whole
    chain, crop and network together."""
    cropper = flip.FlipCropper(stage1, 58.0, 45.0, 150.0)
    animal = Animal(CX + 10, CY + 5, angle=0.5, rise=40.0)
    forward = _crop(cropper, animal, 0.5)
    backward = _crop(cropper, animal, 0.5 + math.pi)
    p = flip.head_probability(network.logits(np.stack([forward, backward])))
    assert p[0] + p[1] == pytest.approx(1.0, abs=0.03)
    # Most pixels of the turned crop are the crop turned round; the bilinear samples' fixed-point rounding
    # differs a little between the two.
    assert np.mean(np.abs(backward - forward[:, ::-1, ::-1]) < 0.02) > 0.97


def test_crops_fill_the_batch_in_place_and_run_in_order(network):
    rng = np.random.default_rng(1)
    crops = rng.uniform(0.0, 1.0, (5, 5, 48, 48)).astype(np.float32)
    small = flip.FlipNetwork(threads=1, batch_size=3, session=network.session)
    got = []
    for crop in crops:
        small.slot()[:] = crop
        if small.full:
            got.append(small.run())
    got.append(small.run())
    assert small.run().size == 0
    np.testing.assert_array_equal(np.concatenate(got), network.logits(crops))
    small.slot(), small.slot(), small.slot()
    with pytest.raises(RuntimeError, match="call run"):
        small.slot()


def test_a_frame_under_a_cable_softens_its_logit():
    logits = np.array([4.0, 4.0, 4.0, -60.0], dtype=np.float32)
    p = flip.head_probability(logits, cable_fraction=np.array([0.0, 0.25, 0.75, 0.0]))
    assert p[0] == p[1] == pytest.approx(1.0 / (1.0 + math.exp(-4.0)), rel=1e-6)
    assert p[2] == pytest.approx(1.0 / (1.0 + math.exp(-4.0 / 2.5)), rel=1e-6)
    assert p[3] == pytest.approx(1.0 / (1.0 + math.exp(30.0)), rel=1e-5)
    assert p.dtype == np.float32


def test_the_calibration_must_have_no_velocity_term():
    calibration = models.flip_calibration()
    assert calibration["vel_weight"] == 0.0
    with pytest.raises(model_contract.ContractMismatch, match="vel_weight"):
        model_contract.check_flip_calibration({**calibration, "vel_weight": 0.5}, models.MODELS["flip"].sha256)


# -- the heading model ----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def calibration():
    return models.flip_calibration()


def walking_sequence(n=3000, seed=0, error_rate=0.05):
    """A wandering animal: its true heading, the axis the segmentation gives (mod 180 degrees, 1 degree of
    noise), its elongation (round bouts of 0.9 among 0.4) and a network right 95% of the time."""
    rng = np.random.default_rng(seed)
    true = np.cumsum(rng.normal(0.0, math.radians(2.0), n)) + 1.0
    e = np.full(n, 0.4)
    for start in range(300, n, 700):
        e[start:start + 40] = 0.9
    theta = np.mod(true + math.pi / 2 + rng.normal(0.0, math.radians(1.0), n), math.pi) - math.pi / 2
    along = np.cos(true - theta) > 0
    right = rng.uniform(size=n) > error_rate
    p = np.where(along == right, 0.93, 0.07)
    intervals = np.full(n, 1000.0 / 30.0)
    intervals[0] = np.nan
    return true, theta, p, e, intervals


def test_the_heading_follows_the_animal(calibration):
    true, theta, p, e, intervals = walking_sequence()
    result = hmm.heading_hmm(theta, p, e, intervals, 1000.0 / 30.0, calibration)
    elongated = e < 0.5
    assert np.median(angle_diff(result.heading, true)[elongated]) < math.radians(2.0)
    assert np.mean(angle_diff(result.heading, true)[elongated] < math.pi / 2) > 0.99
    np.testing.assert_array_equal(result.flips, np.cos(result.heading.astype(np.float64) - theta) < 0)
    assert result.heading.dtype == np.float32 and np.all((result.heading >= 0) & (result.heading < TWO_PI))
    assert np.all((result.confidence > 0) & (result.confidence <= 1.0 + 1e-6))
    assert 300.0 < result.turn_kappa < 5000.0


def test_the_heading_does_not_depend_on_which_end_the_axis_names(calibration):
    """Naming the axis by its other end and asking the network about that end describes the same animal."""
    _, theta, p, e, intervals = walking_sequence(n=1500, seed=1)
    a = hmm.heading_hmm(theta, p, e, intervals, 1000.0 / 30.0, calibration)
    b = hmm.heading_hmm(theta + math.pi, 1.0 - p, e, intervals, 1000.0 / 30.0, calibration)
    assert np.max(angle_diff(a.heading, b.heading)) < 1e-5
    np.testing.assert_array_equal(a.flips, ~b.flips)


def test_turning_every_axis_by_whole_states_turns_every_heading(calibration):
    _, theta, p, e, intervals = walking_sequence(n=1500, seed=2)
    a = hmm.heading_hmm(theta, p, e, intervals, 1000.0 / 30.0, calibration)
    turn = 17 * TWO_PI / hmm.K
    b = hmm.heading_hmm(theta + turn, p, e, intervals, 1000.0 / 30.0, calibration)
    assert np.max(angle_diff(b.heading.astype(np.float64), a.heading.astype(np.float64) + turn)) < 1e-5
    assert a.turn_kappa == pytest.approx(b.turn_kappa, rel=1e-9)


def _reversal(gap_intervals):
    """60 frames whose network is sure the head is east, then 20 sure it is west, the axis east-west
    throughout; ``gap_intervals`` frame intervals pass between the two."""
    n = 80
    theta = np.zeros(n)
    p = np.where(np.arange(n) < 60, 0.97, 0.03)
    e = np.full(n, 0.4)
    intervals = np.full(n, 1000.0 / 30.0)
    intervals[0] = np.nan
    intervals[60] = gap_intervals * 1000.0 / 30.0
    return theta, p, e, intervals


@pytest.mark.parametrize("gap, recovers", [(1.0, False), (3.0, True), (10.0, True)])
def test_the_heading_recovers_after_dropped_frames(calibration, gap, recovers):
    """Without a gap, a 180 degree turn in one frame is impossible, and 20 frames of contrary votes don't
    outweigh it; across a gap of a few frames the turn is allowed, and across a long one the heading starts
    afresh."""
    theta, p, e, intervals = _reversal(gap)
    result = hmm.heading_hmm(theta, p, e, intervals, 1000.0 / 30.0, calibration)
    assert np.all(angle_diff(result.heading[:55], 0.0) < 0.1)
    west = angle_diff(result.heading[65:], math.pi) < 0.1
    assert np.all(west) if recovers else not np.any(west)


def test_frames_without_an_axis_stay_empty_and_leave_the_rest_alone(calibration):
    true, theta, p, e, intervals = walking_sequence(n=600, seed=3)
    theta = theta.copy()
    p = p.copy()
    theta[200:230] = np.nan
    p[400] = np.nan
    result = hmm.heading_hmm(theta, p, e, intervals, 1000.0 / 30.0, calibration)
    lost = np.zeros(600, dtype=bool)
    lost[200:230] = True
    assert np.all(np.isnan(result.heading[lost])) and np.all(np.isnan(result.confidence[lost]))
    assert np.all(np.isfinite(result.heading[~lost])) and np.all(np.isfinite(result.confidence[~lost]))
    assert not np.any(result.flips[lost])
    assert angle_diff(result.heading[400], true[400]) < 0.1


def test_float32_gives_the_same_headings_as_float64(calibration):
    _, theta, p, e, intervals = walking_sequence(n=3000, seed=4)
    a = hmm.heading_hmm(theta, p, e, intervals, 1000.0 / 30.0, calibration)
    b = hmm.heading_hmm(theta, p, e, intervals, 1000.0 / 30.0, calibration, dtype=np.float32)
    np.testing.assert_array_equal(a.flips, b.flips)
    assert np.max(angle_diff(a.heading, b.heading)) < 1e-3


def test_slabs_join_seamlessly(calibration, monkeypatch):
    """The emissions are built slab by slab twice (forward and backward); a recording spanning several slabs
    gives what one slab gives."""
    _, theta, p, e, intervals = walking_sequence(n=700, seed=5)
    whole = hmm.heading_hmm(theta, p, e, intervals, 1000.0 / 30.0, calibration)
    monkeypatch.setattr(hmm, "SLAB", 64)
    sliced = hmm.heading_hmm(theta, p, e, intervals, 1000.0 / 30.0, calibration)
    np.testing.assert_array_equal(whole.heading, sliced.heading)
    np.testing.assert_array_equal(whole.confidence, sliced.confidence)


def test_short_and_empty_recordings(calibration):
    empty = hmm.heading_hmm(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), 33.3, calibration)
    assert empty.heading.size == 0 and empty.flips.size == 0
    _, theta, p, e, intervals = walking_sequence(n=20)
    short = hmm.heading_hmm(theta, p, e, intervals, 1000.0 / 30.0, calibration)
    assert short.turn_kappa == hmm.DEFAULT_TURN_KAPPA and np.all(np.isfinite(short.heading))


def test_elongation_and_intervals():
    np.testing.assert_allclose(hmm.elongation([60.0, 0.0, np.nan], [30.0, 5.0, 2.0]), [0.5, 1.0, np.nan])
    np.testing.assert_allclose(hmm.frame_intervals([0.0, 33.0, 70.0]), [np.nan, 33.0, 37.0])


# -- the smoother ---------------------------------------------------------------------------------------------------


def circling(n=600, radius=80.0, speed=4.0):
    """An animal walking a circle at ``speed`` mm per frame, its heading along its path."""
    t = np.arange(n) * speed / radius
    x, y = radius * np.cos(t), radius * np.sin(t)
    heading = np.mod(t + math.pi / 2, TWO_PI)
    return x, y, heading


def test_the_smoother_does_not_lag_a_turning_walking_animal():
    x, y, heading = circling()
    found = np.ones(len(x), dtype=bool)
    hs = smooth.smooth_heading(heading, np.full(len(x), 0.4), found)
    xs, ys = smooth.smooth_centroid(x, y, found)
    inner = slice(20, -20)
    assert np.median(angle_diff(hs, heading)[inner]) < math.radians(0.65)
    assert np.median(np.hypot(xs - x, ys - y)[inner]) < 0.25


def test_the_smoother_removes_jitter():
    x, y, heading = circling()
    rng = np.random.default_rng(0)
    nx, ny = x + rng.normal(0.0, 1.5, len(x)), y + rng.normal(0.0, 1.5, len(x))
    nh = heading + rng.normal(0.0, math.radians(4.0), len(x))
    found = np.ones(len(x), dtype=bool)
    xs, ys = smooth.smooth_centroid(nx, ny, found)
    hs = smooth.smooth_heading(nh, np.full(len(x), 0.4), found)
    assert np.sqrt(np.mean((xs - x) ** 2 + (ys - y) ** 2)) < 0.85 * np.sqrt(np.mean((nx - x) ** 2 + (ny - y) ** 2))
    assert np.sqrt(np.mean(angle_diff(hs, heading) ** 2)) < 0.7 * np.sqrt(np.mean(angle_diff(nh, heading) ** 2))


def test_round_frames_are_smoothed_harder_than_elongated_ones():
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 0.3, 400)
    found = np.ones(400, dtype=bool)
    elongated = smooth.smooth_heading(noise, np.full(400, 0.3), found)
    e = np.full(400, 0.3)
    e[::2] = 0.95
    mixed = smooth.smooth_heading(noise, e, found)
    # A round frame between two elongated ones is pulled towards them.
    assert np.mean(np.abs(mixed[::2] - noise[::2])) > np.mean(np.abs(elongated[::2] - noise[::2]))


def test_the_heading_smoother_wraps_and_respects_runs():
    heading = np.array([math.pi - 0.02, -math.pi + 0.02, math.pi - 0.01, -math.pi + 0.01, np.nan, 2.0, 2.1, 2.2])
    found = np.array([True, True, True, True, True, False, True, True])
    out = smooth.smooth_heading(heading, np.full(8, 0.3), found)
    # Headings either side of +-pi average to pi, not to 0; the NaN and the lost frame keep their values.
    assert np.all(angle_diff(out[:4], math.pi) < 0.02)
    assert np.isnan(out[4]) and out[5] == 2.0
    assert angle_diff(out[6:], [2.15, 2.15]).max() < 0.06


def test_the_centroid_is_predicted_through_lost_frames():
    x = np.arange(40, dtype=np.float64) * 2.0
    found = np.ones(40, dtype=bool)
    found[:5] = False
    found[20:25] = False
    xs, ys = smooth.smooth_centroid(np.where(found, x, np.nan), np.zeros(40), found)
    assert np.all(np.isfinite(xs))
    np.testing.assert_allclose(xs[20:25], x[20:25], atol=0.5)
    assert np.all(ys == 0.0)
    nothing = smooth.smooth_centroid(x, x, np.zeros(40, dtype=bool))
    assert np.all(np.isnan(nothing[0])) and np.all(np.isnan(nothing[1]))


def _blob(size=80):
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float64)
    r2 = ((cols - 39.5) / 20.0) ** 2 + ((rows - 39.5) / 9.0) ** 2
    heights = np.where(r2 < 1.0, 40.0 * np.sqrt(np.clip(1.0 - r2, 0.0, None)), 0.0).astype(np.float32)
    heights[39:41, 50:55] = 200.0
    return heights, heights > 0


def test_the_warp_turns_and_moves_the_crop_to_the_smoothed_pose():
    frame, mask = _blob()
    same, same_mask = smooth.warp_crop(frame, mask, 0.3, 0.3 + 5e-5, 1e-4, -1e-4, 150.0)
    np.testing.assert_array_equal(same, frame)
    np.testing.assert_array_equal(same_mask, mask)
    # A heading 90 degrees round from the crop's: the body's long axis turns from x to y.
    turned, turned_mask = smooth.warp_crop(frame, mask, 0.0, math.pi / 2, 0.0, 0.0, 150.0)
    rows, cols = np.nonzero(turned_mask)
    assert np.ptp(rows) > 2 * np.ptp(cols)
    assert turned.max() <= 150.0 and np.all(turned[~turned_mask] == 0.0)
    # A smoothed centroid 3 pixels to the right of the crop's centre moves the body 3 pixels left.
    moved, moved_mask = smooth.warp_crop(frame, mask, 0.0, 0.0, 3.0, 0.0, 255.0)
    np.testing.assert_array_equal(moved_mask[:, :-3], mask[:, 3:])
    # On an unrotated crop the smoothed centroid offset is along the image's axes whatever the heading.
    offset, _ = smooth.warp_crop(frame, mask, 0.0, math.pi, 3.0, 0.0, 255.0)
    np.testing.assert_allclose(offset, smooth.warp_crop(moved, moved_mask, 0.0, math.pi, 0.0, 0.0, 255.0)[0],
                               atol=1e-3)


def test_warp_crops_leaves_lost_frames_empty_and_quantizes():
    frame, mask = _blob()
    frames = np.stack([frame, frame])
    masks = np.stack([mask, mask])
    out, out_masks = smooth.warp_crops(frames, masks, np.array([True, False]), np.zeros(2), np.zeros(2),
                                       np.zeros(2), np.zeros(2), np.full(2, 2.0), np.zeros(2), 2.0, 150.0)
    assert np.all(out[1] == 0.0) and not np.any(out_masks[1])
    np.testing.assert_array_equal(out_masks[0][:, :-1], mask[:, 1:])
    u8 = smooth.quantize(np.array([[-3.0, 2.5, 3.5, 300.0]], dtype=np.float32), np.array([[True, True, True, False]]))
    np.testing.assert_array_equal(u8, [[0, 2, 4, 0]])
    assert smooth.crop_area_height(frame, mask, 2.0) == (float(mask.sum()) * 4.0, pytest.approx(frame[mask].mean()))
    assert smooth.crop_area_height(frame, np.zeros_like(mask), 2.0)[0] == 0.0


def test_the_scalars_come_from_the_smoothed_trajectory():
    n = 6
    found = np.array([True, True, False, True, True, True])
    x = np.array([0.0, 3.0, np.nan, 9.0, 12.0, 12.0])
    y = np.zeros(n)
    z = np.array([650.0, 650.0, np.nan, 50.0, 650.0, 650.0])
    heading = np.array([0.1, 3.1, np.nan, -3.1, -3.0, -3.0])
    arena = np.zeros((424, 512), dtype=bool)
    arena[50:300, 100:400] = True
    intr = intrinsics()
    out = smooth.trajectory_scalars(found, x, y, z, heading, np.full(n, 60.0), np.full(n, 30.0), np.full(n, 900.0),
                                    np.full(n, 25.0), arena, intr)
    assert tuple(out) == smooth.SCALAR_NAMES and all(v.dtype == np.float32 and v.shape == (n,) for v in out.values())
    np.testing.assert_allclose(out["centroid_x_px"][[0, 1]], intr.cx + np.array([0.0, 3.0]) * intr.fx / 650.0 - 100,
                               rtol=1e-6)
    assert np.isnan(out["centroid_x_mm"][2]) and out["area_mm"][2] == 0.0 and out["height_ave_mm"][2] == 0.0
    # The angle is the heading counterclockwise, unwrapped across found frames.
    angle = out["angle"]
    assert angle[0] == pytest.approx(-0.1) and angle[1] == pytest.approx(-3.1)
    assert angle[3] == pytest.approx(3.1 - TWO_PI, abs=1e-5) and angle[4] == pytest.approx(3.0 - TWO_PI, abs=1e-5)
    assert np.isnan(angle[2])
    assert out["velocity_2d_mm"][0] == 0.0 and out["velocity_2d_mm"][1] == pytest.approx(3.0)
    assert out["velocity_theta"][1] == pytest.approx(0.0)
    # An implausible depth (50 mm) falls back to 650 mm for the pixel scalars.
    assert out["length_px"][3] == pytest.approx(60.0 / (650.0 / intr.fx), rel=1e-6)
