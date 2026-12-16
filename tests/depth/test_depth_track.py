"""Tracking: the tracker's decisions on hand-made candidates, and the scheduler on the synthetic scene.

The tracker cases are the failures it exists to prevent: a leap beyond the gate, a floating cable, a
still reflection at the start, a rat's rear on rat-sized thresholds, a lock on a dubious blob while
the animal is elsewhere, and a gap in the recording. The scheduler runs the segmenter for real on
``depth_scenes``: when results come out, which pass runs, what a lost frame holds, and that two runs
agree to the bit.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import depth_scenes as ds
from moseq2_extract.depth import models
from moseq2_extract.depth.probe import apply_probe, decide, probe_recording
from moseq2_extract.depth.stage1 import build_stage1
from moseq2_extract.depth.track import (
    FULL_PASS_EVERY, AnimalTracker, AxisOrientation, Thresholds, Tracker, appearance_score, choose_anchor,
    confident_appearance_score, with_neighbours)
from moseq2_extract.depth.types import Candidate
from test_depth_probe import summary

DT = 1.0 / 30.0


def blob(x, y, area=1500.0, h90=40.0, length=60.0, width=30.0, mean_p=0.95, max_p=1.0, wall=60.0, valid=1.0,
         angle=0.0):
    return Candidate(x_px=200.0 + x / 2.0, y_px=200.0 + y / 2.0, x_mm=float(x), y_mm=float(y), z_mouse_mm=630.0,
                     area_mm2=area, length_mm=length, width_mm=width, angle_rad=angle, height_mean_mm=0.7 * h90,
                     height_p90_mm=h90, height_max_mm=1.1 * h90, dist_to_wall_mm=wall, valid_fraction=valid,
                     mean_probability=mean_p, max_probability=max_p, bbox_px=(0, 0, 1, 1), box=(0, 0, 1, 1),
                     mask=np.ones((1, 1), dtype=bool), grid_to_raw=(1.0, 0.0, 1.0, 0.0))


MOUSE = Thresholds.from_probe(decide(summary(area=1500.0, height=40.0), summary(found=18), None,
                                     arena_span_mm=420.0))
RAT = Thresholds.from_probe(decide(summary(area=6000.0), summary(found=20, area=10000.0, height=80.0), None,
                                   arena_span_mm=900.0))


def walked(tracker, steps=5, speed_mm=3.0):
    """Seed at the origin and walk along x for ``steps`` frames."""
    tracker.seed(0.0, 0.0, 1500.0)
    for k in range(1, steps + 1):
        assert tracker.step([blob(speed_mm * k, 0.0)], DT).selected is not None
    return speed_mm * steps


def test_the_thresholds_follow_the_animal():
    assert (MOUSE.area_prior_mm2, MOUSE.low_height_mm, MOUSE.high_height_mm) == (1500.0, 15.0, 110.0)
    assert (MOUSE.cord_height_mm, MOUSE.cord_area_mm2) == (140.0, 750.0)
    assert (MOUSE.max_reference_area_mm2, MOUSE.max_reference_height_mm) == pytest.approx((3300.0, 90.0))
    assert (RAT.low_height_mm, RAT.high_height_mm, RAT.cord_height_mm) == (15.0, 200.0, 234.0)


def test_a_leap_beyond_the_gate_is_lost_until_ten_frames_then_taken():
    tracker = Tracker(MOUSE)
    x = walked(tracker)
    far = blob(x + 200.0, 0.0)
    steps = [tracker.step([far], DT) for _ in range(10)]
    assert all(s.selected is None for s in steps[:9])
    assert steps[9].selected is far and steps[9].reacquired
    assert tracker.lost_streak == 0 and (tracker.vx_mm_s, tracker.vy_mm_s) == (0.0, 0.0)
    assert steps[9].jump_mm == pytest.approx(200.0, abs=5.0)


def test_the_gate_widens_while_the_animal_is_lost():
    tracker = Tracker(MOUSE)
    x = walked(tracker)
    assert tracker.step([blob(x + 65.0, 0.0)], DT).selected is None
    step = tracker.step([blob(x + 65.0, 0.0)], DT)
    assert step.selected is not None and not step.reacquired
    assert (tracker.vx_mm_s, tracker.vy_mm_s) == (0.0, 0.0)


def test_a_floating_cable_never_takes_the_track():
    tracker = Tracker(MOUSE)
    x = walked(tracker)
    for k in range(1, 6):
        cable = blob(x + 3.0 * k + 2.0, 0.0, area=300.0, h90=160.0, length=60.0, width=8.0)
        animal = blob(x + 3.0 * k, 25.0)
        assert tracker.step([cable, animal], DT).selected is animal
    alone = blob(x + 18.0, 0.0, area=300.0, h90=160.0, length=60.0, width=8.0)
    assert tracker.step([alone], DT).selected is None


def test_a_still_reflection_does_not_start_the_track():
    reflection = [blob(150.0, 0.0, area=900.0, h90=12.0, wall=2.0) for _ in range(30)]
    animal = [blob(2.0 * k, 10.0) for k in range(30)]
    assert choose_anchor([[r, a] for r, a in zip(reflection, animal)], MOUSE) == (0.0, 10.0, 1500.0)
    assert choose_anchor([[] for _ in range(30)], MOUSE) is None


def test_a_rat_rearing_is_a_rat_on_rat_thresholds():
    rearing = blob(0.0, 0.0, area=9000.0, h90=180.0, length=150.0, width=70.0)
    assert confident_appearance_score(rearing, 10000.0, RAT) > 0.0
    assert confident_appearance_score(rearing, 10000.0, RAT) > confident_appearance_score(rearing, 10000.0, MOUSE)
    tracker = Tracker(RAT)
    tracker.seed(0.0, 0.0, 10000.0)
    assert tracker.step([rearing], DT).selected is rearing


def test_a_lock_on_a_dubious_blob_escapes_to_the_animal_after_three_frames():
    tracker = Tracker(MOUSE)
    tracker.seed(0.0, 0.0, 1500.0)
    dubious = blob(0.0, 0.0, area=300.0, mean_p=0.5, max_p=0.6)
    clean = blob(160.0, 0.0)
    assert appearance_score(dubious, 1500.0, MOUSE) < -2.2 < 0.0 < appearance_score(clean, 1500.0, MOUSE)
    steps = [tracker.step([dubious, clean], DT) for _ in range(3)]
    assert [s.selected is dubious for s in steps] == [True, True, False]
    assert steps[2].selected is clean and steps[2].reacquired and steps[2].jump_mm == pytest.approx(160.0)


def test_after_a_gap_the_best_animal_anywhere_is_taken():
    tracker = Tracker(MOUSE)
    walked(tracker)
    away = blob(-150.0, 90.0)
    speck = blob(16.0, 0.0, area=200.0, h90=100.0)
    step = tracker.step([speck, away], 0.8)
    assert step.selected is away and step.reacquired
    assert step.jump_mm == pytest.approx(math.hypot(150.0 + 15.0, 90.0))


def test_the_velocity_is_a_moving_average_of_the_steps():
    tracker = Tracker(MOUSE)
    tracker.seed(0.0, 0.0, 1500.0)
    tracker.step([blob(5.0, 0.0)], DT)
    assert tracker.vx_mm_s == pytest.approx(0.6 * 150.0)
    tracker.step([blob(10.0, 0.0)], DT)
    assert tracker.vx_mm_s == pytest.approx(0.6 * 150.0 + 0.4 * 90.0)
    predicted = 10.0 + 0.5 * DT * tracker.vx_mm_s
    step = tracker.step([blob(15.0, 0.0)], DT)
    assert step.jump_mm == pytest.approx(15.0 - predicted) and predicted == pytest.approx(12.1)


def test_the_reference_area_is_the_median_every_tenth_area_and_ignores_fused_cables():
    tracker = Tracker(MOUSE)
    tracker.seed(0.0, 0.0, 1500.0)
    areas = [1000.0, 1100.0, 1200.0, 1300.0, 1400.0]
    for a in areas:
        tracker.step([blob(0.0, 0.0, area=a)], DT)
    assert tracker.reference_area_mm2 == 1200.0
    for _ in range(9):
        tracker.step([blob(0.0, 0.0, area=2000.0)], DT)
    assert tracker.reference_area_mm2 == 1200.0
    tracker.step([blob(0.0, 0.0, area=2000.0)], DT)
    assert tracker.reference_area_mm2 == 2000.0
    every = Tracker(MOUSE, reference_every=1)
    every.seed(0.0, 0.0, 1500.0)
    for a in areas + [5000.0, 1500.0]:
        every.step([blob(0.0, 0.0, area=a, h90=95.0 if a == 1500.0 else 40.0)], DT)
    assert every.reference_area_mm2 == 1200.0


def test_the_drift_exclude_box_follows_the_animal_until_it_is_lost():
    tracker = Tracker(MOUSE)
    assert tracker.exclude_box(1.8) is None
    tracker.seed(0.0, 0.0, 1500.0)
    tracker.step([blob(10.0, 0.0)], DT)
    x0, y0, x1, y1 = tracker.exclude_box(1.5)
    assert (x1 - x0, y1 - y0) == pytest.approx((100.0, 100.0)) and (x0 + x1) / 2 == 205.0
    for _ in range(4):
        tracker.step([], DT)
    assert tracker.exclude_box(1.5) is None


def test_the_axis_keeps_within_90_degrees_and_damps_when_curled():
    axis = AxisOrientation()
    assert axis.refine(0.1, 60.0, 30.0) == pytest.approx(0.1)
    assert axis.refine(0.1 + math.pi, 60.0, 30.0) == pytest.approx(0.1)
    assert axis.refine(1.5, 60.0, 30.0) == pytest.approx(1.5)
    assert axis.refine(-1.5, 60.0, 30.0) == pytest.approx(math.pi - 1.5)
    curled = AxisOrientation()
    curled.refine(0.0, 60.0, 30.0)
    assert curled.refine(1.0, 31.0, 30.0) == pytest.approx(1.0 * (31.0 / 30.0 - 1.0) / 0.15)
    before = curled.previous
    assert curled.refine(1.0, 30.0, 30.0) == pytest.approx(before)


# -- frames in order with their neighbours ----------------------------------------------------------------------

def test_neighbours_stop_at_a_dropped_frame_and_time_steps_are_real():
    frames = [(k, np.full((2, 2), k, dtype=np.uint16)) for k in range(5)]
    times = np.array([0.0, 33.3, 66.7, 133.3, 166.7])
    out = list(with_neighbours(iter(frames), times, nominal_ms=100.0 / 3.0))
    assert [o[0] for o in out] == [0, 1, 2, 3, 4]
    assert [o[2] is None for o in out] == [True, False, False, True, False]
    assert [o[3] is None for o in out] == [False, False, True, False, True]
    assert [o[4] for o in out] == pytest.approx([1 / 30, 0.0333, 0.0334, 0.0666, 0.0334], abs=1e-4)
    assert out[1][2] is frames[0][1] and out[1][3] is frames[2][1]


def test_without_times_every_step_is_nominal():
    out = list(with_neighbours(iter([(k, np.zeros((1, 1), dtype=np.uint16)) for k in range(3)])))
    assert [o[4] for o in out] == pytest.approx([1 / 30] * 3)
    assert out[0][2] is None and out[2][3] is None and out[1][2] is not None
    assert list(with_neighbours(iter([]))) == []


# -- the scheduler on synthetic frames --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def setup():
    session = models.session("segmenter", 1)
    scene = ds.Scene()
    samples = scene.samples(n=60)
    stage1 = build_stage1(samples, ds.intrinsics(), "synthetic")
    probe = probe_recording(samples, stage1, session, "synthetic")
    return session, apply_probe(stage1, probe), probe


def run(setup, frames, times=None, **kw):
    session, stage1, probe = setup
    tracker = AnimalTracker(stage1, probe, session, **kw)
    batches = [tracker.push(*item) for item in with_neighbours(enumerate(frames), times)]
    return tracker, batches, tracker.finish()


@pytest.fixture(scope="module")
def scenario(setup):
    _, frames, times = ds.tracking_frames()
    return frames, times, run(setup, frames, times)


def test_results_come_after_the_start_then_one_per_frame(scenario):
    frames, _, (_, batches, rest) = scenario
    assert [len(b) for b in batches[:29]] == [0] * 29 and len(batches[29]) == 30
    assert all(len(b) == 1 for b in batches[30:]) and rest == []
    results = [r for b in batches for r in b]
    assert [r.index for r in results] == list(range(len(frames)))


def test_a_short_recording_comes_out_at_the_end(setup):
    _, frames, times = ds.tracking_frames()
    tracker, batches, rest = run(setup, frames[:12], times[:12])
    assert all(b == [] for b in batches) and [r.index for r in rest] == list(range(12))
    assert all(not r.lost for r in rest)


def test_a_lost_frame_holds_empty_values(scenario):
    _, _, (_, batches, _) = scenario
    results = [r for b in batches for r in b]
    empty = ds.TRACKING_EVENTS["empty"]
    for r in results[empty[0]:empty[1]]:
        assert r.lost and r.candidate is None and r.probability == 0.0 and r.full_arena_pass
        assert all(math.isnan(v) for v in r.centroid_px) and math.isnan(r.axis_angle_rad)
        assert not r.mask.any() and not r.crop_mm.any() and r.crop_mm.shape == (80, 80)


def test_the_found_frames_carry_the_animal(scenario):
    _, _, (tracker, batches, _) = scenario
    results = [r for b in batches for r in b]
    found = [r for r in results if not r.lost]
    assert len(found) > 100
    for r in found:
        assert r.crop_mm.dtype == np.float32 and r.mask.dtype == bool and r.mask.sum() > 200
        assert r.probability_crop.shape == (80, 80) and r.probability > 0.9
        assert r.pixel_size_mm == 2.0 and 0.0 <= r.filled_fraction <= 1.0
    holes = ds.TRACKING_EVENTS["holes_alternate"] + ds.TRACKING_EVENTS["holes_run"]
    assert all(results[k].filled_fraction > 0 and results[k].filled.any() for k in holes)
    assert results[ds.TRACKING_EVENTS["gap"]].full_arena_pass
    assert tracker.n_full + tracker.n_local == len(results) + tracker.n_fallback


def test_two_runs_agree_to_the_bit(setup, scenario):
    frames, times, (_, batches, _) = scenario
    first = [r for b in batches for r in b][:50]
    _, again, _ = run(setup, frames[:50], times[:50])
    second = [r for b in again for r in b]
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.crop_mm, b.crop_mm)
        np.testing.assert_array_equal(a.probability_crop, b.probability_crop)
        assert a.centroid_px == b.centroid_px and a.drift_mm == b.drift_mm


def test_the_full_arena_pass_runs_every_120_frames(setup):
    scene = ds.Scene()
    n = 152
    frames = np.stack([scene.frame([ds.Animal(ds.CX + 45 * math.cos(0.04 * k), ds.CY + 45 * math.sin(0.04 * k),
                                              angle=0.04 * k + math.pi / 2)], rng=np.random.default_rng(k))
                       for k in range(n)])
    tracker, batches, _ = run(setup, frames)
    full = [r.full_arena_pass for b in batches for r in b]
    assert all(full[:30]) and full[29 + FULL_PASS_EVERY]
    assert not any(full[30:29 + FULL_PASS_EVERY]) and not any(full[30 + FULL_PASS_EVERY:])
    assert (tracker.n_full, tracker.n_fallback) == (31, 0)
