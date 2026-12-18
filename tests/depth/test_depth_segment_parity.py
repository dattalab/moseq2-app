"""The probe, segmentation, tracking, hole fill and crop give what the research extraction gives, on two
real recordings and a synthetic one.

The research outputs are saved arrays (``REFERENCE``), made by the research code's own functions
(``scripts/2026-12-16_extraction_integration/v5-depth-segment/make_segment_reference.py`` in the
modernization project); the research code is never imported here. Per recording:

- the probe's per-frame measurements on 24 background samples at grid scales 1.0 and 0.45, its
  arena coverage, and its cable counts at 1.0 (and the probe's decision: each is a mouse);
- 300 consecutive frames tracked with the research defaults (a mouse: area 1,600 mm², height 40 mm,
  clip 150 mm, ceiling 200 mm, blob area 60 to 13,500 mm², reference-area caps 8,500 mm² and 90 mm),
  the reference area updated on every recorded area as the research tracker does: per frame the
  chosen blob, the tracker's decision, which pass ran, and the 80 by 80 crop with its masks.

Neither real recording loses the animal, fills a hole or offers a second blob in those frames, so the
synthetic walk (``depth_scenes.tracking_frames``) covers them: holes filled from the neighbouring
frames and from around, a still patch the start must pass over, a tall object beside the animal, a
dropped frame, a leap beyond the gate, a 0.8 s gap and frames with no animal.

The research run measured its crops from the background throughout, so the tracker compared with it
measures them without the wall's curved foot (``depth_scenes.without_fillet``). A second tracker, fed
the same frames, measures them as extraction does, and everything but its crops' heights is the
first's (``test_with_the_wall_fillet_only_the_crops_heights_move``).

The saved arrays were made under OpenCV 5.1, whose linear warp every grid and crop passes through
(``research_arrays``): under another OpenCV the comparisons skip, and
``test_the_research_arrays_were_made_under_this_opencv`` fails saying which two versions differ. The tests
skip when the saved arrays or the recordings are not on this machine.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import depth_scenes
import research_arrays
from research_inputs import research_samples
from moseq2_extract.depth import intrinsics as camera
from moseq2_extract.depth import models
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.probe import probe_recording, probe_scale
from moseq2_extract.depth.reader import open_recording
from moseq2_extract.depth.roi3d import with_min_seed_area
from moseq2_extract.depth.segment import grid_canvas
from moseq2_extract.depth.stage1 import build_stage1
from moseq2_extract.depth.drift import FloorDrift
from moseq2_extract.depth.track import AnimalTracker, with_neighbours
from moseq2_extract.depth.types import Probe

REFERENCE = Path("/n/groups/datta/john/projects/user-support/2026-08-02-moseq2-modernization/data/"
                 "2026-12-16_extraction_integration/v5-fix-extract-steps/v5-depth-segment")
REAL = ("saline_avi", "good_session_dat")
TRACKED = REAL + ("synthetic_tracking",)

#: The research extraction's defaults as a probe.
RESEARCH_DEFAULTS = Probe(
    grid_scale=1.0, pixel_size_mm=2.0, crop_size_px=80, area_mm2=1600.0, length_mm=60.0, width_mm=30.0,
    height_mm=40.0, length_p95_mm=70.0, height_clip_mm=150.0, ceiling_mm=200.0, min_area_mm2=120.0,
    max_area_mm2=10000.0, max_reference_area_mm2=8500.0, max_reference_height_mm=90.0, min_seed_area_mm2=150.0,
    pup=False, zoom=1.0, cable_score=0.0, cable_detected=False, burn_in=False, n_frames=24, n_found=24,
    n_found_rat_scale=0)


def sha(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _load(name, *, any_opencv=False):
    path = REFERENCE / f"{name}.npz"
    if not path.is_file():
        pytest.skip(f"the research reference {path} is not on this machine")
    saved = np.load(path, allow_pickle=False)
    if not any_opencv and (reason := research_arrays.mismatch(saved, path)):
        pytest.skip(reason)
    return saved


@pytest.mark.parametrize("name", TRACKED)
def test_the_research_arrays_were_made_under_this_opencv(name):
    saved = _load(name, any_opencv=True)
    reason = research_arrays.mismatch(saved, REFERENCE / f"{name}.npz")
    assert reason is None, f"{reason} To fix it: " + research_arrays.REMAKE.format(
        script="scripts/2026-12-16_extraction_integration/v5-depth-segment/make_segment_reference.py (through "
               "segment_reference_here.py beside reference_here.py)")


def _same(found, expected):
    np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))


@pytest.fixture(scope="module")
def session():
    return models.session("segmenter", 1)


@pytest.fixture(scope="module", params=REAL)
def real(request):
    ref = _load(request.param)
    path = Path(str(ref["path"]))
    if not path.is_file():
        pytest.skip(f"the recording {path} is not on this machine")
    recording = open_recording(path)
    indices, samples = research_samples(recording, 200)
    stage1 = build_stage1(samples, camera.resolve(recording), str(path))
    return ref, recording, samples, stage1


def _recording_frames(name):
    ref = _load(name)
    if name == "synthetic_tracking":
        scene, frames, _ = depth_scenes.tracking_frames()
        samples = scene.samples(n=60)
        assert sha(samples) == str(ref["samples_sha"])
        return ref, build_stage1(samples, depth_scenes.intrinsics(), "synthetic"), enumerate(frames)
    path = Path(str(ref["path"]))
    if not path.is_file():
        pytest.skip(f"the recording {path} is not on this machine")
    recording = open_recording(path)
    _, samples = research_samples(recording, 200)
    stage1 = build_stage1(samples, camera.resolve(recording), str(path))
    start, n = int(ref["track_start"]), int(ref["track_n_frames"])
    return ref, stage1, ((k, raw) for k, (_, raw) in enumerate(recording.frames(start, start + n)))


class _RunningAverage(FloorDrift):
    """The research measured every frame against the floor's running average, not the frame's own offset."""

    def update(self, raw, exclude_box=None):
        super().update(raw, exclude_box)
        return self.drift_mm


@pytest.fixture(scope="module", params=TRACKED)
def tracked(request, session):
    ref, stage1, source = _recording_frames(request.param)
    pts = np.asarray(ref["track_pts_ms"], dtype=np.float64)
    shas = []

    def frames():
        for k, raw in source:
            shas.append(sha(raw))
            yield k, raw

    tracker = AnimalTracker(depth_scenes.without_fillet(stage1), RESEARCH_DEFAULTS, session, reference_every=1)
    curved = AnimalTracker(stage1, RESEARCH_DEFAULTS, session, reference_every=1)
    tracker.drift.__class__ = curved.drift.__class__ = _RunningAverage
    results, with_fillet = [], []
    for item in with_neighbours(frames(), pts if np.all(np.isfinite(pts)) else None, float(ref["track_nominal_ms"])):
        results += tracker.push(*item)
        with_fillet += curved.push(*item)
    results += tracker.finish()
    with_fillet += curved.finish()
    return ref, tracker, results, shas, with_fillet


def run_of(session):
    name = session.get_inputs()[0].name
    return lambda x: session.run(None, {name: x})[0][:, 0]


@pytest.mark.parametrize("label, scale", [("100", 1.0), ("045", 0.45)])
def test_the_probe_measures_each_frame_as_the_research_probe(real, session, label, scale):
    ref, _, samples, stage1 = real
    probing = replace(stage1, roi3d=with_min_seed_area(stage1.roi3d, 40.0))
    grid = build_arena_grid(stage1.arena, stage1.intrinsics, scale=scale)
    frames = np.asarray(samples)[ref["probe_picks"]]
    summary = probe_scale(frames, probing, grid_canvas(probing, grid), run_of(session), exclude_spikes=True,
                          cable=scale == 1.0)
    found = ref[f"probe{label}_found"]
    assert summary.n_found == int(found.sum())
    assert summary.coverage == pytest.approx(float(ref[f"probe{label}_coverage"]), abs=1e-12)
    _same(summary.areas, ref[f"probe{label}_area"])
    _same(summary.lengths, ref[f"probe{label}_length"])
    _same(summary.widths, ref[f"probe{label}_width"])
    _same(summary.heights_all, ref[f"probe{label}_h90"])
    assert all(kept <= every for kept, every in zip(summary.heights, summary.heights_all))
    if scale == 1.0:
        assert summary.cable_frames == int(ref["probe100_cable_valid"].sum())
        assert summary.cable_low == int((ref["probe100_nb55"] >= 8).sum())
        assert summary.cable_high == int((ref["probe100_nb85"] >= 5).sum())


def test_the_probe_calls_each_real_mouse_a_mouse(real, session):
    ref, _, samples, stage1 = real
    probe = probe_recording(samples, stage1, session, str(ref["path"]))
    assert (probe.grid_scale, probe.pixel_size_mm, probe.pup, probe.burn_in) == (1.0, 2.0, False, False)
    assert probe.n_found >= 22 and probe.n_found_zoomed == 0
    assert 1000.0 < probe.area_mm2 < 2200.0 and 25.0 < probe.height_mm < 60.0
    assert not probe.cable_detected and probe.full_arena_scale == 1.0
    assert probe.min_seed_area_mm2 == 150.0 and probe.height_clip_mm == 150.0


def test_the_same_frames_are_tracked(tracked):
    ref, _, results, shas, _ = tracked
    _same(shas, ref["track_frame_sha"])
    _same([r.index for r in results], ref["track_index"] - int(ref["track_start"]))


def test_the_same_passes_run(tracked):
    ref, tracker, results, _, _ = tracked
    _same([r.full_arena_pass for r in results], ref["track_full"])
    _same([tracker.n_full, tracker.n_local, tracker.n_fallback], ref["track_counts"])
    _same([r.n_blobs for r in results], ref["track_n_blobs"])


def test_the_same_floor_drift(tracked):
    ref, _, results, _, _ = tracked
    _same([r.drift_mm for r in results], ref["track_drift"])


def test_the_same_animal_is_chosen_and_measured(tracked):
    ref, _, results, _, _ = tracked
    _same([not r.lost for r in results], ref["track_found"])
    chosen = [r.candidate for r in results if not r.lost]
    found = ref["track_found"]
    for name, attr in (("cx_px", "x_px"), ("cy_px", "y_px"), ("cx_mm", "x_mm"), ("cy_mm", "y_mm"),
                       ("z_mouse", "z_mouse_mm"), ("area", "area_mm2"), ("length", "length_mm"),
                       ("width", "width_mm"), ("angle_raw", "angle_rad"), ("h_mean", "height_mean_mm"),
                       ("h_p90", "height_p90_mm"), ("h_max", "height_max_mm"), ("wall", "dist_to_wall_mm"),
                       ("mean_p", "mean_probability"), ("max_p", "max_probability"),
                       ("valid_orig", "valid_fraction")):
        _same([getattr(c, attr) for c in chosen], ref[f"track_{name}"][found])


def test_the_tracker_decides_the_same(tracked):
    ref, _, results, _, _ = tracked
    found = ref["track_found"]
    _same([r.axis_angle_rad for r in results if not r.lost], ref["track_angle"][found])
    _same([r.jump_mm for r in results], ref["track_jump"])


def test_the_same_hole_fill_and_crop(tracked):
    ref, _, results, _, _ = tracked
    found = ref["track_found"]
    _same([r.filled_fraction for r in results if not r.lost], ref["track_filled_frac"][found])
    _same([r.valid_fraction for r in results if not r.lost], ref["track_valid_frac"][found])
    _same(np.stack([r.mask for r in results]), ref["track_mask"])
    _same(np.stack([r.filled if r.filled is not None else np.zeros_like(r.mask) for r in results]),
          ref["track_filled"])
    _same(np.stack([r.crop_mm for r in results]), ref["track_crop"])


def test_the_probability_crop_is_high_on_the_animal(tracked):
    _, _, results, _, _ = tracked
    for r in results:
        if r.lost:
            continue
        assert r.probability_crop.shape == r.crop_mm.shape
        assert float(np.median(r.probability_crop[r.mask])) > 0.5
        assert math.isfinite(r.axis_angle_rad)


def test_with_the_wall_fillet_only_the_crops_heights_move(tracked):
    """Measured as extraction measures them (Stage 1 with the wall's curved foot), the frames keep their animal,
    its mask, centroid, axis, passes, drift, hole fill and probability; their crops' heights move only on the
    animal."""
    _, _, results, _, with_fillet = tracked
    assert len(with_fillet) == len(results)
    for a, b in zip(with_fillet, results):
        assert (a.index, a.lost, a.full_arena_pass, a.n_blobs) == (b.index, b.lost, b.full_arena_pass, b.n_blobs)
        _same([a.drift_mm, a.jump_mm, a.axis_angle_rad, a.probability, a.max_probability, a.filled_fraction,
               a.valid_fraction], [b.drift_mm, b.jump_mm, b.axis_angle_rad, b.probability, b.max_probability,
                                   b.filled_fraction, b.valid_fraction])
        _same(a.centroid_px, b.centroid_px)
        _same(a.mask, b.mask)
        _same(a.filled if a.filled is not None else a.mask & False, b.filled if b.filled is not None else b.mask & False)
        if a.probability_crop is not None or b.probability_crop is not None:
            _same(a.probability_crop, b.probability_crop)
        assert not np.any((a.crop_mm != b.crop_mm) & ~a.mask), f"frame {a.index}"
