"""Stage 1 gives what the research extraction gives, bit for bit, on two real recordings and a synthetic scene.

The research outputs are saved arrays (``REFERENCE``), made by the research code's own Stage 1
(``scripts/2026-12-16_extraction_integration/v5-depth-stage1/make_stage1_reference.py`` in the
modernization project); the research code is never imported here. Each real recording is 200
background samples, the ones the research reader took (``research_inputs``), and 100 consecutive
frames: the samples, which the reader reads by their indices too, the background, the arena, the 3D
arena test's tables, both height backgrounds, the segmenter grid at both scales, and per frame the
floor drift, the segmenter's heights over the arena's box and over a 70 pixel window, and the
working heights with their ceiling. Neither recording has an animal rearing past the arena's
outline, so the synthetic scene covers the 3D test's geodesic path and the ceiling's head rule.

The tests skip when the saved arrays or the recordings are not on this machine.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from depth_scenes import WIDTH, HEIGHT, intrinsics as scene_intrinsics, parity_frames
from research_inputs import research_samples
from moseq2_extract.depth import intrinsics as camera
from moseq2_extract.depth.drift import FloorDrift
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.heights import ring_kernel, segmenter_heights, working_heights
from moseq2_extract.depth.reader import open_recording
from moseq2_extract.depth.stage1 import build_stage1

REFERENCE = Path("/n/groups/datta/john/projects/user-support/2026-08-02-moseq2-modernization/data/"
                 "2026-12-16_extraction_integration/v5-depth-stage1")
REAL = ("saline_avi", "good_session_dat")


def sha(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _load(name):
    path = REFERENCE / f"{name}.npz"
    if not path.is_file():
        pytest.skip(f"the research reference {path} is not on this machine")
    return np.load(path, allow_pickle=False)


def _same(found, expected):
    np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))


@pytest.fixture(scope="module", params=REAL)
def real(request):
    ref = _load(request.param)
    path = Path(str(ref["path"]))
    if not path.is_file():
        pytest.skip(f"the recording {path} is not on this machine")
    recording = open_recording(path)
    indices, samples = research_samples(recording, 200)
    intr = camera.resolve(recording)
    stage1 = build_stage1(samples, intr, str(path))
    return ref, recording, indices, samples, stage1


def test_the_same_background_frames_are_read(real):
    ref, recording, indices, samples, _ = real
    _same(indices, ref["sample_indices"])
    assert sha(samples) == str(ref["samples_sha"])
    by_index = np.stack([frame for i in indices for _, frame in recording.frames(int(i), int(i) + 1)])
    assert sha(by_index) == str(ref["samples_sha"])


def test_the_same_lens_background_and_arena(real):
    ref, _, _, _, stage1 = real
    intr, background, arena = stage1.intrinsics, stage1.background, stage1.arena
    assert (intr.fx, intr.fy, intr.cx, intr.cy) == (float(ref["fx"]), float(ref["fy"]), float(ref["cx"]),
                                                     float(ref["cy"]))
    _same(background.depth_mm, ref["background"])
    assert background.noise_sd_mm == float(ref["noise_sd"])
    _same(background.valid_fraction, ref["valid_fraction"])
    _same(arena.floor_plane_mm, ref["floor_plane"])
    _same(arena.plane_coeffs, ref["plane_coeffs"])
    _same(arena.mask, ref["roi_mask"])
    _same(arena.segmentation_mask, ref["seg_roi_mask"])
    _same(arena.static_object_mask, ref["static_mask"])
    _same(arena.dist_to_wall_mm, ref["dist_mm"])
    assert (arena.floor_depth_mm, arena.tilt_mm_per_m, arena.area_cm2) == (
        float(ref["floor_med"]), float(ref["tilt"]), float(ref["area"]))


def test_the_same_3d_arena_test(real):
    ref, _, _, _, stage1 = real
    roi = stage1.roi3d
    assert (*roi.normal, roi.plane_offset) == tuple(float(v) for v in ref["roi3d_normal"])
    for mine, theirs in ((roi.signed_dist_mm, "roi3d_signed"), (roi.outer_band, "roi3d_band"),
                         (roi.static_wall, "roi3d_static_wall"), (roi.wall_foot_dist_mm, "roi3d_wall_foot"),
                         (roi.z_lo_mm, "roi3d_z_lo"), (roi.z_hi_mm, "roi3d_z_hi"), (roi.z_lo_u16, "roi3d_z_lo_u16"),
                         (roi.z_hi_u16, "roi3d_z_hi_u16")):
        _same(mine, ref[theirs])


def test_the_same_height_backgrounds(real):
    ref, _, _, _, stage1 = real
    _same(stage1.height_background_mm, ref["height_bg"])
    _same(stage1.height_background_valid, ref["height_valid"])


@pytest.mark.parametrize("scale, key", [(1.0, "grid10"), (0.45, "grid045")])
def test_the_same_segmenter_grid(real, scale, key):
    ref, _, _, _, stage1 = real
    grid = build_arena_grid(stage1.arena, stage1.intrinsics, scale=scale)
    _same(grid.raw_to_grid, ref[f"{key}_r2g"])
    _same(grid.grid_to_raw, ref[f"{key}_g2r"])
    _same(grid.wall_channel, ref[f"{key}_wall"])


def test_the_same_drift_and_heights_frame_by_frame(real):
    ref, recording, _, _, stage1 = real
    start, n = int(ref["start"]), int(ref["n_frames"])
    y0, x0, y1, x1 = (int(v) for v in ref["window"])
    ly0, lx0, ly1, lx1 = (int(v) for v in ref["local"])
    box = tuple(int(v) for v in ref["exclude_box"])
    clip, ceiling = float(ref["clip_mm"]), float(ref["ceiling_mm"])
    arena = stage1.arena
    kernel = ring_kernel(arena.mm_per_px)
    tracker = FloorDrift.from_stage1(stage1)
    out = (np.empty((y1 - y0, x1 - x0), np.float32), np.empty((y1 - y0, x1 - x0), np.uint8))
    saved = {0: 0, n // 2: 1, n - 1: 2}
    seen = 0
    for k, (index, raw) in enumerate(recording.frames(start, start + n)):
        assert index == start + k and sha(raw) == str(ref["frame_sha"][k]), f"frame {index} differs"
        tracker.update(raw, exclude_box=box if k % 2 else None)
        drift = tracker.drift_mm  # the research's drift is the running average
        assert drift == float(ref["drift"][k]), f"frame {index}"
        heights = segmenter_heights(raw, stage1, drift, y0, x0, y1, x1, out=out)
        assert (sha(heights.mm), sha(heights.valid)) == (str(ref["heights_sha"][k]), str(ref["valid_sha"][k]))
        assert heights.exterior_x.size == int(ref["n_exterior"][k])
        if k in saved:
            _same(heights.mm, ref["saved_heights"][saved[k]])
        local = segmenter_heights(raw, stage1, drift, ly0, lx0, ly1, lx1)
        assert (sha(local.mm), sha(local.valid)) == (str(ref["local_sha"][k]), str(ref["local_valid_sha"][k]))
        work, valid, over = working_heights(
            raw[y0:y1, x0:x1], stage1.height_background_mm[y0:y1, x0:x1],
            stage1.height_background_valid[y0:y1, x0:x1], arena.segmentation_mask[y0:y1, x0:x1],
            arena.dist_to_wall_mm[y0:y1, x0:x1], drift, clip_mm=clip, ceiling_mm=ceiling,
            mm_per_px=arena.mm_per_px, kernel=kernel)
        assert (sha(work), sha(valid), sha(over)) == (
            str(ref["work_sha"][k]), str(ref["work_valid_sha"][k]), str(ref["over_sha"][k])), f"frame {index}"
        seen += 1
    assert seen == n


# -- the synthetic scene ------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic():
    ref = _load("synthetic")
    scene, frames, walk = parity_frames()
    samples = scene.samples(n=60)
    assert sha(samples) == str(ref["samples_sha"]), "the synthetic scene changed since the reference was made"
    return ref, frames, walk, build_stage1(samples, scene_intrinsics(), "synthetic")


def test_the_synthetic_stage1_matches(synthetic):
    ref, _, _, stage1 = synthetic
    _same(stage1.background.depth_mm, ref["background"])
    assert stage1.background.noise_sd_mm == float(ref["noise_sd"])
    _same(stage1.arena.mask, ref["roi_mask"])
    _same(stage1.arena.segmentation_mask, ref["seg_roi_mask"])
    _same(stage1.arena.static_object_mask, ref["static_mask"])
    _same(stage1.arena.floor_plane_mm, ref["floor_plane"])
    _same(stage1.height_background_mm, ref["height_bg"])
    roi = stage1.roi3d
    for mine, theirs in ((roi.outer_band, "roi3d_band"), (roi.static_wall, "roi3d_static_wall"),
                         (roi.wall_foot_dist_mm, "roi3d_wall_foot"), (roi.z_lo_mm, "roi3d_z_lo"),
                         (roi.z_hi_mm, "roi3d_z_hi")):
        _same(mine, ref[theirs])


@pytest.mark.parametrize("name", ["rear_clear", "rear_clear_drift30", "rear_clear_drift60", "rear_opaque",
                                  "reflection", "head_and_cable"])
def test_the_synthetic_frames_match(synthetic, name):
    ref, frames, _, stage1 = synthetic
    raw, drift = frames[name]
    assert sha(raw) == str(ref[f"{name}_frame_sha"])
    heights = segmenter_heights(raw, stage1, drift, 0, 0, HEIGHT, WIDTH)
    _same(heights.exterior_y, ref[f"{name}_ey"])
    _same(heights.exterior_x, ref[f"{name}_ex"])
    _same(heights.mm, ref[f"{name}_heights"])
    _same(heights.valid, ref[f"{name}_valid"])
    arena = stage1.arena
    work, _, over = working_heights(raw, stage1.height_background_mm, stage1.height_background_valid,
                                    arena.segmentation_mask, arena.dist_to_wall_mm, drift,
                                    clip_mm=float(ref["clip_mm"]), ceiling_mm=float(ref["ceiling_mm"]),
                                    mm_per_px=arena.mm_per_px)
    assert (sha(work), sha(over)) == (str(ref[f"{name}_work_sha"]), str(ref[f"{name}_over_sha"]))


def test_the_synthetic_drift_matches(synthetic):
    ref, _, walk, stage1 = synthetic
    tracker = FloorDrift.from_stage1(stage1)
    box = tuple(int(v) for v in ref["walk_box"])
    for k, frame in enumerate(walk):
        assert sha(frame) == str(ref["walk_sha"][k])
        tracker.update(frame, exclude_box=box if k % 2 else None)
        assert tracker.drift_mm == float(ref["walk_drift"][k])
