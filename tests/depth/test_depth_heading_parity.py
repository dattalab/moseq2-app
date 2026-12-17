"""Head and tail and the smoother give what the research extraction gives, on a real recording.

The research outputs are saved arrays (``REFERENCE``), made by the research code itself
(``scripts/2026-12-16_extraction_integration/v5-depth-heading/make_heading_reference.py`` in the
modernization project), which ran ``stage3_flip.extract_recording_stage123`` on the first 9,000
frames of ``saline_example_00`` and recorded what its flip crop, flip network, axis fit and axis
continuity were given and gave, then ran the staging copy's heading model and smoother on that
session. The research code is never imported here.

- The flip crop: 300 frames (1000 to 1299), from the recording's own frames and the package's Stage 1,
  with the research run's centroid, axis, depth, drift, segmenter mask and 3D test per frame.
- The flip network: the research run's first two batches of 128 crops, one onnxruntime thread.
- The axis: 400 candidates' moment fits (``segment.physical_moments``), and the continuity step on
  all 9,000 frames (``track.AxisOrientation``).
- The heading model: the whole 9,000 frames, float64 and float32.
- The smoother: the heading and centroid over 9,000 frames, the warp over 300 crops, the 17 scalars.

Everything is bit for bit except the centroid's Kalman filter, which the package computes in scalar
arithmetic and the research code in 2x2 matrix products: they agree to 1e-9 mm.

The saved arrays were made under OpenCV 5.1, whose linear warp every crop passes through
(``research_arrays``): under another OpenCV the comparisons skip, and
``test_the_research_arrays_were_made_under_this_opencv`` fails saying which two versions differ. The tests
skip when the saved arrays or the recording are not on this machine.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import research_arrays
from research_inputs import research_samples
from moseq2_extract.depth import intrinsics as camera
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.heading import flip, hmm, smooth
from moseq2_extract.depth.reader import open_recording
from moseq2_extract.depth.segment import physical_moments
from moseq2_extract.depth.stage1 import build_stage1
from moseq2_extract.depth.track import AxisOrientation
from moseq2_extract.depth.types import Intrinsics

REFERENCE = Path("/n/groups/datta/john/projects/user-support/2026-08-02-moseq2-modernization/data/"
                 "2026-12-16_extraction_integration/v5-fix-extract-steps/v5-depth-heading")


def sha(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _load(name, *, any_opencv=False):
    path = REFERENCE / f"{name}.npz"
    if not path.is_file():
        pytest.skip(f"the research reference {path} is not on this machine")
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    if not any_opencv and (reason := research_arrays.mismatch(arrays, path)):
        pytest.skip(reason)
    return arrays


def test_the_research_arrays_were_made_under_this_opencv():
    reason = research_arrays.mismatch(_load("flip_crops", any_opencv=True), REFERENCE / "flip_crops.npz")
    assert reason is None, f"{reason} To fix it: " + research_arrays.REMAKE.format(
        script="scripts/2026-12-16_extraction_integration/v5-depth-heading/make_heading_reference.py")


def _calibration(ref):
    return {"params": json.loads(str(ref["params"])), "table": json.loads(str(ref["table"]))}


@pytest.fixture(scope="module")
def crops_ref():
    ref = _load("flip_crops")
    path = Path(str(ref["path"]))
    if not path.is_file():
        pytest.skip(f"the recording {path} is not on this machine")
    recording = open_recording(path)
    _, samples = research_samples(recording, 200)
    stage1 = build_stage1(samples, camera.resolve(recording), str(path))
    frames = ref["frame"]
    raw = {index: frame.copy() for index, frame in recording.frames(int(frames.min()) - 1, int(frames.max()) + 2)}
    return ref, stage1, raw


def test_the_crop_reads_the_research_backgrounds(crops_ref):
    ref, stage1, _ = crops_ref
    assert sha(stage1.effective_background_mm) == str(ref["bg_static_sha"])
    assert sha(stage1.height_background_valid) == str(ref["bg_valid_sha"])
    assert stage1.arena.mm_per_px == float(ref["mm_per_px"])


def test_the_same_flip_crops(crops_ref):
    ref, stage1, raw = crops_ref
    grid = build_arena_grid(stage1.arena, stage1.intrinsics, scale=1.0)
    cropper = flip.FlipCropper(stage1, float(ref["length_mm"]), float(ref["height_mm"]), float(ref["clip_mm"]))
    mask_at = np.concatenate([[0], np.cumsum(ref["mask_shape"].prod(axis=1))])
    exterior_at = np.concatenate([[0], np.cumsum(ref["ext_n"])])
    for k, index in enumerate(ref["frame"].tolist()):
        assert sha(raw[index]) == str(ref["sha"][k]), f"frame {index} differs from the one the research code read"
        grid_mask = ref["mask_flat"][mask_at[k]:mask_at[k + 1]].reshape(tuple(ref["mask_shape"][k]))
        centroid = tuple(float(v) for v in ref["centroid"][k])
        mask = flip.grid_mask_to_window(grid_mask, tuple(int(v) for v in ref["gbbox"][k][:2]), grid,
                                        cropper.window(centroid))
        exterior = ((ref["ext_y"][exterior_at[k]:exterior_at[k + 1]], ref["ext_x"][exterior_at[k]:exterior_at[k + 1]])
                    if ref["has_ext"][k] else None)
        previous = raw[index - 1] if str(ref["prev_sha"][k]) else None
        following = raw[index + 1] if str(ref["next_sha"][k]) else None
        crop = cropper.crop(raw[index], centroid, float(ref["angle"][k]), float(ref["z_mouse"][k]),
                            float(ref["drift"][k]), mask, exterior=exterior, previous=previous, following=following)
        np.testing.assert_array_equal(crop, ref["crop"][k], err_msg=f"frame {index}")


def test_the_same_logits_and_probabilities():
    ref = _load("flip_crops")
    network = flip.FlipNetwork(threads=int(ref["threads"]))
    np.testing.assert_array_equal(network.logits(ref["batch_crops"]), ref["batch_logits"])
    heading_ref = _load("hmm")
    p = flip.head_probability(ref["logit"])
    np.testing.assert_array_equal(p.astype(np.float64), heading_ref["p"][ref["frame"]])


def test_the_same_axis_fits():
    ref = _load("axis")
    at = np.concatenate([[0], np.cumsum(ref["n"])])
    dtype = np.dtype(str(ref["weights_dtype"]))
    for k in range(len(ref["n"])):
        part = slice(at[k], at[k + 1])
        sx, sy = (float(v) for v in ref["scale"][k])
        fit = physical_moments(ref["ys"][part], ref["xs"][part], ref["weights"][part].astype(dtype), sx, sy)
        assert fit == tuple(float(v) for v in ref["fit"][k])


def test_the_same_continuous_axis():
    ref = _load("axis")
    continuity = AxisOrientation()
    steps = ref["refine"]
    got = np.array([continuity.refine(a, length, width) for a, length, width, _ in steps.tolist()])
    np.testing.assert_array_equal(got, steps[:, 3])


@pytest.mark.parametrize("dtype, suffix", [(np.float64, ""), (np.float32, "32")])
def test_the_same_headings(dtype, suffix):
    ref = _load("hmm")
    result = hmm.heading_hmm(ref["theta"], ref["p"], ref["e"], ref["dt_ms"], float(ref["nom_dt_ms"]), _calibration(ref),
                             dtype=dtype)
    np.testing.assert_array_equal(result.heading, ref[f"heading{suffix}"])
    np.testing.assert_array_equal(result.confidence, ref[f"conf{suffix}"])
    np.testing.assert_array_equal(result.flips, ref[f"flips{suffix}"] > 0)
    assert result.turn_kappa == float(ref["kappa_n"])
    if dtype is np.float64:
        assert result.log_likelihood == float(ref["logml"])


def test_the_same_smoothed_trajectory():
    ref = _load("smooth")
    found = ref["found"]
    np.testing.assert_array_equal(smooth.smooth_heading(ref["hd_hmm"], ref["elong"], found), ref["hd_sm"])
    x, y = smooth.smooth_centroid(ref["cx_mm"], ref["cy_mm"], found)
    np.testing.assert_allclose(x, ref["cx_sm"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(y, ref["cy_sm"], rtol=0, atol=1e-9)


def test_the_same_warped_frames_and_scalars():
    ref = _load("smooth")
    found = ref["found"]
    start = int(ref["warp_start"])
    part = slice(start, start + len(ref["frames"]))
    frames, masks = smooth.warp_crops(ref["frames"], ref["masks"], found[part], ref["warp_angle"], ref["hd_sm"][part],
                                      ref["cx_mm"][part], ref["cy_mm"][part], ref["cx_sm"][part], ref["cy_sm"][part],
                                      float(ref["pixel_size_mm"]), float(ref["max_height_mm"]))
    np.testing.assert_array_equal(frames, ref["warped"])
    np.testing.assert_array_equal(masks, ref["warped_masks"])
    np.testing.assert_array_equal(smooth.quantize(frames, masks), ref["warped_u8"])
    fx, fy, cx, cy = (float(v) for v in ref["intrinsics"])
    lens = Intrinsics(512, 424, fx, fy, cx, cy, "nominal:kinect_v2")
    scalars = smooth.trajectory_scalars(found, ref["cx_sm"], ref["cy_sm"], ref["z_mouse"], ref["hd_sm"], ref["length"],
                                        ref["width"], ref["area"], ref["height_ave"], ref["roi_mask"], lens)
    assert list(scalars) == [str(name) for name in ref["scalar_names"]]
    for name, values in scalars.items():
        np.testing.assert_array_equal(values, ref[f"scalar_{name}"], err_msg=name)
