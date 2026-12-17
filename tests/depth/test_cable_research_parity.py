"""The cabled track gives what the research extraction gives on 300 frames of a real cabled recording.

The research outputs are saved arrays (``REFERENCE``), made by running the research code's cabled
extraction unchanged on the first 300 frames of a 2-minute Azure recording of a mouse wearing a thin
black photometry cord (``scripts/2026-12-16_extraction_integration/v5-depth-cable/make_cable_reference.py``
in the modernization project, with wrappers that record each stage's inputs and outputs). The
research code is never imported here. Compared:

- the cable model's windows (by SHA-256) and, when the model is on this machine, its output;
- the fine selection's mask and probability, and the running reference area, on 100 frames;
- each of those frames' crop: its heights, height-prior heights, flags and scalars;
- the repair model fitted on the research run's crops and heading flips, and the two repaired slabs;
- the striation cleaner on the research run's warped frames, whole and in slabs.

Stage 1 is the package's own, built from the recording's background samples as extraction builds it;
the research Stage 1 matched it bit for bit on other recordings, and the crop test checks the grid
the research run used. The saved arrays were made under OpenCV 5.1, whose linear warp every crop passes through
(``research_arrays``): under another OpenCV the comparisons skip, and
``test_the_research_arrays_were_made_under_this_opencv`` fails saying which two versions differ. The tests skip
when the saved arrays, the recording or the model is missing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import research_arrays
from cable_scenes import probe as make_probe
from research_inputs import research_samples
from moseq2_extract.depth import intrinsics as camera
from moseq2_extract.depth import models
from moseq2_extract.depth.cable.frame import cabled_frame
from moseq2_extract.depth.cable.refiner import (CableGrid, CableRefiner, GridFrame, Refined, cable_grid, cut,
                                                pack_window, window_indices, window_origin)
from moseq2_extract.depth.cable.repair import FrameStats, fit_repair_model, repair_slab, slabs
from moseq2_extract.depth.cable.select import ReferenceArea, Selection, select_component
from moseq2_extract.depth.cable.striation import clean_striation, clean_striation_slab, kernels
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.reader import open_recording
from moseq2_extract.depth.stage1 import build_stage1

REFERENCE = Path("/n/groups/datta/john/projects/user-support/2026-08-02-moseq2-modernization/data/"
                 "2026-12-16_extraction_integration/v5-fix-extract-steps/v5-depth-cable/jahel_300.npz")


def sha(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _saved() -> dict:
    if not REFERENCE.is_file():
        pytest.skip(f"the research reference {REFERENCE} is not on this machine")
    return dict(np.load(REFERENCE, allow_pickle=False))


@pytest.fixture(scope="module")
def ref():
    saved = _saved()
    if reason := research_arrays.mismatch(saved, REFERENCE):
        pytest.skip(reason)
    return saved


def test_the_research_arrays_were_made_under_this_opencv():
    reason = research_arrays.mismatch(_saved(), REFERENCE)
    assert reason is None, f"{reason} To fix it: " + research_arrays.REMAKE.format(
        script="scripts/2026-12-16_extraction_integration/v5-depth-cable/make_cable_reference.py")


@pytest.fixture(scope="module")
def recording(ref):
    path = Path(str(ref["path"]))
    if not path.is_file():
        pytest.skip(f"the recording {path} is not on this machine")
    recording = open_recording(path)
    _, samples = research_samples(recording, 200)
    stage1 = build_stage1(samples, camera.resolve(recording), str(path))
    grid = build_arena_grid(stage1.arena, stage1.intrinsics, scale=1.0)
    return recording, stage1, grid


def _sigmoid(y):
    return 1.0 / (1.0 + np.exp(-np.clip(y, -20.0, 20.0)))


def _grid_frames(ref) -> dict[int, GridFrame]:
    centres = ref["centre"]
    return {int(t): GridFrame(index=int(t), height=ref["grid_ch0"][k], valid=ref["grid_ch1"][k] > 0,
                              centre=tuple(centres[int(t)]))
            for k, t in enumerate(ref["grid_frames"])}


def _refined(ref, k: int) -> Refined:
    t = int(ref["window_targets"][k])
    y = ref["window_logits"][k]
    return Refined(index=t, origin=window_origin(tuple(ref["centre"][t])), body_probability=_sigmoid(y[0]),
                   cable=_sigmoid(y[1]) >= 0.45, height_prior_mm=np.maximum(y[2], 0.0) * 50.0,
                   height_mm=ref["window_h_mm"][k], valid=ref["window_valid"][k])


def _research_mask(ref, t: int) -> np.ndarray:
    return np.unpackbits(ref["fine_mask"][t])[:128 * 128].reshape(128, 128).astype(bool)


def test_the_same_frames_are_read(ref, recording):
    rec, _, _ = recording
    shas = [sha(raw) for _, raw in rec.frames(0, int(ref["n_frames"]))]
    assert shas == [str(s) for s in ref["frame_sha"]]


def test_the_same_grids(ref, recording):
    _, stage1, grid = recording
    grids = cable_grid(stage1, grid)
    np.testing.assert_array_equal(grids.allow, ref["allow_grid"])
    np.testing.assert_array_equal(grid.wall_channel, ref["wall_grid"])
    g2r = ref["g2r"]
    assert (float(grid.grid_to_raw[0, 0]), float(grid.grid_to_raw[0, 2]), float(grid.grid_to_raw[1, 1]),
            float(grid.grid_to_raw[1, 2])) == tuple(float(v) for v in g2r)
    assert grid.effective_mm_per_px == float(ref["eff_mm_per_px"])
    for k, t in enumerate(ref["window_targets"][:20]):
        origin = window_origin(tuple(ref["centre"][int(t)]))
        np.testing.assert_array_equal(cut(grids.allow, origin, False) | ref["window_valid"][k], ref["window_allow"][k])
        np.testing.assert_array_equal(cut(grids.static, origin, False), ref["window_static"][k])


def test_the_same_windows_are_packed(ref):
    frames = _grid_frames(ref)
    last = int(ref["n_frames"]) - 1
    wall = ref["wall_grid"]
    for t in ref["logit_targets"]:
        t = int(t)
        x = pack_window([frames[i] for i in window_indices(t, last)], wall, window_origin(frames[t].centre))
        assert sha(x) == str(ref["x11_sha"][t]), f"frame {t}"


def test_the_same_cable_model_output(ref):
    try:
        models.model_path("cable_refiner", download=False)
    except models.ModelDownloadError:
        pytest.skip("the cable model is not in this machine's model cache")
    frames = _grid_frames(ref)
    last = int(ref["n_frames"]) - 1
    grids = CableGrid(grid=SimpleNamespace(wall_channel=ref["wall_grid"]), allow=None, static=None)
    refiner = CableRefiner(grids, threads=int(ref["threads"]))
    targets = [int(t) for t in ref["logit_targets"]]
    full_batches = (int(ref["n_frames"]) // 8) * 8
    for k, (t, r) in enumerate(zip(targets, refiner.refine(targets, frames, last))):
        y = ref["logits"][k]
        if t < full_batches:
            np.testing.assert_array_equal(r.body_probability, _sigmoid(y[0]), err_msg=f"frame {t}")
            np.testing.assert_array_equal(r.height_prior_mm, np.maximum(y[2], 0.0) * 50.0)
            np.testing.assert_array_equal(r.cable, _sigmoid(y[1]) >= 0.45)
        else:
            # The research run's last batch held 4 windows; the package's is filled to 8.
            np.testing.assert_allclose(r.body_probability, _sigmoid(y[0]), atol=1e-5)
            np.testing.assert_allclose(r.height_prior_mm, np.maximum(y[2], 0.0) * 50.0, atol=1e-3)
        np.testing.assert_array_equal(r.height_mm, cut(frames[t].height, r.origin, 0).astype(np.float32) * 50.0)


def test_the_same_selection_and_reference_area(ref):
    reference = ReferenceArea()
    n = int(ref["n_frames"])
    for t in range(n):
        expected = float(ref["fine_ref_area"][t])
        assert (reference.value is None and np.isnan(expected)) or reference.value == expected, f"frame {t}"
        mask = _research_mask(ref, t)
        if int(mask.sum()) >= 25:
            reference.update(int(mask.sum()), float(ref["fine_prob"][t]))
    for k, t in enumerate(ref["window_targets"]):
        t = int(t)
        ra = float(ref["fine_ref_area"][t])
        chosen = select_component(ref["window_pb"][k], (64.0, 64.0), None if np.isnan(ra) else ra,
                                  allow=ref["window_allow"][k], height_mm=ref["window_h_mm"][k],
                                  valid=ref["window_valid"][k], static=ref["window_static"][k])
        np.testing.assert_array_equal(chosen.mask, _research_mask(ref, t), err_msg=f"frame {t}")
        assert chosen.probability == float(ref["fine_prob"][t]) and chosen.n_blobs == int(ref["fine_n"][t])


def test_the_same_crops(ref, recording):
    rec, stage1, grid = recording
    probe = make_probe(length_mm=float(ref["L_med_probe"]), height_mm=float(ref["H_med_probe"]))
    raws = dict(rec.frames(0, len(ref["window_targets"])))
    checked = 0
    for k, t in enumerate(ref["window_targets"]):
        t = int(t)
        refined = _refined(ref, k)
        np.testing.assert_array_equal(refined.body_probability, ref["window_pb"][k])
        selection = Selection(_research_mask(ref, t), None, float(ref["fine_prob"][t]), int(ref["fine_n"][t]))
        frame = cabled_frame(refined, selection, raws[t], float(ref["drift"][t]), stage1, grid, probe)
        assert frame.found == bool(ref["found"][t])
        if not frame.found:
            continue
        checked += 1
        np.testing.assert_array_equal(frame.heights.astype(np.float16), ref["cache_crop_raw"][t], err_msg=f"frame {t}")
        np.testing.assert_array_equal(frame.prior_heights.astype(np.float16), ref["cache_crop_nn"][t])
        np.testing.assert_array_equal(frame.flags, ref["cache_crop_flags"][t])
        got = {"cx_px": frame.centroid_px[0], "cy_px": frame.centroid_px[1], "cx_mm": frame.centroid_mm[0],
               "cy_mm": frame.centroid_mm[1], "z_mouse_mm": frame.z_mouse_mm, "len_mm": frame.length_mm,
               "wid_mm": frame.width_mm, "area_mm2": frame.area_mm2, "axis_rad": frame.axis_rad,
               "h_p90_pre": frame.height_p90_mm, "body_px": frame.body_px, "cab_px": frame.cable_px,
               "max_h": frame.max_height_mm, "ext_touch": int(frame.exterior_touch), "cab_frac": frame.cable_fraction}
        for name, value in got.items():
            stored = ref[f"cache_{name}"]
            assert np.asarray(value).astype(stored.dtype) == stored[t], f"frame {t} {name}"
    assert checked > 90


def _research_crops(ref):
    flips = ref["flips"]
    heights = ref["cache_crop_raw"].astype(np.float32)
    prior = ref["cache_crop_nn"].astype(np.float32)
    flags = ref["cache_crop_flags"].copy()
    heights[flips] = heights[flips, ::-1, ::-1]
    prior[flips] = prior[flips, ::-1, ::-1]
    flags[flips] = flags[flips, ::-1, ::-1]
    return heights, prior, flags


def _stats(ref) -> FrameStats:
    return FrameStats(found=ref["found"], body_px=ref["cache_body_px"], cable_px=ref["cache_cab_px"],
                      max_height_mm=ref["cache_max_h"], exterior_touch=ref["cache_ext_touch"])


@pytest.fixture(scope="module")
def repair_model(ref):
    heights, _, flags = _research_crops(ref)
    return fit_repair_model(_stats(ref), lambda idx: (heights[idx], flags[idx]), float(ref["H_med_probe"]))


def test_the_same_repair_model(ref, repair_model):
    model = repair_model
    assert model.enabled == bool(ref["model_enabled"])
    assert model.n_clean == int(ref["model_n_clean"]) and model.used_em_fallback == bool(ref["model_em"])
    assert model.used_mixture == bool(ref["model_mixture"])
    np.testing.assert_array_equal(model.basis.mean, ref["model_mu"])
    np.testing.assert_array_equal(model.basis.components, ref["model_V"])
    np.testing.assert_array_equal(model.basis.variances, ref["model_lam"])
    assert model.basis.noise == float(ref["model_sigma2"])
    assert model.temperature == float(ref["model_mix_tau"]) and model.family_dims == int(ref["model_d_cl"])
    np.testing.assert_array_equal(model.centres, ref["model_centers"])
    for c, family in enumerate(model.families):
        np.testing.assert_array_equal(family.mean, ref[f"model_local{c}_mu"])
        np.testing.assert_array_equal(family.components, ref[f"model_local{c}_V"])
        np.testing.assert_array_equal(family.variances, ref[f"model_local{c}_lam"])
        assert family.noise == float(ref[f"model_local{c}_sigma2"])


def test_the_same_repaired_slabs(ref, repair_model):
    heights, prior, flags = _research_crops(ref)
    found = ref["found"]
    expected = np.split(ref["repaired"], np.cumsum(ref["slab_sizes"])[:-1])
    expected_cable = np.split(ref["repaired_cable"], np.cumsum(ref["slab_sizes"])[:-1])
    bounds = list(slabs(int(ref["n_frames"]), int(ref["chunk"]), int(ref["halo"])))
    assert [h1 - h0 for _, _, h0, h1 in bounds] == list(ref["slab_sizes"])
    for (s0, s1, h0, h1), want, want_cable in zip(bounds, expected, expected_cable):
        out, cable = repair_slab(heights[h0:h1], prior[h0:h1], flags[h0:h1], found[h0:h1], repair_model)
        np.testing.assert_array_equal(out, want, err_msg=f"slab {s0}-{s1}")
        np.testing.assert_array_equal(cable, want_cable)


def test_the_same_striation_cleaning_whole_and_in_slabs(ref):
    frames, masks = ref["warped"], ref["warped_masks"]
    k = kernels(2.0, 28.0)
    assert k.stub == 7
    out, detected, _ = clean_striation(frames, masks, k)
    np.testing.assert_array_equal(out, ref["striation_out"])
    np.testing.assert_array_equal(detected, ref["striation_detected"])
    n = len(frames)
    for s0 in range(0, n, 64):
        s1 = min(n, s0 + 64)
        h0, h1 = max(0, s0 - 2), min(n, s1 + 2)
        part, part_detected, _ = clean_striation_slab(frames[h0:h1], masks[h0:h1], s0 - h0, s1 - h0, k)
        np.testing.assert_array_equal(part, ref["striation_out"][s0:s1])
        np.testing.assert_array_equal(part_detected, ref["striation_detected"][s0:s1])
