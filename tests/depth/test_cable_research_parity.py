"""The cabled track gives what the research extraction gives on 300 frames of a real cabled recording.

The research outputs are saved arrays (``REFERENCE``), made by running the research code's cabled
extraction unchanged on the first 300 frames of a 2-minute Azure recording of a mouse wearing a thin
black photometry cord (``scripts/2026-12-16_extraction_integration/v5-depth-cable/make_cable_reference.py``
in the modernization project, with wrappers that record each stage's inputs and outputs). The
research code is never imported here. Compared:

- the cable model's windows (by SHA-256) and, when the model is on this machine, its output on them,
  against the R2 network's output saved by running it directly on the same windows (``R2_REFERENCE``,
  ``scripts/2026-12-17_research_improvements/v6-merge-final/make_r2_logits.py``), since the research
  run used the network R2 distils;
- the fine selection's mask and probability, and the running reference area, on 100 frames, from the
  research run's own model output;
- each of those frames' crop: its heights, height-prior heights, flags and scalars, within the
  rounding of the crop's affine matrix (``test_the_same_crops``);
- the repair model fitted on the research run's crops and heading flips, to rounding and up to the sign of
  each component (the package takes only the eigenpairs it keeps, whose signs the eigensolver chooses),
  and the two repaired slabs;
- the striation cleaner on the research run's warped frames, whole and in slabs.

Stage 1 is the package's own, built from the recording's background samples as extraction builds it;
the research Stage 1 matched it bit for bit on other recordings, and the crop test checks the grid
the research run used. The research run measured its crops from the background throughout, so the
crops compared with it are measured without the wall's curved foot (``depth_scenes.without_fillet``);
``test_with_the_wall_fillet_only_the_crops_heights_move`` measures the same frames as extraction does.
The saved arrays were made under OpenCV 5.1, whose linear warp every crop passes through
(``research_arrays``): under another OpenCV the comparisons skip, and
``test_the_research_arrays_were_made_under_this_opencv`` fails saying which two versions differ. The tests skip
when the saved arrays, the recording or the model is missing.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

import research_arrays
from cable_previous_forms import cabled_frame_wide
from cable_scenes import probe as make_probe
from depth_scenes import without_fillet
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

DATA = Path("/n/groups/datta/john/projects/user-support/2026-08-02-moseq2-modernization/data")
REFERENCE = DATA / "2026-12-16_extraction_integration" / "v5-fix-extract-steps" / "v5-depth-cable" / "jahel_300.npz"
#: Packed from the OpenCV 5.1 reference's grid frames, so its windows are that reference's.
R2_REFERENCE = DATA / "2026-12-17_research_improvements" / "v6-merge-final" / "jahel_300_r2_logits.npz"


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
    return recording, without_fillet(stage1), grid, stage1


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
    return Refined(index=t, origin=window_origin(tuple(ref["centre"][t])), body_logits=y[0],
                   cable=_sigmoid(y[1]) >= 0.45, prior_logits=y[2], height_mm=ref["window_h_mm"][k],
                   valid=ref["window_valid"][k])


def _research_mask(ref, t: int) -> np.ndarray:
    return np.unpackbits(ref["fine_mask"][t])[:128 * 128].reshape(128, 128).astype(bool)


def test_the_same_frames_are_read(ref, recording):
    rec, _, _, _ = recording
    shas = [sha(raw) for _, raw in rec.frames(0, int(ref["n_frames"]))]
    assert shas == [str(s) for s in ref["frame_sha"]]


def test_the_same_grids(ref, recording):
    _, stage1, grid, _ = recording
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
    if not R2_REFERENCE.is_file():
        pytest.skip(f"the R2 network's saved output {R2_REFERENCE} is not on this machine")
    try:
        models.model_path("cable_refiner", download=False)
    except models.ModelDownloadError:
        pytest.skip("the cable model is not in this machine's model cache")
    r2 = dict(np.load(R2_REFERENCE, allow_pickle=False))
    assert str(r2["model_sha256"]) == models.MODELS["cable_refiner"].sha256
    frames = _grid_frames(ref)
    last = int(ref["n_frames"]) - 1
    grids = CableGrid(grid=SimpleNamespace(wall_channel=ref["wall_grid"]), allow=None, static=None)
    refiner = CableRefiner(grids, threads=int(r2["threads"]))
    targets = [int(t) for t in r2["logit_targets"]]
    # The package batches these 48 windows differently from the saved run; R2's output for a window does not
    # depend on its batch, so every window matches to the bit.
    for k, (t, r) in enumerate(zip(targets, refiner.refine(targets, frames, last))):
        y = r2["logits"][k]
        np.testing.assert_array_equal(r.body_logits, y[0], err_msg=f"frame {t}")
        np.testing.assert_array_equal(r.prior_logits, y[2])
        np.testing.assert_array_equal(r.height_prior_mm, np.maximum(y[2], 0.0) * 50.0)
        np.testing.assert_array_equal(r.cable, y[1] >= math.log(0.45 / 0.55))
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
        chosen = select_component(ref["window_logits"][k][0], (64.0, 64.0), None if np.isnan(ra) else ra,
                                  allow=ref["window_allow"][k], height_mm=ref["window_h_mm"][k],
                                  valid=ref["window_valid"][k], static=ref["window_static"][k])
        np.testing.assert_array_equal(chosen.mask, _research_mask(ref, t), err_msg=f"frame {t}")
        assert chosen.probability == float(ref["fine_prob"][t]) and chosen.n_blobs == int(ref["fine_n"][t])


def _crop_scalars(frame) -> dict:
    return {"cx_px": frame.centroid_px[0], "cy_px": frame.centroid_px[1], "cx_mm": frame.centroid_mm[0],
            "cy_mm": frame.centroid_mm[1], "z_mouse_mm": frame.z_mouse_mm, "len_mm": frame.length_mm,
            "wid_mm": frame.width_mm, "area_mm2": frame.area_mm2, "axis_rad": frame.axis_rad,
            "h_p90_pre": frame.height_p90_mm, "body_px": frame.body_px, "cab_px": frame.cable_px,
            "max_h": frame.max_height_mm, "ext_touch": int(frame.exterior_touch), "cab_frac": frame.cable_fraction}


#: How far a crop scalar may move with the crop matrix's rounding: one body or cable pixel, and the heights read
#: through them.
_CROP_SCALAR_ATOL = {"area_mm2": 4.0, "body_px": 1.0, "cab_px": 1.0, "h_p90_pre": 0.01, "max_h": 0.01,
                     "cab_frac": 0.01}


def test_the_same_crops(ref, recording):
    """The research run cut each crop's patch wider than the package does (``frame.cabled_frame``, which cuts
    it as the research code's later version does). The grid-to-patch and patch-to-crop matrices are float32
    and carry the patch's origin in their translations, so the two round them differently: the previous form
    over the research run's patch gives its crops to the bit, the package gives the previous form over the
    package's patch to the bit, and the package's crops are the research run's up to that rounding. A body-edge
    pixel can fall the other side of a nearest-neighbour warp, on the crop (its flags differ) or on the patch
    (a fraction of its height reaches the crop pixel sampling it). On these 100 frames that is 5 crop pixels
    whose flags differ, 2 other crop pixels whose heights moved through a patch pixel, heights elsewhere within
    a float16 step, and the scalars read through those pixels within one pixel."""
    rec, stage1, grid, _ = recording
    probe = make_probe(length_mm=float(ref["L_med_probe"]), height_mm=float(ref["H_med_probe"]))
    raws = dict(rec.frames(0, len(ref["window_targets"])))
    checked = flag_px = moved_px = 0
    for k, t in enumerate(ref["window_targets"]):
        t = int(t)
        refined = _refined(ref, k)
        np.testing.assert_array_equal(_sigmoid(refined.body_logits), ref["window_pb"][k])
        selection = Selection(_research_mask(ref, t), None, float(ref["fine_prob"][t]), int(ref["fine_n"][t]))
        args = (refined, selection, raws[t], float(ref["drift"][t]), stage1, grid, probe)
        frame = cabled_frame(*args)
        wide = cabled_frame_wide(*args, bounds="wide")
        tight = cabled_frame_wide(*args, bounds="tight")
        assert frame.found == wide.found == tight.found == bool(ref["found"][t])
        if not frame.found:
            continue
        checked += 1
        np.testing.assert_array_equal(wide.heights.astype(np.float16), ref["cache_crop_raw"][t], err_msg=f"frame {t}")
        np.testing.assert_array_equal(wide.prior_heights.astype(np.float16), ref["cache_crop_nn"][t])
        np.testing.assert_array_equal(wide.flags, ref["cache_crop_flags"][t])
        np.testing.assert_array_equal(frame.heights, tight.heights, err_msg=f"frame {t}")
        np.testing.assert_array_equal(frame.prior_heights, tight.prior_heights)
        np.testing.assert_array_equal(frame.flags, tight.flags)
        moved = frame.flags != ref["cache_crop_flags"][t]
        flag_px += int(moved.sum())
        away = ~binary_dilation(moved, np.ones((3, 3), bool))
        step = np.zeros(moved.shape, bool)
        for got, stored in ((frame.heights, ref["cache_crop_raw"][t]), (frame.prior_heights, ref["cache_crop_nn"][t])):
            stored = stored.astype(np.float32)
            step |= ~np.isclose(got.astype(np.float16).astype(np.float32), stored, rtol=2.0 ** -10, atol=1e-3)
        moved_px += int((step & away).sum())
        ours, research_form, tight_form = _crop_scalars(frame), _crop_scalars(wide), _crop_scalars(tight)
        for name, value in ours.items():
            stored = ref[f"cache_{name}"]
            got = np.asarray(value).astype(stored.dtype)
            assert np.asarray(research_form[name]).astype(stored.dtype) == stored[t], f"frame {t} {name}"
            assert np.asarray(tight_form[name]).astype(stored.dtype) == got, f"frame {t} {name}"
            assert abs(float(got) - float(stored[t])) <= _CROP_SCALAR_ATOL.get(name, 0.0), f"frame {t} {name}"
    assert checked > 90
    assert flag_px <= 5 and moved_px <= 2


def test_with_the_wall_fillet_only_the_crops_heights_move(ref, recording):
    """Measured as extraction measures them (Stage 1 with the wall's curved foot), each of the 100 frames keeps
    its animal, its flags and every scalar but the heights read off the crop; its heights and height-prior
    heights move only on the body."""
    rec, research, grid, stage1 = recording
    probe = make_probe(length_mm=float(ref["L_med_probe"]), height_mm=float(ref["H_med_probe"]))
    raws = dict(rec.frames(0, len(ref["window_targets"])))
    for k, t in enumerate(ref["window_targets"]):
        t = int(t)
        refined = _refined(ref, k)
        selection = Selection(_research_mask(ref, t), None, float(ref["fine_prob"][t]), int(ref["fine_n"][t]))
        args = (refined, selection, raws[t], float(ref["drift"][t]))
        before = cabled_frame(*args, research, grid, probe)
        after = cabled_frame(*args, stage1, grid, probe)
        assert after.found == before.found
        if not after.found:
            continue
        for name in ("centroid_px", "centroid_mm", "z_mouse_mm", "axis_rad", "length_mm", "width_mm", "area_mm2",
                     "body_px", "cable_px", "cable_fraction", "exterior_touch"):
            assert getattr(after, name) == getattr(before, name), f"frame {t} {name}"
        np.testing.assert_array_equal(after.flags, before.flags, err_msg=f"frame {t}")
        body = (after.flags & 1) > 0
        assert not np.any((after.heights != before.heights) & ~body), f"frame {t}"
        assert not np.any((after.prior_heights != before.prior_heights) & ~body), f"frame {t}"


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


def _same_basis(basis, mean, components, variances, noise) -> np.ndarray:
    """Check ``basis`` against the research's; returns each component's sign relative to the research's."""
    np.testing.assert_array_equal(basis.mean, mean)
    assert basis.components.shape == components.shape
    signs = np.where(np.sum(basis.components * components, axis=0) < 0.0, -1.0, 1.0)
    np.testing.assert_allclose(basis.components * signs[None, :], components, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(basis.variances, variances, rtol=1e-10, atol=0.0)
    assert basis.noise == pytest.approx(float(noise), rel=1e-10, abs=0.0)
    return signs


def test_the_same_repair_model(ref, repair_model):
    model = repair_model
    assert model.enabled == bool(ref["model_enabled"])
    assert model.n_clean == int(ref["model_n_clean"]) and model.used_em_fallback == bool(ref["model_em"])
    assert model.used_mixture == bool(ref["model_mixture"])
    signs = _same_basis(model.basis, ref["model_mu"], ref["model_V"], ref["model_lam"], ref["model_sigma2"])
    assert model.temperature == pytest.approx(float(ref["model_mix_tau"]), rel=1e-10, abs=0.0)
    assert model.family_dims == int(ref["model_d_cl"])
    np.testing.assert_allclose(model.centres * signs[None, :model.family_dims], ref["model_centers"], rtol=0.0,
                               atol=1e-8)
    for c, family in enumerate(model.families):
        _same_basis(family, ref[f"model_local{c}_mu"], ref[f"model_local{c}_V"], ref[f"model_local{c}_lam"],
                    ref[f"model_local{c}_sigma2"])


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
