"""The soft outline: the written frame's edge follows the segmenter's own probability rather than a hard mask.

``crop.outline_weight`` and ``heading.smooth.warp_outline`` are checked on hand-made arrays; ``Patch.outline`` on
an animal beside the opaque wall of ``depth_scenes.Scene`` with a reflection on the wall next to it; and a whole
extraction of the walking recording (``extract_projects.walking_recording``) against the same extraction with the
weight replaced by the hard mask: inside the body the frames are the same, the area and mean height are the same,
the frames fade to 0 within the band around the mask, and PCA explains more of the frames with fewer components.
"""

from __future__ import annotations

import math

import h5py
import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion

from depth_scenes import CX, CY, Animal, Scene, intrinsics
from extract_projects import walking_recording
from moseq2_extract.depth import run as depth_run
from moseq2_extract.depth import track
from moseq2_extract.depth.crop import OUTLINE_TEMPERATURE, outline_weight
from moseq2_extract.depth.heading.smooth import warp_outline
from moseq2_extract.depth.holes import animal_patch, hole_kernels
from moseq2_extract.depth.roi3d import exterior_pixels
from moseq2_extract.depth.stage1 import build_stage1
from moseq2_extract.depth.types import Candidate

N_FRAMES = 40


def _rectangle(size=40):
    rows, cols = np.mgrid[0:size, 0:size]
    return (np.abs(rows - 20) < 6) & (np.abs(cols - 20) < 10)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def test_the_weight_is_1_inside_the_body_soft_in_the_band_and_0_beyond_it():
    mask = _rectangle()
    logits = np.where(mask, 4.0, -4.0).astype(np.float32)
    weight = outline_weight(logits, mask)
    core = binary_erosion(mask, np.ones((3, 3)))
    halo = binary_dilation(mask, iterations=3)
    assert np.all(weight[core] == 1.0)
    band = mask & ~core
    assert np.allclose(weight[band], _sigmoid(4.0 / OUTLINE_TEMPERATURE), atol=1e-6)
    outside = halo & ~mask
    assert np.allclose(weight[outside & binary_dilation(mask)], _sigmoid(-4.0 / OUTLINE_TEMPERATURE), atol=1e-6)
    assert np.all(weight[~binary_dilation(mask, iterations=4)] == 0.0)


def test_another_blob_beyond_the_band_gets_no_weight_and_excluded_pixels_get_none_off_the_body():
    mask = _rectangle()
    logits = np.full(mask.shape, -10.0, np.float32)
    logits[mask] = 8.0
    logits[2:5, 2:8] = 8.0  # another blob, well away from the body
    cable = np.zeros_like(mask)
    cable[13:15, 5:35] = True  # a cable across the body's top edge
    logits[cable] = 8.0
    weight = outline_weight(logits, mask, exclude=cable)
    assert np.all(weight[2:5, 2:8] == 0.0)
    assert np.all(weight[cable & ~mask] == 0.0)
    assert np.all(weight[cable & mask] > 0.9)


def test_the_warp_multiplies_the_heights_by_the_weight_and_keeps_the_inside():
    mask = _rectangle()
    heights = np.where(binary_dilation(mask, iterations=2), 30.0, 0.0).astype(np.float32)
    weight = outline_weight(np.where(mask, 5.0, -5.0).astype(np.float32), mask)
    same, same_weight, same_mask = warp_outline(heights, mask, weight, 0.0, 0.0, 0.0, 0.0, 150.0)
    np.testing.assert_array_equal(same * same_weight, heights * weight)
    assert np.array_equal(same_mask, mask)
    turned, turned_weight, turned_mask = warp_outline(heights, mask, weight, 0.0, math.pi / 2, 0.0, 0.0, 150.0)
    core = binary_erosion(turned_mask, np.ones((5, 5)))
    assert np.allclose(turned[core], 30.0, atol=1e-3) and np.allclose(turned_weight[core], 1.0)
    assert np.all((turned * turned_weight)[~binary_dilation(turned_mask, iterations=5)] == 0.0)


# -- the outline heights, beside an opaque wall -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def scene_stage1():
    scene = Scene()
    return scene, build_stage1(scene.samples(n=60), intrinsics(), "the synthetic recording")


def test_the_outline_heights_leave_out_a_reflection_on_the_wall_the_3d_test_did_not_accept(scene_stage1):
    scene, stage1 = scene_stage1
    animal = Animal(CX, CY + scene.radius - 30.0, angle=np.pi / 2)
    blob, depth = scene.detached_blob(size=9.0)
    raw = scene.frame([animal], blobs=[(blob, depth)], rng=np.random.default_rng(3))
    body = animal.heights(scene.rows, scene.cols) > 0
    ys, xs = np.nonzero(body)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    candidate = Candidate(x_px=float(animal.x), y_px=float(animal.y), x_mm=0.0, y_mm=0.0, z_mouse_mm=630.0,
                          area_mm2=0.0, length_mm=0.0, width_mm=0.0, angle_rad=float(animal.angle),
                          height_mean_mm=0.0, height_p90_mm=0.0, height_max_mm=0.0, dist_to_wall_mm=0.0,
                          valid_fraction=1.0, mean_probability=1.0, max_probability=1.0, bbox_px=(x0, y0, x1, y1),
                          box=(x0, y0, x1, y1), mask=body[y0:y1, x0:x1], grid_to_raw=(1.0, 0.0, 1.0, 0.0))
    exterior = exterior_pixels(raw, 0.0, stage1.roi3d, y0 - 40, x0 - 40, y1 + 40, x1 + 40)
    patch = animal_patch(raw, None, None, stage1, 0.0, candidate, exterior, clip_mm=150.0, ceiling_mm=200.0,
                         kernels=hole_kernels(stage1.arena.mm_per_px))
    rows, cols = patch.outline.shape
    window = (slice(patch.y0, patch.y0 + rows), slice(patch.x0, patch.x0 + cols))
    reflection = blob[window] & ~stage1.arena.mask[window]
    assert reflection.sum() > 20 and np.all(patch.outline[reflection] == 0.0)
    np.testing.assert_array_equal(patch.outline[patch.mask], patch.heights[patch.mask])


# -- a whole extraction -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def soft_and_hard(tmp_path_factory):
    from moseq2_extract.options import ExtractOptions

    recording = walking_recording(tmp_path_factory.mktemp("walking") / "session", "avi", N_FRAMES)
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        for kind in ("soft", "hard"):
            if kind == "hard":
                mp.setattr(track, "outline_weight", lambda logits, mask, exclude=None: mask.astype(np.float32))
            h5 = depth_run.extract(recording, tmp_path_factory.mktemp(kind), ExtractOptions(threads=2),
                                   uuid="uuid-walking")
            with h5py.File(h5, "r") as f:
                out[kind] = (f["frames"][()].astype(np.float32), f["frames_mask"][()],
                             f["scalars/area_mm"][()], f["scalars/height_ave_mm"][()])
    return out


def test_inside_the_body_the_frames_and_scalars_are_the_hard_outlines(soft_and_hard):
    soft, hard = soft_and_hard["soft"], soft_and_hard["hard"]
    np.testing.assert_array_equal(soft[1], hard[1])
    np.testing.assert_array_equal(soft[2], hard[2])
    np.testing.assert_array_equal(soft[3], hard[3])
    core = np.stack([binary_erosion(m, np.ones((7, 7))) for m in soft[1]])
    assert core.sum() > 1000
    np.testing.assert_array_equal(soft[0][core], hard[0][core])


def test_the_frames_fade_to_0_within_the_band_around_the_mask(soft_and_hard):
    frames, masks = soft_and_hard["soft"][:2]
    near = np.stack([binary_dilation(m, iterations=5) for m in masks])
    assert np.all(frames[~near] == 0.0)
    rim = np.stack([binary_dilation(m) & ~m for m in masks])
    assert np.count_nonzero(frames[rim]) > 0.2 * rim.sum()


def test_pca_explains_more_of_the_soft_frames(soft_and_hard):
    def explained(frames, k=5):
        x = frames.reshape(len(frames), -1)
        x = x - x.mean(axis=0)
        s = np.linalg.svd(x, compute_uv=False) ** 2
        return s[:k].sum() / s.sum()

    assert explained(soft_and_hard["soft"][0]) > explained(soft_and_hard["hard"][0])
