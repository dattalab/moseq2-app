"""A cabled frame's crop: the animal where it is, the cable marked on it, and the height prior under the cable.

The recording is ``depth_scenes.Scene``. Each frame has one animal (``Animal``) and, for most, a cable:
a strip three pixels wide at 145 mm, running from the middle of the animal out past its side. The
cable model's output (``Refined``) is drawn from the same geometry: body where the animal is, cable
where the strip is, the height prior the animal's true heights, and the height channel the animal's
heights with the cable on top. So the tests know where the animal is, how tall, where the cable lies
and what is under it. The crop is checked against its straightforward form over a wider patch
(``cable_previous_forms``), to the bit.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion

from cable_previous_forms import cabled_frame_wide
from cable_scenes import probe
from depth_scenes import CX, CY, Animal, Scene, intrinsics
from moseq2_extract.depth.cable import frame as frame_module
from moseq2_extract.depth.cable.frame import (FLAG_BODY, FLAG_CABLE, FLAG_EXTERIOR, FLAG_SEED, HEIGHT_CAP_MM,
                                              MIN_BODY_PX, cabled_frame, decode_flags, exterior_touch,
                                              keep_components)
from moseq2_extract.depth.cable.refiner import WINDOW, Refined, window_origin
from moseq2_extract.depth.cable.select import Selection
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.roi3d import exterior_pixels
from moseq2_extract.depth.stage1 import build_stage1

SCENE = Scene()
CABLE_MM = 145.0


@pytest.fixture(scope="module")
def stage1():
    return build_stage1(SCENE.samples(n=60), intrinsics(), "the synthetic recording")


@pytest.fixture(scope="module")
def grid(stage1):
    return build_arena_grid(stage1.arena, stage1.intrinsics)


def _strip(animal, rows, cols, reach=45.0):
    """The cable: three pixels wide, from the animal's middle out past its side, at the image points given."""
    along = (cols - animal.x) * math.cos(animal.angle) + (rows - animal.y) * math.sin(animal.angle)
    across = -(cols - animal.x) * math.sin(animal.angle) + (rows - animal.y) * math.cos(animal.angle)
    return (np.abs(along) <= 1.5) & (across >= -5.0) & (across <= reach)


def _window_points(grid, origin):
    """The image ``(rows, cols)`` of every pixel of the window at ``origin``."""
    v, u = np.mgrid[0:WINDOW, 0:WINDOW].astype(np.float64)
    u += origin[0]
    v += origin[1]
    g = grid.grid_to_raw.astype(np.float64)
    return g[1, 0] * u + g[1, 1] * v + g[1, 2], g[0, 0] * u + g[0, 1] * v + g[0, 2]


def _scene(grid, animal, cable=True, seed=5):
    """``(raw, refined, selection)`` for ``animal``, with or without the cable."""
    plane = SCENE.plane()
    blobs = [(_strip(animal, SCENE.rows, SCENE.cols), plane - CABLE_MM)] if cable else []
    raw = SCENE.frame([animal], blobs=blobs, rng=np.random.default_rng(seed))
    centre = grid.raw_to_grid.astype(np.float64) @ np.array([animal.x, animal.y, 1.0])
    origin = window_origin((float(centre[0]), float(centre[1])))
    rows, cols = _window_points(grid, origin)
    truth = animal.heights(rows, cols).astype(np.float32)
    body = truth > 0
    strip = _strip(animal, rows, cols) if cable else np.zeros(body.shape, bool)
    refined = Refined(index=7, origin=origin, body_logits=np.where(body, 3.0, -4.0).astype(np.float32), cable=strip,
                      prior_logits=truth / np.float32(50.0),
                      height_mm=np.where(strip, CABLE_MM, truth).astype(np.float32), valid=np.ones(body.shape, bool))
    return raw, refined, Selection(mask=body, centre=None, probability=0.95, n_blobs=1)


ANIMAL = Animal(CX + 20.0, CY - 10.0, angle=0.4, half_length=26.0, half_width=12.0, height=40.0)


@pytest.fixture(scope="module")
def cabled(stage1, grid):
    raw, refined, selection = _scene(grid, ANIMAL)
    return cabled_frame(refined, selection, raw, 0.0, stage1, grid, probe()), refined


def test_the_animal_is_found_where_it_is_and_turned_along_its_body(cabled, stage1):
    result, _ = cabled
    assert result.found and result.index == 7
    assert result.centroid_px == pytest.approx((ANIMAL.x, ANIMAL.y), abs=0.6)
    turn = (result.axis_rad - ANIMAL.angle + math.pi / 2) % math.pi - math.pi / 2
    assert abs(turn) < 0.03
    assert result.elongation == pytest.approx(12.0 / 26.0, rel=0.06)


def test_the_animals_depth_is_the_floor_less_its_median_height_off_the_cable(cabled, stage1):
    result, _ = cabled
    floor = float(stage1.arena.floor_plane_mm[int(round(ANIMAL.y)), int(round(ANIMAL.x))])
    median_dome = 40.0 * math.sqrt(0.5)
    assert result.z_mouse_mm == pytest.approx(floor - median_dome, abs=1.5)
    x_mm, y_mm = stage1.intrinsics.px_to_mm(*result.centroid_px, result.z_mouse_mm)
    assert result.centroid_mm == pytest.approx((float(x_mm), float(y_mm)))


def test_length_width_and_area_are_the_animals_at_its_depth(cabled, stage1):
    result, _ = cabled
    pixel = result.z_mouse_mm / stage1.intrinsics.fx
    assert result.length_mm == pytest.approx(2 * 26.0 * pixel, rel=0.04)
    assert result.width_mm == pytest.approx(2 * 12.0 * pixel, rel=0.06)
    assert result.area_mm2 == pytest.approx(math.pi * 26.0 * 12.0 * pixel ** 2, rel=0.06)
    assert result.area_mm2 == result.body_px * 2.0 ** 2


def test_the_cable_on_the_body_is_marked_and_its_prior_is_the_body_beneath(cabled):
    result, _ = cabled
    body, cable, seed, exterior = decode_flags(result.flags)
    assert result.heights.shape == (80, 80) and result.flags.dtype == np.uint8
    assert cable.sum() > 20 and not np.any(cable & ~body) and not np.any(seed & ~cable)
    assert np.any(exterior & ~body)
    assert float(np.median(result.heights[cable])) > 120.0
    assert float(np.median(result.prior_heights[cable])) < 40.0
    assert result.max_height_mm == pytest.approx(float(result.heights[body].max()))
    assert result.max_height_mm > 140.0 and result.max_height_mm <= HEIGHT_CAP_MM
    assert result.height_p90_mm == pytest.approx(float(np.percentile(result.heights[body], 90)))
    assert result.cable_px == cable.sum() and result.body_px == body.sum()
    assert result.cable_fraction == pytest.approx(cable.sum() / body.sum())
    assert result.exterior_touch


def test_away_from_the_cable_the_two_height_images_agree_exactly(cabled):
    result, _ = cabled
    body, cable, _, _ = decode_flags(result.flags)
    far = body & ~binary_dilation(cable, np.ones((5, 5), bool))
    assert far.sum() > 300
    np.testing.assert_array_equal(result.heights[far], result.prior_heights[far])
    assert np.all(result.heights[~body] == 0.0) and np.all(result.prior_heights[~body] == 0.0)


def test_the_body_points_along_the_crops_x_axis(cabled):
    result, _ = cabled
    body = decode_flags(result.flags)[0]
    rows, cols = np.nonzero(body)
    assert np.ptp(cols) > 1.8 * np.ptp(rows)
    assert abs(cols.mean() - 39.5) < 1.0 and abs(rows.mean() - 39.5) < 1.0


def test_the_window_arrays_lie_on_the_image_where_the_animal_and_cable_are(cabled, grid):
    result, _ = cabled
    window = (int(ANIMAL.y) - 60, int(ANIMAL.x) - 60, int(ANIMAL.y) + 60, int(ANIMAL.x) + 60)
    body, cable, prior = result.window_arrays(grid, window)
    assert body.shape == (120, 120) and body.dtype == bool and prior.dtype == np.float32
    rows = SCENE.rows[window[0]:window[2], window[1]:window[3]]
    cols = SCENE.cols[window[0]:window[2], window[1]:window[3]]
    animal = ANIMAL.heights(rows, cols) > 0
    assert (body & animal).sum() / (body | animal).sum() > 0.93
    strip = _strip(ANIMAL, rows, cols)
    assert (cable & strip).sum() / (cable | strip).sum() > 0.5
    inner = binary_erosion(animal, iterations=3)
    assert float(np.abs(prior - ANIMAL.heights(rows, cols))[inner].mean()) < 1.0


def test_a_frame_without_a_cable_marks_nothing(stage1, grid):
    raw, refined, selection = _scene(grid, ANIMAL, cable=False)
    result = cabled_frame(refined, selection, raw, 0.0, stage1, grid, probe())
    body, cable, seed, exterior = decode_flags(result.flags)
    assert result.found and body.sum() > 500
    assert not cable.any() and not seed.any() and not exterior.any() and not result.exterior_touch
    assert result.cable_fraction == 0.0
    np.testing.assert_array_equal(result.heights, result.prior_heights)


def test_a_drifting_floor_leaves_the_heights_where_they_were(stage1, grid):
    raw, refined, selection = _scene(grid, ANIMAL, cable=False)
    still = cabled_frame(refined, selection, raw, 0.0, stage1, grid, probe())
    shifted = (raw.astype(np.int32) + np.where(raw > 0, 25, 0)).astype(np.uint16)
    drifted = cabled_frame(refined, selection, shifted, 25.0, stage1, grid, probe())
    assert drifted.z_mouse_mm == pytest.approx(still.z_mouse_mm + 25.0)
    body_still, body_drifted = decode_flags(still.flags)[0], decode_flags(drifted.flags)[0]
    assert abs(float(np.median(drifted.heights[body_drifted])) - float(np.median(still.heights[body_still]))) < 0.5


def test_a_blob_smaller_than_the_smallest_animal_is_no_animal(stage1, grid):
    raw, refined, _ = _scene(grid, ANIMAL)
    small = np.zeros((WINDOW, WINDOW), bool)
    small[60:65, 60:65] = True
    assert small.sum() == MIN_BODY_PX
    found = cabled_frame(refined, Selection(small, None, 0.9, 1), raw, 0.0, stage1, grid, probe())
    assert found.found
    small[60, 60] = False
    lost = cabled_frame(refined, Selection(small, None, 0.9, 1), raw, 0.0, stage1, grid, probe())
    assert not lost.found and lost.index == 7
    assert lost.heights is None and lost.flags is None and math.isnan(lost.z_mouse_mm)
    assert lost.body_px == 0.0 and lost.cable_px == 0.0


def test_a_rearing_animals_head_past_the_clear_wall_stays_on_the_body(stage1, grid, monkeypatch):
    rear = SCENE.rearing_animal()
    raw, refined, selection = _scene(grid, rear, cable=False)
    kept = cabled_frame(refined, selection, raw, 0.0, stage1, grid, probe())
    pixel = kept.z_mouse_mm / stage1.intrinsics.fx
    footprint = math.pi * rear.half_length * rear.half_width * pixel ** 2
    assert kept.area_mm2 == pytest.approx(footprint, rel=0.08)
    assert kept.max_height_mm > 100.0
    monkeypatch.setattr(frame_module, "exterior_pixels", lambda *a: (np.zeros(0, int), np.zeros(0, int)))
    cut = cabled_frame(refined, selection, raw, 0.0, stage1, grid, probe())
    assert cut.body_px < 0.92 * kept.body_px


def _hole(raw, animal, dx=4.0, dy=2.0, r=5.0):
    """``raw`` with no depth over a disk of radius ``r`` pixels on the animal's back."""
    holed = raw.copy()
    holed[np.hypot(SCENE.cols - (animal.x + dx), SCENE.rows - (animal.y + dy)) <= r] = 0
    return holed


def test_a_hole_in_the_depth_on_a_cable_free_body_takes_the_height_prior(stage1, grid):
    raw, refined, selection = _scene(grid, ANIMAL, cable=False)
    assert not refined.cable.any()
    result = cabled_frame(refined, selection, _hole(raw, ANIMAL), 0.0, stage1, grid, probe())
    body, covered, seed, exterior = decode_flags(result.flags)
    assert covered.sum() > 30 and not seed.any() and not exterior.any()
    assert float(np.median(result.heights[covered])) < 5.0
    assert float(np.median(result.prior_heights[covered])) > 25.0
    whole = cabled_frame(refined, selection, raw, 0.0, stage1, grid, probe())
    assert float(np.median(np.abs(result.prior_heights[covered] - whole.heights[covered]))) < 2.0


def test_with_nothing_covered_the_height_prior_is_never_brought_to_the_patch(stage1, grid, monkeypatch):
    raw, refined, selection = _scene(grid, ANIMAL, cable=False)
    warps = []
    real = frame_module.cv2.warpAffine

    def counting(image, *a, **k):
        warps.append(image.dtype)
        return real(image, *a, **k)

    monkeypatch.setattr(frame_module.cv2, "warpAffine", counting)
    clean = cabled_frame(refined, selection, raw, 0.0, stage1, grid, probe())
    assert not decode_flags(clean.flags)[1].any()
    assert np.float32 not in warps[:-4]  # the crop's own: its heights, the body logits twice and its flags
    warps.clear()
    holed = cabled_frame(refined, selection, _hole(raw, ANIMAL), 0.0, stage1, grid, probe())
    assert decode_flags(holed.flags)[1].any() and np.float32 in warps[:-4]


def test_the_3d_test_the_packing_ran_is_reused(stage1, grid, monkeypatch):
    rear = SCENE.rearing_animal()
    raw, refined, selection = _scene(grid, rear, cable=False)
    exterior = exterior_pixels(raw, 0.0, stage1.roi3d)
    assert exterior[0].size > 0
    monkeypatch.setattr(frame_module, "exterior_pixels", lambda *a: pytest.fail("ran the 3D test again"))
    kept = cabled_frame(refined, selection, raw, 0.0, stage1, grid, probe(), exterior=exterior)
    pixel = kept.z_mouse_mm / stage1.intrinsics.fx
    assert kept.area_mm2 == pytest.approx(math.pi * rear.half_length * rear.half_width * pixel ** 2, rel=0.08)


def _same_frame(new, old):
    assert new.found == old.found
    if not new.found:
        return
    for name in ("centroid_px", "centroid_mm", "z_mouse_mm", "axis_rad", "length_mm", "width_mm", "elongation",
                 "area_mm2", "body_px", "cable_px", "cable_fraction", "max_height_mm", "height_p90_mm",
                 "exterior_touch", "origin"):
        assert getattr(new, name) == getattr(old, name), name
    for name in ("heights", "prior_heights", "flags", "grid_mask", "cable_mask", "height_prior_mm"):
        np.testing.assert_array_equal(getattr(new, name), getattr(old, name), err_msg=name)


SCENES = {
    "cable": dict(animal=ANIMAL),
    "no cable": dict(animal=ANIMAL, cable=False),
    "a hole": dict(animal=ANIMAL, cable=False, hole=True),
    "cable and a hole": dict(animal=Animal(CX - 30.0, CY + 15.0, angle=-1.1, half_length=28.0, half_width=11.0),
                             hole=True),
    "turned": dict(animal=Animal(CX + 5.0, CY + 25.0, angle=2.6, half_length=24.0, half_width=13.0, height=35.0)),
    "rearing at the wall": dict(animal=SCENE.rearing_animal(), cable=False),
    "drifted": dict(animal=ANIMAL, drift=18.0),
}


def _spec_scene(grid, stage1, name):
    spec = SCENES[name]
    animal = spec["animal"]
    raw, refined, selection = _scene(grid, animal, cable=spec.get("cable", True))
    if spec.get("hole"):
        raw = _hole(raw, animal)
    drift = spec.get("drift", 0.0)
    if drift:
        raw = (raw.astype(np.int32) + np.where(raw > 0, int(drift), 0)).astype(np.uint16)
    return raw, refined, selection, drift, exterior_pixels(raw, drift, stage1.roi3d)


@pytest.mark.parametrize("name", list(SCENES))
def test_the_crop_is_its_straightforward_form_to_the_bit(stage1, grid, name):
    raw, refined, selection, drift, exterior = _spec_scene(grid, stage1, name)
    for p in (probe(), probe(pixel_size_mm=1.6, length_mm=75.0)):
        new = cabled_frame(refined, selection, raw, drift, stage1, grid, p, exterior=exterior)
        old = cabled_frame_wide(refined, selection, raw, drift, stage1, grid, p, exterior=exterior, bounds="tight")
        assert new.found
        _same_frame(new, old)


@pytest.mark.parametrize("name", list(SCENES))
def test_the_tight_patch_gives_the_wide_patchs_crop_up_to_the_matrix_rounding(stage1, grid, name):
    raw, refined, selection, drift, exterior = _spec_scene(grid, stage1, name)
    for p in (probe(), probe(pixel_size_mm=1.6, length_mm=75.0)):
        new = cabled_frame(refined, selection, raw, drift, stage1, grid, p, exterior=exterior)
        old = cabled_frame_wide(refined, selection, raw, drift, stage1, grid, p, exterior=exterior, bounds="wide")
        assert new.centroid_px == old.centroid_px and new.z_mouse_mm == old.z_mouse_mm
        assert new.axis_rad == old.axis_rad and new.length_mm == old.length_mm
        assert int(np.count_nonzero(new.flags != old.flags)) <= 3
        assert abs(new.body_px - old.body_px) <= 2 and abs(new.cable_px - old.cable_px) <= 2
        same = new.flags == old.flags
        assert float(np.abs(new.heights - old.heights)[same].max()) < 0.05
        assert float(np.abs(new.prior_heights - old.prior_heights)[same].max()) < 0.05


# -- the masks ------------------------------------------------------------------------------------------------------


def test_the_flags_pack_and_unpack():
    rng = np.random.default_rng(1)
    masks = [rng.random((6, 6)) > 0.5 for _ in range(4)]
    flags = (masks[0] * FLAG_BODY | masks[1] * FLAG_CABLE | masks[2] * FLAG_SEED | masks[3] * FLAG_EXTERIOR)
    for got, want in zip(decode_flags(flags.astype(np.uint8)), masks):
        np.testing.assert_array_equal(got, want)


def test_cable_specks_are_dropped_and_a_cable_touching_the_body_is_seen():
    body = np.zeros((40, 40), bool)
    body[10:30, 10:30] = True
    cable = np.zeros((40, 40), bool)
    cable[2:4, 2:4] = True
    np.testing.assert_array_equal(keep_components(cable), np.zeros_like(cable))
    assert not exterior_touch(cable, body).any()
    cable[31:40, 20] = True
    assert keep_components(cable).sum() == 9
    touch = exterior_touch(cable, body)
    assert touch.any() and not np.any(touch & ~body)
    far = np.zeros((40, 40), bool)
    far[34:40, 35] = True
    assert not exterior_touch(far, body).any()
