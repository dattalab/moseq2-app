"""The cable refiner cuts the right window from the right frames, and its batching never changes a result.

The cable model stands in as ``cable_scenes.StubSession``, whose output for a window depends on that
window alone, so these tests see the window the model is given and where each output lands. The real
model's batching is checked against the research code in ``test_cable_research_parity``. The model
file is never downloaded here: the session factory is replaced wherever the refiner would call it.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from moseq2_common.errors import ExpectedError
from scipy.ndimage import binary_dilation

from cable_scenes import StubSession, probe
from depth_scenes import Scene, intrinsics
from moseq2_extract.depth import model_contract as mc
from moseq2_extract.depth import models
from moseq2_extract.depth.cable.refiner import (BATCH_SIZE, WINDOW, CableGrid, CableRefiner, CableTrackScaleError,
                                                GridFrame, cable_grid, cut, pack_window, require_mouse_scale,
                                                window_indices, window_origin)
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.stage1 import build_stage1

SCENE = Scene()
G = mc.GRID_SIZE


@pytest.fixture(scope="module")
def stage1():
    return build_stage1(SCENE.samples(n=60), intrinsics(), "the synthetic recording")


@pytest.fixture(scope="module")
def grid(stage1):
    return build_arena_grid(stage1.arena, stage1.intrinsics)


def _frames(n, centres=None):
    """``n`` grid frames: frame ``i``'s height channel is ``0.01 * i`` everywhere plus a ramp, valid on
    the left half of the grid; its centre walks across the grid, or is ``centres[i]``."""
    ramp = np.linspace(0.0, 0.5, G, dtype=np.float32)[None, :] * np.ones((G, 1), dtype=np.float32)
    valid = np.zeros((G, G), dtype=np.float32)
    valid[:, :G // 2] = 1.0
    out = {}
    for i in range(n):
        centre = centres[i] if centres is not None else (60.0 + 7.0 * i, 128.0 + 3.0 * i)
        out[i] = GridFrame.from_channels(i, 0.01 * i + ramp, valid, centre)
    return out


def _grids(grid):
    return CableGrid(grid=grid, allow=np.ones((G, G), bool), static=np.zeros((G, G), bool))


# -- the window -----------------------------------------------------------------------------------------------------


def test_the_window_is_centred_on_the_rounded_centre():
    assert window_origin((100.4, 50.6)) == (36, -13)
    assert window_origin((64.0, 64.0)) == (0, 0)
    assert window_origin((-3.2, 300.7)) == (-67, 237)


def test_the_five_frames_are_six_and_three_either_side_clamped_to_the_recording():
    assert window_indices(50, 99) == (44, 47, 50, 53, 56)
    assert window_indices(0, 99) == (0, 0, 0, 3, 6)
    assert window_indices(4, 99) == (0, 1, 4, 7, 10)
    assert window_indices(97, 99) == (91, 94, 97, 99, 99)
    assert window_indices(0, 0) == (0, 0, 0, 0, 0)


def test_a_window_past_the_grid_edge_is_filled_where_it_leaves_the_grid():
    array = np.arange(G * G, dtype=np.float32).reshape(G, G)
    window = cut(array, (-10, 200), -1.0)
    assert window.shape == (WINDOW, WINDOW)
    np.testing.assert_array_equal(window[:56, 10:], array[200:, :118])
    assert np.all(window[56:, :] == -1.0) and np.all(window[:, :10] == -1.0)
    np.testing.assert_array_equal(cut(array, (5, 7), 0.0), array[7:7 + WINDOW, 5:5 + WINDOW])
    assert np.all(cut(array, (300, 0), 9.0) == 9.0)


def test_the_eleven_channels_are_heights_then_validity_then_the_wall(grid):
    frames = _frames(5)
    origin = (-20, 150)
    x = pack_window([frames[i] for i in range(5)], grid.wall_channel, origin)
    assert x.shape == (11, WINDOW, WINDOW) and x.dtype == np.float32
    on = (slice(0, 106), slice(20, WINDOW))
    for k in range(5):
        np.testing.assert_array_equal(x[k][on], frames[k].height[150:, :108].astype(np.float32))
        np.testing.assert_array_equal(x[5 + k][on], frames[k].valid[150:, :108].astype(np.float32))
    np.testing.assert_array_equal(x[10][on], grid.wall_channel[150:, :108])
    assert np.all(x[:10, 106:, :] == 0.0) and np.all(x[:10, :, :20] == 0.0)
    assert np.all(x[10, 106:, :] == mc.CABLE_WALL_PAD) and np.all(x[10, :, :20] == mc.CABLE_WALL_PAD)


def test_the_height_channel_is_kept_as_float16_as_the_model_was_trained_on():
    height = np.full((G, G), 0.8123, np.float32)
    frame = GridFrame.from_channels(0, height, np.ones((G, G)), (128.0, 128.0))
    assert frame.height.dtype == np.float16 and frame.valid.dtype == bool
    assert float(frame.height[0, 0]) == float(np.float16(0.8123))


# -- the refiner ----------------------------------------------------------------------------------------------------


def test_each_output_lands_where_the_contract_says(grid):
    frames = _frames(20)
    refiner = CableRefiner(_grids(grid), session=StubSession())
    results = refiner.refine(list(range(20)), frames, last=19)
    assert [r.index for r in results] == list(range(20))
    for r in results:
        t = r.index
        assert r.origin == window_origin(frames[t].centre)
        own = cut(frames[t].height, r.origin, np.float16(0)).astype(np.float32)
        np.testing.assert_array_equal(r.height_mm, own * np.float32(50.0))
        np.testing.assert_array_equal(r.valid, cut(frames[t].valid, r.origin, False))
        np.testing.assert_allclose(r.body_logits, 8.0 * own - 1.0, rtol=1e-6)
        wall = cut(grid.wall_channel, r.origin, np.float32(mc.CABLE_WALL_PAD))
        np.testing.assert_array_equal(r.cable, 4.0 * wall >= math.log(0.45 / 0.55))
        five = np.stack([cut(frames[i].height, r.origin, np.float16(0)).astype(np.float32)
                         for i in window_indices(t, 19)])
        np.testing.assert_allclose(r.height_prior_mm, np.maximum(five.mean(axis=0), 0.0) * 50.0, rtol=1e-6)
        assert r.height_prior_mm.dtype == np.float32


def test_the_cable_is_where_its_probability_reaches_the_threshold():
    """Cable where the logit reaches ``log(0.45 / 0.55)``: the probability's threshold, read on the logit."""
    y1 = np.linspace(-0.5, 0.1, 4001, dtype=np.float32)
    on_logit = y1 >= math.log(mc.CABLE_PROBABILITY / (1.0 - mc.CABLE_PROBABILITY))
    on_probability = 1.0 / (1.0 + np.exp(-y1)) >= mc.CABLE_PROBABILITY
    assert on_logit.sum() > 0 and (~on_logit).sum() > 0
    assert int(np.count_nonzero(on_logit != on_probability)) <= 1


def test_the_height_prior_is_computed_once_and_only_when_read(grid):
    refined = CableRefiner(_grids(grid), session=StubSession()).refine([3], _frames(10), last=9)[0]
    assert "height_prior_mm" not in vars(refined)
    first = refined.height_prior_mm
    assert refined.height_prior_mm is first


def test_running_a_batch_again_after_repacking_some_slots_leaves_the_others_as_they_were(grid):
    frames = _frames(20)
    refiner = CableRefiner(_grids(grid), session=StubSession())
    origins = [refiner.pack(b, t, frames[t].centre, frames, 19) for b, t in enumerate(range(8))]
    refiner.run(8)
    before = [refiner.output(b, t, origins[b]) for b, t in enumerate(range(8))]
    moved = (frames[5].centre[0] + 20.0, frames[5].centre[1] - 9.0)
    origins[5] = refiner.pack(5, 5, moved, frames, 19)
    refiner.run(8)
    after = [refiner.output(b, t, origins[b]) for b, t in enumerate(range(8))]
    for b in range(8):
        same = b != 5
        for name in ("body_logits", "cable", "prior_logits", "height_mm", "valid"):
            assert np.array_equal(getattr(before[b], name), getattr(after[b], name)) == same, (b, name)
    assert after[5].origin == window_origin(moved)


def test_the_model_sees_every_batch_padded_to_eight_with_zero_windows(grid):
    frames = _frames(20)
    session = StubSession(keep_inputs=True)
    refiner = CableRefiner(_grids(grid), session=session)
    refiner.refine(list(range(8)), frames, last=19)
    refiner.refine([8, 9, 10], frames, last=19)
    assert session.batches == [BATCH_SIZE, BATCH_SIZE]
    assert np.any(session.inputs[0][7] != 0.0)
    assert np.all(session.inputs[1][3:] == 0.0)


def test_a_frame_gets_the_same_output_however_the_frames_are_grouped(grid):
    frames = _frames(20)
    whole = CableRefiner(_grids(grid), session=StubSession()).refine(list(range(20)), frames, last=19)
    single = [CableRefiner(_grids(grid), session=StubSession()).refine([t], frames, last=19)[0] for t in range(20)]
    refiner = CableRefiner(_grids(grid), session=StubSession())
    threes = [r for s in range(0, 20, 3) for r in refiner.refine(list(range(s, min(s + 3, 20))), frames, last=19)]
    for a, b, c in zip(whole, single, threes):
        for name in ("body_logits", "cable", "height_prior_mm", "height_mm", "valid"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
            np.testing.assert_array_equal(getattr(a, name), getattr(c, name))


def test_the_cable_model_is_fetched_through_the_session_factory_on_the_refiners_threads(grid, monkeypatch):
    calls = []

    def factory(key, threads, **kwargs):
        calls.append((key, threads))
        return StubSession()

    monkeypatch.setattr(models, "session", factory)
    monkeypatch.setattr(models, "_download", lambda *a: pytest.fail("reached the network"))
    CableRefiner(_grids(grid), threads=3)
    assert calls == [("cable_refiner", 3)]


def test_a_refiner_given_a_session_never_loads_the_model(grid, monkeypatch):
    monkeypatch.setattr(models, "session", lambda *a, **k: pytest.fail("loaded the cable model"))
    CableRefiner(_grids(grid), session=StubSession()).refine([0], _frames(1), last=0)


# -- the recording's grids ------------------------------------------------------------------------------------------


def test_an_animal_may_be_anywhere_on_the_arena_and_one_pixel_past_it(stage1, grid):
    grids = cable_grid(stage1, grid)
    arena = cv2.warpAffine(stage1.arena.mask.astype(np.uint8), grid.raw_to_grid, (G, G),
                           flags=cv2.INTER_NEAREST) > 0
    assert np.all(grids.allow[arena])
    extra = grids.allow & ~arena
    assert extra.sum() > 0
    np.testing.assert_array_equal(extra, binary_dilation(arena, np.ones((3, 3), bool)) & ~arena)


def test_the_block_on_the_floor_is_static_on_the_grid(stage1, grid):
    grids = cable_grid(stage1, grid)
    bx, by, br, _ = SCENE.block
    u, v = grid.raw_to_grid @ np.array([bx, by, 1.0])
    near = np.zeros((G, G), bool)
    rr, cc = np.mgrid[0:G, 0:G]
    near[np.hypot(cc - u, rr - v) < br * 1.5] = True
    assert grids.static[int(round(v)), int(round(u))]
    assert grids.static.sum() > 0 and not np.any(grids.static & ~near)


# -- rat scale ------------------------------------------------------------------------------------------------------


def test_a_mouse_recording_passes():
    require_mouse_scale(probe(), "/data/mice/session_1/depth.avi")


def test_a_rat_on_the_cabled_track_is_refused_with_what_to_do():
    rat = probe(grid_scale=mc.GRID_SCALE_RAT, area_mm2=9123.4, length_mm=150.0)
    with pytest.raises(CableTrackScaleError) as caught:
        require_mouse_scale(rat, "/data/rats/session_4/depth.avi")
    error = caught.value
    assert isinstance(error, ExpectedError)
    assert error.title == "The cable repair is for mice only"
    assert error.message.startswith("/data/rats/session_4/depth.avi holds a rat-sized animal (median area 9,123 mm²")
    assert "cable or an implant" in error.message
    assert error.fix.startswith("in Setup, set Animals to No cable and press Extract again.")
    assert error.command_line_fix.startswith("run `moseq2 setup --no-cable` in the project folder, then "
                                             "`moseq2 extract` again")
    assert "standalone" not in error.command_line_fix


def test_a_rat_extracted_outside_a_project_is_refused_naming_the_flag():
    rat = probe(grid_scale=mc.GRID_SCALE_RAT, area_mm2=9123.4, length_mm=150.0)
    with pytest.raises(CableTrackScaleError) as caught:
        require_mouse_scale(rat, "/data/rats/session_4/depth.avi", in_project=False)
    error = caught.value
    assert error.title == "The cable repair is for mice only"
    assert "`--cable` (or `tethered: true` in the `--config-file`) says it wears a cable" in error.message
    assert "Animals" not in error.message and "Setup" not in error.fix
    assert error.fix == error.command_line_fix
    assert error.fix.startswith("extract it again with `moseq2 standalone extract --no-cable`.")
