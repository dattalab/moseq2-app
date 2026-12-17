"""The cable tracker looks where the animal is: the coarse locator on a heartbeat, local packing between, and a
retry when the animal darts out of the window.

The recording is ``depth_scenes.Scene`` with one animal whose path each test sets. The segmenter and the cable
model stand in: ``StubSegmenter`` and ``cable_scenes.StubSession`` both call a pixel body where its height channel
says the pixel stands more than about 6 mm up, so the animal is exactly where the frame draws it and every
decision the tracker makes can be read off the path. Each test pushes frames one at a time, as the streaming pass
does, and reads what comes back.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from cable_scenes import StubSession, probe
from depth_scenes import CX, CY, Animal, Scene, intrinsics
from moseq2_extract.depth import model_contract as mc
from moseq2_extract.depth.cable import track as track_module
from moseq2_extract.depth.cable.refiner import CableRefiner, cable_grid
from moseq2_extract.depth.cable.track import HEARTBEAT_FRAMES, LOCAL_PAD, CableTracker
from moseq2_extract.depth.heading.flip import FlipNetwork
from moseq2_extract.depth.loop import CabledTrack, Columns, FlipBatch, Pass1, Writer
from moseq2_extract.depth.roi3d import exterior_pixels
from moseq2_extract.depth.segment import grid_canvas, pack_canvas, pack_grid_region
from moseq2_extract.depth.stage1 import build_stage1

SCENE = Scene()


class StubSegmenter:
    """The segmenter's session, standing in: logit ``8 * height channel - 1``, so body above 6.25 mm. ``runs``
    counts its calls."""

    def __init__(self):
        self.runs = 0

    def get_inputs(self):
        return [SimpleNamespace(name="x", shape=["batch", 3, "h", "w"])]

    def run(self, names, feeds):
        self.runs += 1
        x = feeds["x"]
        return [(8.0 * x[:, :1] - 1.0).astype(np.float32)]


@pytest.fixture(scope="module")
def stage1():
    return build_stage1(SCENE.samples(n=60), intrinsics(), "the synthetic recording")


@pytest.fixture(scope="module")
def grids(stage1):
    return cable_grid(stage1, CabledTrack.coarse_grid(stage1))


def _tracker(stage1, grids, n):
    return CableTracker(stage1, grids, StubSegmenter(), CableRefiner(grids, session=StubSession(keep_inputs=False)),
                        n - 1)


def _frames(path, seed=0):
    """One frame per entry of ``path``: an ``Animal`` or None for an empty arena."""
    rng = np.random.default_rng(seed)
    return [SCENE.frame([] if animal is None else [animal], rng=rng) for animal in path]


def _run(tracker, frames):
    out = []
    for k, raw in enumerate(frames):
        out.extend(tracker.push(k, raw, 0.0))
    out.extend(tracker.finish())
    return out


def _on_grid(grids, x, y):
    u, v = grids.grid.raw_to_grid.astype(np.float64) @ np.array([x, y, 1.0])
    return float(u), float(v)


def _centre_px(grids, tracked):
    """The chosen blob's uniform centroid on the image."""
    ys, xs = np.nonzero(tracked.selection.mask)
    u0, v0 = tracked.refined.origin
    g = grids.grid.grid_to_raw.astype(np.float64)
    return g[0, 0] * (xs.mean() + u0) + g[0, 2], g[1, 1] * (ys.mean() + v0) + g[1, 2]


STILL = Animal(CX - 20.0, CY + 10.0, angle=0.3)


# -- the heartbeat --------------------------------------------------------------------------------------------------


def test_the_coarse_locator_runs_until_the_lock_then_every_sixty_frames(stage1, grids):
    n = 150
    tracker = _tracker(stage1, grids, n)
    out = _run(tracker, _frames([STILL] * n))
    assert [t.index for t in out] == list(range(n))
    coarse = [t.index for t in out if t.full_arena]
    # The first eight targets are reached when frame 13 arrives; until then nothing has locked the tracker.
    assert coarse == list(range(14)) + [13 + HEARTBEAT_FRAMES, 13 + 2 * HEARTBEAT_FRAMES]
    assert tracker.session.runs == len(coarse)
    assert all(t.selection.mask.sum() > 300 for t in out)
    for t in out:
        assert _centre_px(grids, t) == pytest.approx((STILL.x, STILL.y), abs=1.0)


def test_between_heartbeats_a_frame_is_packed_only_around_the_prediction(stage1, grids, monkeypatch):
    packed = []
    real = track_module.CableTracker._local

    def spy(self, index, raw, drift, centre):
        frame = real(self, index, raw, drift, centre)
        packed.append(frame)
        return frame

    monkeypatch.setattr(track_module.CableTracker, "_local", spy)
    _run(_tracker(stage1, grids, 40), _frames([STILL] * 40))
    assert packed and all(f.local for f in packed)
    u, v = _on_grid(grids, STILL.x, STILL.y)
    for f in packed:
        assert f.centre == pytest.approx((u, v), abs=1.5)
        iu, iv = int(round(f.centre[0])), int(round(f.centre[1]))
        rows, cols = np.nonzero(f.valid)
        assert cols.min() >= iu - LOCAL_PAD and cols.max() < iu + LOCAL_PAD
        assert rows.min() >= iv - LOCAL_PAD and rows.max() < iv + LOCAL_PAD
        outside = np.ones(f.valid.shape, bool)
        outside[max(0, iv - LOCAL_PAD):iv + LOCAL_PAD, max(0, iu - LOCAL_PAD):iu + LOCAL_PAD] = False
        assert not f.valid[outside].any() and not f.height[outside].any()


# -- the fast-dart retry --------------------------------------------------------------------------------------------


DART_AT = 20
FAR = Animal(CX + 34.0, CY + 10.0, angle=0.3)


@pytest.fixture(scope="module")
def dart(stage1, grids):
    """An animal still for 20 frames that darts 54 pixels in one frame, in the middle of a batch of targets, and
    stays there; with a record of every pack and every run of the cable model."""
    n = 40
    tracker = _tracker(stage1, grids, n)
    packs, runs = [], []
    real_local, real_run = tracker._local, tracker.refiner.run

    def local(index, raw, drift, centre):
        packs.append((index, centre))
        return real_local(index, raw, drift, centre)

    def run(k):
        runs.append(k)
        real_run(k)

    tracker._local, tracker.refiner.run = local, run
    out = _run(tracker, _frames([STILL] * DART_AT + [FAR] * (n - DART_AT)))
    return SimpleNamespace(tracker=tracker, out=out, packs=packs, runs=runs, n=n)


def test_the_retry_fires_when_the_animal_darts_to_the_window_edge(dart, grids):
    jump = dart.out[DART_AT]
    assert jump.full_arena, "the coarse locator ran on the frame the animal darted on"
    assert not any(t.full_arena for t in dart.out[14:DART_AT]) and not dart.out[DART_AT + 1].full_arena
    assert _centre_px(grids, jump) == pytest.approx((FAR.x, FAR.y), abs=1.0)
    mask = jump.selection.mask
    edge = track_module.RETRY_EDGE_PX
    assert not (mask[:, :edge].any() or mask[:, -edge:].any() or mask[:edge].any() or mask[-edge:].any())


def test_without_the_retry_the_dart_would_have_been_cut_at_the_window_edge(stage1, grids, monkeypatch):
    monkeypatch.setattr(track_module.CableTracker, "_at_edge", lambda self, mask, origin: False)
    out = _run(_tracker(stage1, grids, 30), _frames([STILL] * DART_AT + [FAR] * 10))
    cut = out[DART_AT].selection.mask
    assert not out[DART_AT].full_arena
    assert cut[:, -track_module.RETRY_EDGE_PX:].any()


def test_after_the_retry_the_rest_of_the_batch_is_packed_again_around_the_new_centre(dart, grids):
    u, v = _on_grid(grids, FAR.x, FAR.y)
    # Targets 16 to 23 share a batch; the dart is its fifth. One run for the batch, one after the retry.
    assert dart.runs[2:4] == [8, 8]
    for t in dart.out[DART_AT:DART_AT + 4]:
        centre = (t.refined.origin[0] + 64, t.refined.origin[1] + 64)
        assert centre == pytest.approx((u, v), abs=2.0), t.index
        assert _centre_px(grids, t) == pytest.approx((FAR.x, FAR.y), abs=1.0)


def test_stale_neighbours_are_packed_again_around_the_window(dart, grids):
    u, v = _on_grid(grids, FAR.x, FAR.y)
    near = {index for index, centre in dart.packs if math.hypot(centre[0] - u, centre[1] - v) < 3.0}
    # Targets 20 to 23 read frames 14 to 29, all packed around the old position before the batch ran.
    assert set(range(14, 30)) - {DART_AT} <= near
    # The targets before the dart keep the result of the batch's first run: the animal where it was.
    for t in dart.out[16:DART_AT]:
        assert _centre_px(grids, t) == pytest.approx((STILL.x, STILL.y), abs=1.0)


def test_a_locally_packed_frame_that_loses_the_animal_retries_on_the_whole_arena(stage1, grids):
    n = 60
    gone = list(range(30, 44))
    path = [None if k in gone else STILL for k in range(n)]
    out = _run(_tracker(stage1, grids, n), _frames(path))
    assert [t.index for t in out] == list(range(n))
    for t in out:
        assert (t.selection.mask.sum() == 0) == (t.index in gone), t.index
    assert out[30].full_arena, "the first empty frame was packed locally and retried"
    assert all(t.full_arena for t in out[30:44])
    assert out[44].full_arena and _centre_px(grids, out[44]) == pytest.approx((STILL.x, STILL.y), abs=1.0)


# -- frames in, frames out ------------------------------------------------------------------------------------------


class _Cache:
    def __init__(self):
        self.items = []

    def append(self, crop, mask, prior):
        self.items.append((crop, mask, prior))


class _FlipSession:
    def get_inputs(self):
        return [SimpleNamespace(name="x", shape=["batch", 5, 48, 48])]

    def run(self, names, feeds):
        return [np.zeros((len(feeds["x"]), 1), np.float32)]


@pytest.mark.parametrize("n", [37, 5])
def test_every_frame_is_handed_back_once_in_order_with_empty_frames_in_place(stage1, grids, n):
    path = [None if k % 7 in (2, 3) or k >= n - 3 else STILL for k in range(n)]
    columns = Columns(n)
    cache = _Cache()
    out = Pass1(columns, cache, Writer())
    flips = FlipBatch(FlipNetwork(1, session=_FlipSession()), columns)
    cabled = CabledTrack(stage1, probe(), out, flips, StubSegmenter(), CableRefiner(grids, session=StubSession()),
                         grids, n)
    cabled.run(enumerate(_frames(path)))
    out.writer.close()
    assert out.committed == n and len(cache.items) == n
    empty = np.array([a is None for a in path])
    np.testing.assert_array_equal(columns.found, ~empty)
    assert all((crop is None) == e for (crop, _, _), e in zip(cache.items, empty))
    assert np.all(np.isnan(columns.x_px[empty])) and np.all(np.isfinite(columns.x_px[~empty]))
    assert columns.full_arena[0]


# -- the local pack -------------------------------------------------------------------------------------------------


def test_the_local_pack_is_the_whole_arena_pack_inside_its_square(stage1, grids):
    rear = SCENE.rearing_animal()
    raw = SCENE.frame([rear], rng=np.random.default_rng(3))
    canvas = grid_canvas(stage1, grids.grid)
    full_exterior = pack_canvas(raw, stage1, 0.0, canvas)
    full_h = canvas.x[0, 0].copy()
    full_v = canvas.x[0, 1] > 0.5
    cu, cv = _on_grid(grids, rear.x, rear.y)
    size = grids.grid.size
    height = np.empty((size, size), np.float16)
    valid = np.empty((size, size), bool)
    ys, xs = pack_grid_region(raw, stage1, 0.0, canvas, cu, cv, LOCAL_PAD, height, valid)
    iu, iv = int(round(cu)), int(round(cv))
    inner = (slice(max(0, iv - LOCAL_PAD + 2), iv + LOCAL_PAD - 2),
             slice(max(0, iu - LOCAL_PAD + 2), iu + LOCAL_PAD - 2))
    np.testing.assert_array_equal(valid[inner], full_v[inner])
    np.testing.assert_allclose(height[inner].astype(np.float32), full_h[inner].astype(np.float16).astype(np.float32),
                               atol=1e-3)
    assert xs.size > 0, "the rearing animal's head past the clear wall is accepted in the square"
    full = set(zip(full_exterior[0].tolist(), full_exterior[1].tolist()))
    assert set(zip(ys.tolist(), xs.tolist())) == full
    assert set(zip(*exterior_pixels(raw, 0.0, stage1.roi3d))) == full


def test_a_square_past_the_grid_edge_is_packed_where_it_is_on_the_grid(stage1, grids):
    raw = SCENE.frame([Animal(CX - 95.0, CY, angle=1.4)], rng=np.random.default_rng(4))
    canvas = grid_canvas(stage1, grids.grid)
    pack_canvas(raw, stage1, 0.0, canvas)
    full_h, full_v = canvas.x[0, 0].copy(), canvas.x[0, 1] > 0.5
    size = grids.grid.size
    assert size == mc.GRID_SIZE
    height = np.full((size, size), 7.0, np.float16)
    valid = np.ones((size, size), bool)
    pack_grid_region(raw, stage1, 0.0, canvas, 30.0, 128.0, LOCAL_PAD, height, valid)
    inside = (slice(128 - LOCAL_PAD + 2, 128 + LOCAL_PAD - 2), slice(0, 30 + LOCAL_PAD - 2))
    assert full_v[inside].sum() > 1000
    np.testing.assert_array_equal(valid[inside], full_v[inside])
    np.testing.assert_allclose(height[inside].astype(np.float32), full_h[inside].astype(np.float16).astype(np.float32),
                               atol=1e-3)
    outside = np.ones((size, size), bool)
    outside[128 - LOCAL_PAD:128 + LOCAL_PAD, :30 + LOCAL_PAD] = False
    assert not valid[outside].any() and not height[outside].any()
