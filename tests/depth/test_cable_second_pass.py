"""The cabled second pass cleans striations on the smoothed crops and writes a mask that agrees with the frame.

``run.second_pass`` warps each repaired slab to the smoothed pose first and cleans the warped frames
after (``cable.striation``), and a stub the cleaner snips leaves the written mask as well as the frame,
so the frame, its mask, its area and its mean height all describe the same pixels. Each session here
is a run of 80-pixel crops of an oval body on 2 mm pixels with no cable, so the repair leaves the crops
as they are and only the warp and the cleaner act.

- *A stub*: a finger of body two pixels wide sticking out of the body on one frame only, the crops
  cut at the smoothed pose so that the warp leaves them as they are.
- *A snout*: a narrow protrusion four pixels wide at the front of the body on every frame, the animal
  still, and each crop cut at an axis that jitters by up to 0.25 rad from frame to frame while the
  smoothed heading holds still. On the crops as cut the snout sits somewhere else in each frame, and
  the cleaner would trim it as a stub; on the warped crops it lines up, and stays.
"""

from __future__ import annotations

import numpy as np

from cable_scenes import crop_flags, ego_session, frame_stats, probe
from moseq2_extract.depth import run as depth_run
from moseq2_extract.depth.cable.striation import clean_striation, kernels
from moseq2_extract.depth.loop import Columns
from moseq2_extract.depth.output import MemoryCache

SIZE = 80
PIXEL_MM = 2.0


def _second_pass(heights, body, crop_angle):
    """``(frames, masks, written)`` from the cabled second pass over crops cut at ``crop_angle``, the smoothed
    heading 0 and the smoothed centroid where the crops were cut."""
    n = len(heights)
    flags = crop_flags(body)
    cache = MemoryCache(SIZE, cabled=True)
    for t in range(n):
        cache.append(heights[t], flags[t], np.zeros((SIZE, SIZE), np.float32))
    cache.close_writing()
    stats = frame_stats(heights, flags)
    columns = Columns(n)
    columns.found[:] = True
    columns.body_px[:] = stats.body_px
    columns.cable_px[:] = stats.cable_px
    columns.max_height_mm[:] = stats.max_height_mm
    columns.exterior_touch[:] = stats.exterior_touch
    columns.x_mm[:] = 0.0
    columns.y_mm[:] = 0.0
    columns.axis[:] = crop_angle
    path = depth_run.Trajectory(flips=np.zeros(n, bool), crop_angle=np.asarray(crop_angle, np.float64),
                                heading=np.zeros(n), confidence=np.ones(n, np.float32), x_mm=np.zeros(n),
                                y_mm=np.zeros(n))
    frames = np.zeros((n, SIZE, SIZE), np.uint8)
    masks = np.zeros((n, SIZE, SIZE), bool)

    def write(start, f, m):
        frames[start:start + len(f)] = f
        masks[start:start + len(f)] = m

    written = depth_run.second_pass(cache, columns, path, probe(pixel_size_mm=PIXEL_MM), write, tethered=True)
    return frames, masks, written


def test_a_stub_the_cleaner_snips_leaves_the_written_mask_area_and_height():
    _, heights, body, _ = ego_session(40, cable_fraction=0.0)
    t = 20
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    finger = (yy >= 39) & (yy <= 40) & (xx >= 50) & (xx <= 68) & ~body[t]
    animal = body[t].copy()
    body[t] |= finger
    heights[t][finger] = 20.0
    stored = heights.astype(np.float16).astype(np.float32)

    frames, masks, written = _second_pass(heights, body, np.zeros(40))

    kept = masks[t]
    tip = finger & (xx >= 59)
    assert not kept[tip].any() and not frames[t][tip].any(), "the stub left the frame and its mask"
    assert np.array_equal(kept & animal, animal) and not np.any(kept & ~(animal | finger))
    assert written.area_mm2[t] == np.float32(np.count_nonzero(kept) * PIXEL_MM ** 2)
    assert written.height_mm[t] == np.float32(stored[t][kept].mean())
    with_stub = float(stored[t][kept | finger].mean())
    assert with_stub < float(written.height_mm[t]) - 0.3, "the stub would have pulled the mean height down"
    others = [s for s in range(40) if s != t]
    np.testing.assert_array_equal(masks[others], body[others])


def _snout_session(n, jitter):
    """``(heights, body, snout)``: crops of a still body with a snout, cut at the angles ``jitter`` (module
    docstring), and the snout's core in the smoothed crop."""
    c = (SIZE - 1) * 0.5
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    heights = np.zeros((n, SIZE, SIZE), np.float32)
    body = np.zeros((n, SIZE, SIZE), bool)
    for t, a in enumerate(jitter):
        px = np.cos(a) * (xx - c) - np.sin(a) * (yy - c)
        py = np.sin(a) * (xx - c) + np.cos(a) * (yy - c)
        r2 = (px / 16.0) ** 2 + (py / 9.0) ** 2
        oval = r2 <= 1.0
        snout = (np.abs(py) <= 1.6) & (px >= 15.0) & (px <= 24.0) & ~oval
        heights[t] = np.where(oval, 6.0 + 30.0 * np.sqrt(np.maximum(0.0, 1.0 - r2)), np.where(snout, 15.0, 0.0))
        body[t] = oval | snout
    core = (np.abs(yy - c) <= 0.5) & (xx - c >= 17.0) & (xx - c <= 22.0)
    return heights, body, core


def test_a_narrow_snout_survives_the_cleaner_after_the_smoothing_warp():
    n = 30
    jitter = np.random.default_rng(4).uniform(-0.25, 0.25, n)
    heights, body, core = _snout_session(n, jitter)

    _, cut_stubs = clean_striation(heights, body, kernels(PIXEL_MM, 28.0))[1:]
    trimmed = [t for t in range(n) if cut_stubs[t].any()]
    assert len(trimmed) >= n // 2, "on the crops as cut, the jittering snout reads as a stub"

    frames, masks, written = _second_pass(heights, body, jitter)
    for t in range(n):
        assert masks[t][core].all(), f"frame {t} lost its snout"
        assert np.all(frames[t][core] > 0)
    assert np.all(written.area_mm2 > 0.0)
