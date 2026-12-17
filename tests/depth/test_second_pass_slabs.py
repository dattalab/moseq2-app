"""The second pass writes the same recording whatever its slab size: the slabs and their halos leave no trace.

``run.second_pass`` works through the pass-one cache slab by slab: ``run.SLAB_FRAMES`` frames at a time on
the untethered track, ``cable.repair.SLAB_FRAMES`` on the cabled one, where each slab is repaired with
``cable.repair.SLAB_HALO`` frames read on each side and its warped frames are cleaned of striations with
``cable.striation.HALO`` frames carried over from the slab before. Each session here goes through the second
pass twice, once with a small slab on a length that leaves a short last slab, and once with one slab covering
every frame, and everything the pass writes and measures must agree to the bit: the uint8 frames, their
masks, and each frame's area, mean height and share of the body rebuilt.

The cabled sessions are ``cable_scenes.ego_session`` (an oval body breathing over time, a strip of cable at
145 mm sweeping across it in the last 45% of the frames) with what the second pass has to clean up added:
a one-pixel ridge 12 mm high on every ninth frame and a thin finger of body on every eleventh, each in one
frame only, so the striation cleaner both blends and trims stubs; a few frames without an animal, which
break the repair's temporal coupling; and crops turned half a turn where the heading flipped. The long
session holds enough clean frames for the repair's posture families, so the mixture is exercised too.
"""

from __future__ import annotations

import numpy as np
import pytest

from cable_scenes import crop_flags, ego_session, frame_stats, probe
from moseq2_extract.depth import run as depth_run
from moseq2_extract.depth.cable import repair, striation
from moseq2_extract.depth.loop import Columns
from moseq2_extract.depth.output import MemoryCache

SIZE = 80
LOST = (17, 18, 61)


def _session(n: int, *, cabled: bool):
    """``(cache, columns, path)`` for ``n`` frames (module docstring)."""
    truth, heights, body, cable = ego_session(n, cable_fraction=0.45 if cabled else 0.0)
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    for t in range(3, n, 9):
        ridge = body[t] & ~cable[t] & (xx == 30 + t % 7)
        heights[t][ridge] += 12.0
    for t in range(5, n, 11):
        finger = (yy >= 39) & (yy <= 40) & (xx >= 50) & (xx <= 66) & ~body[t]
        body[t] |= finger
        heights[t][finger] = 20.0
    found = np.ones(n, dtype=bool)
    found[[i for i in LOST if i < n]] = False
    heights[~found] = 0.0
    body[~found] = False
    cable[~found] = False
    flags = crop_flags(body, cable=cable, seed=cable)
    prior = np.where(cable, truth + rng.normal(0.0, 2.0, truth.shape), 0.0).astype(np.float32)

    cache = MemoryCache(SIZE, cabled=cabled)
    for t in range(n):
        if not found[t]:
            cache.append(None, None, None)
        elif cabled:
            cache.append(heights[t], flags[t], prior[t])
        else:
            cache.append(heights[t], body[t].astype(np.uint8))
    cache.close_writing()

    stats = frame_stats(heights, flags, found)
    columns = Columns(n)
    columns.found[:] = found
    columns.body_px[:] = stats.body_px
    columns.cable_px[:] = stats.cable_px
    columns.max_height_mm[:] = stats.max_height_mm
    columns.exterior_touch[:] = stats.exterior_touch
    t = np.arange(n, dtype=np.float64)
    columns.x_mm[:] = np.where(found, 100.0 + 30.0 * np.sin(t / 20.0), np.nan)
    columns.y_mm[:] = np.where(found, -40.0 + 25.0 * np.cos(t / 17.0), np.nan)
    columns.axis[:] = np.where(found, 0.4 * np.sin(t / 13.0), np.nan)
    flips = found & (rng.random(n) < 0.25)
    crop_angle = np.where(found, columns.axis + np.where(flips, np.pi, 0.0), np.nan)
    path = depth_run.Trajectory(flips=flips, crop_angle=crop_angle,
                                heading=np.where(found, crop_angle + 0.05 * np.sin(t / 5.0), np.nan),
                                confidence=np.ones(n, np.float32),
                                x_mm=columns.x_mm + 0.6 * np.cos(t / 7.0), y_mm=columns.y_mm - 0.4 * np.sin(t / 9.0))
    return cache, columns, path


def _second_pass(session, slab: int, monkeypatch, *, cabled: bool):
    """The second pass over ``session`` with ``slab`` frames a slab: ``(frames, masks, written)``."""
    cache, columns, path = session
    n = columns.n
    monkeypatch.setattr(repair if cabled else depth_run, "SLAB_FRAMES", slab)
    frames = np.zeros((n, SIZE, SIZE), np.uint8)
    masks = np.zeros((n, SIZE, SIZE), bool)
    stretches = []

    def write(start, f, m):
        stretches.append((start, len(f)))
        frames[start:start + len(f)] = f
        masks[start:start + len(f)] = m

    written = depth_run.second_pass(cache, columns, path, probe(), write, tethered=cabled)
    starts = [0] + [start + length for start, length in stretches[:-1]]
    assert [start for start, _ in stretches] == starts, "each stretch is written once, in order"
    assert sum(length for _, length in stretches) == n
    return frames, masks, written


@pytest.fixture
def spies(monkeypatch):
    """What the cabled second pass did: the repair model it fitted, and the pixels the cleaner blended and
    trimmed."""
    seen = {"models": [], "detected": 0, "stubs": 0}
    fit, clean = repair.fit_repair_model, striation.clean_striation_slab

    def fit_and_keep(*args, **kwargs):
        model = fit(*args, **kwargs)
        seen["models"].append(model)
        return model

    def clean_and_count(*args, **kwargs):
        cleaned, detected, stubs = clean(*args, **kwargs)
        seen["detected"] += int(detected.sum())
        seen["stubs"] += int(stubs.sum())
        return cleaned, detected, stubs

    monkeypatch.setattr(repair, "fit_repair_model", fit_and_keep)
    monkeypatch.setattr(striation, "clean_striation_slab", clean_and_count)
    return seen


def _assert_same(got, whole):
    frames, masks, written = got
    frames_whole, masks_whole, written_whole = whole
    np.testing.assert_array_equal(masks, masks_whole)
    np.testing.assert_array_equal(frames, frames_whole)
    for name in ("area_mm2", "height_mm", "cable_cleaned"):
        np.testing.assert_array_equal(getattr(written, name), getattr(written_whole, name), err_msg=name)


@pytest.mark.parametrize("n, slab", [(95, 2), (95, 7), (95, 30), (453, 50)],
                         ids=["slabs-of-2", "slabs-of-7", "slabs-of-30", "posture-families-slabs-of-50"])
def test_the_cabled_second_pass_writes_the_same_frames_whatever_the_slab_size(n, slab, monkeypatch, spies):
    assert n % slab, "the last slab is a short one"
    session = _session(n, cabled=True)

    whole = _second_pass(session, n, monkeypatch, cabled=True)
    stubs_whole = spies["stubs"]
    got = _second_pass(session, slab, monkeypatch, cabled=True)

    model = spies["models"][0]
    assert model.enabled and model.used_mixture == (n > 300)
    assert whole[2].cable_cleaned.max() > 0.05, "the repair rebuilt the body under the cable"
    assert spies["detected"] > 0 and stubs_whole > 0, "the cleaner blended ridges and trimmed stubs"
    _assert_same(got, whole)


def test_the_untethered_second_pass_writes_the_same_frames_whatever_the_slab_size(monkeypatch):
    session = _session(95, cabled=False)

    whole = _second_pass(session, 95, monkeypatch, cabled=False)
    got = _second_pass(session, 7, monkeypatch, cabled=False)

    assert whole[1].any(axis=(1, 2)).sum() == 95 - len(LOST)
    _assert_same(got, whole)


@pytest.mark.parametrize("cabled", [True, False], ids=["cabled", "untethered"])
def test_the_second_pass_is_timed_from_its_first_slab(cabled, monkeypatch):
    """The bar's clock starts (``moseq2_common.report.start_clock``) after the cable repair model is fitted and
    before the first slab's frames are counted, so the fit's time is not counted as frames' time."""
    cache, columns, path = _session(95, cabled=cabled)
    events = []
    fit = repair.fit_repair_model

    def fit_and_note(*args, **kwargs):
        events.append("fit")
        return fit(*args, **kwargs)

    class Bar:
        def start_clock(self):
            events.append("clock")

        def advance(self, n=1):
            events.append("advance")

    monkeypatch.setattr(repair, "fit_repair_model", fit_and_note)
    depth_run.second_pass(cache, columns, path, probe(), lambda *a: None, tethered=cabled, bar=Bar())

    assert events[:2] == (["fit", "clock"] if cabled else ["clock", "advance"])
    assert events.count("clock") == 1 and "advance" in events
