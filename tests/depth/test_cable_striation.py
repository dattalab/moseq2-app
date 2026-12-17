"""The striation cleaner blends away a seam the repair left in one frame, and nothing the animal holds still.

Every session is 30 crops of an oval body with a dome of heights, the same in every frame, on 2 mm
pixels, so a frame's five-frame median is the body as it was. A seam is a one-pixel ridge or trench
across one frame; a stub is a thin finger of cable on the body's edge in one frame.

The cleaner computes each frame inside a box around its body; ``cable_previous_forms.clean_striation_slab``
computes every frame over the whole crop. A busier session checks the two agree to the bit: a body that
drifts to the crop's edges and breathes, with noise, one-frame seams and fingers, heights off the body, and
frames with no body.
"""

from __future__ import annotations

import numpy as np
import pytest

import cable_previous_forms as previous
from moseq2_extract.depth.cable.striation import (HALO, Kernels, clean_striation, clean_striation_slab, kernels,
                                                  temporal_median5)

SIZE = 80
K = kernels(2.0, 28.0)


def _session(n=30):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    r2 = ((xx - 40.0) / 20.0) ** 2 + ((yy - 40.0) / 10.0) ** 2
    body = r2 <= 1.0
    dome = np.where(body, 6.0 + 30.0 * np.sqrt(np.maximum(0.0, 1.0 - r2)), 0.0).astype(np.float32)
    return np.repeat(dome[None], n, axis=0), np.repeat(body[None], n, axis=0)


def test_the_kernels_are_lengths_in_mm():
    assert K == Kernels(erode=5, tophat=7, dilate=3, blur=5, sigma=1.0, stub=7)
    assert kernels(4.5, 63.0) == Kernels(erode=3, tophat=5, dilate=3, blur=3, sigma=2.0 / 4.5, stub=7)
    assert kernels(2.0, 60.0).stub == 11
    assert kernels(2.0, 12.0).stub == 5


def test_a_seam_in_one_frame_is_blended_into_the_frames_around_it():
    frames, masks = _session()
    clean = frames.copy()
    seam = masks[15] & (np.abs(np.arange(SIZE) - 40) == 0)[None, :]
    trench = masks[16] & (np.abs(np.arange(SIZE) - 34) == 0)[None, :]
    frames[15][seam] += 12.0
    frames[16][trench] -= 12.0
    cleaned, detected, stubs = clean_striation(frames, masks, K)
    middle = (np.abs(np.arange(SIZE) - 40) < 6)[:, None]
    for t, line in ((15, seam), (16, trench)):
        assert detected[t][line & middle].all()
        np.testing.assert_allclose(cleaned[t][line & middle], clean[t][line & middle], atol=1e-4)
        column = int(np.flatnonzero(line.any(axis=0))[0])
        near = np.zeros((SIZE, SIZE), bool)
        near[:, column - 3:column + 4] = True
        assert not np.any((cleaned[t] != frames[t]) & ~near)
        assert np.all(np.abs(cleaned[t] - clean[t])[line] <= np.abs(frames[t] - clean[t])[line])
    untouched = [t for t in range(30) if t not in (15, 16)]
    np.testing.assert_array_equal(cleaned[untouched], frames[untouched])
    assert not detected[untouched].any() and not stubs.any()


def test_a_bump_the_animal_holds_still_is_kept():
    frames, masks = _session()
    bump = (np.hypot(*np.mgrid[0:SIZE, 0:SIZE] - np.array([40, 50])[:, None, None]) <= 1.5) & masks[0]
    frames[:, bump] += 15.0
    cleaned, detected, _ = clean_striation(frames, masks, K)
    np.testing.assert_array_equal(cleaned, frames)
    assert not detected.any()


def test_a_thin_finger_on_one_frame_is_trimmed_and_a_head_turn_is_not():
    frames, masks = _session()
    finger = np.zeros((SIZE, SIZE), bool)
    finger[39:41, 60:71] = True
    head = (np.hypot(*np.mgrid[0:SIZE, 0:SIZE] - np.array([30, 24])[:, None, None]) <= 6.0) & ~masks[0]
    masks[10] |= finger
    frames[10][finger] = 20.0
    masks[11] |= head
    frames[11][head] = 25.0
    cleaned, detected, stubs = clean_striation(frames, masks, K)
    out = finger & ~masks[0]
    tip = out & (np.arange(SIZE) >= 62)[None, :]
    assert stubs[10][tip].all() and not np.any(stubs[10] & ~out)
    assert np.all(cleaned[10][stubs[10]] == 0.0) and np.all(detected[10][stubs[10]])
    assert not stubs[11].any()
    np.testing.assert_array_equal(cleaned[11], frames[11])


def test_a_finger_on_every_frame_is_part_of_the_animal():
    frames, masks = _session()
    finger = np.zeros((SIZE, SIZE), bool)
    finger[39:41, 60:71] = True
    masks[:, finger] = True
    frames[:, finger] = 20.0
    cleaned, _, stubs = clean_striation(frames, masks, K)
    assert not stubs.any()
    np.testing.assert_array_equal(cleaned, frames)


def test_a_frame_with_no_body_is_left_as_it_is():
    frames, masks = _session(10)
    masks[4] = False
    frames[4] = 0.0
    cleaned, detected, _ = clean_striation(frames, masks, K)
    assert np.all(cleaned[4] == 0.0) and not detected[4].any()


def test_cleaning_slab_by_slab_with_a_two_frame_halo_is_cleaning_the_whole():
    rng = np.random.default_rng(9)
    frames, masks = _session(41)
    frames += rng.normal(0.0, 1.0, frames.shape).astype(np.float32) * masks
    for t in rng.choice(41, 12, replace=False):
        column = int(rng.integers(28, 52))
        frames[t][masks[t] & (np.arange(SIZE) == column)[None, :]] += float(rng.choice([-1.0, 1.0])) * 10.0
    for t in (0, 20, 40):
        masks[t][39:41, 60:71] = True
        frames[t][39:41, 60:71] = 18.0
    whole = clean_striation(frames, masks, K)
    parts = [np.empty_like(a) for a in whole]
    for s0 in range(0, 41, 7):
        s1 = min(41, s0 + 7)
        h0, h1 = max(0, s0 - HALO), min(41, s1 + HALO)
        slab = clean_striation_slab(frames[h0:h1], masks[h0:h1], s0 - h0, s1 - h0, K)
        for part, got in zip(parts, slab):
            part[s0:s1] = got
    for a, b in zip(whole, parts):
        np.testing.assert_array_equal(a, b)
    assert whole[1].any() and whole[2].any()


def test_the_temporal_median_repeats_the_first_and_last_frames():
    frames = np.arange(6, dtype=np.float32)[:, None, None] * np.ones((1, 2, 2), np.float32)
    median = temporal_median5(frames)
    np.testing.assert_array_equal(median[:, 0, 0], [0, 1, 2, 3, 4, 5])
    frames[2] = 50.0
    assert temporal_median5(frames)[2, 0, 0] == 3.0
    assert temporal_median5(frames[:1])[0, 0, 0] == 0.0


@pytest.mark.parametrize("pixel_mm", [2.0, 4.5])
def test_the_threshold_is_five_mm_whatever_the_pixel(pixel_mm):
    frames, masks = _session()
    seam = masks[15] & (np.arange(SIZE) == 40)[None, :]
    frames[15][seam] += 4.0
    _, detected, _ = clean_striation(frames, masks, kernels(pixel_mm, 28.0))
    assert not detected.any()
    frames[15][seam] += 2.0
    _, detected, _ = clean_striation(frames, masks, kernels(pixel_mm, 28.0))
    assert detected[15].any()


def _busy_session(n=48, seed=5):
    """``(frames, masks)``: the busier session (module docstring)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    frames = np.zeros((n, SIZE, SIZE), np.float32)
    masks = np.zeros((n, SIZE, SIZE), bool)
    for t in range(n):
        cx, cy = 40.0 + 33.0 * np.sin(t / 9.0), 40.0 + 31.0 * np.cos(t / 13.0)
        rx, ry = 14.0 + 3.0 * np.sin(t / 4.0), 8.0 + 2.0 * np.cos(t / 5.0)
        r2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        body = r2 <= 1.0
        noise = rng.normal(0.0, 1.5, (SIZE, SIZE))
        frames[t] = np.where(body, 6.0 + 30.0 * np.sqrt(np.maximum(0.0, 1.0 - r2)) + noise, 0.0)
        masks[t] = body
        if rng.random() < 0.35:
            seam = body & (np.abs(xx - np.round(cx + rng.uniform(-6.0, 6.0))) < 0.5)
            frames[t][seam] += float(rng.choice([-12.0, 12.0]))
        if rng.random() < 0.3:
            row = int(np.clip(np.round(cy), 1, SIZE - 2))
            finger = (np.abs(yy - row) <= 0.5) & (xx >= cx + rx - 3.0) & (xx <= cx + rx + 9.0)
            masks[t] |= finger
            frames[t][finger] = 20.0
        if rng.random() < 0.25:
            stray = ~masks[t] & (rng.random((SIZE, SIZE)) < 0.02)
            frames[t][stray] = rng.uniform(1.0, 30.0, int(stray.sum())).astype(np.float32)
    for t in rng.choice(n, 3, replace=False):
        masks[t] = False
        frames[t] = 0.0 if t % 2 else frames[t]
    return frames, masks


def test_the_temporal_median_is_the_middle_of_the_five_values():
    frames, _ = _busy_session()
    np.testing.assert_array_equal(temporal_median5(frames), previous.temporal_median5(frames))
    signed = np.random.default_rng(3).normal(0.0, 10.0, (9, 7, 5)).astype(np.float32)
    signed[:, 0] = 0.0
    signed[4, 3] = -0.0
    np.testing.assert_array_equal(temporal_median5(signed), previous.temporal_median5(signed))


@pytest.mark.parametrize("trim_stubs", [True, False], ids=["stubs-trimmed", "stubs-kept"])
@pytest.mark.parametrize("pixel_mm, width_mm", [(2.0, 28.0), (2.0, 12.0), (2.0, 36.0), (2.0, 60.0), (4.5, 63.0)],
                         ids=["stub-7", "stub-5", "stub-9", "stub-11", "pixel-4.5mm"])
def test_the_cleaner_gives_what_cleaning_the_whole_crop_gives(pixel_mm, width_mm, trim_stubs):
    frames, masks = _busy_session()
    k = kernels(pixel_mm, width_mm)
    n = len(frames)
    for h0, h1, lo, hi in ((0, n, 0, n), (0, 14, 0, 12), (10, 31, 2, 19), (n - 13, n, 2, 13)):
        got = clean_striation_slab(frames[h0:h1], masks[h0:h1], lo, hi, k, trim_stubs=trim_stubs)
        want = previous.clean_striation_slab(frames[h0:h1], masks[h0:h1], lo, hi, k, trim_stubs=trim_stubs)
        for a, b, name in zip(got, want, ("cleaned", "detected", "stubs")):
            np.testing.assert_array_equal(a, b, err_msg=f"{name}, frames {h0 + lo}-{h0 + hi}")
    cleaned, detected, stubs = clean_striation(frames, masks, k, trim_stubs=trim_stubs)
    assert detected.any() and (stubs.any() == trim_stubs)
