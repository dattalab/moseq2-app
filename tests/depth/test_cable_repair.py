"""The cable repair fills in the body under a cable from the session's clean frames and leaves the rest alone.

Every session here is ``cable_scenes.ego_session``: an oval body with a dome of heights, and a strip
of cable at 145 mm across it in part of the session. The repair runs as extraction runs it: the
model fitted once (``fit_repair_model``), then the session repaired slab by slab (``repair_slab``).

The package's repair computes over the active pixels and the frames that need it, and adds each frame's
covered pixels as the cable grows; ``cable_previous_forms`` holds the same repair over every pixel. The two
agree to rounding: the same bases up to each component's sign, and repaired heights within 1.53e-5 mm
with the same cable masks.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

import cable_previous_forms as previous
from cable_scenes import crop_flags, ego_session, frame_stats, reader
from moseq2_extract.depth.cable import repair
from moseq2_extract.depth.cable.frame import HEIGHT_CAP_MM
from moseq2_extract.depth.cable.repair import (RepairConstants, fit_basis, fit_repair_model, poisson_stitch,
                                               repair_constants, repair_slab, slabs, solve_latents)

H_MED = 40.0


def _repair(heights, flags, prior=None, found=None, slab=None, halo=24):
    """Fit, then repair slab by slab; returns ``(repaired, cable, model)``."""
    stats = frame_stats(heights, flags, found)
    model = fit_repair_model(stats, reader(heights, flags), H_MED)
    prior = heights if prior is None else prior
    found = stats.found
    n = len(heights)
    out = np.empty_like(heights)
    cable = np.zeros(heights.shape, dtype=bool)
    for s0, s1, h0, h1 in slabs(n, slab or max(n, 1), halo):
        rep, cab = repair_slab(heights[h0:h1], prior[h0:h1], flags[h0:h1], found[h0:h1], model)
        out[s0:s1] = rep[s0 - h0:s1 - h0]
        cable[s0:s1] = cab[s0 - h0:s1 - h0]
    return out, cable, model


def test_outside_the_cable_every_pixel_is_bit_exact_and_inside_it_the_body_is_back():
    truth, heights, body, cable = ego_session(140, cable_fraction=0.45)
    flags = crop_flags(body, cable=cable, seed=cable)
    out, final, model = _repair(heights, flags)
    assert model.enabled and not model.used_em_fallback and not model.used_mixture
    assert np.array_equal(out[~final], heights[~final])
    assert float(np.mean(np.abs(heights[cable] - truth[cable]))) > 80.0
    assert float(np.mean(np.abs(out[cable] - truth[cable]))) < 2.5


def test_a_session_with_the_cable_on_every_frame_falls_back_to_the_masked_em_fit():
    truth, heights, body, cable = ego_session(120, cable_fraction=1.0)
    flags = crop_flags(body, cable=cable, seed=cable)
    out, final, model = _repair(heights, flags)
    assert model.used_em_fallback
    assert np.array_equal(out[~final], heights[~final])
    assert float(np.mean(np.abs(out[cable] - truth[cable]))) < 4.0


def test_a_long_clean_pool_fits_posture_families_and_still_repairs():
    truth, heights, body, cable = ego_session(400, cable_fraction=0.4)
    flags = crop_flags(body, cable=cable, seed=cable)
    out, final, model = _repair(heights, flags, slab=128)
    assert model.used_mixture and len(model.families) >= 2
    assert np.array_equal(out[~final], heights[~final])
    assert float(np.mean(np.abs(out[cable] - truth[cable]))) < 2.5


def test_slabs_with_a_halo_cover_every_frame_once():
    covered = []
    for s0, s1, h0, h1 in slabs(700, 256, 24):
        assert h0 == max(0, s0 - 24) and h1 == min(700, s1 + 24)
        covered.extend(range(s0, s1))
    assert covered == list(range(700))
    assert list(slabs(0, 256, 24)) == []


def test_a_cable_stem_connected_to_the_cable_outside_is_cleaned_and_the_implant_kept():
    truth, _, body, _ = ego_session(120, cable_fraction=0.0)
    yy, xx = np.mgrid[0:80, 0:80]
    implant = body & ((xx - 52) ** 2 + (yy - 40) ** 2 <= 4)
    with_implant = np.where(implant, truth + 40.0, truth).astype(np.float32)
    stem = body & (yy >= 30) & (yy <= 43) & (xx >= 39) & (xx <= 42)
    wire = ~body & (yy >= 18) & (yy <= 34) & (xx >= 39) & (xx <= 42)
    heights = with_implant.copy()
    exterior = np.zeros_like(body)
    heights[70:] = np.where(stem[70:], with_implant[70:] + 45.0, with_implant[70:])
    exterior[70:] = wire[70:]
    flags = crop_flags(body, exterior=exterior)
    out, final, _ = _repair(heights, flags)
    assert np.array_equal(out[:70], heights[:70])
    assert np.array_equal(out[70:][implant[70:]], heights[70:][implant[70:]])
    assert float(np.mean(np.abs(heights[70:][stem[70:]] - with_implant[70:][stem[70:]]))) > 40.0
    assert float(np.mean(np.abs(out[70:][stem[70:]] - with_implant[70:][stem[70:]]))) < 3.5


def test_a_one_pixel_hole_does_not_grow_and_a_rear_keeps_its_peak():
    truth, _, body, _ = ego_session(140, cable_fraction=0.0)
    yy, xx = np.mgrid[0:80, 0:80]
    peak = body & ((xx - 44) ** 2 + (yy - 40) ** 2 <= 36)
    heights = truth.copy()
    hole = np.zeros_like(body)
    for t in range(100, 115):
        heights[t] = np.where(peak[t], 120.0, truth[t])
        hole[t, 40, 40] = True
        heights[t, 40, 40] = 0.0
    out, final, _ = _repair(heights, crop_flags(body, cable=hole))
    for t in range(100, 115):
        assert int(final[t].sum()) == 1
        assert float(out[t].max()) >= 119.5
        assert np.array_equal(out[t][~hole[t]], heights[t][~hole[t]])


def test_a_heavily_covered_body_is_drawn_toward_the_height_prior():
    truth, heights, body, cable = ego_session(120, cable_fraction=0.5, strip_half_width=8.0)
    occluded = cable.sum(axis=(1, 2)) / np.maximum(body.sum(axis=(1, 2)), 1)
    assert occluded.max() > 0.40
    noise = np.random.default_rng(123).normal(0.0, 2.0, size=truth.shape).astype(np.float32)
    prior = np.clip(truth + noise, 0.0, 200.0)
    flags = crop_flags(body, cable=cable, seed=cable)
    out, final, _ = _repair(heights, flags, prior=prior)
    assert np.array_equal(out[~final], heights[~final])
    assert float(np.mean(np.abs(out[cable] - truth[cable]))) < 3.0


def test_frames_without_an_animal_break_the_temporal_coupling():
    truth, heights, body, cable = ego_session(140, cable_fraction=0.45)
    found = np.ones(140, dtype=bool)
    found[100:103] = False
    body[100:103] = False
    heights[100:103] = 0.0
    flags = crop_flags(body, cable=cable & body, seed=cable & body)
    out, final, _ = _repair(heights, flags, found=found)
    assert np.array_equal(out[100:103], heights[100:103])
    assert np.array_equal(out[~final], heights[~final])


@pytest.mark.parametrize("n_frames", [0, 12])
def test_an_empty_session_or_one_without_an_animal_comes_back_unchanged(n_frames):
    heights = np.zeros((n_frames, 80, 80), dtype=np.float32)
    flags = np.zeros((n_frames, 80, 80), dtype=np.uint8)
    model = fit_repair_model(frame_stats(heights, flags, np.zeros(n_frames, bool)), reader(heights, flags), H_MED)
    assert not model.enabled
    out, cable = repair_slab(heights, heights, flags, np.zeros(n_frames, bool), model)
    assert out.shape == (n_frames, 80, 80) and np.array_equal(out, heights) and not cable.any()


def test_a_session_with_no_cable_is_not_touched():
    truth, _, body, _ = ego_session(60, cable_fraction=0.0)
    flags = crop_flags(body)
    out, final, model = _repair(truth, flags)
    assert not model.enabled and np.array_equal(out, truth) and not final.any()


def test_the_stitch_removes_a_constant_offset_without_a_seam():
    truth, _, body, cable = ego_session(10, cable_fraction=0.5)
    t = 7
    stitched = poisson_stitch(truth[t], truth[t] + 12.0, body[t], cable[t], clip_offset_mm=14.0, screening=0.001)
    assert np.array_equal(stitched[~cable[t]], truth[t][~cable[t]])
    assert float(np.mean(np.abs(stitched[cable[t]] - truth[t][cable[t]]))) < 0.5


def test_the_stitch_ignores_a_sensor_fringe_next_to_the_cable():
    truth, _, body, cable = ego_session(120, cable_fraction=0.5)
    t = 80
    fringe = truth[t].copy()
    ay, ax = np.nonzero(binary_dilation(cable[t]) & body[t] & ~cable[t])
    fringe[ay[0], ax[0]] = 180.0
    stitched = poisson_stitch(fringe, truth[t], body[t], cable[t], clip_offset_mm=14.0)
    assert float(np.mean(np.abs(stitched[cable[t]] - truth[t][cable[t]]))) < 0.5


def test_the_basis_drops_empty_directions_and_stays_orthonormal():
    rng = np.random.default_rng(42)
    directions = rng.normal(0.0, 1.0, size=(3, 80 * 80))
    frames = (rng.normal(0.0, 10.0, size=(60, 3)) @ directions + 20.0).reshape(60, 80, 80).astype(np.float32)
    basis = fit_basis(frames, 12)
    assert basis.n_components == 3
    assert np.allclose(basis.components.T @ basis.components, np.eye(3), atol=1e-6)


def test_heights_never_exceed_the_mouse_cap():
    truth, heights, body, cable = ego_session(60, cable_fraction=0.3)
    flags = crop_flags(body, cable=cable, seed=cable)
    out, _, model = _repair(heights, flags)
    assert float(out[body].max()) <= HEIGHT_CAP_MM + 1e-3


def test_the_session_constants_follow_the_animals_height():
    assert repair_constants(40.0) == RepairConstants(145.0, 14.0)
    tall = repair_constants(60.0)
    assert tall.spike_cap_mm == pytest.approx(204.0) and tall.clip_offset_mm == pytest.approx(21.0)


def test_the_repair_is_deterministic():
    truth, heights, body, cable = ego_session(400, cable_fraction=0.4)
    flags = crop_flags(body, cable=cable, seed=cable)
    first = _repair(heights, flags, slab=128)[0]
    assert np.array_equal(first, _repair(heights, flags, slab=128)[0])


def test_the_fit_and_each_slab_hold_blas_to_one_thread_and_give_its_threads_back(monkeypatch):
    from threadpoolctl import threadpool_info, threadpool_limits

    def blas_threads():
        return sorted({info["num_threads"] for info in threadpool_info() if info["user_api"] == "blas"})

    seen = {}
    for name in ("_LatentSolver", "fit_basis"):
        original = getattr(repair, name)

        def watched(*args, _original=original, _name=name, **kwargs):
            seen.setdefault(_name, set()).update(blas_threads())
            return _original(*args, **kwargs)
        monkeypatch.setattr(repair, name, watched)
    truth, heights, body, cable = ego_session(140, cable_fraction=0.45)
    flags = crop_flags(body, cable=cable, seed=cable)

    with threadpool_limits(limits=2, user_api="blas"):
        _repair(heights, flags, slab=64)
        after = blas_threads()

    assert seen == {"_LatentSolver": {1}, "fit_basis": {1}}
    assert after == [2]


#: The largest difference in repaired heights the fast repair may show against the previous one.
REPAIR_TOLERANCE_MM = 1.53e-5


def _same_basis(got, want) -> np.ndarray:
    """Check ``got`` against ``want`` to rounding; returns each component's sign relative to ``want``'s."""
    np.testing.assert_allclose(got.mean, want.mean, rtol=0.0, atol=1e-9)
    assert got.components.shape == want.components.shape
    signs = np.where(np.sum(got.components * want.components, axis=0) < 0.0, -1.0, 1.0)
    np.testing.assert_allclose(got.components * signs[None, :], want.components, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(got.variances, want.variances, rtol=1e-9, atol=0.0)
    assert got.noise == pytest.approx(want.noise, rel=1e-9, abs=0.0)
    assert got.shape == want.shape
    return signs


def _stem_session():
    """A session whose cable reaches the body only from outside it, as ``frame.exterior_touch`` finds it."""
    truth, _, body, _ = ego_session(120, cable_fraction=0.0)
    yy, xx = np.mgrid[0:80, 0:80]
    stem = body & (yy >= 30) & (yy <= 43) & (xx >= 39) & (xx <= 42)
    wire = ~body & (yy >= 18) & (yy <= 34) & (xx >= 39) & (xx <= 42)
    heights = truth.copy()
    exterior = np.zeros_like(body)
    heights[70:] = np.where(stem[70:], truth[70:] + 45.0, truth[70:])
    exterior[70:] = wire[70:]
    return heights, heights, crop_flags(body, exterior=exterior), None, None


def _sessions():
    truth, heights, body, cable = ego_session(140, cable_fraction=0.45)
    yield "clean-pool", (heights, heights, crop_flags(body, cable=cable, seed=cable), None, None)
    truth, heights, body, cable = ego_session(120, cable_fraction=1.0)
    yield "masked-em-fit", (heights, heights, crop_flags(body, cable=cable, seed=cable), None, None)
    truth, heights, body, cable = ego_session(400, cable_fraction=0.4)
    yield "posture-families", (heights, heights, crop_flags(body, cable=cable, seed=cable), None, 128)
    truth, heights, body, cable = ego_session(260, cable_fraction=1.0)
    yield "masked-em-fit-with-families", (heights, heights, crop_flags(body, cable=cable, seed=cable), None, 100)
    truth, heights, body, cable = ego_session(120, cable_fraction=0.5, strip_half_width=8.0)
    prior = np.clip(truth + np.random.default_rng(123).normal(0.0, 2.0, size=truth.shape), 0.0, 200.0)
    yield "height-prior", (heights, prior.astype(np.float32), crop_flags(body, cable=cable, seed=cable), None, None)
    truth, heights, body, cable = ego_session(140, cable_fraction=0.45)
    found = np.ones(140, dtype=bool)
    found[100:103] = False
    body[100:103] = False
    heights[100:103] = 0.0
    yield "frames-without-an-animal", (heights, heights, crop_flags(body, cable=cable & body, seed=cable & body),
                                       found, 60)
    yield "cable-from-outside", _stem_session()


SESSIONS = dict(_sessions())


@pytest.mark.parametrize("name", list(SESSIONS))
def test_the_fast_repair_gives_what_the_previous_one_gives(name):
    heights, prior, flags, found, slab = SESSIONS[name]
    stats = frame_stats(heights, flags, found)
    fast = fit_repair_model(stats, reader(heights, flags), H_MED)
    slow = previous.fit_repair_model(stats, reader(heights, flags), H_MED)
    assert fast.enabled and slow.enabled
    assert (fast.n_clean, fast.used_em_fallback, fast.used_mixture) == (slow.n_clean, slow.used_em_fallback,
                                                                         slow.used_mixture)
    signs = _same_basis(fast.basis, slow.basis)
    if fast.used_mixture:
        assert fast.family_dims == slow.family_dims and len(fast.families) == len(slow.families)
        np.testing.assert_allclose(fast.centres * signs[None, :fast.family_dims], slow.centres, rtol=0.0, atol=1e-7)
        assert fast.temperature == pytest.approx(slow.temperature, rel=1e-9)
        for got, want in zip(fast.families, slow.families):
            _same_basis(got, want)

    n = len(heights)
    found = stats.found
    repaired = 0
    for s0, s1, h0, h1 in slabs(n, slab or n, 24):
        args = (heights[h0:h1], prior[h0:h1], flags[h0:h1], found[h0:h1])
        out, cable = repair_slab(*args, fast)
        want, want_cable = previous.repair_slab(*args, slow)
        np.testing.assert_array_equal(cable, want_cable, err_msg=f"slab {s0}-{s1}")
        np.testing.assert_allclose(out, want, rtol=0.0, atol=REPAIR_TOLERANCE_MM, err_msg=f"slab {s0}-{s1}")
        repaired += int(cable.sum())
    assert repaired > 0


@pytest.mark.parametrize("n_frames, side, what", [(60, 80, "gram"), (60, 6, "few-pixels"), (300, 80, "few-active"),
                                                  (1, 80, "one-frame"), (30, 80, "all-zero")])
def test_the_basis_matches_the_full_decomposition(n_frames, side, what):
    rng = np.random.default_rng(7)
    directions = rng.normal(0.0, 1.0, size=(6, side * side))
    frames = rng.normal(0.0, 10.0, size=(n_frames, 6)) @ directions + 20.0
    if what == "few-active":
        frames[:, 200:] = 0.0
    if what == "all-zero":
        frames[:] = 0.0
    frames = frames.reshape(n_frames, side, side).astype(np.float32)
    basis = fit_basis(frames, 12)
    _same_basis(basis, previous.fit_basis(frames, 12))
    assert np.all(basis.mean[np.setdiff1d(np.arange(side * side), basis.active)] == 0.0)


@pytest.mark.parametrize("alpha", [1.5, 0.0], ids=["coupled", "frame-by-frame"])
def test_the_latents_match_the_previous_solve(alpha):
    truth, heights, body, cable = ego_session(90, cable_fraction=0.6, strip_half_width=8.0)
    basis = fit_basis(truth[:40], 16)
    prior = np.clip(truth + 3.0, 0.0, 200.0).astype(np.float32)
    weights = np.linspace(0.0, 0.3, 90)
    gaps = np.zeros(90, dtype=bool)
    gaps[[50, 51, 70]] = True
    kwargs = dict(alpha=alpha, gap_breaks=gaps, prior=prior, prior_weight=weights, regularization=1.2)
    surface, latents = solve_latents(heights, body, cable, basis, **kwargs)
    want_surface, want_latents = previous.solve_latents(heights, body, cable, basis, **kwargs)
    np.testing.assert_allclose(latents, want_latents, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(surface, want_surface, rtol=0.0, atol=REPAIR_TOLERANCE_MM)


def test_an_empty_slab_solves_to_nothing():
    truth, heights, body, cable = ego_session(140, cable_fraction=0.45)
    flags = crop_flags(body, cable=cable, seed=cable)
    model = fit_repair_model(frame_stats(heights, flags), reader(heights, flags), H_MED)
    surface, latents = solve_latents(heights[:0], body[:0], cable[:0], model.basis)
    assert surface.shape == (0, 80, 80) and latents.shape == (0, model.basis.n_components)
    out, final = repair_slab(heights[:0], heights[:0], flags[:0], np.zeros(0, bool), model)
    assert out.shape == (0, 80, 80) and final.shape == (0, 80, 80)


def _stitch_cases():
    truth, _, body, cable = ego_session(10, cable_fraction=0.5)
    yy, xx = np.mgrid[0:80, 0:80]
    guide = truth[7] + 9.0 + 0.1 * xx
    yield "a-strip", truth[7], guide, body[7], cable[7]
    wide = (np.abs(yy - 40) <= 6) & (np.abs(xx - 40) <= 15)
    yield "wider-than-tall", truth[7], guide, body[7] | wide, wide
    block = (np.abs(yy - 40) <= 31) & (np.abs(xx - 40) <= 33)
    rim = (np.abs(yy - 40) <= 33) & (np.abs(xx - 40) <= 35)
    noisy = (truth[7] + np.random.default_rng(1).normal(0.0, 4.0, (80, 80))).astype(np.float32)
    yield "wider-band-than-fifty", noisy, guide, rim, block
    holes = body[7] & ((xx + 2 * yy) % 7 == 0)
    yield "scattered-pixels", truth[7], guide, body[7], holes
    fringe = truth[7].copy()
    fringe[binary_dilation(cable[7]) & body[7] & ~cable[7]] = 180.0
    yield "every-neighbour-a-fringe", fringe, guide, body[7], cable[7]
    yield "no-clean-neighbour", truth[7], guide, cable[7], cable[7]


@pytest.mark.parametrize("name, heights, guide, body, covered", list(_stitch_cases()),
                         ids=[case[0] for case in _stitch_cases()])
def test_the_stitch_matches_the_sparse_solve(name, heights, guide, body, covered):
    got = poisson_stitch(heights, guide, body, covered, clip_offset_mm=14.0)
    want = previous.poisson_stitch(heights, guide, body, covered, clip_offset_mm=14.0)
    np.testing.assert_allclose(got, want, rtol=0.0, atol=REPAIR_TOLERANCE_MM)
    np.testing.assert_array_equal(got[~(covered & body)], heights[~(covered & body)])


def test_a_banded_solve_that_fails_falls_back_to_the_sparse_one_with_its_right_hand_side(monkeypatch):
    truth, _, body, cable = ego_session(10, cable_fraction=0.5)
    guide = truth[7] + 9.0
    seen = []

    def failing(banded, rhs, **kwargs):
        seen.append(rhs.copy())
        if kwargs.get("overwrite_b"):
            rhs[:] = np.nan
        return banded, np.full_like(rhs, np.nan), 1

    monkeypatch.setattr(repair, "dpbsv", failing)
    got = poisson_stitch(truth[7], guide, body[7], cable[7], clip_offset_mm=14.0)
    want = previous.poisson_stitch(truth[7], guide, body[7], cable[7], clip_offset_mm=14.0)
    assert seen and np.any(seen[0] != 0.0)
    np.testing.assert_allclose(got, want, rtol=0.0, atol=REPAIR_TOLERANCE_MM)
