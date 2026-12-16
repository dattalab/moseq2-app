"""The cable repair fills in the body under a cable from the session's clean frames and leaves the rest alone.

Every session here is ``cable_scenes.ego_session``: an oval body with a dome of heights, and a strip
of cable at 145 mm across it in part of the session. The repair runs as extraction runs it: the
model fitted once (``fit_repair_model``), then the session repaired slab by slab (``repair_slab``).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from cable_scenes import crop_flags, ego_session, frame_stats, reader
from moseq2_extract.depth.cable.frame import HEIGHT_CAP_MM
from moseq2_extract.depth.cable.repair import (RepairConstants, fit_basis, fit_repair_model, poisson_stitch,
                                               repair_constants, repair_slab, slabs)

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
