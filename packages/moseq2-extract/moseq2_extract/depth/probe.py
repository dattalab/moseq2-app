"""The startup probe: the animal's size, measured on the background sample frames before extraction.

Nothing about the animal is chosen; everything size-dependent follows from what the probe measures
on ``PROBE_FRAMES`` (24) evenly spaced frames of the 200 background samples, which are already in
memory. Steps:

1. **Two grid scales.** The segmenter runs over the whole arena at grid scale 1.0 (mice) and 0.45
   (rats), with no area or height filter, the floor drift taken as 0 and the 3D test's smallest seed
   lowered to 40 mm² so a small animal at the wall is not dropped. In each frame the blob with the
   largest ``sum(p) * mean(p)**2`` (8-connected, at least 4 grid pixels) is the animal; its area,
   length and width (``segment.physical_moments`` weighted by probability and height clipped to
   5-40 mm, at its own depth) and its 90th-percentile height are recorded. On a mouse-scale probe
   (grid scale 1.0 and the zoomed probe) pixels over ``CABLE_SPIKE_MM`` (110 mm) are left out of the
   height percentile as cable spikes, unless nothing else is left. ``found`` is the fraction of
   frames with a blob; the medians and the 95th percentile of length are over those frames.
2. **Pups.** When the 1.0 probe finds the animal in under 85% of frames and the 0.45 probe in under
   half, the segmenter also runs zoomed 1.8 times (1.11 mm grid pixels) on the tiled canvas
   (``segment.tiled_canvas``).
3. **Burn-in.** When the background holds a burnt-in patch (``Stage1.burnt_in_patch``: raised above
   the floor and vacated in some sample frames), the probes run again against the floor plane over
   that patch and the background everywhere else (``stage1.use_floor_plane_over_burn_in``). With
   ``f`` the largest found fraction of the probes (the zoomed one included when it ran), the animal
   is burnt in when that raises ``f`` by at least 0.20, or lifts it from under 0.70 to at least
   0.90. The probe then takes those results, and ``apply_probe`` switches the recording's background
   the same way. An object standing on the floor stays in the background throughout, since it never
   shows the floor; so does an animal that never left its spot in any sample frame, which the probe
   cannot tell from an object.
4. **Rules.** With ``f`` the found fraction and ``A`` the median area of each probe:

   - rat-scale when ``f(0.45) >= 0.5`` and ``A(0.45) >= 3600`` mm², or ``A(0.45) >= 2800`` mm² with
     ``A(0.45) / A(1.0) >= 1.35`` or the 1.0 grid covering under 85% of the arena: grid scale 0.45,
     the 0.45 probe's measurements;
   - otherwise a mouse when ``f(1.0) >= 0.85`` and ``A(1.0) >= 550`` mm²: grid scale 1.0;
   - otherwise a pup when the zoomed probe found it in at least half its frames under 650 mm², or
     ``f(1.0) >= 0.85`` with ``A(1.0)`` under 550 mm²: grid scale 1.0, the zoomed probe's (or the 1.0
     probe's) measurements, and the segmenter zoomed ``clamp(sqrt(1500 / max(A, 200)), 1, 2)``;
   - otherwise, when ``f(1.0) >= 0.20``: a mouse with the 1.0 probe's measurements when
     ``A(1.0) >= 550`` mm², else a pup with the zoomed probe's measurements (the zoomed probe runs now
     if it has not) when that found the animal in at least 20% of frames, else with the 1.0 probe's.

   A probe that finds an animal in under 20% of frames at every scale raises
   ``AnimalNotFoundError``; one that fits none of the rules raises ``AnimalSizeError``.
   ``found_fraction`` is the found fraction of the probe the measurements came from.
5. **What follows.** The output crop is 80 pixels of 4.5 mm for a rat-scale animal or one whose
   95th-percentile length exceeds 135 mm, else of 2.0 mm. The bounds are ``bounds(A, H)`` of the
   median area and height. A mouse in an arena the 1.0 grid covers under 95% of runs its full-arena
   pass at grid scale ``clamp(480 / arena span in mm, 0.45, 1.0)``.
6. **Cable.** On each frame of the 1.0 probe with a blob of at least 10 grid pixels (the largest),
   the pixels within 140 mm of its centroid, outside it dilated by a 5 by 5 ellipse, at least 15 mm in
   from the wall, off static objects, valid and under probability 0.25, are counted at 55 mm and over
   and at 85 mm and over. ``cable_score`` is the fraction of those frames with at least 8 at 55 mm;
   ``cable_score_85`` with at least 5 at 85 mm. A cable is detected at ``cable_score >= 0.25``
   (confidence high from 0.5, moderate from 0.25; under it low from 0.10, else moderate). A rat-scale
   animal is never flagged: the cabled track is mouse-only.

The probe writes to and reads from a small YAML file (``write_probe``, ``read_probe``), which also records
the SHA-256 of the segmenter that measured it (``SEGMENTER_KEY``); a file measured by another segmenter
does not read back.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace

import cv2
import numpy as np

from moseq2_common.errors import ExpectedError
from moseq2_common.records import InputError
from moseq2_extract.depth import model_contract as mc
from moseq2_extract.depth.grid import build_arena_grid
from moseq2_extract.depth.roi3d import with_min_seed_area
from moseq2_extract.depth.segment import grid_canvas, infer_canvas, pack_canvas, physical_moments, tiled_canvas
from moseq2_extract.depth.stage1 import use_floor_plane_over_burn_in
from moseq2_extract.depth.types import Probe, Stage1

__all__ = ["CABLE_SPIKE_MM", "MIN_FOUND_FRACTION", "PROBE_FRAMES", "AnimalNotFoundError", "AnimalSizeError",
           "SEGMENTER_KEY", "ProbeFileError", "ScaleSummary", "apply_probe", "bounds", "decide", "probe_recording",
           "probe_scale", "read_probe", "write_probe"]

PROBE_FRAMES = 24
#: The probe raises an error when no scale finds the animal in at least this fraction of its frames.
MIN_FOUND_FRACTION = 0.20
#: On a mouse, pixels higher than this are cable spikes and stay out of the height percentile, in mm.
CABLE_SPIKE_MM = 110.0
PROBE_MIN_SEED_AREA_MM2 = 40.0
PUP_PROBE_ZOOM = 1.8
CROP_SIZE_PX = 80
MOUSE_PIXEL_MM, RAT_PIXEL_MM = 2.0, 4.5
ISSUES = "https://github.com/dattalab/moseq2-app/issues"

_BURN_IN_GAIN = 0.20
_BURN_IN_FROM, _BURN_IN_TO = 0.70, 0.90
_MIN_BLOB_PX = 4
_CABLE_MIN_BODY_PX = 10
_CABLE_RADIUS_MM = 140.0
_CABLE_WALL_MM = 15.0
_CABLE_LOW_MM, _CABLE_LOW_PX = 55.0, 8
_CABLE_HIGH_MM, _CABLE_HIGH_PX = 85.0, 5
_CABLE_BODY_P = 0.25
_CABLE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class AnimalNotFoundError(InputError):
    """The startup probe found an animal in too few of a recording's sample frames to measure it."""


class AnimalSizeError(InputError):
    """The startup probe found an animal whose measurements fit none of its rules."""


class ProbeFileError(ExpectedError):
    """A saved probe that cannot be read back."""


@dataclass
class ScaleSummary:
    """What one probe pass found: per frame with a blob, and summarized.

    ``areas``, ``lengths``, ``widths`` and ``heights`` (the 90th percentile, cable spikes left out on a
    mouse-scale probe) are per frame with a blob, in mm² and mm; ``heights_all`` is the same percentile
    with every pixel. ``coverage`` is the fraction of the arena floor the canvas covers. ``cable_frames``
    counts the frames the cable count ran on, ``cable_low`` and ``cable_high`` those with elevated
    pixels at 55 and 85 mm (cable counting runs on the 1.0 probe only).
    """

    n_frames: int
    coverage: float = 1.0
    areas: list = field(default_factory=list)
    lengths: list = field(default_factory=list)
    widths: list = field(default_factory=list)
    heights: list = field(default_factory=list)
    heights_all: list = field(default_factory=list)
    cable_frames: int = 0
    cable_low: int = 0
    cable_high: int = 0

    @property
    def n_found(self) -> int:
        return len(self.areas)

    @property
    def found(self) -> float:
        return self.n_found / max(self.n_frames, 1)

    def median(self, name: str) -> float:
        values = getattr(self, name)
        return float(np.median(values)) if values else 0.0

    @property
    def length_p95(self) -> float:
        return float(np.percentile(self.lengths, 95)) if self.lengths else 0.0


def bounds(area_mm2: float, height_mm: float) -> dict:
    """The plausibility bounds that follow from the animal's median area and 90th-percentile height."""
    clip = min(max(10.0 * round(3.5 * height_mm / 10.0), 150.0), 260.0)
    return {
        "height_clip_mm": clip,
        "ceiling_mm": min(max(1.2 * clip + 20.0, 200.0), 320.0),
        "min_area_mm2": min(max(0.15 * area_mm2, 40.0), 800.0),
        "max_area_mm2": min(max(3.5 * area_mm2, 3500.0), 30000.0),
        "max_reference_area_mm2": 2.2 * area_mm2,
        "max_reference_height_mm": min(max(2.2 * height_mm, 90.0), 0.75 * clip),
        "min_seed_area_mm2": min(max(0.15 * area_mm2, 25.0), 150.0),
    }


def _percentile_90(values: np.ndarray) -> float:
    return float(np.percentile(values, 90))


def probe_scale(frames: np.ndarray, stage1: Stage1, canvas, run, *, exclude_spikes: bool,
                cable: bool = False) -> ScaleSummary:
    """One probe pass over ``frames`` on ``canvas`` (``segment.grid_canvas`` or ``segment.tiled_canvas``);
    see the module docstring. ``run`` runs the segmenter on a batch."""
    arena = stage1.arena
    frame = canvas.frame
    eff = frame.effective_mm_per_px
    gh, gw = canvas.shape
    true_area = float(arena.area_cm2) * 100.0
    coverage = min(1.0, float(np.count_nonzero(canvas.arena_on_canvas)) * eff * eff / max(true_area, 1.0))
    summary = ScaleSummary(n_frames=len(frames), coverage=coverage)
    floor_depth = max(float(arena.floor_depth_mm), 100.0)
    interior = None
    if cable:
        keep = (arena.mask & (arena.dist_to_wall_mm >= _CABLE_WALL_MM) & ~arena.static_object_mask).astype(np.uint8)
        interior = cv2.warpAffine(keep, canvas.matrix, (gw, gh), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        rows, cols = np.ogrid[:gh, :gw]
    for raw in frames:
        pack_canvas(raw, stage1, 0.0, canvas)
        logits = infer_canvas(canvas, run)
        ch0, ch1 = canvas.x[0, 0], canvas.x[0, 1]
        allow = canvas.arena_dilated | (ch1 > 0.5)
        binary = ((logits >= np.float32(0.0)) & allow).astype(np.uint8)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        best_score, best = -1.0, None
        for label in range(1, n_labels):
            area_px = int(stats[label, cv2.CC_STAT_AREA])
            if area_px < _MIN_BLOB_PX:
                continue
            u0, v0 = int(stats[label, cv2.CC_STAT_LEFT]), int(stats[label, cv2.CC_STAT_TOP])
            sub = labels[v0:v0 + int(stats[label, cv2.CC_STAT_HEIGHT]),
                         u0:u0 + int(stats[label, cv2.CC_STAT_WIDTH])] == label
            vs, us = np.nonzero(sub)
            au, av = us + u0, vs + v0
            p = 1.0 / (1.0 + np.exp(-np.clip(logits[av, au], -30.0, 30.0)))
            mean_p, sum_p = float(p.mean()), float(p.sum())
            score = sum_p * mean_p ** 2
            if score > best_score:
                best_score, best = score, (au, av, p, sum_p, area_px)
        if cable and n_labels > 1:
            _count_cable(summary, labels, stats, n_labels, logits, ch0, ch1, interior, rows, cols, eff)
        if best is None:
            continue
        au, av, p, sum_p, area_px = best
        cu = float((au.astype(np.float64) * p).sum() / max(sum_p, 1e-6))
        cv = float((av.astype(np.float64) * p).sum() / max(sum_p, 1e-6))
        ui, vi = int(np.clip(round(cu), 0, gw - 1)), int(np.clip(round(cv), 0, gh - 1))
        valid = ch1[av, au] > 0.5
        h = ch0[av, au] * 50.0
        positive = h[valid & (h > 0.0)]
        if positive.size:
            h_mean, h90 = float(positive.mean()), _percentile_90(positive)
            below = positive[positive <= CABLE_SPIKE_MM] if exclude_spikes else positive
            h90_kept = _percentile_90(below) if below.size else h90
        else:
            h_mean, h90, h90_kept = 10.0, 15.0, 15.0
        z_mouse = max(150.0, float(frame.floor_mm[vi, ui]) - h_mean)
        g_mm = eff * (z_mouse / floor_depth)
        weights = np.where(valid, np.clip(h, 5.0, 40.0), min(max(h_mean, 5.0), 40.0)) * p
        _, _, length, width, _ = physical_moments(av, au, weights, g_mm, g_mm)
        summary.areas.append(float(area_px) * g_mm * g_mm)
        summary.lengths.append(float(length))
        summary.widths.append(float(width))
        summary.heights.append(h90_kept)
        summary.heights_all.append(h90)
    return summary


def _count_cable(summary, labels, stats, n_labels, logits, ch0, ch1, interior, rows, cols, eff) -> None:
    areas = stats[1:n_labels, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    if int(stats[best, cv2.CC_STAT_AREA]) < _CABLE_MIN_BODY_PX:
        return
    summary.cable_frames += 1
    body = labels == best
    ys, xs = np.nonzero(body)
    cu, cv = float(xs.mean()), float(ys.mean())
    near = ((cols - cu) ** 2 + (rows - cv) ** 2) <= (_CABLE_RADIUS_MM / eff) ** 2
    dilated = cv2.dilate(body.astype(np.uint8), _CABLE_KERNEL) > 0
    h = ch0 * 50.0
    zone = interior & (ch1 > 0.5) & near & ~dilated & (h >= _CABLE_LOW_MM)
    zy, zx = np.nonzero(zone)
    if not zx.size:
        return
    p = 1.0 / (1.0 + np.exp(-np.clip(logits[zy, zx], -30.0, 30.0)))
    off_body = p < _CABLE_BODY_P
    if int(np.count_nonzero(off_body)) >= _CABLE_LOW_PX:
        summary.cable_low += 1
    if int(np.count_nonzero(off_body & (h[zy, zx] >= _CABLE_HIGH_MM))) >= _CABLE_HIGH_PX:
        summary.cable_high += 1


def _not_found(recording, s100, s045, zoomed) -> AnimalNotFoundError:
    zoomed_text = f", and zoomed for a pup in {zoomed.n_found}" if zoomed is not None else ""
    return AnimalNotFoundError(
        f"No animal was found in {recording}. The startup probe looked at {s100.n_frames} of its background "
        f"sample frames and found an animal in {s100.n_found} of them at the mouse grid, in {s045.n_found} at the "
        f"rat grid{zoomed_text}; at least {MIN_FOUND_FRACTION:.0%} of the frames is needed to measure the animal.",
        fix="check that the recording shows the animal in the arena for most of its length and that the camera "
            f"sees the arena floor. If it does, report the recording at {ISSUES}.")


def _area(summary: ScaleSummary) -> str:
    return f" (median {summary.median('areas'):,.0f} mm²)" if summary.n_found else ""


def _no_rule(recording, s100, s045, zoomed) -> AnimalSizeError:
    zoomed_text = f", and zoomed for a pup in {zoomed.n_found}{_area(zoomed)}" if zoomed is not None else ""
    return AnimalSizeError(
        f"The startup probe could not tell the size of the animal in {recording}. Of {s100.n_frames} background "
        f"sample frames it found an animal in {s100.n_found} at the mouse grid{_area(s100)} and in "
        f"{s045.n_found} at the rat grid{_area(s045)}{zoomed_text}. Measuring the animal needs it in at least "
        f"{MIN_FOUND_FRACTION:.0%} of the frames at the mouse grid, or, for a rat, in at least half of the "
        "frames at the rat grid with at least 3,600 mm² (2,800 mm² when that is well above its area at the "
        "mouse grid).",
        fix=f"check that the recording shows one animal in the arena for most of its length. If it does, report "
            f"the recording at {ISSUES}, since the probe's rules do not cover it.")


def decide(s100: ScaleSummary, s045: ScaleSummary, zoomed: ScaleSummary | None, *, arena_span_mm: float,
           burn_in: bool = False, recording: str = "the recording",
           run_zoomed: Callable[[], ScaleSummary] | None = None) -> Probe:
    """The probe's result from its passes; see the module docstring, steps 4 to 6. ``run_zoomed`` runs the
    zoomed probe for the pup fallback when ``zoomed`` is None; without it the fallback uses the 1.0 probe."""
    f100, f045 = s100.found, s045.found
    a100, a045 = s100.median("areas"), s045.median("areas")
    f_zoom = zoomed.found if zoomed is not None else 0.0
    if max(f100, f045, f_zoom) < MIN_FOUND_FRACTION:
        raise _not_found(recording, s100, s045, zoomed)
    rat = (f045 >= 0.5 and a045 >= 3600.0) or (
        f045 >= 0.5 and a045 >= 2800.0 and (a045 / max(a100, 1.0) >= 1.35 or s100.coverage < 0.85))
    pup = False
    if rat:
        chosen, scale = s045, mc.GRID_SCALE_RAT
    elif f100 >= 0.85 and a100 >= 550.0:
        chosen, scale = s100, mc.GRID_SCALE_MOUSE
    elif zoomed is not None and f_zoom >= 0.5 and zoomed.median("areas") < 650.0:
        chosen, scale, pup = zoomed, mc.GRID_SCALE_MOUSE, True
    elif f100 >= 0.85 and a100 < 550.0:
        chosen, scale, pup = s100, mc.GRID_SCALE_MOUSE, True
    elif f100 >= MIN_FOUND_FRACTION and a100 >= 550.0:
        chosen, scale = s100, mc.GRID_SCALE_MOUSE
    elif f100 >= MIN_FOUND_FRACTION:
        if zoomed is None and run_zoomed is not None:
            zoomed = run_zoomed()
        use_zoomed = zoomed is not None and zoomed.found >= MIN_FOUND_FRACTION
        chosen, scale, pup = (zoomed if use_zoomed else s100), mc.GRID_SCALE_MOUSE, True
    else:
        raise _no_rule(recording, s100, s045, zoomed)

    area, height = chosen.median("areas"), chosen.median("heights")
    length_p95 = chosen.length_p95
    zoom = min(max(math.sqrt(1500.0 / max(area, 200.0)), 1.0), 2.0) if pup else 1.0
    full_scale = scale
    if not rat and not pup and s100.coverage < 0.95:
        full_scale = min(max(480.0 / max(arena_span_mm, 1.0), mc.GRID_SCALE_RAT), mc.GRID_SCALE_MOUSE)
    if rat:
        cable_score = cable_85 = 0.0
        detected, confidence = False, "not applicable"
    else:
        cable_score = s100.cable_low / max(s100.cable_frames, 1)
        cable_85 = s100.cable_high / max(s100.cable_frames, 1)
        detected = cable_score >= 0.25
        confidence = ("high" if cable_score >= 0.5 else "moderate" if cable_score >= 0.25
                      else "low" if cable_score >= 0.10 else "moderate")
    return Probe(
        grid_scale=scale, pixel_size_mm=RAT_PIXEL_MM if (rat or length_p95 > 135.0) else MOUSE_PIXEL_MM,
        crop_size_px=CROP_SIZE_PX, area_mm2=area, length_mm=chosen.median("lengths"),
        width_mm=chosen.median("widths"), height_mm=height, length_p95_mm=length_p95, **bounds(area, height),
        pup=pup, zoom=zoom, cable_score=cable_score, cable_detected=detected, burn_in=burn_in,
        n_frames=s100.n_frames, n_found=s100.n_found, n_found_rat_scale=s045.n_found, cable_confidence=confidence,
        n_found_zoomed=zoomed.n_found if zoomed is not None else 0, arena_coverage=s100.coverage,
        full_arena_scale=full_scale, cable_score_85=cable_85, found_fraction=chosen.found)


def probe_recording(samples: np.ndarray, stage1: Stage1, session, recording: str = "the recording") -> Probe:
    """The startup probe of a recording from its ``(N, H, W)`` uint16 background sample frames and its
    ``Stage1``; see the module docstring. ``session`` is the segmenter's onnxruntime session."""
    name = session.get_inputs()[0].name

    def run(x):
        return session.run(None, {name: x})[0][:, 0]

    n = len(samples)
    frames = np.asarray(samples)[np.linspace(0, n - 1, min(PROBE_FRAMES, n), dtype=int)]
    probing = replace(stage1, roi3d=with_min_seed_area(stage1.roi3d, PROBE_MIN_SEED_AREA_MM2))
    arena, intrinsics = stage1.arena, stage1.intrinsics
    grid_100 = build_arena_grid(arena, intrinsics, scale=mc.GRID_SCALE_MOUSE)
    grid_045 = build_arena_grid(arena, intrinsics, scale=mc.GRID_SCALE_RAT)

    def zoomed_probe(st):
        return probe_scale(frames, st, tiled_canvas(st, mc.GRID_MM_PER_PX / PUP_PROBE_ZOOM), run,
                           exclude_spikes=True)

    def probes(st):
        s100 = probe_scale(frames, st, grid_canvas(st, grid_100), run, exclude_spikes=True, cable=True)
        s045 = probe_scale(frames, st, grid_canvas(st, grid_045), run, exclude_spikes=False)
        zoomed = zoomed_probe(st) if s100.found < 0.85 and s045.found < 0.5 else None
        return s100, s045, zoomed

    def best(found):
        return max(s.found for s in found if s is not None)

    found, used = probes(probing), probing
    burn_in = False
    if np.any(stage1.burnt_in_patch):
        patched = use_floor_plane_over_burn_in(probing)
        on_patch = probes(patched)
        before, after = best(found), best(on_patch)
        if after - before >= _BURN_IN_GAIN or (before < _BURN_IN_FROM and after >= _BURN_IN_TO):
            burn_in, found, used = True, on_patch, patched
    s100, s045, zoomed = found
    return decide(s100, s045, zoomed, arena_span_mm=max(grid_100.arena_size_mm), burn_in=burn_in,
                  recording=recording, run_zoomed=lambda: zoomed_probe(used))


def apply_probe(stage1: Stage1, probe: Probe) -> Stage1:
    """``stage1`` as the probe found the recording: heights measured against the floor plane over the
    burnt-in patch when the animal was burnt in, and the 3D test's smallest seed from the animal's size."""
    if probe.burn_in and stage1.background_mode == "quantile":
        stage1 = use_floor_plane_over_burn_in(stage1)
    return replace(stage1, roi3d=with_min_seed_area(stage1.roi3d, probe.min_seed_area_mm2))


# -- the probe's file ------------------------------------------------------------------------------------------------

_FIELDS = {f.name: f for f in fields(Probe)}
_CASTS = {"float": float, "int": int, "bool": bool, "str": str}
#: The key under which a probe's file records the SHA-256 of the segmenter that measured it.
SEGMENTER_KEY = "segmenter_sha256"


def _segmenter_sha256() -> str:
    from moseq2_extract.depth import models

    return models.MODELS["segmenter"].sha256


def write_probe(probe: Probe, path) -> None:
    """Write ``probe`` to the YAML file ``path``, with the SHA-256 of the installed segmenter, which measured it."""
    from moseq2_common.yaml import write_yaml

    write_yaml({**asdict(probe), SEGMENTER_KEY: _segmenter_sha256()}, str(path))


def read_probe(path) -> Probe:
    """The probe in the YAML file ``path``. Raises ``ProbeFileError`` when it is unreadable, was measured by another
    segmenter than the one installed (or records none), or does not hold exactly the fields of a ``Probe`` of this
    version."""
    from moseq2_common.yaml import read_yaml

    fix = "delete it; the next extraction of the recording probes it again."
    try:
        data = read_yaml(str(path))
    except Exception as error:  # noqa: BLE001 - any parse failure reads the same to the person
        raise ProbeFileError(f"The saved probe {path} cannot be read: {error}.", fix=fix) from None
    if not isinstance(data, dict):
        raise ProbeFileError(f"The saved probe {path} does not hold a probe's values.", fix=fix)
    data = dict(data)
    measured_by = data.pop(SEGMENTER_KEY, None)
    missing = sorted(set(_FIELDS) - set(data))
    extra = sorted(set(data) - set(_FIELDS))
    if missing or extra:
        parts = ([f"it lacks {', '.join(missing)}"] if missing else []) + (
            [f"it has {', '.join(extra)}, which this version does not use"] if extra else [])
        raise ProbeFileError(f"The saved probe {path} was written by another version: {'; '.join(parts)}.",
                             fix=fix)
    values = {}
    for name, value in data.items():
        kind = _FIELDS[name].type
        cast = _CASTS[kind if isinstance(kind, str) else kind.__name__]
        if cast is bool and not isinstance(value, bool):
            raise ProbeFileError(f"The saved probe {path} holds {value!r} for {name}, and true or false was "
                                 "expected.", fix=fix)
        try:
            values[name] = cast(value)
        except (TypeError, ValueError):
            raise ProbeFileError(f"The saved probe {path} holds {value!r} for {name}, which is not a {kind}.",
                                 fix=fix) from None
    if measured_by != _segmenter_sha256():
        raise ProbeFileError(f"The saved probe {path} was measured by another segmenter than the one installed: it "
                             f"records {measured_by or 'none'}, and the installed segmenter's SHA-256 is "
                             f"{_segmenter_sha256()}.", fix=fix)
    return Probe(**values)
