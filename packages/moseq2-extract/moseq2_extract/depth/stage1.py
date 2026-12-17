"""Stage 1: everything about a recording that the per-frame stages read, built once from its sample frames.

``build_stage1`` checks the depth units, builds the background from the sample frames, finds the
arena in it, finds the burnt-in patch, and builds the 3D arena membership test and the height
background. The arena and the 3D test always work from the quantile background, which keeps the
walls; ``background_mode`` decides only what heights and the floor drift are measured against:

- ``"quantile"``: the background itself;
- ``"plane_over_burn_in"``: the floor plane over the burnt-in patch and the background everywhere
  else, so an animal burnt into the background gets its full height back while objects standing on
  the floor are still subtracted.

The burnt-in patch (``burnt_in_patch``) is where the background holds something raised that moved
away during the recording. Inside the arena's static-object mask (background over 15 mm above the
floor plane), a pixel is vacated when at least ``max(2, 1%)`` of the sample frames hold a depth within
``FLOOR_SEEN_MM`` (10 mm) of the floor plane there. The vacated pixels are opened with a 2 mm disk,
pieces under ``MIN_PATCH_MM2`` (100 mm²) are dropped (the rim of an object, where depths flicker
between the object and the floor), and what is left is grown by ``PATCH_GROW_MM`` (10 mm) inside the
arena, to take in the animal's lower edge, without reaching into the rest of the static-object mask.
An object that never moves shows no floor in any sample and stays in the background; so does an
animal that never left its spot.

The crop's background and the wall's curved foot (``heights.wall_fillet``) follow the height background,
so they are built with it.

``use_floor_plane_over_burn_in`` switches a built ``Stage1`` to ``"plane_over_burn_in"``; the probe makes
the switch when it finds the animal burnt in.
"""

from __future__ import annotations

from dataclasses import replace

import math

import cv2
import numpy as np

from moseq2_extract.depth.background import MAX_DEPTH_MM, compute_background
from moseq2_extract.depth.geometry import detect_arena, disk
from moseq2_extract.depth.heights import height_background, wall_fillet
from moseq2_extract.depth.intrinsics import check_depth_units
from moseq2_extract.depth.roi3d import build_roi3d
from moseq2_extract.depth.types import Arena, Background, Intrinsics, Roi3D, Stage1

__all__ = ["BACKGROUND_MODES", "FLOOR_SEEN_MM", "MIN_PATCH_MM2", "PATCH_GROW_MM", "build_stage1", "burnt_in_patch",
           "effective_background", "use_floor_plane_over_burn_in"]

BACKGROUND_MODES = ("quantile", "plane_over_burn_in")
#: A sample frame shows the floor at a pixel when its depth there is within this of the floor plane, in mm.
FLOOR_SEEN_MM = 10.0
#: A burnt-in patch needs the floor seen in at least this many sample frames, and this fraction of them.
FLOOR_SEEN_MIN_SAMPLES = 2
FLOOR_SEEN_MIN_FRACTION = 0.01
#: Vacated pieces smaller than this are the flickering rim of an object, not an animal, in mm².
MIN_PATCH_MM2 = 100.0
#: The patch grows by this much inside the arena to take in the animal's lower edge, in mm.
PATCH_GROW_MM = 10.0
_PATCH_OPEN_MM = 2.0


def effective_background(background_mm: np.ndarray, arena: Arena, mode: str,
                         burnt_in: np.ndarray | None = None) -> np.ndarray:
    """What heights are measured against under ``mode``; see the module docstring. ``burnt_in`` is the
    burnt-in patch, needed for ``"plane_over_burn_in"``."""
    if mode == "plane_over_burn_in":
        if burnt_in is None:
            raise ValueError("background mode 'plane_over_burn_in' needs the burnt-in patch")
        return np.where(burnt_in, arena.floor_plane_mm, background_mm).astype(np.float32)
    if mode == "quantile":
        return background_mm
    raise ValueError(f"background mode {mode!r} is not one of {BACKGROUND_MODES}")


def burnt_in_patch(samples: np.ndarray, arena: Arena) -> np.ndarray:
    """bool ``(H, W)``: where the background holds something raised that moved away during the recording,
    from the ``(K, H, W)`` sample frames the background was built from; see the module docstring."""
    static = arena.static_object_mask
    if not np.any(static):
        return np.zeros(static.shape, dtype=bool)
    ys, xs = np.nonzero(static)
    depths = np.asarray(samples)[:, ys, xs].astype(np.float32)
    near_plane = np.abs(depths - arena.floor_plane_mm[ys, xs]) <= FLOOR_SEEN_MM
    on_floor = (depths > 0.0) & (depths < MAX_DEPTH_MM) & near_plane
    need = max(FLOOR_SEEN_MIN_SAMPLES, math.ceil(FLOOR_SEEN_MIN_FRACTION * len(depths)))
    vacated = np.zeros(static.shape, dtype=np.uint8)
    vacated[ys, xs] = np.count_nonzero(on_floor, axis=0) >= need
    mm_px = max(arena.mm_per_px, 0.25)
    opened = cv2.morphologyEx(vacated, cv2.MORPH_OPEN, disk(round(_PATCH_OPEN_MM / mm_px)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] * mm_px * mm_px >= MIN_PATCH_MM2
    keep[0] = False
    core = keep[labels]
    if not np.any(core):
        return core
    grown = cv2.dilate(core.astype(np.uint8), disk(round(PATCH_GROW_MM / mm_px))) > 0
    return grown & arena.mask & ~(static & ~core)


def build_stage1(samples: np.ndarray, intrinsics: Intrinsics, recording: str = "the recording",
                 background_mode: str = "quantile") -> Stage1:
    """Stage 1 of a recording from its ``(K, H, W)`` uint16 sample frames; see the module docstring.

    ``recording`` names the recording in the errors: ``intrinsics.DepthUnitsError`` when the depths are
    not millimeters, ``geometry.ArenaNotFoundError`` when no arena floor is found.
    """
    check_depth_units(recording, samples)
    background = compute_background(samples)
    arena = detect_arena(background.depth_mm, intrinsics, recording)
    burnt_in = burnt_in_patch(samples, arena)
    roi3d = build_roi3d(background.depth_mm, arena, intrinsics, valid_fraction=background.valid_fraction)
    return Stage1(intrinsics=intrinsics, background=background, arena=arena, roi3d=roi3d,
                  burnt_in_patch=burnt_in, **_measured_against(background, arena, roi3d, background_mode, burnt_in))


def use_floor_plane_over_burn_in(stage1: Stage1) -> Stage1:
    """``stage1`` with heights and drift measured against the floor plane over the burnt-in patch and the
    background elsewhere (``"plane_over_burn_in"``)."""
    return _with_mode(stage1, "plane_over_burn_in")


def _with_mode(stage1: Stage1, mode: str) -> Stage1:
    return replace(stage1, **_measured_against(stage1.background, stage1.arena, stage1.roi3d, mode,
                                               stage1.burnt_in_patch))


def _measured_against(background: Background, arena: Arena, roi3d: Roi3D, mode: str,
                      burnt_in: np.ndarray) -> dict:
    """``Stage1``'s fields that follow ``mode``: the effective and height backgrounds, the crop's background
    and the wall's curved foot."""
    effective = effective_background(background.depth_mm, arena, mode, burnt_in)
    height_bg, height_valid = height_background(effective, arena.mask, arena.floor_plane_mm)
    crop_bg, fillet, ramp_start = wall_fillet(height_bg, arena.floor_plane_mm, arena.mask, arena.dist_to_wall_mm,
                                              arena.static_object_mask, roi3d.static_wall, background.noise_sd_mm)
    return {"background_mode": mode, "effective_background_mm": effective, "height_background_mm": height_bg,
            "height_background_valid": height_valid, "crop_background_mm": crop_bg, "fillet_mm": fillet,
            "fillet_ramp_start_mm": ramp_start}
