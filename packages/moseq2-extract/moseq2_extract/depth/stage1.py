"""Stage 1: everything about a recording that the per-frame stages read, built once from its sample frames.

``build_stage1`` checks the depth units, builds the background from the sample frames, finds the
arena in it, and builds the 3D arena membership test and the height background. The arena and the
3D test always work from the quantile background, which keeps the walls; ``background_mode``
decides only what heights and the floor drift are measured against:

- ``"quantile"``: the background itself;
- ``"plane"``: the floor plane inside the arena and the background outside it. A background with the
  animal burnt in (it sat still for most of the recording) then still gives the animal its full
  height, at the cost of no longer subtracting objects standing on the floor.

``use_floor_plane_background`` switches a built ``Stage1`` to ``"plane"``, for when the probe finds
the animal burnt in.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from moseq2_extract.depth.background import compute_background
from moseq2_extract.depth.geometry import detect_arena
from moseq2_extract.depth.heights import height_background
from moseq2_extract.depth.intrinsics import check_depth_units
from moseq2_extract.depth.roi3d import build_roi3d
from moseq2_extract.depth.types import Arena, Intrinsics, Stage1

__all__ = ["BACKGROUND_MODES", "build_stage1", "effective_background", "use_floor_plane_background"]

BACKGROUND_MODES = ("quantile", "plane")


def effective_background(background_mm: np.ndarray, arena: Arena, mode: str) -> np.ndarray:
    """What heights are measured against under ``mode``; see the module docstring."""
    if mode == "plane":
        return np.where(arena.mask, arena.floor_plane_mm, background_mm).astype(np.float32)
    if mode == "quantile":
        return background_mm
    raise ValueError(f"background mode {mode!r} is not one of {BACKGROUND_MODES}")


def build_stage1(samples: np.ndarray, intrinsics: Intrinsics, recording: str = "the recording",
                 background_mode: str = "quantile") -> Stage1:
    """Stage 1 of a recording from its ``(K, H, W)`` uint16 sample frames; see the module docstring.

    ``recording`` names the recording in the errors: ``intrinsics.DepthUnitsError`` when the depths are
    not millimeters, ``geometry.ArenaNotFoundError`` when no arena floor is found.
    """
    check_depth_units(recording, samples)
    background = compute_background(samples)
    arena = detect_arena(background.depth_mm, intrinsics, recording)
    roi3d = build_roi3d(background.depth_mm, arena, intrinsics, valid_fraction=background.valid_fraction)
    effective = effective_background(background.depth_mm, arena, background_mode)
    height_bg, height_valid = height_background(effective, arena.mask, arena.floor_plane_mm)
    return Stage1(intrinsics=intrinsics, background=background, arena=arena, roi3d=roi3d,
                  background_mode=background_mode, effective_background_mm=effective,
                  height_background_mm=height_bg, height_background_valid=height_valid)


def use_floor_plane_background(stage1: Stage1) -> Stage1:
    """``stage1`` with heights and drift measured against the floor plane inside the arena (``"plane"``)."""
    effective = effective_background(stage1.background.depth_mm, stage1.arena, "plane")
    height_bg, height_valid = height_background(effective, stage1.arena.mask, stage1.arena.floor_plane_mm)
    return replace(stage1, background_mode="plane", effective_background_mm=effective,
                   height_background_mm=height_bg, height_background_valid=height_valid)
