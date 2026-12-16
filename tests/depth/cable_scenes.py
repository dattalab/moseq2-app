"""Synthetic sessions for the cabled track's tests, and stand-ins for its network and its probe.

``ego_session`` is a run of crops already turned to face ``+x``, as the repair sees them: an oval body
whose length and width breathe over time, a dome of heights 6 to 48 mm, and, in the last part of the
session, a 5-pixel strip of cable at 145 mm sweeping back and forth across it. Every array is
seeded, so a session is the same on every run.

``crop_flags`` packs masks into the crop flags ``frame.CabledFrame`` writes, and ``frame_stats`` reads
the per-frame scalars the repair's fit needs off a session, as ``cabled_frame`` computes them.

``StubSession`` stands in for the cable model's onnxruntime session: its logits are a fixed function
of each window alone, so tests of batching see what a real network does with a window whatever
batch it shares.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from moseq2_extract.depth.cable.frame import FLAG_BODY, FLAG_CABLE, FLAG_EXTERIOR, FLAG_SEED, exterior_touch
from moseq2_extract.depth.cable.repair import FrameStats
from moseq2_extract.depth.types import Probe

SIZE = 80


def ego_session(n_frames: int = 120, cable_fraction: float = 0.5, strip_half_width: float = 2.5):
    """``(truth, heights, body, cable)``: float32 and bool ``(n_frames, 80, 80)``; the cable lies on the last
    ``cable_fraction`` of the frames."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    truth = np.zeros((n_frames, SIZE, SIZE), dtype=np.float32)
    body = np.zeros((n_frames, SIZE, SIZE), dtype=bool)
    cable = np.zeros((n_frames, SIZE, SIZE), dtype=bool)
    for t in range(n_frames):
        rx = 16.0 + 3.0 * np.sin(2.0 * np.pi * t / 40.0)
        ry = 9.0 + 1.5 * np.cos(2.0 * np.pi * t / 30.0)
        r2 = ((xx - 40.0) / rx) ** 2 + ((yy - 40.0) / ry) ** 2
        inside = r2 <= 1.0
        truth[t] = np.where(inside, 42.0 * np.sqrt(np.maximum(0.0, 1.0 - r2)) + 6.0, 0.0)
        body[t] = inside
        if t >= int(n_frames * (1.0 - cable_fraction)):
            x_c = 40.0 + 6.0 * np.sin(2.0 * np.pi * t / 25.0)
            cable[t] = inside & (np.abs(xx - x_c) <= strip_half_width)
    heights = np.where(cable, 145.0, truth).astype(np.float32)
    return truth, heights, body, cable


def crop_flags(body, cable=None, seed=None, exterior=None) -> np.ndarray:
    """uint8 crop flags from bool masks (``frame`` module docstring, step 5)."""
    flags = body.astype(np.uint8) * FLAG_BODY
    for mask, bit in ((cable, FLAG_CABLE), (seed, FLAG_SEED), (exterior, FLAG_EXTERIOR)):
        if mask is not None:
            flags |= mask.astype(np.uint8) * bit
    return flags


def frame_stats(heights, flags, found=None) -> FrameStats:
    """The fit's per-frame scalars for a session, as ``cabled_frame`` computes them."""
    body = (flags & FLAG_BODY) > 0
    cable = ((flags & FLAG_CABLE) > 0) & body
    exterior = (flags & FLAG_EXTERIOR) > 0
    n = len(flags)
    found = np.ones(n, dtype=bool) if found is None else np.asarray(found, dtype=bool)
    touch = np.array([bool(np.any(exterior[t]) and np.any(body[t]) and np.any(exterior_touch(exterior[t], body[t])))
                      for t in range(n)], dtype=bool)
    return FrameStats(found=found, body_px=body.sum(axis=(1, 2)).astype(np.float32),
                      cable_px=cable.sum(axis=(1, 2)).astype(np.float32),
                      max_height_mm=np.where(body, heights, 0.0).max(axis=(1, 2)).astype(np.float32)
                      if n else np.zeros(0, np.float32), exterior_touch=touch)


def reader(heights, flags):
    """A ``fit_repair_model`` reader over in-memory crops."""
    return lambda indices: (heights[indices].astype(np.float32), flags[indices])


def probe(*, grid_scale=1.0, length_mm=58.0, width_mm=28.0, height_mm=40.0, area_mm2=1200.0, pixel_size_mm=2.0):
    """A mouse's ``Probe`` with the measurements given."""
    return Probe(grid_scale=grid_scale, pixel_size_mm=pixel_size_mm, crop_size_px=80, area_mm2=area_mm2,
                 length_mm=length_mm, width_mm=width_mm, height_mm=height_mm, length_p95_mm=length_mm * 1.2,
                 height_clip_mm=150.0, ceiling_mm=200.0, min_area_mm2=180.0, max_area_mm2=4200.0,
                 max_reference_area_mm2=2640.0, max_reference_height_mm=90.0, min_seed_area_mm2=150.0, pup=False,
                 zoom=1.0, cable_score=0.6, cable_detected=True, burn_in=False, n_frames=24, n_found=24,
                 n_found_rat_scale=0)


class StubSession:
    """The cable model's session, standing in: each window's logits depend on that window alone.

    Logit 0 is ``8 * (height channel at the centre frame) - 1``, logit 1 is the wall channel times 4,
    logit 2 is the mean of the five height channels; ``batches`` records each batch's size and, with
    ``keep_inputs``, ``inputs`` a copy of each batch.
    """

    def __init__(self, keep_inputs: bool = False):
        self.batches: list[int] = []
        self.keep_inputs = keep_inputs
        self.inputs: list[np.ndarray] = []

    def get_inputs(self):
        return [SimpleNamespace(name="x", shape=["batch", 11, 128, 128])]

    def run(self, names, feeds):
        x = feeds["x"]
        self.batches.append(int(x.shape[0]))
        if self.keep_inputs:
            self.inputs.append(x.copy())
        y = np.empty((x.shape[0], 3, x.shape[2], x.shape[3]), dtype=np.float32)
        y[:, 0] = 8.0 * x[:, 2] - 1.0
        y[:, 1] = 4.0 * x[:, 10]
        y[:, 2] = x[:, :5].mean(axis=1)
        return [y]
