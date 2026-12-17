"""How well an extraction went: the per-frame confidence written with it, its summary, and the contact sheet.

**Per frame** (``frame_qc``), written to ``results.h5``'s ``/metadata/extraction/qc``:

- ``found``: the animal was found in the frame;
- ``segmentation_probability``: the segmenter's (or the cable model's) mean probability over the animal;
- ``head_probability``: the head and tail network's probability that the head lies along the body axis;
- ``heading_confidence``: the heading model's posterior mass within 20 degrees of its heading;
- ``filled_fraction``: the share of the animal's pixels without a depth that were filled (untethered);
- ``cable_cleaned_fraction``: the share of the body the cable repair rebuilt (cabled);
- ``full_arena_pass``: the segmenter looked at the whole arena for this frame;
- ``drift_mm``: the floor drift the heights were measured with.

**The summary** (``summary``): the frames, the share with the animal and the longest stretch without it
in seconds, the frames that follow a dropped frame, the head and tail flips the heading model made,
the median heading confidence and the share of frames under ``LOW_CONFIDENCE``, the median turn of the
heading between frames before and after smoothing and the turns over 15 degrees, the floor drift's
range, the median share of the body rebuilt under a cable, and the probe's facts (the share of its
frames with an animal, a burnt-in animal, the cable it saw).

**The contact sheet** (``contact_sheet``): ``SHEET_FRAMES`` final crops taken evenly over the
recording, each with its time, above the per-frame confidence over the whole recording.
"""

from __future__ import annotations

import math
import os

import numpy as np

__all__ = ["LOW_CONFIDENCE", "SHEET_COLUMNS", "SHEET_FRAMES", "contact_sheet", "frame_qc", "sheet_indices",
           "summary"]

#: A heading confidence under this counts as a low-confidence frame.
LOW_CONFIDENCE = 0.6
#: The crops the contact sheet shows, and in how many columns.
SHEET_FRAMES = 48
SHEET_COLUMNS = 12
#: The heights, in mm, the contact sheet's crops colour from first colour to last.
SHEET_HEIGHTS_MM = (0.0, 80.0)
_TURN_JUMP_DEG = 15.0


def frame_qc(columns, heading_confidence: np.ndarray, cable_cleaned: np.ndarray, *, tethered: bool) -> dict:
    """The per-frame confidence (module docstring) from the streaming pass's ``columns`` (``loop.Columns``)."""
    out = {
        "found": np.asarray(columns.found, dtype=bool),
        "segmentation_probability": np.asarray(columns.probability, dtype=np.float32),
        "head_probability": np.where(columns.found, columns.head_probability, np.nan).astype(np.float32),
        "heading_confidence": np.asarray(heading_confidence, dtype=np.float32),
        "full_arena_pass": np.asarray(columns.full_arena, dtype=bool),
        "drift_mm": np.asarray(columns.drift_mm, dtype=np.float32),
    }
    if tethered:
        out["cable_cleaned_fraction"] = np.asarray(cable_cleaned, dtype=np.float32)
    else:
        out["filled_fraction"] = np.asarray(columns.filled_fraction, dtype=np.float32)
    return out


def _wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def _turns(angle: np.ndarray) -> np.ndarray:
    if len(angle) < 2:
        return np.zeros(0)
    step = np.degrees(np.abs(_wrap(np.diff(np.asarray(angle, dtype=np.float64)))))
    return step[np.isfinite(step)]


def _rounded(value, digits: int = 4):
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def summary(qc: dict, *, fps: float, gaps: int, flips: np.ndarray, crop_angle: np.ndarray,
            smoothed_heading: np.ndarray, probe) -> dict:
    """The run's summary (module docstring) from ``frame_qc``'s ``qc``; ``gaps`` counts the frames that follow a
    dropped frame."""
    found = qc["found"]
    n = int(found.size)
    confidence = qc["heading_confidence"][found & np.isfinite(qc["heading_confidence"])]
    raw_turns, smooth_turns = _turns(crop_angle), _turns(smoothed_heading)
    drift = qc["drift_mm"]
    out = {
        "frames": n,
        "found_fraction": _rounded(found.mean()) if n else 0.0,
        "longest_lost_seconds": _rounded(_longest_run(~found) / max(fps, 1e-6), 2),
        "frames_after_a_dropped_frame": int(gaps),
        "heading_flips": int(np.count_nonzero(flips)),
        "median_heading_confidence": _rounded(np.median(confidence)) if confidence.size else None,
        "low_confidence_fraction": _rounded(np.mean(confidence < LOW_CONFIDENCE)) if confidence.size else None,
        "median_turn_deg": _rounded(np.median(raw_turns), 2) if raw_turns.size else None,
        "median_smoothed_turn_deg": _rounded(np.median(smooth_turns), 2) if smooth_turns.size else None,
        "turns_over_15_deg": int(np.count_nonzero(raw_turns > _TURN_JUMP_DEG)),
        "smoothed_turns_over_15_deg": int(np.count_nonzero(smooth_turns > _TURN_JUMP_DEG)),
        "drift_mm": [_rounded(drift.min(), 2), _rounded(drift.max(), 2)] if n else [0.0, 0.0],
        "probe_found_fraction": _rounded(probe.found_fraction),
        "probe_burnt_in": bool(probe.burn_in),
        "probe_cable_detected": bool(probe.cable_detected),
        "probe_cable_confidence": str(probe.cable_confidence),
    }
    if "cable_cleaned_fraction" in qc:
        cleaned = qc["cable_cleaned_fraction"][found]
        out["median_cable_cleaned_fraction"] = _rounded(np.median(cleaned)) if cleaned.size else 0.0
    return out


def sheet_indices(n: int, count: int = SHEET_FRAMES) -> np.ndarray:
    """The frames the contact sheet shows: ``count`` spread evenly over ``n`` (all of them when fewer)."""
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, min(count, n)).round().astype(np.int64))


def contact_sheet(path: str | os.PathLike, crops: np.ndarray, indices: np.ndarray, qc: dict, *, fps: float,
                  title: str) -> None:
    """Write the contact sheet (module docstring) to ``path`` as a PNG: ``crops`` are the uint8 final crops of the
    frames ``indices``; ``qc`` the per-frame confidence."""
    from matplotlib.figure import Figure

    n_crops = len(indices)
    columns = SHEET_COLUMNS
    rows = max(1, math.ceil(n_crops / columns))
    figure = Figure(figsize=(columns * 1.1, rows * 1.25 + 3.2), dpi=100)
    grid = figure.add_gridspec(rows + 1, columns, height_ratios=[1.0] * rows + [2.4], hspace=0.45, wspace=0.08)
    low, high = SHEET_HEIGHTS_MM
    for j in range(rows * columns):
        axis = figure.add_subplot(grid[j // columns, j % columns])
        axis.set_axis_off()
        if j < n_crops:
            axis.imshow(crops[j], cmap="jet", vmin=low, vmax=high, interpolation="nearest")
            axis.set_title(f"{indices[j] / max(fps, 1e-6):.1f} s", fontsize=7)
    traces = figure.add_subplot(grid[rows, :])
    n = int(qc["found"].size)
    time_s = np.arange(n) / max(fps, 1e-6)
    traces.plot(time_s, qc["segmentation_probability"], lw=0.6, label="segmentation probability")
    traces.plot(time_s, qc["heading_confidence"], lw=0.6, label="heading confidence")
    if "cable_cleaned_fraction" in qc:
        traces.plot(time_s, qc["cable_cleaned_fraction"], lw=0.6, label="share rebuilt under the cable")
    lost = ~qc["found"]
    if np.any(lost):
        traces.fill_between(time_s, 0, 1, where=lost, color="0.6", alpha=0.5, step="mid", label="no animal")
    traces.set_ylim(-0.02, 1.02)
    traces.set_xlim(0, max(time_s[-1] if n else 1.0, 1e-3))
    traces.set_xlabel("time (s)")
    # above the traces, so it never hides a dip
    traces.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2, fontsize=7, ncol=4, frameon=False)
    figure.suptitle(title, fontsize=9)
    figure.savefig(os.fspath(path), format="png")
