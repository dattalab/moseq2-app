"""Tracking: which blob is the animal in each frame, and when the segmenter looks at the whole arena.

**The tracker** (``Tracker``) follows the animal in mm at its own depth, with real time steps.

- *Appearance.* Every candidate gets a score for looking like this animal. The score compares its
  area with the running reference area (``-2.2 |log(area / reference)|``, or ``-0.9`` times the same
  against the probe's median area before there is one), its 90th-percentile height with the probe's
  (penalized under ``min(15, 0.55 H)`` and over ``max(110, 2.5 H)``), and its shape. A *confident*
  candidate (mean probability at least 0.70 and peak at least 0.85) is scored for being a floating
  cable only when it reaches ``max(140, 0.9 * height clip)`` and is smaller than half the probe's
  area or longer than 3.5 times its width, gets its leap penalty capped at -1.5, and earns
  ``1.5 * (mean probability - 0.5)``. Any other candidate is scored as a cable from 85 mm when under
  1,000 mm² or longer than 3 times its width, or from 100 mm when under 2,600 mm², and gets small
  bonuses for being away from the wall and for holding depth.
- *Association.* The prediction is the last position plus half the velocity times the time step
  (at most 0.2 s). Candidates within ``min(220, max(45, 1400 * dt) * (1 + 0.5 * min(lost, 4)))`` mm
  of it are ranked by ``3 * distance / gate - appearance``. The best is refused when it looks like a
  cable or speck (as above) and scores under -2, or scores under -3.8 more than 45 mm away. Locked
  for 3 frames on a candidate scoring under -2.2 while another scores over 0, it switches to that one.
- *Reacquisition.* With no position yet, or after a time step of 0.5 s or more, it takes the best
  appearance, unless it already had the animal and the best scores under -3. After 10 lost frames it
  takes the best appearance anywhere when it scores over -1.8.
- *Velocity* is ``0.6`` of the step's (capped at 1,400 mm/s) plus ``0.4`` of the last, reset to 0 after
  a reacquisition, a lost frame or a jump over 45 mm.
- *Reference area.* The median of the last 600 accepted areas, updated when 5 are held and every
  ``REFERENCE_EVERY`` (10) after; an area over the probe's reference-area cap, or a blob whose height
  exceeds its reference-height cap (a cable fused to the animal), is not recorded.
- *Start.* The first ``BOOTSTRAP_FRAMES`` (30) frames' candidates are linked into short tracklets
  (within 65 mm, gaps up to 5 frames); the tracklet with the best ``2.5 * presence + median
  appearance + 0.6 * min(spread / 20 mm, 1)`` seeds the position and the reference area, so tracking
  never starts on a still reflection.
- *Axis.* ``AxisOrientation`` keeps the long axis within 90 degrees of the previous frame's, and when
  the animal is curled up (elongation under 1.15) moves it only part of the way.

**The scheduler** (``AnimalTracker``) runs one frame at a time. The full-arena pass runs during the
start, while the animal is lost, every ``FULL_PASS_EVERY`` (120) frames, and after a time step of
0.5 s or more; otherwise the local window runs around the prediction, and the full pass runs after it
when it found nothing, when the candidate nearest the prediction comes within 14 mm of the window's
edge (at least 4 pixels), or when that candidate's peak probability is under 0.85. It keeps the
floor's offset (``drift.FloorDrift``), each frame against its own floor, excluding the box 75 mm around the
animal's last position, and for the chosen candidate fills the holes (``holes``) and cuts the crops, the
outline heights and the soft outline's weight (``crop``) into a ``FrameResult``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from moseq2_extract.depth import timestamps
from moseq2_extract.depth.crop import crop_heights, crop_logits, crop_outline, outline_weight
from moseq2_extract.depth.drift import FloorDrift
from moseq2_extract.depth.holes import animal_patch, hole_kernels
from moseq2_extract.depth.segment import Pass, Segmenter
from moseq2_extract.depth.types import Candidate, FrameResult, Probe, Stage1

__all__ = ["BOOTSTRAP_FRAMES", "EDGE_MARGIN_MM", "FULL_PASS_EVERY", "REACQUIRE_GAP_S", "REFERENCE_EVERY",
           "AnimalTracker", "AxisOrientation", "Step", "Thresholds", "Tracker", "appearance_score",
           "choose_anchor", "confident", "confident_appearance_score", "with_neighbours"]

MIN_GATE_MM = 45.0
MAX_GATE_MM = 220.0
MAX_SPEED_MM_S = 1400.0
MAX_STEP_S = 0.20
REACQUIRE_AFTER_LOST = 10
REACQUIRE_GAP_S = 0.5
BOOTSTRAP_FRAMES = 30
FULL_PASS_EVERY = 120
EDGE_MARGIN_MM = 14.0
MIN_EDGE_MARGIN_PX = 4.0
LOW_PEAK_PROBABILITY = 0.85
AREA_HISTORY = 600
REFERENCE_EVERY = 10
EXCLUDE_PAD_MM = 75.0
_ANCHOR_GATE_MM = 65.0
_ANCHOR_MAX_GAP = 5


@dataclass(frozen=True)
class Thresholds:
    """The tracker's size-dependent values, from the probe (``from_probe``)."""

    area_prior_mm2: float
    low_height_mm: float
    high_height_mm: float
    cord_height_mm: float
    cord_area_mm2: float
    max_reference_area_mm2: float
    max_reference_height_mm: float

    @classmethod
    def from_probe(cls, probe: Probe) -> Thresholds:
        height = float(probe.height_mm)
        return cls(area_prior_mm2=float(probe.area_mm2), low_height_mm=min(15.0, 0.55 * height),
                   high_height_mm=max(110.0, 2.5 * height), cord_height_mm=max(140.0, 0.9 * probe.height_clip_mm),
                   cord_area_mm2=0.5 * float(probe.area_mm2), max_reference_area_mm2=probe.max_reference_area_mm2,
                   max_reference_height_mm=probe.max_reference_height_mm)


def confident(candidate: Candidate) -> bool:
    """Whether the segmenter is sure of ``candidate``: mean probability 0.70 and peak 0.85 or more."""
    return candidate.mean_probability >= 0.70 and candidate.max_probability >= 0.85


def _area_score(candidate: Candidate, reference: float | None, t: Thresholds) -> float:
    if reference is not None and reference > 0:
        return -2.2 * abs(math.log(max(candidate.area_mm2, 1.0) / reference))
    return -0.9 * abs(math.log(max(candidate.area_mm2, 1.0) / t.area_prior_mm2))


def appearance_score(candidate: Candidate, reference: float | None, t: Thresholds) -> float:
    """How much ``candidate`` looks like the animal, higher better, for a candidate the segmenter is not
    sure of; see the module docstring."""
    h90 = candidate.height_p90_mm
    elong = candidate.elongation
    if h90 < t.low_height_mm:
        height = -2.0 * (t.low_height_mm - h90) / 5.0
    elif h90 > t.high_height_mm:
        height = -3.0 * (h90 - t.high_height_mm) / 20.0
    else:
        height = 0.5
    cord = 0.0
    if h90 > 85.0 and (candidate.area_mm2 < 1000.0 or elong > 3.0):
        cord = -5.0
    elif h90 > 100.0 and candidate.area_mm2 < 2600.0:
        cord = -3.5
    return (_area_score(candidate, reference, t) + height + cord - 1.5 * max(0.0, elong - 3.5)
            + 0.35 * min(candidate.dist_to_wall_mm / 25.0, 1.0) + 0.3 * candidate.valid_fraction)


def confident_appearance_score(candidate: Candidate, reference: float | None, t: Thresholds) -> float:
    """``appearance_score`` for a candidate the segmenter is sure of (``confident``); see the module docstring.
    Falls back to ``appearance_score`` for any other."""
    if not confident(candidate):
        return appearance_score(candidate, reference, t)
    h90 = candidate.height_p90_mm
    elong = candidate.elongation
    if h90 < t.low_height_mm:
        height = -2.0 * (t.low_height_mm - h90) / 5.0
    elif h90 > t.high_height_mm:
        height = max(-3.0 * (h90 - t.high_height_mm) / 20.0, -1.5)
    else:
        height = 0.5
    cord = -3.5 if (h90 >= t.cord_height_mm and (candidate.area_mm2 < t.cord_area_mm2 or elong > 3.5)) else 0.0
    shape = -1.5 * max(0.0, elong - 3.6) if elong > 3.6 else 0.0
    return (_area_score(candidate, reference, t) + height + cord + shape
            + 1.5 * (candidate.mean_probability - 0.50))


def choose_anchor(buffered: Sequence[Sequence[Candidate]], t: Thresholds) -> tuple[float, float, float] | None:
    """``(x_mm, y_mm, area_mm2)`` to start tracking from, from the first frames' candidates; see the module
    docstring. None when no frame had a candidate."""
    tracklets: list[dict] = []
    for k, candidates in enumerate(buffered):
        used: set[int] = set()
        for c in candidates:
            best, best_d = -1, _ANCHOR_GATE_MM
            for i, tr in enumerate(tracklets):
                if i in used or k - tr["last"] > _ANCHOR_MAX_GAP:
                    continue
                d = math.hypot(c.x_mm - tr["x"], c.y_mm - tr["y"])
                if d < best_d:
                    best, best_d = i, d
            if best >= 0:
                tr = tracklets[best]
                tr["points"].append(c)
                tr["x"], tr["y"], tr["last"] = c.x_mm, c.y_mm, k
                used.add(best)
            else:
                tracklets.append({"points": [c], "x": c.x_mm, "y": c.y_mm, "last": k})
    if not tracklets:
        return None
    n = max(1, len(buffered))
    best_score, anchor = -1e9, None
    for tr in tracklets:
        points = tr["points"]
        appearance = float(np.median([appearance_score(c, None, t) for c in points]))
        xs = np.array([c.x_mm for c in points], dtype=np.float64)
        ys = np.array([c.y_mm for c in points], dtype=np.float64)
        spread = float(math.hypot(xs.max() - xs.min(), ys.max() - ys.min())) if len(points) >= 2 else 0.0
        score = 2.5 * (len(points) / n) + appearance + 0.6 * min(spread / 20.0, 1.0)
        if score > best_score:
            best_score = score
            anchor = (points[0].x_mm, points[0].y_mm, float(np.median([c.area_mm2 for c in points])))
    return anchor


def _wrap(angle: float) -> float:
    return ((angle + math.pi) % (2.0 * math.pi)) - math.pi


class AxisOrientation:
    """The long axis kept within 90 degrees of the previous frame's; see the module docstring."""

    def __init__(self) -> None:
        self.previous: float | None = None

    def refine(self, axis_rad: float, length_mm: float, width_mm: float) -> float:
        a = ((axis_rad + math.pi / 2.0) % math.pi) - math.pi / 2.0
        if self.previous is None:
            self.previous = a
            return a
        best, best_d = a, abs(_wrap(a - self.previous))
        for shift in (math.pi, -math.pi):
            candidate = _wrap(a + shift)
            d = abs(_wrap(candidate - self.previous))
            if d < best_d:
                best, best_d = candidate, d
        elong = length_mm / max(width_mm, 1e-3)
        if elong < 1.15:
            blend = max(0.0, (elong - 1.0) / 0.15)
            best = _wrap(self.previous + blend * _wrap(best - self.previous))
        self.previous = best
        return best


@dataclass
class Step:
    """One frame's decision: the ``selected`` candidate (None when lost), its axis, how far it was from the
    prediction (from the last position after a reacquisition, 0 for the first), and whether it was a
    reacquisition."""

    selected: Candidate | None
    angle_rad: float = math.nan
    jump_mm: float = math.nan
    reacquired: bool = False


class Tracker:
    """The confidence-aware tracker; see the module docstring.

    ``nominal_interval_s`` stands in for a time step that is missing or not positive.
    ``reference_every`` is how many recorded areas pass between updates of the reference area.
    """

    def __init__(self, thresholds: Thresholds, *, nominal_interval_s: float = 1.0 / 30.0,
                 reference_every: int = REFERENCE_EVERY):
        self.t = thresholds
        self.nominal_interval_s = float(nominal_interval_s)
        self.reference_every = max(1, int(reference_every))
        self.orientation = AxisOrientation()
        self.has_state = False
        self.x_mm = self.y_mm = self.x_px = self.y_px = 0.0
        self.vx_mm_s = self.vy_mm_s = 0.0
        self.lost_streak = 0
        self.lock_streak = 0
        self._bad_streak = 0
        self._areas: deque[float] = deque(maxlen=AREA_HISTORY)
        self._appended = 0
        self._updated_at = 0
        self._from_history = False
        self.reference_area_mm2: float | None = None

    def seed(self, x_mm: float, y_mm: float, area_mm2: float) -> None:
        """Start from ``(x_mm, y_mm)`` with reference area ``area_mm2`` (``choose_anchor``)."""
        self.has_state = True
        self.x_mm, self.y_mm = float(x_mm), float(y_mm)
        self.vx_mm_s = self.vy_mm_s = 0.0
        self.lost_streak = 0
        self.lock_streak = 2
        self.reference_area_mm2 = float(area_mm2)

    def exclude_box(self, mm_per_px: float) -> tuple[float, float, float, float] | None:
        """``(x0, y0, x1, y1)``: the image box ``EXCLUDE_PAD_MM`` around the animal's last position, for the floor
        drift; None before the first position or after more than 3 lost frames."""
        if not self.has_state or self.lost_streak > 3 or self.x_px <= 0:
            return None
        pad = EXCLUDE_PAD_MM / max(float(mm_per_px), 0.25)
        return self.x_px - pad, self.y_px - pad, self.x_px + pad, self.y_px + pad

    def _score(self, candidate: Candidate) -> float:
        return confident_appearance_score(candidate, self.reference_area_mm2, self.t)

    def _lost(self) -> Step:
        self.lost_streak += 1
        self.lock_streak = 0
        return Step(None)

    def step(self, candidates: Sequence[Candidate], dt_s: float) -> Step:
        """Choose the animal among ``candidates`` (largest first) after a time step of ``dt_s`` seconds."""
        if not candidates:
            return self._lost()
        dt_raw = float(dt_s) if (math.isfinite(dt_s) and dt_s > 0.0) else self.nominal_interval_s
        dt_raw = max(dt_raw, 1e-3)
        dt = min(dt_raw, MAX_STEP_S)
        if not self.has_state or dt_raw >= REACQUIRE_GAP_S:
            scored = sorted(((self._score(c), i) for i, c in enumerate(candidates)), key=lambda s: s[0],
                            reverse=True)
            best_score, best_i = scored[0]
            if self.has_state and best_score < -3.0:
                return self._lost()
            best = candidates[best_i]
            jump = math.hypot(best.x_mm - self.x_mm, best.y_mm - self.y_mm) if self.has_state else 0.0
            self._bad_streak = 0
            self._accept(best, dt, jump, update_velocity=False)
            return Step(best, self._axis(best), float(jump), True)

        pred_x = self.x_mm + self.vx_mm_s * dt * 0.5
        pred_y = self.y_mm + self.vy_mm_s * dt * 0.5
        gate = min(MAX_GATE_MM, max(MIN_GATE_MM, MAX_SPEED_MM_S * dt) * (1.0 + 0.5 * min(self.lost_streak, 4)))
        scores = [self._score(c) for c in candidates]
        in_gate = []
        for i, (c, score) in enumerate(zip(candidates, scores)):
            d = math.hypot(c.x_mm - pred_x, c.y_mm - pred_y)
            if d <= gate:
                in_gate.append(((d / max(gate, 1.0)) * 3.0 - score, d, i))
        chosen, distance, reacquired = -1, math.nan, False
        if in_gate:
            in_gate.sort(key=lambda g: g[0])
            _, distance, i = in_gate[0]
            c = candidates[i]
            if confident(c):
                cable = c.height_p90_mm >= self.t.cord_height_mm and (
                    c.area_mm2 < self.t.cord_area_mm2 or c.elongation > 3.5)
            else:
                cable = c.height_p90_mm > 85.0 and (c.area_mm2 < 1000.0 or c.elongation > 3.0)
            score = scores[i]
            if not ((cable and score < -2.0) or (score < -3.8 and distance > MIN_GATE_MM)):
                chosen = i
                if score < -2.2 and len(candidates) > 1:
                    best_i = int(np.argmax(scores))
                    if best_i != i and scores[best_i] > 0.0:
                        self._bad_streak += 1
                        if self._bad_streak >= 3:
                            self._bad_streak = 0
                            chosen, reacquired = best_i, True
                            distance = math.hypot(candidates[best_i].x_mm - self.x_mm,
                                                  candidates[best_i].y_mm - self.y_mm)
                    else:
                        self._bad_streak = 0
                else:
                    self._bad_streak = 0
        if chosen < 0:
            self.lost_streak += 1
            self.lock_streak = 0
            if self.lost_streak >= REACQUIRE_AFTER_LOST:
                best_i = int(np.argmax(scores))
                if scores[best_i] > -1.8:
                    chosen, reacquired = best_i, True
                    distance = math.hypot(candidates[best_i].x_mm - pred_x, candidates[best_i].y_mm - pred_y)
                    self._bad_streak = 0
        if chosen < 0:
            return Step(None)
        selected = candidates[chosen]
        self._accept(selected, dt, distance, update_velocity=not reacquired)
        return Step(selected, self._axis(selected), distance, reacquired)

    def _axis(self, c: Candidate) -> float:
        return self.orientation.refine(c.angle_rad, c.length_mm, c.width_mm)

    def _accept(self, c: Candidate, dt: float, jump: float, update_velocity: bool) -> None:
        if update_velocity and self.has_state and self.lost_streak == 0 and (not math.isfinite(jump) or jump <= 45.0):
            vx = (c.x_mm - self.x_mm) / dt
            vy = (c.y_mm - self.y_mm) / dt
            speed = math.hypot(vx, vy)
            if speed > MAX_SPEED_MM_S:
                vx *= MAX_SPEED_MM_S / speed
                vy *= MAX_SPEED_MM_S / speed
            self.vx_mm_s = 0.6 * vx + 0.4 * self.vx_mm_s
            self.vy_mm_s = 0.6 * vy + 0.4 * self.vy_mm_s
        else:
            self.vx_mm_s = self.vy_mm_s = 0.0
        self.has_state = True
        self.x_mm, self.y_mm, self.x_px, self.y_px = c.x_mm, c.y_mm, c.x_px, c.y_px
        self.lost_streak = 0
        self.lock_streak += 1
        if c.height_p90_mm > self.t.max_reference_height_mm or c.area_mm2 > self.t.max_reference_area_mm2:
            return
        self._areas.append(float(c.area_mm2))
        self._appended += 1
        due = not self._from_history or self._appended - self._updated_at >= self.reference_every
        if len(self._areas) >= 5 and due:
            self.reference_area_mm2 = float(np.median(list(self._areas)))
            self._updated_at = self._appended
            self._from_history = True


def with_neighbours(frames: Iterable[tuple[int, np.ndarray]], timestamps_ms: np.ndarray | None = None,
                    nominal_ms: float | None = None) -> Iterator[tuple[int, np.ndarray, np.ndarray | None,
                                                                       np.ndarray | None, float]]:
    """``(index, raw, previous, following, dt_s)`` for each of ``frames`` (``(index, raw)`` in order), one frame
    behind: the neighbours are None across a gap of more than ``timestamps.GAP_INTERVALS`` nominal intervals,
    and ``dt_s`` is the time since the previous frame (the nominal interval for the first or without times).

    ``timestamps_ms`` is indexed by frame index; ``nominal_ms`` defaults to its ``timestamps.nominal_interval_ms``
    (1000 / 30 without times).
    """
    if nominal_ms is None:
        nominal_ms = timestamps.nominal_interval_ms(timestamps_ms) if timestamps_ms is not None else 1000.0 / 30.0
    limit = timestamps.GAP_INTERVALS * nominal_ms

    def interval(a: int | None, b: int | None) -> float:
        if timestamps_ms is None or a is None or b is None:
            return nominal_ms
        step = float(timestamps_ms[b]) - float(timestamps_ms[a])
        return step if step > 0 else nominal_ms

    previous: tuple[int, np.ndarray] | None = None
    current: tuple[int, np.ndarray] | None = None

    def emit(following: tuple[int, np.ndarray] | None):
        index, raw = current
        before = interval(previous[0] if previous else None, index)
        after = interval(index, following[0] if following else None)
        prev_raw = previous[1] if previous is not None and before <= limit else None
        next_raw = following[1] if following is not None and after <= limit else None
        return index, raw, prev_raw, next_raw, before / 1000.0

    for item in frames:
        if current is not None:
            yield emit(item)
            previous = current
        current = item
    if current is not None:
        yield emit(None)


class AnimalTracker:
    """Segmentation, tracking, hole filling and crops, one frame at a time; see the module docstring.

    ``stage1`` should be the probe's (``probe.apply_probe``); ``session`` is the segmenter's onnxruntime
    session. ``pixel_size_mm`` is the crop's pixel, the probe's unless the project's differs.

    ``push`` takes each frame in order and returns the results (``FrameResult``) that are ready, in order: none
    during the first ``BOOTSTRAP_FRAMES`` frames, then those frames at once, then one per frame. ``finish``
    returns any still held. Until a frame's result is returned, its arrays are held, so the caller must not
    reuse them.
    """

    def __init__(self, stage1: Stage1, probe: Probe, session, *, pixel_size_mm: float | None = None,
                 nominal_interval_s: float = 1.0 / 30.0, reference_every: int = REFERENCE_EVERY):
        self.stage1 = stage1
        self.probe = probe
        self.segmenter = Segmenter(stage1, probe, session)
        self.tracker = Tracker(Thresholds.from_probe(probe), nominal_interval_s=nominal_interval_s,
                               reference_every=reference_every)
        self.drift = FloorDrift.from_stage1(stage1)
        self.kernels = hole_kernels(stage1.arena.mm_per_px)
        self.pixel_size_mm = float(probe.pixel_size_mm if pixel_size_mm is None else pixel_size_mm)
        self.size = int(probe.crop_size_px)
        self.edge_margin_px = max(MIN_EDGE_MARGIN_PX, EDGE_MARGIN_MM / self.segmenter.local_effective_mm_per_px)
        self.n_full = self.n_local = self.n_fallback = 0
        self._z_mouse = max(150.0, float(stage1.arena.floor_depth_mm) - 30.0)
        self._last_full = -FULL_PASS_EVERY - 1
        self._exclude: tuple[float, float, float, float] | None = None
        self._bootstrapped = False
        self._held: list[tuple] = []

    def push(self, index: int, raw: np.ndarray, previous: np.ndarray | None, following: np.ndarray | None,
             dt_s: float) -> list[FrameResult]:
        """Process frame ``index``; see the class docstring. ``previous`` and ``following`` are the neighbouring
        raw frames, None across a gap; ``dt_s`` is the time since the previous frame (``with_neighbours``)."""
        drift = self.drift.update(raw, exclude_box=self._exclude)
        tracker = self.tracker
        need_full = (not self._bootstrapped or not tracker.has_state or tracker.lost_streak > 0
                     or index - self._last_full >= FULL_PASS_EVERY or dt_s >= REACQUIRE_GAP_S)
        if need_full:
            found = self._full(raw, drift, index)
        else:
            dt = min(max(dt_s, 1e-3), MAX_STEP_S)
            pred_x = tracker.x_mm + tracker.vx_mm_s * dt * 0.5
            pred_y = tracker.y_mm + tracker.vy_mm_s * dt * 0.5
            intrinsics = self.stage1.intrinsics
            x_px = (pred_x * intrinsics.fx / self._z_mouse) + intrinsics.cx
            y_px = (pred_y * intrinsics.fy / self._z_mouse) + intrinsics.cy
            found = self.segmenter.local_pass(raw, drift, x_px, y_px)
            self.n_local += 1
            if self._needs_full(found, pred_x, pred_y):
                self.n_fallback += 1
                found = self._full(raw, drift, index)
        item = (index, raw, previous, following, drift, dt_s, found)
        if self._bootstrapped:
            return [self._commit(*item)]
        self._held.append(item)
        return self._release() if len(self._held) >= BOOTSTRAP_FRAMES else []

    def finish(self) -> list[FrameResult]:
        """The results still held: the frames of a recording shorter than the start."""
        return self._release() if self._held else []

    def _full(self, raw: np.ndarray, drift: float, index: int) -> Pass:
        self._last_full = index
        self.n_full += 1
        return self.segmenter.full_pass(raw, drift)

    def _needs_full(self, found: Pass, pred_x: float, pred_y: float) -> bool:
        if not found.candidates:
            return True
        nearest = min(found.candidates, key=lambda c: math.hypot(c.x_mm - pred_x, c.y_mm - pred_y))
        u0, v0, u1, v1 = nearest.box
        wu, wv = found.window
        size, margin = self.segmenter.window, self.edge_margin_px
        near_edge = (u0 - wu < margin or v0 - wv < margin or size - (u1 - wu) < margin
                     or size - (v1 - wv) < margin)
        return near_edge or nearest.max_probability < LOW_PEAK_PROBABILITY

    def _release(self) -> list[FrameResult]:
        anchor = choose_anchor([item[6].candidates for item in self._held], self.tracker.t)
        if anchor is not None:
            self.tracker.seed(*anchor)
        results = [self._commit(*item) for item in self._held]
        self._held.clear()
        self._bootstrapped = True
        return results

    def _commit(self, index, raw, previous, following, drift, dt_s, found: Pass) -> FrameResult:
        step = self.tracker.step(found.candidates, dt_s)
        chosen = step.selected
        size = self.size
        if chosen is None:
            result = FrameResult(
                index=index, lost=True, centroid_px=(math.nan, math.nan), mask=np.zeros((size, size), dtype=bool),
                crop_mm=np.zeros((size, size), dtype=np.float32), flip_channels=np.empty((0,), dtype=np.float32),
                probability=0.0, full_arena_pass=found.full_arena, drift_mm=drift, n_blobs=found.n_blobs,
                pixel_size_mm=self.pixel_size_mm, exterior_y=found.exterior_y, exterior_x=found.exterior_x)
        else:
            self._z_mouse = max(150.0, float(chosen.z_mouse_mm))
            intrinsics = self.stage1.intrinsics
            patch = animal_patch(raw, previous, following, self.stage1, drift, chosen,
                                 (found.exterior_y, found.exterior_x), clip_mm=self.probe.height_clip_mm,
                                 ceiling_mm=self.probe.ceiling_mm, kernels=self.kernels)
            crop, mask, filled = crop_heights(patch, chosen, intrinsics, size, self.pixel_size_mm)
            logits = crop_logits(found.logits, found.raw_to_logits, chosen, intrinsics, size, self.pixel_size_mm)
            result = FrameResult(
                index=index, lost=False, centroid_px=(chosen.x_px, chosen.y_px), mask=mask, crop_mm=crop,
                flip_channels=np.empty((0,), dtype=np.float32), probability=chosen.mean_probability,
                full_arena_pass=found.full_arena, candidate=chosen,
                probability_crop=(1.0 / (1.0 + np.exp(-logits))).astype(np.float32),
                max_probability=chosen.max_probability, filled=filled, filled_fraction=patch.filled_fraction,
                valid_fraction=patch.valid_fraction, axis_angle_rad=step.angle_rad, drift_mm=drift,
                jump_mm=step.jump_mm, n_blobs=found.n_blobs, pixel_size_mm=self.pixel_size_mm,
                exterior_y=found.exterior_y, exterior_x=found.exterior_x, window_px=_window_box(found),
                outline_mm=crop_outline(patch, chosen, intrinsics, size, self.pixel_size_mm),
                outline_weight=outline_weight(logits, mask))
        self._exclude = self.tracker.exclude_box(self.stage1.arena.mm_per_px)
        return result


def _window_box(found: Pass) -> tuple[float, float, float, float] | None:
    """``(x0, y0, x1, y1)``: the image box a local pass's window covered; None for a full-arena pass."""
    if found.full_arena:
        return None
    ax, tx, ay, ty = found.raw_to_logits
    rows, cols = found.logits.shape[-2:]
    return (-tx / ax, -ty / ay, (cols - tx) / ax, (rows - ty) / ay)
