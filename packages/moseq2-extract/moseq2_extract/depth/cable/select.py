"""Which blob of a network's body logits is the animal, and its uniform silhouette.

``select_component`` reads logits, the cable model's body channel or the segmenter's output. It
thresholds them at the logit of the probability threshold (0 for 0.5, so a pixel is body exactly
where its probability reaches 0.5) inside the pixels an animal may occupy (the arena on the grid,
dilated by one pixel, or any valid pixel), labels the 8-connected blobs and keeps those of
``MIN_AREA_PX`` to ``MAX_AREA_PX`` grid pixels. Probabilities, ``sigmoid`` of the logits clipped to
``[-20, 20]``, are computed on each kept blob's own pixels only. For each blob it measures:

- ``p``: its mean probability; ``v``: the fraction of its pixels with a valid depth; ``s``: the
  fraction on a static object; ``h90``: the 90th percentile of its valid pixels' heights (0 when
  none is valid).
- **Dead hole:** ``v < 0.08`` with ``h90 < 6`` mm, or ``s > 0.45`` with ``v < 0.25``: a blob of
  missing depth, not an animal.
- **Appearance score:** ``-1.8 * |ln(area / reference)|`` when the running reference area exceeds 20
  pixels, else ``-0.6 * |ln(area / 420)|``; plus ``2.5 * (p - 0.5)``; plus
  ``1.6 * min(v, 0.6) - 2.5 * s``; plus 0.6 when ``h90 >= 10`` mm, else -1.5.

With no previous position, the best-scoring blob that is not a dead hole, preferring those with
``v >= 0.20`` and ``h90 >= 8`` mm. With one, among the blobs that are not dead holes (all of them
when every blob is one), those within ``gate_px`` of it, ranked by ``2.5 * distance / gate_px`` minus
the score; when none is within the gate, the best-scoring blob that is not a dead hole. The cable
model's window is centred on the tracked animal, so its previous position is the window's centre and
the gate is ``GATE_PX`` (42 pixels).

``ReferenceArea`` is the running reference: each frame whose chosen blob has a mean probability over
0.72 and fewer than 1,800 pixels adds its area, and the 20th addition and every 10th after it set
the reference to the median of the last 400 areas added.

``silhouette_moments`` measures the chosen blob with every pixel weighted equally: centroid; the
second central moments ``mu20``, ``mu02``, ``mu11``; their eigenvalues ``l1 >= l2``; length
``4 * sqrt(l1)`` and width ``4 * sqrt(l2)`` in pixels; the axis ``0.5 * atan2(2 * mu11, mu20 - mu02)``;
and the elongation ``sqrt(l2 / l1)``. All NaN for a blob of fewer than 10 pixels.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from moseq2_extract.depth import model_contract as mc

__all__ = ["GATE_PX", "MAX_AREA_PX", "MIN_AREA_PX", "ReferenceArea", "Selection", "logit", "select_component",
           "silhouette_moments"]

MIN_AREA_PX = 35
MAX_AREA_PX = 3200
#: How far the animal may be from the window's centre and still be ranked by distance, in grid pixels.
GATE_PX = 42.0
_DEFAULT_AREA_PX = 420.0

_REFERENCE_MIN_PROBABILITY = 0.72
_REFERENCE_MAX_AREA_PX = 1800
_REFERENCE_HISTORY = 400
_REFERENCE_FIRST = 20
_REFERENCE_EVERY = 10
_MIN_MOMENT_PX = 10
_LOGIT_CLIP = 20.0


@dataclass
class Selection:
    """The chosen blob: ``mask`` (bool, over the logits' grid), its ``centre`` ``(x, y)`` (or the
    previous position when nothing was chosen), its mean ``probability`` and its highest
    ``max_probability`` (0 when nothing was chosen), and ``n_blobs``, the blobs within the area range."""

    mask: np.ndarray
    centre: tuple[float, float] | None
    probability: float
    n_blobs: int
    max_probability: float = 0.0


@dataclass
class _Blob:
    label: int
    x: float
    y: float
    score: float
    distance: float
    probability: float
    dead: bool
    valid_fraction: float
    height_p90: float
    box: tuple[slice, slice]
    max_probability: float


def logit(probability: float) -> float:
    """The logit at which a pixel's probability reaches ``probability``."""
    return math.log(probability / (1.0 - probability))


def select_component(logits: np.ndarray, previous: tuple[float, float] | None, reference_area: float | None,
                     *, allow: np.ndarray, height_mm: np.ndarray, valid: np.ndarray, static: np.ndarray,
                     gate_px: float = GATE_PX, threshold: float = mc.CABLE_BODY_PROBABILITY,
                     min_area: int = MIN_AREA_PX, max_area: int = MAX_AREA_PX) -> Selection:
    """The blob of ``logits`` that is the animal (module docstring); ``threshold`` is the probability a
    body pixel reaches.

    ``allow``: bool, the pixels an animal may occupy. ``height_mm``: float32 heights. ``valid``: bool,
    pixels with a valid depth. ``static``: bool, static objects. All over ``logits``' grid.
    """
    body = (logits >= logit(threshold)) & allow
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    empty = np.zeros_like(body)
    if n_labels <= 1:
        return Selection(empty, previous, 0.0, 0)

    blobs: list[_Blob] = []
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        u0, v0 = int(stats[label, cv2.CC_STAT_LEFT]), int(stats[label, cv2.CC_STAT_TOP])
        box = (slice(v0, v0 + int(stats[label, cv2.CC_STAT_HEIGHT])),
               slice(u0, u0 + int(stats[label, cv2.CC_STAT_WIDTH])))
        pixels = labels[box] == label
        p = _sigmoid(logits[box][pixels])
        mean_p = float(p.mean())
        x, y = float(centroids[label, 0]), float(centroids[label, 1])
        on_valid = valid[box][pixels]
        v_frac = float(on_valid.mean())
        s_frac = float(static[box][pixels].mean())
        valid_heights = height_mm[box][pixels][on_valid]
        h90 = float(np.percentile(valid_heights, 90)) if valid_heights.size else 0.0
        dead = (v_frac < 0.08 and h90 < 6.0) or (s_frac > 0.45 and v_frac < 0.25)
        if reference_area and reference_area > 20:
            area_term = -1.8 * abs(math.log(max(area, 1.0) / reference_area))
        else:
            area_term = -0.6 * abs(math.log(max(area, 1.0) / _DEFAULT_AREA_PX))
        depth_term = 1.6 * min(v_frac, 0.6) - 2.5 * s_frac + (0.6 if h90 >= 10.0 else -1.5)
        score = area_term + 2.5 * (mean_p - 0.5) + depth_term
        distance = math.hypot(x - previous[0], y - previous[1]) if previous is not None else 0.0
        blobs.append(_Blob(label, x, y, score, distance, mean_p, dead, v_frac, h90, box, float(p.max())))
    n_blobs = len(blobs)
    if not blobs:
        return Selection(empty, previous, 0.0, n_blobs)

    real = [b for b in blobs if not b.dead]
    if previous is None:
        settled = [b for b in real if b.valid_fraction >= 0.20 and b.height_p90 >= 8.0]
        pool = settled if settled else real
        if not pool:
            return Selection(empty, None, 0.0, n_blobs)
        pool.sort(key=lambda b: b.score, reverse=True)
        best = pool[0]
    else:
        pool = real if real else blobs
        gated = [b for b in pool if b.distance <= gate_px]
        if gated:
            gated.sort(key=lambda b: (b.distance / max(gate_px, 1.0)) * 2.5 - b.score)
            best = gated[0]
        else:
            if not real:
                return Selection(empty, previous, 0.0, n_blobs)
            real.sort(key=lambda b: b.score, reverse=True)
            best = real[0]
    mask = np.zeros_like(body)
    mask[best.box] = labels[best.box] == best.label
    return Selection(mask, (best.x, best.y), best.probability, n_blobs, best.max_probability)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -_LOGIT_CLIP, _LOGIT_CLIP)))


class ReferenceArea:
    """The running reference area, in grid pixels (module docstring); ``value`` is None until the first
    update sets it."""

    def __init__(self) -> None:
        self._areas: deque[float] = deque(maxlen=_REFERENCE_HISTORY)
        self._added = 0
        self.value: float | None = None

    def update(self, area_px: int, probability: float) -> None:
        """Add a frame's chosen blob."""
        if probability > _REFERENCE_MIN_PROBABILITY and area_px < _REFERENCE_MAX_AREA_PX:
            self._areas.append(float(area_px))
            self._added += 1
            if self._added >= _REFERENCE_FIRST and self._added % _REFERENCE_EVERY == 0:
                self.value = float(np.median(np.asarray(self._areas)))

    def state(self) -> dict:
        """What a resumed run needs to continue the reference exactly."""
        return {"areas": list(self._areas), "added": self._added, "value": self.value}

    @classmethod
    def from_state(cls, state: dict) -> ReferenceArea:
        """The reference ``state()`` saved."""
        reference = cls()
        reference._areas.extend(float(a) for a in state["areas"])
        reference._added = int(state["added"])
        reference.value = None if state["value"] is None else float(state["value"])
        return reference


def silhouette_moments(mask: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """``(x, y, length_px, width_px, axis_rad, elongation)`` of ``mask`` (module docstring)."""
    ys, xs = np.nonzero(mask)
    if xs.size < _MIN_MOMENT_PX:
        return (math.nan,) * 6
    n = float(xs.size)
    x = float(xs.sum() / n)
    y = float(ys.sum() / n)
    dx = xs - x
    dy = ys - y
    mu20 = float((dx * dx).sum() / n)
    mu02 = float((dy * dy).sum() / n)
    mu11 = float((dx * dy).sum() / n)
    spread = math.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11))
    l1 = max(0.5 * (mu20 + mu02 + spread), 1e-6)
    l2 = max(0.5 * (mu20 + mu02 - spread), 1e-6)
    return x, y, 4.0 * math.sqrt(l1), 4.0 * math.sqrt(l2), 0.5 * math.atan2(2.0 * mu11, mu20 - mu02), math.sqrt(l2 / l1)
