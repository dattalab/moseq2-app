"""The 360 degree heading of every frame, from the body axis and the head and tail network, over the recording.

The axis says where the body points modulo 180 degrees; the network says, frame by frame, how likely
the head lies along it. Neither is enough alone: the axis cannot tell head from tail, and the
network is unreliable when the animal is curled up. A hidden Markov model over ``K`` (180) heading
states, one per 2 degrees, combines them over the whole recording with a forward-backward pass.

**Emissions.** With ``e = width / length`` the elongation and ``A = (1 - e^2) / (1 + e^2)`` its
anisotropy (1 for a line, 0 for a circle), a frame's log-likelihood of heading ``h`` given axis
``theta`` is a mixture of an axial von Mises and a uniform floor,
``log((1 - eps) * exp(c A cos(2 (h - theta))) / (pi I0(c A)) + eps / pi)``, with ``eps`` running from
``eps_elong`` for a line to ``eps_round`` for a circle, plus the network's vote
``s * cos(h - theta)``, where ``s = 0.5 * lam * logit(pt)`` and ``pt`` is the network's probability
calibrated by the reliability table for the frame's confidence and elongation. A round frame
therefore neither pulls the heading towards its axis nor votes much on polarity. Frames without an
axis (lost, or no elongation) have a flat emission. Emissions are built ``SLAB`` frames at a time,
each frame's shifted by its own maximum, so the likelihoods stay in range without a log-space pass.

**Transitions.** Between consecutive frames the heading turns by a von Mises step capped at 45
degrees: a narrow one (``kappa_n``, estimated per recording from how much the axis of elongated
frames turns between frames, as a standard deviation of 1.5 to 4 degrees) mixed with a wide one
(``kappa_w``) at weight ``w``, which runs from ``w_elong`` for a line to ``w_round`` for a circle.
Across a gap in the timestamps of more than 1.8 frame intervals the step is a broad uncapped von
Mises (kappa 3); across one of more than 8, any heading is equally likely.

**Pass.** The forward pass keeps the normalized forward vector of every frame (``T x K`` float64,
311 MB at 216,000 frames, the only array that grows with the recording); the backward pass rebuilds
the emissions slab by slab rather than keeping them, normalizes the backward vector by its maximum
at every step so it stays in ``[0, 1]``, and writes each frame's posterior over the forward vector.
The transition matrix is circulant and applied as one dense product against the stacked narrow and
wide kernels, so entries beyond the 45 degree cap stay exactly zero.

**Readout.** Each frame's heading is the circular mean of the posterior within 30 degrees of its
mode, in ``[0, 2 pi)``; its confidence, the posterior mass within 20 degrees of the mode. A frame
without an axis has neither (NaN). ``flips`` marks the frames whose heading points opposite the
axis angle given.

The constants (``c``, the kernels' ``kappa``, ``w``, ``eps``, ``lam``, the reliability table) are
the flip network's calibration (``models.flip_calibration``), fixed when it was trained.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, i1e

__all__ = ["K", "SLAB", "HeadingResult", "elongation", "estimate_turn_kappa", "frame_intervals", "heading_hmm"]

#: Heading states, evenly spaced over 360 degrees.
K = 180
#: Frames per slab when building the emissions.
SLAB = 8192
#: The heading is the posterior's circular mean within this many degrees of its mode.
MEAN_HALF_DEG = 30.0
#: The confidence is the posterior mass within this many degrees of its mode.
CONFIDENCE_HALF_DEG = 20.0
#: A step over more than this many frame intervals widens the turn; over more than ``RESET_GAP``, resets it.
WIDEN_GAP = 1.8
RESET_GAP = 8.0
#: The broad turn across a widened gap, uncapped.
GAP_KAPPA = 3.0
#: ``kappa_n`` when the recording is too short or has too few elongated frames to estimate it.
DEFAULT_TURN_KAPPA = 680.0
_TURN_SD_DEG = (1.5, 4.0)
#: Robust spread (median absolute turn) to standard deviation, for the axis turns of elongated frames.
_MAD_TO_SD = 1.70
_ELONGATED = 0.60
_MIN_FRAMES_FOR_KAPPA = 30
_MIN_TURNS_FOR_KAPPA = 25
_PT_CLIP = 1e-6


@dataclass(frozen=True)
class HeadingResult:
    """One recording's headings (module docstring).

    ``heading``: float32 radians in ``[0, 2 pi)``, NaN where the frame had no axis. ``confidence``:
    float32 posterior mass within 20 degrees of the mode, NaN likewise. ``flips``: bool, the heading
    points opposite the axis angle given. ``turn_kappa``: the narrow turn's ``kappa_n`` used.
    ``log_likelihood``: the model's log marginal likelihood of the recording.
    """

    heading: np.ndarray
    confidence: np.ndarray
    flips: np.ndarray
    turn_kappa: float
    log_likelihood: float


def elongation(length_mm: np.ndarray, width_mm: np.ndarray) -> np.ndarray:
    """float64 ``width / length`` in ``[0, 1]`` (length floored at 1e-6 mm); NaN where either is NaN."""
    length = np.asarray(length_mm, dtype=np.float64)
    width = np.asarray(width_mm, dtype=np.float64)
    return np.clip(width / np.maximum(length, 1e-6), 0.0, 1.0)


def frame_intervals(timestamps_ms: np.ndarray) -> np.ndarray:
    """float64 ms from each frame's predecessor to it; NaN for the first frame."""
    ts = np.asarray(timestamps_ms, dtype=np.float64)
    out = np.full(ts.shape, np.nan, dtype=np.float64)
    out[1:] = np.diff(ts)
    return out


def _anisotropy(e: np.ndarray) -> np.ndarray:
    a = (1.0 - e * e) / (1.0 + e * e)
    a = np.where(np.isfinite(a), a, 0.0)
    return np.clip(a, 0.0, 1.0)


def _kappa_to_sd_deg(kappa: float) -> float:
    r = float(i1e(kappa) / i0e(kappa))
    r = min(max(r, 1e-12), 1.0 - 1e-12)
    return math.degrees(math.sqrt(-2.0 * math.log(r)))


def _sd_deg_to_kappa(sd_deg: float) -> float:
    return float(brentq(lambda k: _kappa_to_sd_deg(k) - float(sd_deg), 1e-3, 1e6))


def _von_mises_kernel(kappa: float, cap_deg: float | None) -> np.ndarray:
    """The turn distribution over the ``K`` heading differences, zero beyond ``cap_deg``, summing to 1."""
    grid = 2.0 * np.pi * np.arange(K, dtype=np.float64) / K
    lk = float(kappa) * np.cos(grid)
    k = np.exp(lk - lk.max())
    if cap_deg is not None:
        dist = np.degrees(np.minimum(grid, 2.0 * np.pi - grid))
        k = np.where(dist <= float(cap_deg) + 1e-9, k, 0.0)
    total = k.sum()
    if total <= 0.0:
        k = np.zeros(K, dtype=np.float64)
        k[0] = 1.0
        return k
    return k / total


def _circulant(kernel: np.ndarray) -> np.ndarray:
    idx = (np.arange(K)[None, :] - np.arange(K)[:, None]) % K
    return kernel[idx]


def estimate_turn_kappa(axis_rad: np.ndarray, e: np.ndarray, intervals_ms: np.ndarray,
                        nominal_interval_ms: float) -> float:
    """The narrow turn's ``kappa_n`` for this recording (module docstring, Transitions).

    From consecutive pairs of frames that both have an axis and are elongated (``e`` under 0.6) and
    are one frame interval apart (within half of one), the median absolute axis turn modulo 180
    degrees times 1.7, clipped to 1.5-4 degrees, as a von Mises concentration. ``DEFAULT_TURN_KAPPA``
    with fewer than 30 frames or 25 such pairs.
    """
    th = np.asarray(axis_rad, dtype=np.float64)
    el = np.asarray(e, dtype=np.float64)
    if len(th) < _MIN_FRAMES_FOR_KAPPA:
        return DEFAULT_TURN_KAPPA
    ok = np.isfinite(th[1:]) & np.isfinite(th[:-1]) & np.isfinite(el[1:]) & np.isfinite(el[:-1])
    ok &= np.maximum(el[1:], el[:-1]) < _ELONGATED
    dt = np.asarray(intervals_ms[1:], dtype=np.float64)
    ok &= np.isfinite(dt) & (dt > 0.5 * nominal_interval_ms) & (dt < 1.5 * nominal_interval_ms)
    if int(ok.sum()) < _MIN_TURNS_FOR_KAPPA:
        return DEFAULT_TURN_KAPPA
    turn = np.angle(np.exp(2j * (th[1:][ok] - th[:-1][ok]))) * 0.5
    mad_deg = float(np.median(np.abs(np.degrees(turn))))
    return _sd_deg_to_kappa(float(np.clip(mad_deg * _MAD_TO_SD, *_TURN_SD_DEG)))


def _calibrated(p: np.ndarray, e: np.ndarray, table: Mapping) -> np.ndarray:
    """The network's probability through the reliability table, per confidence and elongation bin."""
    conf = np.maximum(p, 1.0 - p)
    conf_edges = np.asarray(table["conf_edges"], dtype=np.float64)
    elong_edges = np.asarray(table["elong_edges"], dtype=np.float64)
    q = np.asarray(table["q"], dtype=np.float64)
    ci = np.clip(np.searchsorted(conf_edges, conf, side="right") - 1, 0, len(conf_edges) - 2)
    ei = np.clip(np.searchsorted(elong_edges, np.nan_to_num(e, nan=1.0), side="right") - 1, 0, len(elong_edges) - 2)
    qt = q[ei, ci]
    pt = np.where(p >= 0.5, qt, 1.0 - qt)
    return np.where(np.isfinite(e) & np.isfinite(p), pt, 0.5)


class _Emissions:
    """Builds the per-frame likelihoods slab by slab, the same way every time it is asked."""

    def __init__(self, theta, valid, kappa_axis, eps, vote, dtype):
        self.theta, self.valid, self.kappa_axis, self.vote, self.dtype = theta, valid, kappa_axis, vote, dtype
        self.log_i0 = np.log(i0e(kappa_axis)) + kappa_axis
        self.log_keep = np.log1p(-eps)
        self.log_floor = np.log(eps / math.pi)
        self.grid = 2.0 * np.pi * np.arange(K, dtype=np.float64) / K
        self.n = len(theta)

    def slabs(self, reverse: bool = False):
        starts = range(0, self.n, SLAB)
        return reversed(starts) if reverse else starts

    def slab(self, s0: int) -> tuple[np.ndarray, np.ndarray]:
        """``(L, shift)`` for frames ``s0`` to ``s0 + SLAB``: ``L = exp(ll - shift)`` and each row's ``shift``.

        Each step runs in place on one or two slab-sized arrays, in the order the formula reads."""
        s1 = min(self.n, s0 + SLAB)
        diff = self.grid[None, :] - self.theta[s0:s1, None]
        lvm = np.multiply(diff, 2.0)
        np.cos(lvm, out=lvm)
        lvm *= self.kappa_axis[s0:s1, None]
        lvm -= math.log(math.pi)
        lvm -= self.log_i0[s0:s1, None]
        lvm += self.log_keep[s0:s1, None]
        ll = np.logaddexp(lvm, self.log_floor[s0:s1, None], out=lvm)
        ll[~self.valid[s0:s1]] = 0.0
        np.cos(diff, out=diff)
        diff *= self.vote[s0:s1, None]
        ll += diff
        shift = ll.max(axis=1)
        ll -= shift[:, None]
        np.exp(ll, out=ll)
        return ll.astype(self.dtype, copy=False), shift


def _forward_backward(emissions: _Emissions, w: np.ndarray, narrow: np.ndarray, wide: np.ndarray,
                      gap_steps: np.ndarray, dtype) -> tuple[np.ndarray, float]:
    """The posterior over headings, ``(T, K)`` in ``dtype``, and the log marginal likelihood."""
    T = emissions.n
    stacked = np.ascontiguousarray(np.hstack([_circulant(narrow), _circulant(wide)]).astype(dtype))
    broad = _circulant(_von_mises_kernel(GAP_KAPPA, cap_deg=None)).astype(dtype)
    w_arr = w.astype(dtype, copy=False)
    keep = (1.0 - w).astype(dtype, copy=False)
    mode = np.zeros(T, dtype=np.int8)
    mode[gap_steps > WIDEN_GAP] = 1
    mode[gap_steps > RESET_GAP] = 2

    alpha = np.empty((T, K), dtype=dtype)
    scale = np.empty(T, dtype=np.float64)
    shifts = np.empty(T, dtype=np.float64)
    y = np.empty(2 * K, dtype=dtype)
    y_narrow, y_wide = y[:K], y[K:]
    tmp = np.empty(K, dtype=dtype)
    wide_part = np.empty(K, dtype=dtype)
    uniform = dtype(1.0 / K)
    # Per-frame scalars as Python numbers: each holds its dtype value exactly, and numpy applies a Python number
    # to an array in the array's dtype, so every product below is the one the dtype scalars would give.
    modes = mode.tolist()
    keeps = keep.tolist()
    widths = w_arr.tolist()

    for s0 in emissions.slabs():
        L, shift = emissions.slab(s0)
        shifts[s0:s0 + len(L)] = shift
        first = 0
        if s0 == 0:
            np.multiply(L[0], uniform, out=tmp)
            s = float(tmp.sum())
            if s <= 0.0:
                alpha[0] = uniform
                scale[0] = 1.0
            else:
                scale[0] = s
                np.divide(tmp, s, out=alpha[0])
            first = 1
        for j in range(first, len(L)):
            t = s0 + j
            m = modes[t]
            if m == 0:
                np.dot(alpha[t - 1], stacked, out=y)
                np.multiply(y_narrow, keeps[t], out=tmp)
                np.multiply(y_wide, widths[t], out=wide_part)
                tmp += wide_part
            elif m == 1:
                np.dot(alpha[t - 1], broad, out=tmp)
            else:
                tmp.fill(uniform)
            tmp *= L[j]
            s = float(tmp.sum())
            if s <= 1e-30:
                alpha[t] = uniform
                scale[t] = 1e-30
            else:
                scale[t] = s
                np.divide(tmp, s, out=alpha[t])
    log_likelihood = float(np.log(np.maximum(scale, 1e-300)).sum() + shifts.sum())

    beta = np.ones(K, dtype=dtype)
    beta_prev = np.empty(K, dtype=dtype)
    lb = np.empty(K, dtype=dtype)
    for s0 in emissions.slabs(reverse=True):
        L, _ = emissions.slab(s0)
        for j in range(len(L) - 1, -1, -1):
            t = s0 + j
            if t == 0:
                break
            np.multiply(L[j], beta, out=lb)
            m = modes[t]
            if m == 0:
                np.dot(lb, stacked, out=y)
                np.multiply(y_narrow, keeps[t], out=beta_prev)
                np.multiply(y_wide, widths[t], out=wide_part)
                beta_prev += wide_part
            elif m == 1:
                np.dot(lb, broad, out=beta_prev)
            else:
                beta_prev.fill(dtype(float(lb.sum()) * uniform))
            top = float(beta_prev.max())
            if not math.isfinite(top) or top <= 1e-30:
                beta_prev.fill(1.0)
            else:
                beta_prev /= top
            row = alpha[t - 1]
            row *= beta_prev
            total = float(row.sum())
            if math.isfinite(total) and total > 0.0:
                row /= total
            else:
                row.fill(uniform)
            beta, beta_prev = beta_prev, beta
    return alpha, log_likelihood


def _readout(gamma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each frame's heading (circular mean within 30 degrees of the mode) and confidence (mass within 20)."""
    T = len(gamma)
    bin_deg = 360.0 / K
    grid = 2.0 * np.pi * np.arange(K, dtype=np.float64) / K
    offsets_mean = np.arange(-int(round(MEAN_HALF_DEG / bin_deg)), int(round(MEAN_HALF_DEG / bin_deg)) + 1)
    offsets_conf = np.arange(-int(round(CONFIDENCE_HALF_DEG / bin_deg)),
                             int(round(CONFIDENCE_HALF_DEG / bin_deg)) + 1)
    heading = np.empty(T, dtype=np.float64)
    confidence = np.empty(T, dtype=np.float64)
    for s0 in range(0, T, SLAB):
        g = gamma[s0:s0 + SLAB]
        mode = g.argmax(axis=1)
        rows = np.arange(len(g))[:, None]
        idx_m = (mode[:, None] + offsets_mean[None, :]) % K
        idx_c = (mode[:, None] + offsets_conf[None, :]) % K
        z = (g[rows, idx_m].astype(np.float64) * np.exp(1j * grid[idx_m])).sum(axis=1)
        heading[s0:s0 + SLAB] = np.mod(np.angle(z), 2.0 * np.pi)
        confidence[s0:s0 + SLAB] = g[rows, idx_c].sum(axis=1).astype(np.float64)
    return heading, confidence


def heading_hmm(axis_rad: np.ndarray, head_probability: np.ndarray, elongation: np.ndarray,
                intervals_ms: np.ndarray, nominal_interval_ms: float, calibration: Mapping,
                *, dtype=np.float64) -> HeadingResult:
    """The heading of every frame (module docstring).

    ``axis_rad``: each frame's body axis, NaN where the frame has none (lost). ``head_probability``:
    the network's probability that the head lies along that axis. ``elongation``: ``width / length``
    (``elongation()``), NaN where unknown. ``intervals_ms``: ms since the previous frame
    (``frame_intervals``), NaN where unknown; the first frame's is ignored. ``nominal_interval_ms``:
    the camera's frame interval. ``calibration``: ``models.flip_calibration()``. ``dtype`` float32 is
    only for checking that precision does not change the headings.
    """
    params = calibration["params"]
    table = calibration["table"]
    theta = np.asarray(axis_rad, dtype=np.float64)
    p = np.asarray(head_probability, dtype=np.float64)
    e = np.asarray(elongation, dtype=np.float64)
    intervals = np.asarray(intervals_ms, dtype=np.float64)
    T = len(theta)
    if T == 0:
        return HeadingResult(heading=np.zeros(0, dtype=np.float32), confidence=np.zeros(0, dtype=np.float32),
                             flips=np.zeros(0, dtype=bool), turn_kappa=float(params["kappa_n"]),
                             log_likelihood=0.0)
    turn_kappa = estimate_turn_kappa(theta, e, intervals, nominal_interval_ms)

    valid = np.isfinite(theta) & np.isfinite(e)
    A = np.where(valid, _anisotropy(e), 0.0)
    theta_clean = np.where(valid, theta, 0.0)
    kappa_axis = np.where(valid, params["c"] * A, 0.0)
    eps = params["eps_elong"] + (params["eps_round"] - params["eps_elong"]) * (1.0 - A)
    pt = np.clip(_calibrated(p, e, table), _PT_CLIP, 1.0 - _PT_CLIP)
    vote = 0.5 * float(params["lam"]) * np.log(pt / (1.0 - pt))
    vote[~(valid & np.isfinite(p))] = 0.0
    emissions = _Emissions(theta_clean, valid, kappa_axis, eps, vote, dtype)

    w = params["w_elong"] + (params["w_round"] - params["w_elong"]) * (1.0 - A)
    cap = params.get("turn_cap_deg", 45.0)
    narrow = _von_mises_kernel(turn_kappa, cap)
    wide = _von_mises_kernel(params["kappa_w"], cap)
    gap_steps = np.where(np.isfinite(intervals), intervals / max(nominal_interval_ms, 1.0), 1.0)
    gap_steps[0] = 1.0

    gamma, log_likelihood = _forward_backward(emissions, w, narrow, wide, gap_steps, dtype)
    heading, confidence = _readout(gamma)
    del gamma
    heading[~valid] = np.nan
    confidence[~valid] = np.nan
    flips = np.zeros(T, dtype=bool)
    flips[valid] = np.cos(heading[valid] - theta[valid]) < 0.0
    return HeadingResult(heading=heading.astype(np.float32), confidence=confidence.astype(np.float32), flips=flips,
                         turn_kappa=float(turn_kappa), log_likelihood=float(log_likelihood))
