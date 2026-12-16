"""The empty arena, built from frames sampled across the recording, resistant to an animal that sits still.

An overhead animal is always closer to the camera than the floor, so a pixel's samples are the floor
plus, while the animal was over it, smaller depths. A plain median puts the animal in the background
once it sat on a pixel for more than half the recording. ``compute_background`` instead takes, per
pixel:

1. Depths of 0 or 10,000 mm and more are no depth. Depths more than ``MULTIPATH_MARGIN_MM`` deeper
   than the 98th percentile of every pixel's ``UPPER_QUANTILE`` quantile are reflections from behind
   the floor and are dropped too.
2. The 15%, 50% and 85% quantiles. Where the 15-85% spread is under 35 mm over a floor deeper than
   200 mm, the samples are one cluster of noise; the median of ``(q85 - q50) / 1.0364`` over those
   pixels is the noise's standard deviation ``sigma``, clipped to 1-20 mm (3 mm when 200 pixels or
   fewer qualify).
3. With ``band = max(12, 2.5 sigma)``: where the spread is within ``band`` the pixel is one cluster
   and its background is the median; where it is wider the animal lingered there, and the background
   is the median of the samples within ``band`` of the 85% quantile, which sit in the deeper (floor)
   cluster. That holds up to an animal present 75-80% of the time, and adds no noise bias.

Quantiles are exact: each pixel's samples are sorted once, with no-depth samples last, and a
quantile interpolates linearly between the two order statistics around it, as ``numpy.percentile``
does. The image is processed in bands of rows, so memory is the samples plus a few images however
many there are.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri

from moseq2_extract.depth.types import Background

__all__ = ["MULTIPATH_MARGIN_MM", "UPPER_QUANTILE", "compute_background", "valid_fraction"]

UPPER_QUANTILE = 0.85
MULTIPATH_MARGIN_MM = 45.0
#: Depths at or beyond this are no depth.
MAX_DEPTH_MM = 10000.0
#: A band of rows holds at most this many float32 samples, about 16 MB.
_SLAB_SAMPLES = 4_000_000


def nan_quantiles(stack: np.ndarray, quantiles) -> list[np.ndarray]:
    """Exact quantiles along axis 0 of ``stack``, ignoring NaN; NaN where a column has no value.

    One sort with NaN mapped to infinity puts each column's ``n`` values first; quantile ``q`` sits at
    ``q * (n - 1)`` and interpolates between the order statistics on either side, in float32.
    """
    valid = np.isfinite(stack)
    n_valid = np.count_nonzero(valid, axis=0)
    has_any = n_valid > 0
    ordered = np.sort(np.where(valid, stack, np.inf), axis=0)
    last = np.maximum(n_valid - 1, 0)
    out = []
    for q in quantiles:
        position = q * last
        lo = np.floor(position).astype(np.intp)
        hi = np.minimum(lo + 1, last)
        fraction = (position - lo).astype(np.float32)
        v_lo = np.where(has_any, np.take_along_axis(ordered, lo[None, ...], axis=0)[0], 0.0)
        v_hi = np.where(has_any, np.take_along_axis(ordered, hi[None, ...], axis=0)[0], 0.0)
        out.append(np.where(has_any, v_lo + fraction * (v_hi - v_lo), np.nan).astype(np.float32))
    return out


def _slab(samples: np.ndarray, rows: slice, z_cap: float | None) -> np.ndarray:
    """Rows ``rows`` of the samples as float32 mm, with no-depth samples (and those beyond ``z_cap``) NaN."""
    stack = samples[:, rows].astype(np.float32)
    stack[~((stack > 0.0) & (stack < MAX_DEPTH_MM))] = np.nan
    if z_cap is not None:
        stack[stack > z_cap] = np.nan
    return stack


def _row_bands(samples: np.ndarray):
    k, height, width = samples.shape
    step = max(1, _SLAB_SAMPLES // max(1, k * width))
    return [slice(y, min(height, y + step)) for y in range(0, height, step)]


def valid_fraction(samples: np.ndarray) -> np.ndarray:
    """float32 ``(H, W)``: the fraction of ``samples`` in which each pixel held a depth."""
    stack = np.asarray(samples)
    return np.mean(stack > 0, axis=0).astype(np.float32)


def compute_background(samples: np.ndarray) -> Background:
    """The background of ``samples``, a ``(K, H, W)`` stack of raw uint16 depth frames; see the module docstring.

    Raises ``ValueError`` when no sample holds a depth (``intrinsics.check_depth_units`` stops such a
    recording first, with a message).
    """
    samples = np.asarray(samples)
    if samples.ndim != 3 or samples.shape[0] == 0:
        raise ValueError(f"compute_background needs a (K, H, W) stack of frames, and got shape {samples.shape}")
    k, height, width = samples.shape
    bands = _row_bands(samples)

    rough = np.empty((height, width), dtype=np.float32)
    for rows in bands:
        (rough[rows],) = nan_quantiles(_slab(samples, rows, None), (UPPER_QUANTILE,))
    if not np.any(np.isfinite(rough)):
        raise ValueError("compute_background was given frames in which no pixel holds a depth")
    floor = rough[np.isfinite(rough) & (rough > 200.0)]
    z_cap = float(np.percentile(floor, 98.0)) + MULTIPATH_MARGIN_MM if floor.size else None

    q_lo = np.empty((height, width), dtype=np.float32)
    q_med = np.empty_like(q_lo)
    q_hi = np.empty_like(q_lo)
    for rows in bands:
        q_lo[rows], q_med[rows], q_hi[rows] = nan_quantiles(_slab(samples, rows, z_cap), (0.15, 0.50, UPPER_QUANTILE))

    spread = q_hi - q_lo
    unimodal = np.isfinite(spread) & (q_med > 200.0) & (spread < 35.0)
    if np.count_nonzero(unimodal) > 200:
        z = float(ndtri(UPPER_QUANTILE))
        sigma = float(np.nanmedian((q_hi[unimodal] - q_med[unimodal]) / max(z, 0.2)))
        noise_sd = float(np.clip(sigma, 1.0, 20.0))
    else:
        noise_sd = 3.0

    band = max(12.0, 2.5 * noise_sd)
    background = np.where(np.isfinite(q_med), q_med, 0.0).astype(np.float32)
    bimodal = np.isfinite(q_hi) & np.isfinite(q_lo) & (spread > band)
    for rows in bands:
        ys, xs = np.nonzero(bimodal[rows])
        if ys.size == 0:
            continue
        columns = _slab(samples, rows, z_cap)[:, ys, xs]
        anchor = q_hi[rows][ys, xs][None, :]
        in_cluster = np.isfinite(columns) & (columns >= anchor - band) & (columns <= anchor + band)
        (cluster,) = nan_quantiles(np.where(in_cluster, columns, np.nan), (0.50,))
        ok = np.isfinite(cluster)
        background[rows][ys[ok], xs[ok]] = cluster[ok]
    background[~np.isfinite(background)] = 0.0
    return Background(depth_mm=background, noise_sd_mm=noise_sd, n_samples=k, valid_fraction=valid_fraction(samples))
