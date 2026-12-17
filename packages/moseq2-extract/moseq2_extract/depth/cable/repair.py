"""The cable repair: the body surface under the cable, filled in from the recording's own clean frames.

The repair works on the cabled track's crops after heading has turned each to face ``+x``
(``frame.CabledFrame.heights``, ``prior_heights`` and ``flags``, flipped by 180 degrees where the head
faces ``-x``). It is split in two so that memory never grows with the recording's length:
``fit_repair_model`` reads at most 2,500 frames once, and ``repair_slab`` repairs one slab of frames
at a time, with a halo of frames on each side whose results are discarded.

**The model of a body surface.** A crop of ``D`` pixels is ``h = mu + V z + noise``: a probabilistic
PCA (``fit_basis``) with mean ``mu``, ``K`` components ``V`` of variances ``lam``, and isotropic noise
``sigma2``, the mean variance left over per active pixel (a pixel above 1 mm in some frame), at least
2 mm squared.

**The fit** (``fit_repair_model``), from the per-frame scalars every frame's crop produced
(``FrameStats``):

1. Nothing to repair, and the model is disabled, when fewer than 5 frames hold an animal or no frame
   shows a cable on the body or touching it.
2. *Clean frames:* frames whose body area is within 0.65 to 1.35 times the median, with no cable on
   the body, no cable touching it, and no height above the spike cap ``max(145, 3.4 * H_med)`` mm.
   With fewer than ``min(150, max(45, K + 12))`` of them, the conditions relax in turn: the touching
   cable is allowed, then the spike, then cable on under 2% of the body with no spike.
3. With at least ``max(40, K + 10)`` clean frames, the basis is fitted on up to 2,500 of them, evenly
   spaced, with ``K = min(32, max(8, n / 4))``. Otherwise (a recording where the cable is nearly
   always on the body), on up to 1,500 frames of plausible area: their covered pixels are first set
   to the mean of the uncovered ones, then twice the basis is fitted and the covered pixels are
   replaced by its reconstruction (``solve_latents`` with regularization 1.5 and no temporal
   coupling), with ``K = min(32, max(8, n / 8))``.
4. With at least 200 frames in that pool: the frames' first ``min(12, K)`` latent coordinates are
   clustered into ``M = min(12, max(2, n / 40))`` posture families (k-means++, seed 42, 20 rounds), and
   each family gets its own local basis (``K = min(16, n_nbr - 4)``) fitted on the
   ``n_nbr = min(n, max(140, n / max(M / 2, 1)))`` pool frames nearest its centre, so neighbouring
   families overlap. The mixture's temperature is 0.45 times the pool's median gap between the
   nearest and third-nearest centre, at least 1.

**The repair of a slab** (``repair_slab``):

1. *Latents* (``solve_latents``): per frame, the latent ``z_t`` that best explains the uncovered body
   pixels, under the prior ``z ~ N(0, lam)`` and a temporal coupling ``1.5 * sigma2 * (z_t - z_{t-1})^T
   Q (z_t - z_{t-1})`` with ``Q = diag(min(sigma2 / lam, 2.5))`` that frames without an animal break.
   Covered pixels are treated as observations of the mean, or, when the cable covers more than 30% of
   the body, are drawn toward the cable model's height prior with a weight rising linearly to 0.20 at
   65%. Solved exactly over the slab as a block-tridiagonal system (forward elimination, back
   substitution).
2. *Grow the cable* twice: from seed cable blobs of at least 6 pixels on the body, and from body pixels
   next to a cable blob outside it (``frame.exterior_touch``) whose height is off the surface by more
   than half the thresholds, through connected body pixels that stand more than 11 mm above the
   reconstructed surface or 16 mm below it, plus a 1-pixel shoulder above 5 mm around the raised
   part. A growth that would cover more than 35% of the body is redone with 1.6 and 1.5 times the
   thresholds. Latents are solved again after each growth.
3. *Mixture* (when the fit has families): per frame, the up to three families with responsibility
   over 0.04 (responsibilities ``exp(-d2 / temperature)``, smoothed over time with a Gaussian of 1
   frame within runs of frames with an animal) each reconstruct the frame from the uncovered pixels;
   the blend takes 80% of that and 20% of step 1's surface, less of the mixture past half the body
   covered.
4. *Stitch* (``poisson_stitch``): the covered pixels take the reconstruction plus a correction that
   solves the screened Poisson equation ``(-Laplacian + 0.015) u = 0`` with the uncovered neighbours'
   offsets from the reconstruction as its boundary values, each clipped to ``max(14, 0.35 * H_med)``
   mm and dropped when it is over 20 mm (a sensor fringe). Every uncovered pixel is left exactly as
   it was.

Heights are clipped to ``frame.HEIGHT_CAP_MM`` throughout.

**Where the work is done.** The arithmetic above is arranged so that its cost follows the pixels and
frames that matter; the results agree with the plain computation to rounding.

- A fit works on the *active* pixels, those nonzero in some fitted frame (``Basis.active``); the mean
  and components are 0 on every other pixel. With fewer frames than active pixels it takes the largest
  eigenpairs of the frames' Gram matrix, and otherwise of their covariance, computing only the
  eigenpairs it keeps; the variance left over is the matrix's trace less the kept variances.
- A pool with families has its Gram matrix formed once (``_fit_pool``): the basis comes from it, the
  pool frames' latent coordinates are its eigenvectors scaled by ``sqrt((n - 1) lam)``, and each
  family's Gram matrix is the block of the family's frames, centred again on both sides.
- ``solve_latents`` projects every frame onto the basis once and adds each frame's covered pixels as a
  Gram matrix and projections of their own (``_LatentSolver``), which the cable's growth extends by the
  pixels it adds. A run of frames with nothing covered, whose blocks stay diagonal, is solved element by
  element. The surface is reconstructed only for the frames the next step reads: those with cable or a
  rim.
- The growth runs inside each frame's body box, and the mixture is evaluated only at the covered
  pixels and the body pixels beside them, the only pixels the stitch reads.
- The stitch orders its unknowns along the window's shorter side and solves the banded system by
  Cholesky when its half-bandwidth is at most 50, and otherwise, or should that fail, by the sparse
  solver.
- ``fit_repair_model`` and ``repair_slab`` hold numpy's and scipy's BLAS to one thread while they run
  (``threadpoolctl``) and give it back its threads when they return: their systems are small, and more
  threads cost more in handing out the work than they save. The rest of the extraction keeps BLAS's own
  thread count.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dpbsv
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from moseq2_extract.depth.cable.frame import HEIGHT_CAP_MM, decode_flags, exterior_touch, keep_components

__all__ = ["SLAB_FRAMES", "SLAB_HALO", "Basis", "FrameStats", "RepairConstants", "RepairModel", "clean_frames",
           "fit_basis", "fit_repair_model", "poisson_stitch", "repair_constants", "repair_slab", "slabs",
           "solve_latents"]

#: Frames per slab, and frames of halo on each side.
SLAB_FRAMES = 3000
SLAB_HALO = 24
#: Global basis components.
COMPONENTS = 32
TEMPORAL_ALPHA = 1.5
PRIOR_WEIGHT = 0.20
#: Above this fraction of the body covered, covered pixels are drawn toward the cable model's height prior.
OCCLUSION_START = 0.30
_OCCLUSION_RAMP = 0.35
_PRIOR_WEIGHT_MAX = 0.5
_MIN_SIGMA_MM = 2.0
_MAX_POOL = 2500
_MAX_EM_POOL = 1500
_MIN_CLEAN_FRAMES = 150
_MIXTURE_MIN_POOL = 200
_FAMILIES = 12
_FAMILY_DIMS = 12
_LOCAL_COMPONENTS = 16
_FAMILY_MIN_NEIGHBOURS = 140
_RIDGE_MM = 11.0
_TRENCH_MM = 16.0
_GROW_PASSES = 2
_GROW_CAP = 0.35
SCREENING = 0.015
RIM_OUTLIER_MM = 20.0
_KERNEL_3 = np.ones((3, 3), dtype=np.uint8)
_CROSS_3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
#: The widest half-bandwidth the stitch solves as a banded system.
_MAX_BAND = 50
#: Frames per block when projecting onto a basis or reconstructing from it.
_CHUNK = 256


def _one_blas_thread(function: Callable) -> Callable:
    """``function`` run with numpy's and scipy's BLAS held to one thread (module docstring, the last point)."""

    @functools.wraps(function)
    def held(*args, **kwargs):
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1, user_api="blas"):
            return function(*args, **kwargs)

    return held


@dataclass(frozen=True)
class RepairConstants:
    """The constants that follow from the animal's median height ``H_med``."""

    spike_cap_mm: float
    clip_offset_mm: float


def repair_constants(height_mm: float) -> RepairConstants:
    """``spike_cap_mm = max(145, 3.4 * H_med)`` and ``clip_offset_mm = max(14, 0.35 * H_med)``."""
    return RepairConstants(spike_cap_mm=max(145.0, 3.4 * float(height_mm)),
                           clip_offset_mm=max(14.0, 0.35 * float(height_mm)))


@dataclass(frozen=True)
class Basis:
    """A probabilistic PCA of crops of ``shape``: ``mean`` ``(D,)``, ``components`` ``(D, K)``,
    ``variances`` ``(K,)`` (at least 1e-3) and ``noise`` ``sigma2``, all float64. ``active`` holds the
    indices of the pixels nonzero in some fitted frame; ``mean`` and ``components`` are 0 elsewhere."""

    mean: np.ndarray
    components: np.ndarray
    variances: np.ndarray
    noise: float
    shape: tuple[int, int]
    active: np.ndarray | None = None

    @property
    def n_components(self) -> int:
        return int(self.variances.size)

    def prior_matrix(self) -> np.ndarray:
        """``I + diag(sigma2 / lam)``."""
        return np.eye(self.n_components, dtype=np.float64) + np.diag(self.noise / self.variances)

    def active_pixels(self) -> np.ndarray:
        """``active``, or for a basis built without it, the pixels where ``mean`` or ``components`` is nonzero."""
        if self.active is not None:
            return self.active
        return np.flatnonzero((self.mean != 0.0) | np.any(self.components != 0.0, axis=1))


def _component_count(n_components: int, n: int, d: int) -> int:
    """The components a fit of ``n`` frames of ``d`` pixels asks for."""
    return max(1, min(int(n_components), n - 2 if n <= d else d - 1))


def _columns(x: np.ndarray) -> tuple[np.ndarray, int]:
    """The indices of ``x``'s columns that are nonzero in some row, and how many columns exceed 1 mm in some row."""
    high = x.max(axis=0)
    low = x.min(axis=0)
    return np.flatnonzero((high > 0.0) | (low < 0.0)), int(np.count_nonzero(high > 1.0))


def _top_eigen(matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The largest ``k`` eigenvalues of the symmetric ``matrix`` (read from its lower triangle, which is
    overwritten), largest first and at least 0, with their eigenvectors, less those of at most 1e-6 (the
    largest is always kept)."""
    m = matrix.shape[0]
    k = min(int(k), m)
    values, vectors = eigh(matrix, lower=True, subset_by_index=[m - k, m - 1], driver="evr", overwrite_a=True,
                           check_finite=False)
    values = np.maximum(values[::-1], 0.0)
    vectors = vectors[:, ::-1]
    keep = values > 1e-6
    if not np.any(keep):
        keep[0] = True
    return values[keep], vectors[:, keep]


def _basis(mean: np.ndarray, components: np.ndarray, variances: np.ndarray, trace: float, active: np.ndarray,
           active_px: int, shape: tuple[int, int], min_sigma_mm: float) -> Basis:
    """The ``Basis`` with ``mean`` and ``components`` on the ``active`` pixels, whose noise is the ``trace``
    left over per active pixel above 1 mm."""
    k = int(variances.size)
    residual = max(0.0, trace - float(variances.sum())) / max(active_px - k, 1)
    d = shape[0] * shape[1]
    full_mean = np.zeros(d, dtype=np.float64)
    full_mean[active] = mean
    full_components = np.zeros((d, k), dtype=np.float64)
    full_components[active] = components
    return Basis(mean=full_mean, components=full_components, variances=np.maximum(variances, 1e-3),
                 noise=float(max(residual, float(min_sigma_mm) ** 2)), shape=shape, active=active)


def _still_basis(mean: np.ndarray, active: np.ndarray, shape: tuple[int, int], min_sigma_mm: float) -> Basis:
    """The basis of frames that do not vary: one zero component."""
    d = shape[0] * shape[1]
    return Basis(mean=mean, components=np.zeros((d, 1), dtype=np.float64), variances=np.array([1e-3]),
                 noise=float(min_sigma_mm) ** 2, shape=shape, active=active)


def fit_basis(frames: np.ndarray, n_components: int, min_sigma_mm: float = _MIN_SIGMA_MM) -> Basis:
    """The probabilistic PCA of float32 ``(N, H, W)`` ``frames`` with up to ``n_components`` components."""
    n, height, width = frames.shape
    d = height * width
    if n == 0:
        return _still_basis(np.zeros(d, dtype=np.float64), np.zeros(0, dtype=np.intp), (height, width),
                            min_sigma_mm)
    x = frames.reshape(n, d)
    active, active_px = _columns(x)
    centred = np.take(x, active, axis=1).astype(np.float64)
    mean = centred.mean(axis=0)
    if n == 1 or active.size == 0:
        full_mean = np.zeros(d, dtype=np.float64)
        full_mean[active] = mean
        return _still_basis(full_mean, active, (height, width), min_sigma_mm)
    centred -= mean[None, :]
    k = _component_count(n_components, n, d)
    scale = 1.0 / (n - 1)
    if n <= active.size:
        gram = dsyrk(scale, centred.T, trans=1, lower=1)
        trace = float(np.trace(gram))
        variances, vectors = _top_eigen(gram, k)
        components = (centred.T @ vectors) / np.sqrt(np.maximum((n - 1) * variances, 1e-12))[None, :]
    else:
        covariance = dsyrk(scale, centred.T, trans=0, lower=1)
        trace = float(np.trace(covariance))
        variances, components = _top_eigen(covariance, k)
    return _basis(mean, components, variances, trace, active, active_px, (height, width), min_sigma_mm)


def _fit_pool(pool: np.ndarray, n_components: int) -> tuple[Basis, np.ndarray, Callable[[np.ndarray, int], Basis]]:
    """``(basis, coords, fit_family)`` for the float32 ``(n, H, W)`` ``pool``: its basis, the pool frames'
    first ``min(12, K)`` latent coordinates, and ``fit_family(rows, k)``, the basis of the pool frames at
    ``rows`` with up to ``k`` components (fit step 4). With fewer frames than active pixels, all three
    come from one Gram matrix of the pool."""
    n, height, width = pool.shape
    d = height * width
    x = pool.reshape(n, d)
    active, active_px = _columns(x)
    if n < 3 or n > active.size:
        basis = fit_basis(pool, n_components)
        dims = min(_FAMILY_DIMS, basis.n_components)
        centred = x.astype(np.float64)
        centred -= basis.mean[None, :]
        return basis, centred @ basis.components[:, :dims], lambda rows, k: fit_basis(pool[rows], k)

    raw = np.take(x, active, axis=1).astype(np.float64)
    mean = raw.mean(axis=0)
    centred = raw - mean[None, :]
    products = dsyrk(1.0, centred.T, trans=1, lower=1)
    products = np.tril(products) + np.tril(products, -1).T
    gram = products * (1.0 / (n - 1))
    trace = float(np.trace(gram))
    variances, vectors = _top_eigen(gram, _component_count(n_components, n, d))
    scale = np.sqrt(np.maximum((n - 1) * variances, 1e-12))
    components = (centred.T @ vectors) / scale[None, :]
    del centred
    basis = _basis(mean, components, variances, trace, active, active_px, (height, width), _MIN_SIGMA_MM)
    dims = min(_FAMILY_DIMS, basis.n_components)
    coords = vectors[:, :dims] * scale[None, :dims]

    def fit_family(rows: np.ndarray, k: int) -> Basis:
        m = int(rows.size)
        family = raw[rows]
        columns, family_px = _columns(family)
        if m < 2 or columns.size == 0:
            return fit_basis(pool[rows], k)
        block = products[np.ix_(rows, rows)]
        row_means = block.mean(axis=1)
        block -= row_means[:, None]
        block -= row_means[None, :]
        block += float(row_means.mean())
        block *= 1.0 / (m - 1)
        family_trace = float(np.trace(block))
        family_variances, family_vectors = _top_eigen(block, _component_count(k, m, d))
        family = family[:, columns]
        family_mean = family.mean(axis=0)
        family -= family_mean[None, :]
        family_components = ((family.T @ family_vectors)
                             / np.sqrt(np.maximum((m - 1) * family_variances, 1e-12))[None, :])
        return _basis(family_mean, family_components, family_variances, family_trace, active[columns], family_px,
                      (height, width), _MIN_SIGMA_MM)

    return basis, coords, fit_family


class _LatentSolver:
    """``solve_latents``'s system for one stack of float32 ``(T, H, W)`` ``frames`` (module docstring, step 1).

    The frames' projection onto the basis is computed once. Each frame's covered pixels enter through a
    Gram matrix and projections of their own, which ``cover`` extends as pixels are added.
    """

    def __init__(self, frames: np.ndarray, basis: Basis, *, regularization: float = 1.0,
                 alpha: float = TEMPORAL_ALPHA, gap_breaks: np.ndarray | None = None,
                 prior: np.ndarray | None = None) -> None:
        t_frames, height, width = frames.shape
        d = height * width
        self.frames = frames.reshape(t_frames, d)
        self.prior = None if prior is None else prior.reshape(t_frames, d)
        self.mean, self.v = basis.mean, basis.components
        self.active = basis.active_pixels()
        self.v_active = np.ascontiguousarray(self.v[self.active])
        self.mean_active = self.mean[self.active]
        k = basis.n_components
        inv_lam = basis.noise / basis.variances
        prior_diag = regularization * inv_lam
        self.base = 1.0 + prior_diag
        self.identity_prior = np.eye(k, dtype=np.float64) + np.diag(prior_diag)
        self.alpha = float(alpha)
        self.q = alpha * np.minimum(inv_lam, 2.5) if alpha > 0 else np.zeros(k, dtype=np.float64)
        link_prev = np.ones(t_frames, dtype=bool)
        link_prev[:1] = False
        if gap_breaks is not None:
            link_prev &= ~np.asarray(gap_breaks, dtype=bool)
        link_next = np.zeros(t_frames, dtype=bool)
        link_next[:-1] = link_prev[1:]
        self.link_prev, self.link_next = link_prev.tolist(), link_next.tolist()

        self.raw = np.zeros((t_frames, k), dtype=np.float64)
        if self.active.size > 0:
            for s in range(0, t_frames, _CHUNK):
                block = np.take(self.frames[s:s + _CHUNK], self.active, axis=1).astype(np.float64)
                block -= self.mean_active[None, :]
                self.raw[s:s + _CHUNK] = block @ self.v_active
        self.gram: list[np.ndarray | None] = [None] * t_frames
        self.covered_projection: list[np.ndarray | None] = [None] * t_frames
        self.prior_projection: list[np.ndarray | None] = [None] * t_frames
        self.pixels: list[list[np.ndarray]] = [[] for _ in range(t_frames)]

    def cover(self, t: int, pixels: np.ndarray) -> None:
        """Treat frame ``t``'s flat ``pixels`` as covered, in addition to those covered already."""
        if pixels.size == 0:
            return
        v = self.v[pixels]
        mean = self.mean[pixels]
        gram = v.T @ v
        projection = (self.frames[t, pixels].astype(np.float64) - mean) @ v
        if self.gram[t] is None:
            self.gram[t], self.covered_projection[t] = gram, projection
        else:
            self.gram[t] += gram
            self.covered_projection[t] += projection
            if self.prior_projection[t] is not None:
                self.prior_projection[t] += (self.prior[t, pixels].astype(np.float64) - mean) @ v
        self.pixels[t].append(pixels)

    def cover_mask(self, covered: np.ndarray) -> None:
        """Treat the pixels of bool ``(T, H, W)`` ``covered`` as covered."""
        flat = covered.reshape(covered.shape[0], -1)
        for t in np.flatnonzero(flat.any(axis=1)).tolist():
            self.cover(t, np.flatnonzero(flat[t]))

    def _prior(self, t: int) -> np.ndarray:
        if self.prior_projection[t] is None:
            pixels = np.concatenate(self.pixels[t])
            self.prior_projection[t] = (self.prior[t, pixels].astype(np.float64) - self.mean[pixels]) @ self.v[pixels]
        return self.prior_projection[t]

    def solve(self, weights: np.ndarray | None = None) -> np.ndarray:
        """The float64 ``(T, K)`` latents, with covered pixels drawn toward the prior by per-frame ``weights``
        (clipped to ``[0, 0.5]``; none without a prior)."""
        t_frames, k = self.raw.shape
        if weights is not None and self.prior is not None:
            weights = np.clip(np.asarray(weights, dtype=np.float64), 0.0, _PRIOR_WEIGHT_MAX)
        else:
            weights = None
        rhs = self.raw.copy()
        systems: list[np.ndarray | None] = [None] * t_frames
        for t, gram in enumerate(self.gram):
            if gram is None:
                continue
            w = 0.0 if weights is None else float(weights[t])
            if w > 0.0:
                systems[t] = self.identity_prior - (1.0 - w) * gram
                rhs[t] = self.raw[t] - self.covered_projection[t] + w * self._prior(t)
            else:
                systems[t] = self.identity_prior - gram
                rhs[t] -= self.covered_projection[t]

        latents = np.empty((t_frames, k), dtype=np.float64)
        if self.alpha <= 0.0:
            for t in range(t_frames):
                latents[t] = rhs[t] / self.base if systems[t] is None else np.linalg.solve(systems[t], rhs[t])
            return latents

        q = self.q
        c_full = np.empty((t_frames, k, k), dtype=np.float64)
        c_diag = np.empty((t_frames, k), dtype=np.float64)
        diagonal = np.zeros(t_frames, dtype=bool)
        d_prime = np.empty((t_frames, k), dtype=np.float64)
        coupled = np.zeros((k, k + 1), dtype=np.float64)
        coupled[:, :k] = -np.diag(q)
        for t in range(t_frames):
            a, lp, ln = systems[t], self.link_prev[t], self.link_next[t]
            links = int(lp) + int(ln)
            b = rhs[t] + q * d_prime[t - 1] if lp else rhs[t]
            if a is None and (not lp or diagonal[t - 1]):
                diagonal[t] = True
                d_vec = self.base + links * q
                if lp:
                    d_vec = d_vec + q * c_diag[t - 1]
                d_prime[t] = b / d_vec
                if ln:
                    c_diag[t] = -q / d_vec
                continue
            d_t = (self.identity_prior if a is None else a).copy()
            d_t.flat[::k + 1] += links * q
            if lp:
                if diagonal[t - 1]:
                    d_t.flat[::k + 1] += q * c_diag[t - 1]
                else:
                    d_t += q[:, None] * c_full[t - 1]
            if ln:
                coupled[:, k] = b
                solution = np.linalg.solve(d_t, coupled)
                c_full[t] = solution[:, :k]
                d_prime[t] = solution[:, k]
            else:
                d_prime[t] = np.linalg.solve(d_t, b)
        latents[t_frames - 1] = d_prime[t_frames - 1]
        for t in range(t_frames - 2, -1, -1):
            if not self.link_next[t]:
                latents[t] = d_prime[t]
            elif diagonal[t]:
                latents[t] = d_prime[t] - c_diag[t] * latents[t + 1]
            else:
                latents[t] = d_prime[t] - c_full[t] @ latents[t + 1]
        return latents

    def reconstruct(self, latents: np.ndarray, which: np.ndarray, out: np.ndarray,
                    cap_mm: float = HEIGHT_CAP_MM) -> None:
        """Write ``mu + V z_t`` clipped to ``[0, cap_mm]`` into float32 ``out`` (zeros off the active pixels)
        for the frames ``which`` selects."""
        flat = out.reshape(latents.shape[0], -1)
        frames = np.flatnonzero(which)
        if frames.size == 0 or self.active.size == 0:
            return
        for s in range(0, frames.size, _CHUNK):
            rows = frames[s:s + _CHUNK]
            block = latents[rows] @ self.v_active.T
            block += self.mean_active[None, :]
            np.clip(block, 0.0, float(cap_mm), out=block)
            flat[np.ix_(rows, self.active)] = block.astype(np.float32)


def solve_latents(frames: np.ndarray, body: np.ndarray, covered: np.ndarray, basis: Basis, *,
                  regularization: float = 1.0, alpha: float = TEMPORAL_ALPHA, gap_breaks: np.ndarray | None = None,
                  prior: np.ndarray | None = None, prior_weight: np.ndarray | None = None,
                  cap_mm: float = HEIGHT_CAP_MM) -> tuple[np.ndarray, np.ndarray]:
    """``(surface, latents)``: float32 ``(T, H, W)`` ``mu + V z_t`` clipped to ``[0, cap_mm]``, and float64
    ``(T, K)`` latents, for float32 ``frames`` whose ``covered & body`` pixels are unobserved.

    ``alpha`` couples neighbouring frames (0 solves each frame alone); ``gap_breaks`` (bool ``(T,)``)
    breaks the coupling into a frame. ``prior`` (float32 ``(T, H, W)``) with per-frame ``prior_weight``
    draws covered pixels toward it (module docstring, step 1).
    """
    t_frames, height, width = frames.shape
    if t_frames == 0:
        return np.zeros((0, height, width), dtype=np.float32), np.zeros((0, basis.n_components), dtype=np.float64)
    solver = _LatentSolver(frames, basis, regularization=regularization, alpha=alpha, gap_breaks=gap_breaks,
                           prior=prior)
    solver.cover_mask(covered & body)
    latents = solver.solve(prior_weight if prior is not None else None)
    surface = np.zeros((t_frames, height, width), dtype=np.float32)
    solver.reconstruct(latents, np.ones(t_frames, dtype=bool), surface, cap_mm)
    return surface, latents


def _stitch_into(out: np.ndarray, heights: np.ndarray, guide: np.ndarray, body: np.ndarray, occ: np.ndarray, *,
                 clip_offset_mm: float, screening: float, rim_outlier_mm: float, cap_mm: float) -> None:
    """``poisson_stitch`` for a nonempty ``occ`` on the body, written into ``out``."""
    x, y, w, h = cv2.boundingRect(occ.astype(np.uint8))
    y0, y1 = max(0, y - 2), min(heights.shape[0], y + h + 2)
    x0, x1 = max(0, x - 2), min(heights.shape[1], x + w + 2)
    oc = occ[y0:y1, x0:x1]
    clean = body[y0:y1, x0:x1] & ~oc
    if not np.any(clean):
        out[occ] = guide[occ]
        return
    hi = heights[y0:y1, x0:x1].astype(np.float32)
    hg = guide[y0:y1, x0:x1].astype(np.float32)
    offset = (hi - hg).astype(np.float64)
    usable = clean & ~(offset > rim_outlier_mm)

    h_sub, w_sub = oc.shape
    pad_oc = np.zeros((h_sub + 2, w_sub + 2), dtype=bool)
    pad_oc[1:-1, 1:-1] = oc
    pad_usable = np.zeros((h_sub + 2, w_sub + 2), dtype=bool)
    pad_usable[1:-1, 1:-1] = usable
    pad_value = np.zeros((h_sub + 2, w_sub + 2), dtype=np.float64)
    pad_value[1:-1, 1:-1] = np.where(usable, np.clip(offset, -clip_offset_mm, clip_offset_mm), 0.0)

    oy, ox = np.nonzero(oc)
    if h_sub < w_sub:
        order = np.lexsort((oy, ox))
        oy, ox = oy[order], ox[order]
    m = oy.size
    py, px = oy + 1, ox + 1
    diagonal = np.full(m, float(screening), dtype=np.float64)
    rhs = np.zeros(m, dtype=np.float64)
    for ny, nx in ((py - 1, px), (py + 1, px), (py, px - 1), (py, px + 1)):
        diagonal += pad_oc[ny, nx]
        rhs += pad_value[ny, nx]
        diagonal += pad_usable[ny, nx]

    if not np.any(usable):
        correction = np.zeros(m, dtype=np.float64)
    else:
        index = np.full((h_sub + 2, w_sub + 2), -1, dtype=np.int64)
        index[py, px] = np.arange(m)
        right, down = index[py, px + 1], index[py + 1, px]
        first = np.concatenate([np.flatnonzero(right >= 0), np.flatnonzero(down >= 0)])
        second = np.concatenate([right[right >= 0], down[down >= 0]])
        band = int((second - first).max()) if first.size else 0
        correction = None
        if band == 0:
            correction = rhs / diagonal
        elif band <= _MAX_BAND:
            banded = np.zeros((band + 1, m), dtype=np.float64, order="F")
            banded[0] = diagonal
            banded[second - first, first] = -1.0
            _, solution, info = dpbsv(banded, rhs, lower=1, overwrite_ab=1, overwrite_b=0)
            if info == 0:
                correction = solution
        if correction is None:
            ar = np.arange(m)
            matrix = csr_matrix((np.concatenate([diagonal, -np.ones(2 * first.size)]),
                                 (np.concatenate([ar, first, second]), np.concatenate([ar, second, first]))),
                                shape=(m, m), dtype=np.float64)
            correction = spsolve(matrix, rhs)
    out[oy + y0, ox + x0] = np.clip(hg[oy, ox] + correction.astype(np.float32), 0.0, float(cap_mm))


def poisson_stitch(heights: np.ndarray, guide: np.ndarray, body: np.ndarray, covered: np.ndarray, *,
                   clip_offset_mm: float, screening: float = SCREENING, rim_outlier_mm: float = RIM_OUTLIER_MM,
                   cap_mm: float = HEIGHT_CAP_MM) -> np.ndarray:
    """One frame's float32 ``heights`` with its ``covered & body`` pixels replaced by ``guide`` plus the
    screened Poisson correction (module docstring, step 4); every other pixel is unchanged."""
    occ = covered & body
    if not np.any(occ):
        return heights
    out = heights.copy()
    _stitch_into(out, heights, guide, body, occ, clip_offset_mm=clip_offset_mm, screening=screening,
                 rim_outlier_mm=rim_outlier_mm, cap_mm=cap_mm)
    return out


def _kmeans(points: np.ndarray, n_clusters: int, rounds: int = 20, seed: int = 42) -> np.ndarray:
    """k-means++ centres of float64 ``(N, d)`` ``points``, seeded."""
    rng = np.random.default_rng(seed)
    n, dims = points.shape
    n_clusters = min(n_clusters, max(1, n // 20))
    centres = np.empty((n_clusters, dims), dtype=np.float64)
    centres[0] = points[rng.integers(0, n)]
    for c in range(1, n_clusters):
        d2 = np.min(np.sum((points[:, None, :] - centres[None, :c, :]) ** 2, axis=-1), axis=1)
        total = float(d2.sum())
        centres[c] = points[rng.integers(0, n)] if total <= 1e-12 else points[rng.choice(n, p=d2 / total)]
    for _ in range(rounds):
        labels = np.argmin(np.sum((points[:, None, :] - centres[None, :, :]) ** 2, axis=-1), axis=1)
        moved = centres.copy()
        for c in range(n_clusters):
            members = labels == c
            if np.any(members):
                moved[c] = points[members].mean(axis=0)
        if np.allclose(moved, centres, atol=1e-4):
            break
        centres = moved
    return centres


@dataclass
class FrameStats:
    """The per-frame scalars the fit reads, one entry per frame (``frame.CabledFrame``'s): ``found``,
    ``body_px``, ``cable_px``, ``max_height_mm`` and ``exterior_touch``."""

    found: np.ndarray
    body_px: np.ndarray
    cable_px: np.ndarray
    max_height_mm: np.ndarray
    exterior_touch: np.ndarray


@dataclass
class RepairModel:
    """The fitted repair (module docstring). ``enabled`` is False when there is nothing to repair."""

    enabled: bool
    constants: RepairConstants
    n_clean: int = 0
    used_em_fallback: bool = False
    basis: Basis | None = None
    centres: np.ndarray | None = None
    family_dims: int = 0
    temperature: float = 1.0
    families: list[Basis] = field(default_factory=list)

    @property
    def used_mixture(self) -> bool:
        return bool(self.families)


def clean_frames(stats: FrameStats, constants: RepairConstants, n_components: int = COMPONENTS) -> np.ndarray:
    """The indices of the clean frames (module docstring, fit step 2)."""
    found = np.asarray(stats.found) > 0
    body_px = np.asarray(stats.body_px).astype(np.float32)
    cable_px = np.asarray(stats.cable_px).astype(np.float32)
    max_h = np.asarray(stats.max_height_mm).astype(np.float32)
    touch = np.asarray(stats.exterior_touch) > 0
    cable_fraction = cable_px / np.maximum(body_px, 1.0)
    spike = constants.spike_cap_mm
    median_area = float(np.median(body_px[found])) if np.any(found) else 400.0
    area_ok = found & (body_px >= 0.65 * median_area) & (body_px <= 1.35 * median_area)
    enough = min(_MIN_CLEAN_FRAMES, max(45, n_components + 12))
    for condition in (area_ok & (cable_px == 0) & ~touch & (max_h <= spike),
                      area_ok & (cable_px == 0) & (max_h <= spike),
                      area_ok & (cable_px == 0),
                      area_ok & (cable_fraction < 0.02) & (max_h <= spike)):
        clean = np.nonzero(condition)[0]
        if len(clean) >= enough:
            break
    return clean


@_one_blas_thread
def fit_repair_model(stats: FrameStats, read: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
                     height_mm: float, n_components: int = COMPONENTS) -> RepairModel:
    """The recording's repair model (module docstring, the fit).

    ``read(indices)`` returns the crops of the increasing frame ``indices``, turned to face ``+x``: float32
    ``heights`` and uint8 ``flags``, each ``(n, C, C)``. ``height_mm`` is the probe's ``H_med``.
    """
    constants = repair_constants(height_mm)
    found = np.asarray(stats.found) > 0
    has_cable = bool(np.any(np.asarray(stats.cable_px) > 0) or np.any(np.asarray(stats.exterior_touch) > 0))
    if found.size == 0 or int(found.sum()) < 5 or not has_cable:
        return RepairModel(enabled=False, constants=constants, n_clean=int(found.sum()))

    k = int(n_components)
    clean = clean_frames(stats, constants, k)
    used_em = False
    if len(clean) >= max(40, k + 10):
        pick = clean[np.linspace(0, len(clean) - 1, _MAX_POOL, dtype=np.int64)] if len(clean) > _MAX_POOL else clean
        pool = read(pick)[0]
        k_fit = min(k, max(8, len(pick) // 4))
    else:
        used_em = True
        body_px = np.asarray(stats.body_px).astype(np.float32)
        median_area = float(np.median(body_px[found]))
        plausible = np.nonzero(found & (body_px >= 0.65 * median_area) & (body_px <= 1.35 * median_area))[0]
        if len(plausible) < 30:
            plausible = np.nonzero(found)[0]
        pick = plausible[np.linspace(0, len(plausible) - 1, min(_MAX_EM_POOL, len(plausible)), dtype=np.int64)]
        heights, flags = read(pick)
        body = (flags & 1) > 0
        covered = ((flags & 2) > 0) & body
        observed = (~covered).astype(np.float32)
        n_observed = observed.sum(axis=0)
        mean0 = np.where(n_observed > 3.0, (heights * observed).sum(axis=0) / np.maximum(n_observed, 1.0), 0.0)
        pool = np.where(covered, mean0[None, :, :], heights)
        k_fit = min(k, max(8, len(pick) // 8))
        has_cover = covered.reshape(len(pick), -1).any(axis=1)
        for _ in range(2):
            solver = _LatentSolver(heights, fit_basis(pool, k_fit), regularization=1.5, alpha=0.0)
            solver.cover_mask(covered)
            surface = np.zeros(heights.shape, dtype=np.float32)
            solver.reconstruct(solver.solve(), has_cover, surface)
            pool = np.where(covered, surface, heights).astype(np.float32)

    if len(pool) < _MIXTURE_MIN_POOL:
        basis = fit_basis(pool, k_fit)
        return RepairModel(enabled=True, constants=constants, n_clean=int(len(clean)), used_em_fallback=used_em,
                           basis=basis, family_dims=min(_FAMILY_DIMS, basis.n_components))
    basis, coords, fit_family = _fit_pool(pool, k_fit)
    model = RepairModel(enabled=True, constants=constants, n_clean=int(len(clean)), used_em_fallback=used_em,
                        basis=basis, family_dims=min(_FAMILY_DIMS, basis.n_components))
    n = len(pool)
    n_families = min(_FAMILIES, max(2, n // 40))
    centres = _kmeans(coords, n_families)
    d2 = np.sum((coords[:, None, :] - centres[None, :, :]) ** 2, axis=-1)
    d2 = np.sort(d2, axis=1)
    model.temperature = max(float(np.median(d2[:, min(2, n_families - 1)] - d2[:, 0])) * 0.45, 1.0)
    n_neighbours = min(n, max(_FAMILY_MIN_NEIGHBOURS, n // max(n_families // 2, 1)))
    for c in range(n_families):
        dist = np.sum((coords - centres[c][None, :]) ** 2, axis=1)
        nearest = np.argpartition(dist, n_neighbours - 1)[:n_neighbours]
        model.families.append(fit_family(nearest, min(_LOCAL_COMPONENTS, n_neighbours - 4)))
    model.centres = centres
    return model


def _prior_weights(covered: np.ndarray, body_px: np.ndarray) -> np.ndarray:
    """Per frame, how strongly covered pixels are drawn toward the height prior (module docstring, step 1)."""
    fraction = covered.sum(axis=(1, 2)).astype(np.float64) / np.maximum(body_px.astype(np.float64), 1.0)
    return PRIOR_WEIGHT * np.clip((fraction - OCCLUSION_START) / _OCCLUSION_RAMP, 0.0, 1.0)


def _grow(seed: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """The 8-connected components of ``allowed`` (which contains ``seed``) that hold a seed pixel."""
    n_labels, labels = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=8)
    hit = np.zeros(n_labels, dtype=bool)
    hit[labels[seed]] = True
    hit[0] = False
    return hit[labels]


def _dilate3(mask: np.ndarray) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), _KERNEL_3) > 0


def _grow_cable(residual: np.ndarray, body: np.ndarray, current: np.ndarray, seed: np.ndarray,
                rim: np.ndarray | None, body_px: float) -> np.ndarray | None:
    """One frame's new cable pixels from the residual ``heights - surface`` (module docstring, step 2), or
    None when there is no seed. ``seed`` holds the frame's seed cable blobs on the body."""
    grow_seed = seed
    if rim is not None:
        grow_seed = seed | (rim & ((residual > 0.55 * _RIDGE_MM) | (residual < -0.75 * _TRENCH_MM)))
    if not np.any(grow_seed):
        return None
    candidates = body & ((residual > _RIDGE_MM) | (residual < -_TRENCH_MM))
    grown = _grow(grow_seed, grow_seed | candidates) & body
    raised = grown & (residual > _RIDGE_MM)
    if np.any(raised):
        grown |= _dilate3(raised) & body & (residual > 0.45 * _RIDGE_MM)
    extra = grown & ~current
    if int(extra.sum()) > int(_GROW_CAP * body_px):
        strict = body & ((residual > 1.6 * _RIDGE_MM) | (residual < -1.5 * _TRENCH_MM))
        strict_seed = seed if rim is None else seed | (rim & (residual > _RIDGE_MM))
        extra = _grow(strict_seed, strict_seed | strict) & body & ~current
    return extra


@_one_blas_thread
def repair_slab(heights: np.ndarray, prior_heights: np.ndarray, flags: np.ndarray, found: np.ndarray,
                model: RepairModel) -> tuple[np.ndarray, np.ndarray]:
    """``(repaired, cable)`` for one slab of crops facing ``+x`` (module docstring, the repair).

    ``heights`` and ``prior_heights``: float32 ``(T, C, C)``; ``flags``: uint8; ``found``: bool ``(T,)``.
    Returns the float32 repaired heights and the bool cable mask the repair settled on.
    """
    body, cable, seed_source, exterior = decode_flags(flags)
    if not model.enabled or heights.shape[0] == 0:
        return heights.astype(np.float32, copy=True), cable.copy()
    t_frames, height, width = heights.shape
    found = np.asarray(found) > 0
    current = cable & body
    body_px = body.sum(axis=(1, 2)).astype(np.float32)

    rims: list[np.ndarray | None] = [None] * t_frames
    for t in range(t_frames):
        if np.any(exterior[t]) and np.any(body[t]):
            rim = exterior_touch(exterior[t], body[t])
            if np.any(rim):
                rims[t] = rim
    has_rim = np.array([rim is not None for rim in rims], dtype=bool)
    has_cable = current.reshape(t_frames, -1).any(axis=1)

    solver = _LatentSolver(heights, model.basis, gap_breaks=~found, prior=prior_heights)
    solver.cover_mask(current)
    surface = np.zeros((t_frames, height, width), dtype=np.float32)

    def solve() -> tuple[np.ndarray, np.ndarray]:
        weights = _prior_weights(current, body_px)
        latents = solver.solve(weights)
        solver.reconstruct(latents, has_cable | has_rim, surface)
        return latents, weights

    latents, weights = solve()
    boxes: dict[int, tuple[int, int, int, int] | None] = {}
    seeds: dict[int, np.ndarray] = {}
    for _ in range(_GROW_PASSES):
        changed = False
        for t in np.flatnonzero(has_cable | has_rim).tolist():
            if t not in boxes:
                x, y, w, h = cv2.boundingRect(body[t].astype(np.uint8))
                boxes[t] = (y, y + h, x, x + w) if w > 0 else None
            if boxes[t] is None:
                continue
            y0, y1, x0, x1 = boxes[t]
            inside = body[t, y0:y1, x0:x1]
            if t not in seeds:
                seeds[t] = keep_components(seed_source[t, y0:y1, x0:x1] & inside)
            covered = current[t, y0:y1, x0:x1]
            extra = _grow_cable(heights[t, y0:y1, x0:x1] - surface[t, y0:y1, x0:x1], inside, covered, seeds[t],
                                None if rims[t] is None else rims[t][y0:y1, x0:x1], body_px[t])
            if extra is not None and np.any(extra):
                covered |= extra
                ey, ex = np.nonzero(extra)
                solver.cover(t, (ey + y0) * width + (ex + x0))
                has_cable[t] = True
                changed = True
        if not changed:
            break
        latents, weights = solve()

    if model.used_mixture and np.any(has_cable):
        _mixture(heights, prior_heights, surface, latents, weights, current, body, body_px, found, model)

    out = heights.astype(np.float32, copy=True)
    for t in np.flatnonzero(has_cable).tolist():
        _stitch_into(out[t], heights[t], surface[t], body[t], current[t],
                     clip_offset_mm=model.constants.clip_offset_mm, screening=SCREENING,
                     rim_outlier_mm=RIM_OUTLIER_MM, cap_mm=HEIGHT_CAP_MM)
    return out, current


def _mixture(heights: np.ndarray, prior_heights: np.ndarray, surface: np.ndarray, latents: np.ndarray,
             weights: np.ndarray, current: np.ndarray, body: np.ndarray, body_px: np.ndarray, found: np.ndarray,
             model: RepairModel) -> None:
    """Step 3's blend of the families' reconstructions with ``surface``, written into ``surface`` at the
    pixels the stitch reads: each covered pixel and the body pixels beside it."""
    t_frames, height, width = heights.shape
    d = height * width
    coords = latents[:, :model.family_dims]
    d2 = np.sum((coords[:, None, :] - model.centres[None, :, :]) ** 2, axis=-1)
    resp = np.exp(np.clip(-(d2 - d2.min(axis=1, keepdims=True)) / model.temperature, -30.0, 0.0))
    resp /= np.maximum(resp.sum(axis=1, keepdims=True), 1e-8)
    with_animal = np.nonzero(found)[0]
    if with_animal.size > 0:
        for run in np.split(with_animal, np.where(np.diff(with_animal) > 1)[0] + 1):
            if len(run) >= 3:
                resp[run] = gaussian_filter1d(resp[run], sigma=1.0, axis=0, mode="nearest")
    resp /= np.maximum(resp.sum(axis=1, keepdims=True), 1e-8)

    flat_heights = heights.reshape(t_frames, d)
    flat_surface = surface.reshape(t_frames, d)
    flat_prior = prior_heights.reshape(t_frames, d)
    occluded = current.reshape(t_frames, d)
    frames = np.flatnonzero(occluded.any(axis=1))
    plans = []
    members: list[list[int]] = [[] for _ in model.families]
    for i, t in enumerate(frames.tolist()):
        idx = np.flatnonzero(occluded[t])
        read = np.flatnonzero((cv2.dilate(current[t].astype(np.uint8), _CROSS_3) > 0) & body[t])
        fraction = float(idx.size) / max(float(body_px[t]), 1.0)
        w = resp[t]
        active = [int(c) for c in np.argsort(w)[::-1][:3] if w[c] > 0.04] or [int(np.argmax(w))]
        total = sum(float(w[c]) for c in active)
        if float(weights[t]) > 0.0:
            anchor_weight = float(weights[t])
            anchor = flat_prior[t, idx].astype(np.float64)
        elif fraction > 0.25:
            anchor_weight = min(0.20, 0.40 * (fraction - 0.25))
            anchor = flat_surface[t, idx].astype(np.float64)
        else:
            anchor_weight, anchor = 0.0, None
        plans.append((t, idx, read, fraction, [(c, float(w[c]) / total) for c in active], anchor_weight, anchor))
        for c in active:
            members[c].append(i)

    solved: dict[tuple[int, int], np.ndarray] = {}
    for c, family in enumerate(model.families):
        if not members[c]:
            continue
        columns = family.active_pixels()
        rows = frames[members[c]]
        rhs = ((flat_heights[np.ix_(rows, columns)].astype(np.float64) - family.mean[columns][None, :])
               @ family.components[columns])
        prior = family.prior_matrix()
        systems = np.empty((len(members[c]), family.n_components, family.n_components), dtype=np.float64)
        for j, i in enumerate(members[c]):
            t, idx, _, _, _, anchor_weight, anchor = plans[i]
            vm = family.components[idx]
            mean = family.mean[idx]
            observed = flat_heights[t, idx].astype(np.float64) - mean
            if anchor_weight > 0.0 and anchor is not None:
                rhs[j] -= (observed - anchor_weight * (anchor - mean)) @ vm
                systems[j] = prior - (1.0 - anchor_weight) * (vm.T @ vm)
            else:
                rhs[j] -= observed @ vm
                systems[j] = prior - (vm.T @ vm)
        z = np.linalg.solve(systems, rhs[:, :, None])[:, :, 0]
        for j, i in enumerate(members[c]):
            solved[(i, c)] = z[j]

    for i, (t, idx, read, fraction, shares, _, _) in enumerate(plans):
        blend = np.zeros(read.size, dtype=np.float64)
        for c, share in shares:
            family = model.families[c]
            blend += share * (family.mean[read] + family.components[read] @ solved[(i, c)])
        local_weight = 0.80 if fraction <= 0.50 else max(0.50, 0.80 - 0.60 * (fraction - 0.50))
        flat_surface[t, read] = np.clip(local_weight * blend + (1.0 - local_weight) * flat_surface[t, read], 0.0,
                                        HEIGHT_CAP_MM).astype(np.float32)


def slabs(n_frames: int, size: int = SLAB_FRAMES, halo: int = SLAB_HALO) -> Iterator[tuple[int, int, int, int]]:
    """``(s0, s1, h0, h1)`` for each slab: the frames ``[s0, s1)`` it returns and ``[h0, h1)`` it reads."""
    for s0 in range(0, n_frames, size):
        s1 = min(n_frames, s0 + size)
        yield s0, s1, max(0, s0 - halo), min(n_frames, s1 + halo)
