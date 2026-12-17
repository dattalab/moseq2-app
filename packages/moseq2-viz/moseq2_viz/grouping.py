"""Groups of near-duplicate syllables: arrays in, arrays and tables out (the file layer).

A fitted model often has several syllables that are the same movement. This
finds them from the model's own dynamics: each syllable's mean autoregressive
dynamics are rolled forward from the same real starting poses, every pair of
syllables is scored by how alike the movements they predict are, and syllables
that land in one community of the similarity's nearest-neighbour graphs in
almost every run are grouped.

Nothing here reads or writes files. The project layer
(``moseq2_viz.syllable_results``) builds a ``GroupingInputs`` from the
project's model, PCA and scores, and the functions below take it from there:

1. ``check_label_alignment``         the labels line up with the frames whose dynamics they describe
2. ``summarize_syllable_usage``      frames and bouts per syllable; the median bout duration
3. ``compute_direction_similarity``  rollout-direction similarity between every pair of syllables
4. ``run_louvain_sweep``             Louvain on k-nearest-neighbour graphs, every k and seed
5. ``find_consensus_groups``         complete linkage on 1 - co-assignment, cut at ``tau``

``find_syllable_groups`` runs them in order with one ``GroupingSettings``, on
the syllables it is given (the project layer gives the set every view shows,
``moseq2_common.syllables.shown_syllables``). ``consensus_clusters`` cuts the
co-assignment at any other ``tau``, so the groups can be cut again without
computing anything else, and ``transition_communities`` orders syllables by the
Louvain communities of their transitions.

The method, its defaults and its checks are the ``moseq-syllable-grouping``
skill's (``grouping_core.py``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from moseq2_common.report import checkpoint

# networkx, scipy and scikit-learn are imported by the functions that use them, so that importing this module for
# its settings (``moseq2_viz.syllable_results``, which every status reads) stays quick.
if TYPE_CHECKING:
    import networkx as nx

__all__ = ["ALIGNMENT_OFFSETS", "ALIGNMENT_SAMPLE", "ALIGNMENT_SEED", "LOUVAIN_RESOLUTION", "START_SEED",
           "TAU_SENSITIVITY", "TRANSITION_SEED", "DirectionSimilarity", "GroupingInputs", "GroupingResult",
           "GroupingSettings", "LabelAlignmentError", "LouvainSweep", "check_label_alignment",
           "compute_direction_similarity", "consensus_clusters", "find_consensus_groups", "find_syllable_groups",
           "knn_graph", "run_louvain_sweep", "summarize_syllable_usage", "symmetric_similarity",
           "transition_communities", "usable_states"]

ALIGNMENT_SAMPLE = 50_000  # frames sampled for the label-alignment check
ALIGNMENT_OFFSETS = list(range(-3, 4))
ALIGNMENT_SEED = 0
START_SEED = 0  # onset sampling for the rollouts
LOUVAIN_RESOLUTION = 1.0
TAU_SENSITIVITY = [0.8, 0.9, 0.95]  # group counts at these cutoffs are logged alongside tau
TRANSITION_SEED = 0  # Louvain on the transitions, so the order is the same every time

log = logging.getLogger("moseq2.viz")

# ---------------------------------------------------------------- inputs and settings


@dataclass
class GroupingInputs:
    """Everything the method needs from a fitted AR-HMM, in arrays.

    Notation: S states, d PCs, L lags, P pixels; session i has T_i frames.

    Fields
    ------
    ar_mats : (S, d, L*d + 1) float
        Each state's AR matrix, acting on whitened scores. Columns are the
        lags oldest first, d columns per lag (x_{t-L}, ..., x_{t-1}), then one
        column for the affine (bias) term, so the predicted mean is
        x_t = A [x_{t-L}; ...; x_{t-1}; 1]. Every state of the model is
        listed, indexed by state ID; unused states are fine.
    noise_covs : (S, d, d) float
        Each state's noise covariance (Gaussian) or scale matrix (Student t),
        in whitened units. Used only by the label-alignment check.
    nu : (S,) float or None
        Student-t degrees of freedom per state for robust AR-HMMs; None for
        Gaussian ones.
    components : (d, P) float
        The PCA components the scores are coordinates in, one row per PC, in
        the same order as the score columns. Their units set the units of
        ``movement_mm`` (mm of height per score unit per pixel).
    whiten_mean, whiten_chol, whiten_offset : (d,), (d, d) lower triangular, (d,) float
        The whitening the model was fit with: whitened w = whiten_chol^-1 (x - whiten_mean)
        + whiten_offset for PC scores x. For a model fit on unwhitened scores
        use zeros, the identity and zeros.
    scores : list of (T_i, d) float
        Each session's PC scores before whitening, in the units of
        ``components``. NaN rows mark dropped frames. Only the first d PCs.
    labels : list of (T_i,) int
        Each session's state per frame, aligned with ``scores`` at offset 0:
        labels[i][t] is the state whose dynamics produced scores[i][t] from
        the L frames before it. Negative values mark frames with no label
        (moseq2 writes -5 for each session's first L frames).
    session_ids : list of str, optional
        Session names, used only in error messages.

    Attributes set on construction
    ------------------------------
    whitened : list of (T_i, d) float64
        The scores whitened with the fields above.
    """

    ar_mats: np.ndarray
    noise_covs: np.ndarray
    nu: np.ndarray | None
    components: np.ndarray
    whiten_mean: np.ndarray
    whiten_chol: np.ndarray
    whiten_offset: np.ndarray
    scores: list
    labels: list
    session_ids: list | None = None
    whitened: list = field(init=False, repr=False)

    def __post_init__(self):
        self.ar_mats = np.asarray(self.ar_mats, dtype=np.float64)
        self.noise_covs = np.asarray(self.noise_covs, dtype=np.float64)
        self.nu = None if self.nu is None else np.asarray(self.nu, dtype=np.float64)
        self.components = np.asarray(self.components, dtype=np.float64)
        self.whiten_mean = np.asarray(self.whiten_mean, dtype=np.float64)
        self.whiten_chol = np.asarray(self.whiten_chol, dtype=np.float64)
        self.whiten_offset = np.asarray(self.whiten_offset, dtype=np.float64)
        self.scores = [np.asarray(x, dtype=np.float64) for x in self.scores]
        self.labels = [np.asarray(lab) for lab in self.labels]
        if self.session_ids is None:
            self.session_ids = [str(i) for i in range(len(self.scores))]
        S, d, cols = self.ar_mats.shape
        if (cols - 1) % d or cols < d + 1:
            raise ValueError(f"ar_mats has shape {self.ar_mats.shape}; expected (states, d, lags * d + 1).")
        if self.noise_covs.shape != (S, d, d):
            raise ValueError(f"noise_covs has shape {self.noise_covs.shape}; expected {(S, d, d)}.")
        if self.nu is not None and self.nu.shape != (S,):
            raise ValueError(f"nu has shape {self.nu.shape}; expected {(S,)}.")
        if self.components.shape[0] != d:
            raise ValueError(f"components has {self.components.shape[0]} rows; the AR matrices use {d} PCs.")
        if self.whiten_mean.shape != (d,) or self.whiten_chol.shape != (d, d) or self.whiten_offset.shape != (d,):
            raise ValueError(f"Whitening shapes {self.whiten_mean.shape}, {self.whiten_chol.shape}, "
                             f"{self.whiten_offset.shape}; expected {(d,)}, {(d, d)}, {(d,)}.")
        if len(self.scores) != len(self.labels) or len(self.session_ids) != len(self.scores):
            raise ValueError(f"{len(self.scores)} score arrays, {len(self.labels)} label arrays and "
                             f"{len(self.session_ids)} session IDs; expected one of each per session.")
        for k, x, lab in zip(self.session_ids, self.scores, self.labels):
            if x.ndim != 2 or x.shape[1] != d:
                raise ValueError(f"Session {k}: scores have shape {x.shape}; expected (frames, {d}).")
            if x.shape[0] != len(lab):
                raise ValueError(f"Session {k}: {x.shape[0]} score frames but {len(lab)} labels.")
        self.whitened = [np.linalg.solve(self.whiten_chol, (x - self.whiten_mean).T).T + self.whiten_offset
                         for x in self.scores]

    @property
    def n_states(self) -> int:
        return self.ar_mats.shape[0]

    @property
    def npcs(self) -> int:
        return self.ar_mats.shape[1]

    @property
    def nlags(self) -> int:
        return (self.ar_mats.shape[2] - 1) // self.npcs

    @property
    def robust(self) -> bool:
        return self.nu is not None


@dataclass
class GroupingSettings:
    """The method's settings, with its defaults.

    horizon    rollout frames; None means the median bout duration
    max_starts bout onsets sampled per syllable
    k_values   neighbour counts for the Louvain sweep
    seeds      Louvain runs per k
    tau        every pair in a group shares a community in at least this share of runs
    """

    horizon: int | None = None
    max_starts: int = 1000
    k_values: list = field(default_factory=lambda: list(range(2, 21)))
    seeds: int = 50
    tau: float = 0.9

# ---------------------------------------------------------------- helpers


def lagged_design(x: np.ndarray, nlags: int, lag_order: str = "oldest_first") -> tuple[np.ndarray, np.ndarray]:
    """AR predictor rows [x_{t-nlags}, ..., x_{t-1}, 1] for frames t >= nlags, and their validity.

    The AR matrices take the lags oldest first with the bias last;
    "newest_first" exists only so the alignment check can rule it out.
    """
    n, L = x.shape[0], nlags
    lags = [x[L - d: n - d] for d in range(L, 0, -1)]
    if lag_order == "newest_first":
        lags = lags[::-1]
    U = np.concatenate(lags + [np.ones((n - L, 1))], axis=1)
    valid = ~np.isnan(U).any(1) & ~np.isnan(x[L:]).any(1)
    return U, valid


def ar_log_likelihoods(X: np.ndarray, U: np.ndarray, inputs: GroupingInputs, states: np.ndarray) -> np.ndarray:
    """Per-frame AR log-likelihood of X under each state: Gaussian, or multivariate t for robust models."""
    from scipy.special import gammaln

    out = np.empty((X.shape[0], len(states)))
    d = inputs.npcs
    for i, k in enumerate(states):
        L = np.linalg.cholesky(inputs.noise_covs[k])
        z = np.linalg.solve(L, (X - U @ inputs.ar_mats[k].T).T)
        m = (z ** 2).sum(0)
        logdet = np.log(np.diag(L)).sum()
        if inputs.robust:
            nu = float(inputs.nu[k])
            out[:, i] = (gammaln((nu + d) / 2) - gammaln(nu / 2) - 0.5 * d * np.log(nu * np.pi) - logdet
                         - 0.5 * (nu + d) * np.log1p(m / nu))
        else:
            out[:, i] = -0.5 * m - logdet - 0.5 * d * np.log(2 * np.pi)
    return out


def _onsets(labels: list, white: list, state: int, horizon: int, nlags: int) -> list:
    """Every bout onset of ``state`` with nlags valid frames before and ``horizon`` valid frames from onset, as
    (session index, onset frame) pairs."""
    found = []
    for i, (lab, w) in enumerate(zip(labels, white)):
        t = np.flatnonzero((lab[1:] == state) & (lab[:-1] != state)) + 1
        t = t[(t >= nlags) & (t + horizon <= len(lab))]
        bad = np.isnan(w).any(1)
        found.extend((i, int(s)) for s in t if not bad[s - nlags: s + horizon].any())
    return found


def sample_onsets(labels: list, white: list, state: int, horizon: int, nlags: int, max_starts: int,
                  rng: np.random.Generator) -> list:
    """Bout onsets of ``state`` with nlags valid frames before and ``horizon`` valid frames from onset.

    Returns up to max_starts (session index, onset frame) pairs, a random subset when more qualify.
    """
    found = _onsets(labels, white, state, horizon, nlags)
    if len(found) > max_starts:
        idx = rng.choice(len(found), size=max_starts, replace=False)
        found = [found[j] for j in sorted(idx)]
    return found


def usable_states(inputs: GroupingInputs, states: Sequence[int], horizon: int) -> list[int]:
    """The states of ``states`` with at least one bout onset the rollouts can start from: nlags valid frames
    before it and ``horizon`` from it (``compute_direction_similarity`` needs one for every state it is given)."""
    return [int(s) for s in states if _onsets(inputs.labels, inputs.whitened, int(s), horizon, inputs.nlags)]


def roll_forward(lags: np.ndarray, ar_mat: np.ndarray, horizon: int) -> np.ndarray:
    """Noise-free AR rollout of ``horizon`` frames from (n, nlags, npcs) whitened starting lags (oldest first)."""
    window = lags.copy()
    out = np.empty((lags.shape[0], horizon, ar_mat.shape[0]))
    ones = np.ones((lags.shape[0], 1))
    for h in range(horizon):
        nxt = np.concatenate([window.reshape(len(window), -1), ones], axis=1) @ ar_mat.T
        out[:, h] = nxt
        window = np.concatenate([window[:, 1:], nxt[:, None]], axis=1)
    return out


def displacement_cosine(path_a: np.ndarray, path_b: np.ndarray, start: np.ndarray, gram: np.ndarray) -> np.ndarray:
    """Per-start cosine between two predicted movements in pixel space.

    Each movement is the frame-to-frame changes of a raw-PC path, starting
    from the last real frame before onset, concatenated over the horizon. The
    PCA Gram matrix makes the inner product the pixel-space one, and the cosine
    ignores movement size, so a scaled copy of a movement scores 1.
    """
    da = np.diff(np.concatenate([start[:, None], path_a], axis=1), axis=1)
    db = np.diff(np.concatenate([start[:, None], path_b], axis=1), axis=1)
    dot = np.einsum("nhi,ij,nhj->n", da, gram, db)
    na = np.sqrt(np.einsum("nhi,ij,nhj->n", da, gram, da))
    nb = np.sqrt(np.einsum("nhi,ij,nhj->n", db, gram, db))
    return dot / (na * nb)


def knn_graph(S: np.ndarray, k: int) -> nx.Graph:
    """Each syllable linked to its k most similar others (union of the directed links), weight = similarity > 0."""
    import networkx as nx

    n = len(S)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    off = S.copy()
    np.fill_diagonal(off, -np.inf)
    for i in range(n):
        for j in np.argsort(-off[i])[:k]:
            if S[i, j] > 0:
                G.add_edge(i, int(j), weight=float(S[i, j]))
    return G


def consensus_clusters(P: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Complete-linkage clusters of 1 - co-assignment cut so every pair in a cluster has co-assignment >= tau.

    Returns cluster IDs per syllable (singletons included) and the optimally ordered dendrogram leaf order.
    """
    from scipy.cluster.hierarchy import fcluster, leaves_list, linkage, optimal_leaf_ordering
    from scipy.spatial.distance import squareform

    n = len(P)
    if n < 2:
        return np.ones(n, dtype=int), np.arange(n)
    D = 1.0 - P
    np.fill_diagonal(D, 0.0)
    y = squareform(D, checks=False)
    if n == 2:
        Z = linkage(y, method="complete")
    else:
        Z = optimal_leaf_ordering(linkage(y, method="complete"), y)
    return fcluster(Z, t=1.0 - tau + 1e-12, criterion="distance"), leaves_list(Z)


def linkage_tree(P: np.ndarray) -> np.ndarray:
    """The optimally ordered complete-linkage tree of 1 - co-assignment that ``consensus_clusters`` cuts, as
    scipy's linkage matrix (one row per merge: the two clusters merged, the distance between them, the size)."""
    from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering
    from scipy.spatial.distance import squareform

    if len(P) < 2:
        return np.zeros((0, 4))
    D = 1.0 - P
    np.fill_diagonal(D, 0.0)
    y = squareform(D, checks=False)
    Z = linkage(y, method="complete")
    return Z if len(P) == 2 else optimal_leaf_ordering(Z, y)

# ---------------------------------------------------------------- core steps


class LabelAlignmentError(ValueError):
    """The labels agree best with the most likely state somewhere other than offset 0 with oldest-first lags
    (``check_label_alignment``); ``table`` holds the agreement at every offset and lag order."""

    def __init__(self, message: str, table: pd.DataFrame, offset: int, lag_order: str):
        super().__init__(message)
        self.table = table
        self.offset = offset
        self.lag_order = lag_order


def check_label_alignment(inputs: GroupingInputs, sample: int = ALIGNMENT_SAMPLE,
                          offsets: list = ALIGNMENT_OFFSETS, seed: int = ALIGNMENT_SEED) -> pd.DataFrame:
    """Confirm the labels line up with the frames whose dynamics they describe.

    Rollouts start from each bout's real onset, so a label shifted by a frame
    or AR matrices read with the lags in the wrong order would start every
    rollout in the wrong place without any error. On a random sample of frames
    this counts how often the labeled state is the single most likely state,
    for each label offset and both lag orders; the layout is right only if
    agreement peaks at offset 0 with oldest-first lags.

    Returns
    -------
    pd.DataFrame
        offset, lag_order, n_frames, agreement; one row per offset and lag order.

    Raises
    ------
    LabelAlignmentError
        If agreement peaks anywhere but offset 0 with oldest-first lags.
    """
    nlags = inputs.nlags
    states = np.arange(inputs.n_states)
    rng = np.random.default_rng(seed)
    rows = []
    for lag_order in ["oldest_first", "newest_first"]:
        X_all, U_all, labs = [], [], {d: [] for d in offsets}
        for x, lab in zip(inputs.whitened, inputs.labels):
            U, valid = lagged_design(x, nlags, lag_order)
            t = np.arange(nlags, x.shape[0])
            ok = valid.copy()
            for d in offsets:
                td = t + d
                ok &= (td >= 0) & (td < len(lab)) & (lab[np.clip(td, 0, len(lab) - 1)] >= 0)
            X_all.append(x[nlags:][ok])
            U_all.append(U[ok])
            for d in offsets:
                labs[d].append(lab[t[ok] + d])
        X_all, U_all = np.concatenate(X_all), np.concatenate(U_all)
        pick = rng.choice(X_all.shape[0], size=min(sample, X_all.shape[0]), replace=False)
        best = states[ar_log_likelihoods(X_all[pick], U_all[pick], inputs, states).argmax(1)]
        for d in offsets:
            agreement = float((best == np.concatenate(labs[d])[pick]).mean())
            rows.append({"offset": d, "lag_order": lag_order, "n_frames": len(pick), "agreement": agreement})
            log.info(f"check_label_alignment: lags {lag_order}, offset {d:+d}: agreement {agreement:.3f}")
    df = pd.DataFrame(rows)
    top = df.loc[df["agreement"].idxmax()]
    if top["offset"] != 0 or top["lag_order"] != "oldest_first":
        raise LabelAlignmentError(
            f"Labels agree best with the most likely state at offset {top['offset']:+d} with {top['lag_order']} "
            f"lags (agreement {top['agreement']:.3f}), not offset 0 with oldest-first lags.\n{df.to_string()}",
            df, int(top["offset"]), str(top["lag_order"]))
    return df


def summarize_syllable_usage(inputs: GroupingInputs, states: Sequence[int]) -> tuple[pd.DataFrame, dict]:
    """Frames and bouts per syllable, the syllables grouped, and the model's median bout duration.

    A syllable's frames are those whose own and lag scores exist. The
    median bout duration over every complete bout of every state sets the
    default rollout horizon, so a rollout spans a typical bout.

    Returns
    -------
    usage : pd.DataFrame
        One row per state, most frames first: state, usage_rank, n_frames, n_bouts, frame_fraction,
        cumulative_fraction, analysed (among ``states``).
    bouts : dict
        median_bout_frames (float) and n_bouts (int) over complete bouts of every state.
    """
    n_states = inputs.n_states
    n_frames = np.zeros(n_states, dtype=np.int64)
    n_bouts = np.zeros(n_states, dtype=np.int64)
    durations = []
    for x, lab in zip(inputs.whitened, inputs.labels):
        _, valid = lagged_design(x, inputs.nlags)
        z = lab[inputs.nlags:]
        n_frames += np.bincount(z[valid & (z >= 0)], minlength=n_states)
        real = lab[lab >= 0]
        if real.size:
            n_bouts += np.bincount(real[np.concatenate([[True], real[1:] != real[:-1]])], minlength=n_states)
        b = np.flatnonzero(lab[1:] != lab[:-1]) + 1  # complete bouts only: the first and last runs are cut off
        durs, run_labels = np.diff(b), lab[b[:-1]]
        durations.append(durs[run_labels >= 0])
    durations = np.concatenate(durations)
    median_dur = float(np.median(durations)) if durations.size else 0.0
    order = np.argsort(-n_frames, kind="stable")
    frac = n_frames[order] / max(n_frames.sum(), 1)
    syl = pd.DataFrame({"state": order, "usage_rank": np.arange(1, n_states + 1), "n_frames": n_frames[order],
                        "n_bouts": n_bouts[order], "frame_fraction": frac, "cumulative_fraction": np.cumsum(frac),
                        "analysed": np.isin(order, list(states))})
    log.info(f"summarize_syllable_usage: {int(syl['analysed'].sum())} syllables analysed; median bout "
             f"{median_dur:g} frames")
    return syl, {"median_bout_frames": median_dur, "n_bouts": int(len(durations))}


@dataclass
class DirectionSimilarity:
    """Output of ``compute_direction_similarity``.

    states      (n,) state IDs, in the order of every other array's rows and columns
    C_dir       (n, n) mean cosine of b's predicted movement with a's, over a's onsets (row a, column b)
    n_starts    (n,) onsets used per syllable
    movement_mm (n,) RMS predicted movement per pixel per frame of each syllable's own rollouts
    horizon     rollout length in frames
    """

    states: np.ndarray
    C_dir: np.ndarray
    n_starts: np.ndarray
    movement_mm: np.ndarray
    horizon: int

    @property
    def S(self) -> np.ndarray:
        """The symmetric similarity used for grouping."""
        return symmetric_similarity(self.C_dir)


def symmetric_similarity(C_dir: np.ndarray) -> np.ndarray:
    """S = (C + C^T) / 2: the rollout-direction similarity averaged over both syllables' onsets."""
    return (C_dir + C_dir.T) / 2


def compute_direction_similarity(inputs: GroupingInputs, states: np.ndarray, horizon: int, max_starts: int,
                                 seed: int = START_SEED,
                                 advance: Callable[[], None] | None = None) -> DirectionSimilarity:
    """Rollout-direction similarity between every pair of the given syllables.

    For syllable a, up to ``max_starts`` real bout onsets are sampled. From
    each onset's nlags preceding (real) frames, every listed syllable's mean
    AR dynamics are rolled forward ``horizon`` frames without noise, mapped back
    to raw PC scores, and compared with syllable a's rollout by the cosine of
    the predicted movements in pixel space (``displacement_cosine``).
    C_dir[a, b] is the mean over a's onsets; the symmetric similarity used for
    grouping averages both directions. Movement size is ignored, so the same
    movement at a different body size or amplitude scores as similar; a
    different speed does not. movement_mm records each syllable's typical
    predicted movement (RMS per pixel per frame, mm for depth MoSeq), since
    direction is poorly defined for syllables that barely move. ``advance`` is
    called once each syllable is done.

    Raises
    ------
    ValueError
        If a state has no onset with nlags valid frames before it and ``horizon`` after (``usable_states``
        finds those that do).
    """
    nlags = inputs.nlags
    raw, white = inputs.scores, inputs.whitened
    mu, L, offset = inputs.whiten_mean, inputs.whiten_chol, inputs.whiten_offset
    comps = inputs.components
    gram = comps @ comps.T
    n_pixels = comps.shape[1]
    rng = np.random.default_rng(seed)
    states = np.asarray(states)
    n = len(states)
    C_dir = np.zeros((n, n))
    n_starts = np.zeros(n, dtype=int)
    movement_mm = np.zeros(n)
    for a, s in enumerate(states):
        checkpoint()
        starts = sample_onsets(inputs.labels, white, int(s), horizon, nlags, max_starts, rng)
        if not starts:
            raise ValueError(f"State {s} has no bout onset with {nlags} valid frames before and {horizon} after; "
                             "leave it out of the states grouped.")
        n_starts[a] = len(starts)
        lags = np.stack([white[i][t - nlags:t] for i, t in starts])
        start_raw = np.stack([raw[i][t - 1] for i, t in starts])
        paths = np.stack([(roll_forward(lags, inputs.ar_mats[k], horizon) - offset) @ L.T + mu for k in states])
        own = np.diff(np.concatenate([start_raw[:, None], paths[a]], axis=1), axis=1)
        movement_mm[a] = np.sqrt(np.einsum("nhi,ij,nhj->nh", own, gram, own).mean() / n_pixels)
        for b in range(n):
            C_dir[a, b] = displacement_cosine(paths[a], paths[b], start_raw, gram).mean()
        log.info(f"compute_direction_similarity: [{a + 1}/{n}] state {s}: {len(starts)} onsets, "
                 f"movement {movement_mm[a]:.3f} mm/pixel/frame")
        if advance is not None:
            advance()
    return DirectionSimilarity(states=states, C_dir=C_dir, n_starts=n_starts, movement_mm=movement_mm,
                               horizon=horizon)


@dataclass
class LouvainSweep:
    """Output of ``run_louvain_sweep``.

    k_values (n_k,) neighbour counts
    labels   (n_k, seeds, n) community of each syllable in each run
    P        (n, n) share of all runs in which two syllables share a community
    runs     one row per run: k, seed, n_communities, mean_silhouette, modularity
    summary  one row per k: n_edges, silhouette mean and SD, community-count mean/min/max,
             seed_stability_ari, mean_modularity, best (highest mean silhouette)
    """

    k_values: list
    labels: np.ndarray
    P: np.ndarray
    runs: pd.DataFrame
    summary: pd.DataFrame


def run_louvain_sweep(S: np.ndarray, k_values: list, seeds: int, resolution: float = LOUVAIN_RESOLUTION,
                      advance: Callable[[], None] | None = None) -> LouvainSweep:
    """Louvain communities on k-nearest-neighbour graphs for every k in k_values, ``seeds`` seeds each.

    No single k is right, and Louvain depends on its seed, so groups come from
    all runs pooled. Per run: community count, mean silhouette (distance
    1 - similarity, comparable across k) and modularity. Per k: silhouette
    mean and SD, community-count range and seed stability (mean ARI over all
    pairs of runs). P[i, j] is the share of all runs in which i and j share a
    community. ``advance`` is called once each k is done.
    """
    from networkx.algorithms.community import louvain_communities, modularity
    from sklearn.metrics import adjusted_rand_score, silhouette_samples

    n = len(S)
    D = 1.0 - S
    np.fill_diagonal(D, 0.0)
    D = np.clip(D, 0.0, None)
    labels = np.zeros((len(k_values), seeds, n), dtype=int)
    runs, summary = [], []
    for ki, k in enumerate(k_values):
        checkpoint()
        G = knn_graph(S, k)
        for seed in range(seeds):
            comms = louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
            for ci, c in enumerate(comms):
                labels[ki, seed, list(c)] = ci
            m = len(comms)
            sil = float(silhouette_samples(D, labels[ki, seed], metric="precomputed").mean()) if 2 <= m < n else np.nan
            # a graph with no edge (no pair of syllables similar at all) has no modularity
            runs.append({"k": k, "seed": seed, "n_communities": m, "mean_silhouette": sil,
                         "modularity": modularity(G, comms, weight="weight", resolution=resolution)
                         if G.number_of_edges() else np.nan})
        r = pd.DataFrame(runs[-seeds:])
        stability = float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labels[ki], 2)]))
        summary.append({"k": k, "n_edges": G.number_of_edges(), "mean_silhouette": r["mean_silhouette"].mean(),
                        "sd_silhouette": r["mean_silhouette"].std(), "mean_n_communities": r["n_communities"].mean(),
                        "min_n_communities": r["n_communities"].min(), "max_n_communities": r["n_communities"].max(),
                        "seed_stability_ari": stability, "mean_modularity": r["modularity"].mean()})
        log.info(f"run_louvain_sweep: [{ki + 1}/{len(k_values)}] k={k}: silhouette "
                 f"{summary[-1]['mean_silhouette']:.3f}, {summary[-1]['mean_n_communities']:.1f} communities, "
                 f"stability ARI {stability:.3f}")
        if advance is not None:
            advance()
    flat = labels.reshape(-1, n)
    P = np.zeros((n, n))
    for lab in flat:
        P += lab[:, None] == lab[None, :]
    P /= max(len(flat), 1)
    summ = pd.DataFrame(summary)
    if len(summ):
        summ["best"] = summ["mean_silhouette"] == summ["mean_silhouette"].max()
    log.info(f"run_louvain_sweep: {len(flat)} runs pooled")
    return LouvainSweep(k_values=list(k_values), labels=labels, P=P, runs=pd.DataFrame(runs), summary=summ)


def find_consensus_groups(states: np.ndarray, P: np.ndarray, labels: np.ndarray, k_values: list, S: np.ndarray,
                          n_frames: np.ndarray, tau: float,
                          sensitivity: list = TAU_SENSITIVITY) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Groups of syllables that share a community in almost every pooled run.

    A group is a complete-linkage cluster of 1 - co-assignment cut at
    1 - tau, so every pair of members shares a community in at least tau of
    the runs. Per group: size, weakest and mean pairwise co-assignment, the
    share of runs in which the whole group shares one community, the k values
    at which it does so in at least tau of seeds, its share of frames and mean
    within-group direction similarity. Groups are named G1, G2, ... from most
    to least often together. Group counts at the ``sensitivity`` cutoffs are logged.

    Parameters
    ----------
    states : (n,) state IDs, the row order of every other argument
    P : (n, n) co-assignment from ``run_louvain_sweep``
    labels : (n_k, seeds, n) Louvain communities from ``run_louvain_sweep``
    k_values : (n_k,) neighbour counts of ``labels``' first axis
    S : (n, n) symmetric direction similarity
    n_frames : (n,) frames per state, for each group's share of frames
    tau : co-assignment every pair in a group reaches

    Returns
    -------
    groups : pd.DataFrame
        One row per group: group, states (space-separated, most central first),
        size, min/mean_pair_coassignment, together_fraction, n_k_held,
        k_min_held, k_max_held, frame_share, mean_within_similarity.
    members : pd.DataFrame
        One row per syllable in dendrogram order: state, group (or "ungrouped"),
        leaf_position, mean_coassignment_with_group, strongest_partner,
        strongest_partner_coassignment.
    """
    n_frames = np.asarray(n_frames)
    total = max(n_frames.sum(), 1)
    n = len(states)
    flat = labels.reshape(-1, n)
    for t in sorted(set(sensitivity + [tau])):
        cl, _ = consensus_clusters(P, t)
        sizes = np.bincount(cl)[np.bincount(cl) > 1]
        log.info(f"find_consensus_groups: at co-assignment >= {t}: {len(sizes)} groups covering "
                 f"{sizes.sum()} of {n} syllables")
    clusters, leaves = consensus_clusters(P, tau)
    leaf_pos = np.empty(n, dtype=int)
    leaf_pos[leaves] = np.arange(n)
    groups = []
    for c in np.unique(clusters):
        m = np.flatnonzero(clusters == c)
        if len(m) < 2:
            continue
        off = ~np.eye(len(m), dtype=bool)
        pm = P[np.ix_(m, m)][off]
        together = np.array([[len(set(labels[ki, s, m])) == 1 for s in range(labels.shape[1])]
                             for ki in range(labels.shape[0])])
        held = [int(k) for k, f in zip(k_values, together.mean(1)) if f >= tau]
        mean_in = np.array([P[i, m[m != i]].mean() for i in m])
        groups.append({"members": m[np.argsort(-mean_in, kind="stable")], "size": len(m),
                       "min_pair_coassignment": float(pm.min()), "mean_pair_coassignment": float(pm.mean()),
                       "together_fraction": float(np.mean([len(set(lab[m])) == 1 for lab in flat])),
                       "n_k_held": len(held), "k_min_held": min(held) if held else None,
                       "k_max_held": max(held) if held else None,
                       "frame_share": float(n_frames[m].sum() / total),
                       "mean_within_similarity": float(S[np.ix_(m, m)][off].mean())})
    groups.sort(key=lambda g: (-g["together_fraction"], -g["size"]))
    group_of, mean_with, rows = {}, {}, []
    for gi, g in enumerate(groups):
        name = f"G{gi + 1}"
        for i in g["members"]:
            group_of[i] = name
            mean_with[i] = float(P[i, g["members"][g["members"] != i]].mean())
        rows.append({"group": name, "states": " ".join(str(int(states[i])) for i in g["members"]),
                     **{k: v for k, v in g.items() if k != "members"}})
        log.info(f"find_consensus_groups: {name} (n={g['size']}): together {g['together_fraction']:.2f} of runs, "
                 f"weakest pair {g['min_pair_coassignment']:.2f}, states {rows[-1]['states']}")
    Poff = P.copy()
    np.fill_diagonal(Poff, -1)
    members = []
    for i in range(n):
        j = int(np.argmax(Poff[i])) if n > 1 else i
        members.append({"state": int(states[i]), "group": group_of.get(i, "ungrouped"),
                        "leaf_position": int(leaf_pos[i]),
                        "mean_coassignment_with_group": mean_with.get(i, np.nan),
                        "strongest_partner": int(states[j]), "strongest_partner_coassignment": float(P[i, j])})
    log.info(f"find_consensus_groups: {len(groups)} groups covering {len(group_of)} of {n} syllables")
    columns = ["group", "states", "size", "min_pair_coassignment", "mean_pair_coassignment", "together_fraction",
               "n_k_held", "k_min_held", "k_max_held", "frame_share", "mean_within_similarity"]
    return (pd.DataFrame(rows, columns=columns),
            pd.DataFrame(members).sort_values("leaf_position").reset_index(drop=True))

# ---------------------------------------------------------------- all steps


@dataclass
class GroupingResult:
    """Every output of ``find_syllable_groups``; see each core function for the fields' contents. ``k_values`` are
    the neighbour counts the sweep ran (``GroupingSettings.k_values`` below the number of syllables)."""

    alignment: pd.DataFrame
    usage: pd.DataFrame
    bouts: dict
    similarity: DirectionSimilarity
    sweep: LouvainSweep
    groups: pd.DataFrame
    members: pd.DataFrame
    k_values: list


def find_syllable_groups(inputs: GroupingInputs, states: Sequence[int], settings: GroupingSettings | None = None,
                         *, advance: Callable[[], None] | None = None) -> GroupingResult:
    """Run the five core steps in order on ``states``, writing nothing.

    A k-nearest-neighbour graph links each syllable to at most n - 1 others, so the sweep runs the k of
    ``settings.k_values`` below the number of syllables n; with fewer than three syllables there is no graph to
    sweep, and every syllable is its own. ``advance`` is called once per syllable of the similarity and once per k
    of the sweep.
    """
    settings = settings or GroupingSettings()
    states = np.asarray([int(s) for s in states], dtype=int)
    alignment = check_label_alignment(inputs)
    usage, bouts = summarize_syllable_usage(inputs, states)
    horizon = settings.horizon or max(1, int(round(bouts["median_bout_frames"])))
    sim = compute_direction_similarity(inputs, states, horizon, settings.max_starts, advance=advance)
    k_values = [int(k) for k in settings.k_values if k < len(states)]
    sweep = run_louvain_sweep(sim.S, k_values, settings.seeds if k_values else 0, advance=advance)
    if not k_values:
        sweep.P = np.eye(len(states))
    n_frames = usage.set_index("state").loc[[int(s) for s in states], "n_frames"].to_numpy()
    groups, members = find_consensus_groups(states, sweep.P, sweep.labels, k_values, sim.S, n_frames, settings.tau)
    return GroupingResult(alignment=alignment, usage=usage, bouts=bouts, similarity=sim, sweep=sweep,
                          groups=groups, members=members, k_values=k_values)


def transition_communities(counts: np.ndarray, seed: int = TRANSITION_SEED,
                           resolution: float = LOUVAIN_RESOLUTION) -> tuple[np.ndarray, np.ndarray]:
    """Louvain communities of the transitions among n syllables, and the order that places each community's
    syllables together.

    ``counts[a, b]`` is how many times syllable b followed syllable a. The graph links every pair that follows
    each other either way, weighted by both directions' counts together, and networkx's Louvain runs on it with
    a fixed ``seed``, so the same counts give the same communities every time. Communities are numbered from the
    one whose syllables take part in the most transitions, and the order lists them in that order, each one's
    syllables by their number.

    Returns
    -------
    community : (n,) int, each syllable's community
    order : (n,) int, the syllables (row indices of ``counts``) in community order
    """
    import networkx as nx
    from networkx.algorithms.community import louvain_communities

    counts = np.asarray(counts, dtype=float)
    n = len(counts)
    if n == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    both = counts + counts.T
    np.fill_diagonal(both, 0)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for a, b in zip(*np.nonzero(np.triu(both, 1))):
        G.add_edge(int(a), int(b), weight=float(both[a, b]))
    found = [sorted(c) for c in louvain_communities(G, weight="weight", resolution=resolution, seed=seed)]
    weight = [both[c].sum() for c in found]
    found = [c for _, c in sorted(zip(weight, found), key=lambda item: (-item[0], item[1][0]))]
    community = np.zeros(n, dtype=int)
    for ci, c in enumerate(found):
        community[c] = ci
    order = np.array([s for c in found for s in c], dtype=int)
    return community, order
