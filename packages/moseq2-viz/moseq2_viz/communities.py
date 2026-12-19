"""The Louvain communities of a model's transitions: arrays in, arrays out (the file layer).

``transition_communities`` orders the syllables so that those that follow each
other most often sit together; Fit model's statistics stage
(``moseq2_viz.syllable_results``) writes the order beside the transition
counts, and Analysis shows each group's transitions in it. The graph and the
Louvain run are networkx's, with a fixed seed, so the same counts give the same
order every time.
"""

from __future__ import annotations

import numpy as np

__all__ = ["LOUVAIN_RESOLUTION", "TRANSITION_SEED", "transition_communities"]

LOUVAIN_RESOLUTION = 1.0
TRANSITION_SEED = 0  # Louvain on the transitions, so the order is the same every time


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
