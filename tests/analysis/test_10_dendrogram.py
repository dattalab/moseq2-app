"""Which syllables are versions of the same movement: what the dendrogram is built from.

The model's syllables are not independent. Several will be slow forward
walks that differ only in speed, and a few will be near-duplicates the
fitting split apart. ``moseq2 analyze`` measures how alike their dynamics
are and draws the result as a tree (``moseq2_viz.project``'s dendrogram
part), so a user can see which syllables sit together before reading
anything into a difference between them.

The distance is taken from the model itself rather than from the
recordings: each syllable is an autoregressive matrix saying how the
mouse's pose carries forward while it is in that state, and ``ar[init]``
compares those matrices. So the tree describes what the model learned,
not what any one animal did.
"""

from __future__ import annotations

import json

import numpy as np


def test_the_distances_are_a_symmetric_comparison_of_every_pair(analysis, covered):
    """What the tree is built from.

    ``ar[init]`` compares the autoregressive matrix of each syllable
    against every other, giving a square matrix of distances. The tree is
    only as meaningful as this: it has to be symmetric, zero down the
    diagonal and positive elsewhere, or the clustering is reading noise.
    """
    from moseq2_common.bookkeeping import session_index
    from moseq2_viz.model.dist import get_behavioral_distance
    from moseq2_viz.util import get_sorted_index

    index = get_sorted_index(session_index(analysis.project))
    distances = get_behavioral_distance(
        index, str(analysis.model), max_syllable=covered, distances="ar[init]"
    )["ar[init]"]

    assert distances.shape == (covered, covered)
    np.testing.assert_allclose(distances, distances.T, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(np.diag(distances), 0.0, atol=1e-9)

    off_diagonal = distances[~np.eye(covered, dtype=bool)]
    assert (off_diagonal > 0).all(), "two syllables are indistinguishable"
    assert np.isfinite(distances).all()


def test_each_leaf_is_a_syllable_analyzed_named_as_typed(analysis_project_1_6, tmp_path, monkeypatch):
    """One leaf per syllable analyzed, 0 to n - 1 in the model's numbering, each labelled with its number, then
    the name typed for it in the Analysis step when there is one. A name for a syllable beyond the ones analyzed,
    or an empty one, is left out, in the figure and in the numbers saved beside it that the page draws."""
    from analysis_projects import analysis_files
    from moseq2_viz import steps
    from moseq2_viz.model.util import parse_model_results
    from moseq2_viz.project import covering

    drawn = []
    real = steps.save_figure

    def kept(figure, *args, **kwargs):
        drawn.append(figure)
        return real(figure, *args, **kwargs)

    monkeypatch.setattr(steps, "save_figure", kept)
    model, extractions, scores, _ = analysis_files(analysis_project_1_6)
    covered = covering(list(parse_model_results(str(model))["labels"]))
    names = {0: "rear", 2: "walk", 5: "", covered + 3: "beyond"}

    result = steps.dendrogram(model, extractions, scores, tmp_path / "dendrogram", max_syllable=covered,
                              names=names)

    (figure,) = drawn
    leaves = [label.get_text() for label in figure.axes[0].get_xticklabels()]
    assert len(leaves) == covered
    assert set(leaves) == ({str(i) for i in range(covered)} - {"0", "2"}) | {"0 rear", "2 walk"}
    assert not any("beyond" in leaf for leaf in leaves)
    saved = json.loads(result.data_file.read_text(encoding="utf-8"))
    assert sorted(saved["leaves"]) == list(range(covered))
    assert [steps._leaf(s, saved["names"]) for s in saved["leaves"]] == leaves
    assert saved["names"] == {"0": "rear", "2": "walk"}
