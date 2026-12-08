"""How one syllable leads to the next, per group: the matrices the analysis computes.

``moseq2 analyze`` computes one transition matrix per group
(``moseq2_viz.model.trans_graph.get_group_trans_mats``), as the 1.x
Analysis notebook's cell 12 did, and draws them side by side
(``moseq2_viz.project``'s transition matrices part). ``conftest.transitions``
runs that computation on the finished project.

Usage says how often a syllable happens; this says what it follows and
what follows it. Two groups can use the same syllables equally often and
string them together quite differently, and that is a result usage alone
cannot show.

Each session is in its group in config.yaml, and the sessions whose group
changed since the fit are named; a model fit with a separate transition matrix
per group keeps the groups it was fit with.

One matrix per group, syllable by syllable, over the syllables that cover
99% of the frames (``conftest.covered``). ``normalize`` chooses what an
entry means: ``bigram`` makes the whole matrix a distribution over
transitions, ``rows`` makes each row the distribution of what follows that
syllable, ``columns`` the distribution of what precedes it.
"""

from __future__ import annotations

import numpy as np
import pytest

from moseq2_common.bookkeeping import session_index
from moseq2_viz.model.trans_graph import (
    get_group_trans_mats,
    get_trans_graph_groups,
)
from moseq2_viz.model.util import parse_model_results, relabel_by_usage


def test_every_modelled_session_is_assigned_its_group(transitions, sorted_index):
    """1. Where the per-group split comes from.

    The grouping is read out of the model rather than the index, because
    the model holds only the sessions it was fit on. If the two
    disagreed, the matrices would be averaging the wrong animals
    together.
    """
    expected = {uuid: entry["group"] for uuid, entry in sorted_index["files"].items()}
    assigned = dict(zip(transitions["uuids"], transitions["label_group"]))

    assert set(assigned) <= set(expected)
    for uuid, group in assigned.items():
        assert group == expected[uuid], f"{uuid} is {group} in the model, {expected[uuid]} in the index"

    assert len(transitions["group"]) > 1, "one group; there is nothing to compare"


def test_there_is_one_square_matrix_per_group(transitions, covered):
    """2. Syllable by syllable, for each condition.

    The matrix has to be square and cover every syllable being analysed:
    the analysis slices it to ``max_syllables`` and indexes both axes by
    syllable number.
    """
    assert len(transitions["trans_mats"]) == len(transitions["group"])
    for name, matrix in zip(transitions["group"], transitions["trans_mats"]):
        assert matrix.shape == (covered, covered), f"{name} is {matrix.shape}"
        assert np.isfinite(matrix).all(), f"{name} holds non-finite entries"
        assert (matrix >= 0).all(), f"{name} holds a negative probability"


def test_bigram_normalisation_makes_the_whole_matrix_a_distribution(transitions):
    """3. What an entry of the matrix means under the default.

    With ``bigram`` every entry is the share of all transitions that went
    from one syllable to another, so the matrix sums to one and two
    groups are directly comparable on the shared colour scale the figure
    sets.
    """
    for name, matrix in zip(transitions["group"], transitions["trans_mats"]):
        assert matrix.sum() == pytest.approx(1.0), name


def test_row_normalisation_asks_a_different_question(analysis, covered, transitions):
    """4. ``normalize`` is a real choice.

    Row-normalized, each row is the distribution over what follows that
    syllable, so every row sums to one regardless of how often the
    syllable occurred. That answers "what does the mouse do next" rather
    than "what does it do most".
    """
    model_data = parse_model_results(str(analysis.model))
    model_data["labels"] = relabel_by_usage(model_data["labels"], count="usage")[0]
    label_group, _ = get_trans_graph_groups(model_data, session_index(analysis.project), str(analysis.model))

    by_row, _ = get_group_trans_mats(
        model_data["labels"], label_group, transitions["group"], covered, normalize="rows"
    )

    for name, matrix in zip(transitions["group"], by_row):
        totals = matrix.sum(axis=1)
        used = totals > 0
        np.testing.assert_allclose(totals[used], 1.0, atol=1e-9, err_msg=name)


def test_each_group_brings_the_usage_counts_the_graph_scales_nodes_by(transitions, covered):
    """5. The analysis exports these beside the matrices, and its transition graph sizes nodes by them."""
    assert len(transitions["usages"]) == len(transitions["group"])
    for name, usage in zip(transitions["group"], transitions["usages"]):
        assert set(usage) >= set(range(covered)), f"{name} is missing syllables"
        assert all(count >= 0 for count in usage.values()), name
