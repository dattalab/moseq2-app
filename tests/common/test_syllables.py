"""How a model's syllables are numbered, and how many of them the analysis covers (``moseq2_common.syllables``).

A syllable occurs once for each run of it in a recording's labels (a bout),
labels below 0 being no syllable. A model numbers its syllables by how many
times each occurs, the one that occurs most numbered 0, as 1.x's
``relabel_by_usage(..., count="usage")`` did, and ``covering`` counts how many,
from 0, make up a share of the times syllables occur. ``renumber`` reorders a
model file's contents and records each syllable's number before; a file without
the record is renumbered when it is read (``renumbered``).
"""

from __future__ import annotations

import numpy as np
import pytest

from moseq2_common.syllables import (RENUMBERED, SHARE, covering, occurrences, original_numbers, renumber,
                                     renumbered, shown_syllables, usage_order)

#: Three frames of no syllable, as every recording's labels start (a model's ``nlags``).
LEAD = [-5, -5, -5]


def _runs(*runs) -> np.ndarray:
    """Labels made of ``runs``, each (syllable, frames), after ``LEAD``."""
    return np.array(LEAD + [syllable for syllable, frames in runs for _ in range(frames)])


def test_a_syllable_occurs_once_per_bout_whatever_its_length():
    labels = [_runs((2, 10), (0, 1), (2, 1), (1, 4)), _runs((2, 3), (0, 30))]

    np.testing.assert_array_equal(occurrences(labels), [2, 1, 3])
    np.testing.assert_array_equal(occurrences(labels, num_states=5), [2, 1, 3, 0, 0])
    # by recording, as viz holds them, counts the same
    np.testing.assert_array_equal(occurrences({"a": labels[0], "b": labels[1]}), [2, 1, 3])


def test_labels_beyond_the_model_say_which_syllable():
    with pytest.raises(ValueError, match="The labels hold syllable 4, and the model has only 3 syllables"):
        occurrences([_runs((4, 2))], num_states=3)


def test_covering_counts_occurrences_not_frames():
    """Syllable 0 occurs 6 times for a frame each, syllable 1 three times for ten frames each, syllable 2 once.

    By occurrences syllable 0 makes up 60% and syllables 0 and 1 make up 90%, so 75% takes two. Ranked by frames,
    as the analysis counted before, syllable 1 alone labels 30 of the 37 frames (81%) and 75% took one.
    """
    labels = [_runs((0, 1), (1, 10), (0, 1), (1, 10), (0, 1), (1, 10), (0, 1), (2, 1), (0, 1)), _runs((0, 1))]

    np.testing.assert_array_equal(occurrences(labels), [6, 3, 1])
    assert covering(labels, 0.75) == 2
    assert covering(labels, 0.5) == 1
    assert covering(labels, 0.95) == 3
    assert covering(labels, 1.0) == 3
    assert covering([np.array(LEAD)], 0.99) == 0


def test_every_view_shows_the_syllables_that_make_up_99_percent_of_occurrences():
    """Syllable 0 occurs 50 times, syllable 1 48 times, syllables 2 and 3 once each: 0 and 1 make up 98%, so the
    syllables every view shows are 0 to 2."""
    labels = [_runs(*[(0, 1), (1, 1)] * 48, (0, 1), (2, 1), (0, 1), (3, 1))]

    np.testing.assert_array_equal(occurrences(labels), [50, 48, 1, 1])
    assert SHARE == 0.99
    assert shown_syllables(labels) == covering(labels, SHARE) == 3
    assert covering(labels, 0.98) == 2


def test_covering_matches_1_5_0s_count():
    """1.5.0's notebook cut the analysis off at ``get_num_syllables_for_coverage`` of labels numbered by usage.

    The shares are ones no syllable's cumulative share lands on exactly: there 1.5.0's running sum of fractions
    can fall a rounding error short and take one syllable more, where ``covering`` counts whole occurrences.
    """
    from moseq2_viz.model.util import get_num_syllables_for_coverage, relabel_by_usage

    rng = np.random.default_rng(0)
    for _ in range(20):
        raw = [np.concatenate([LEAD, rng.choice(30, size=400, p=rng.dirichlet(np.ones(30) * 0.3))])
               for _ in range(3)]
        numbered, _ = relabel_by_usage(raw, count="usage")
        for share in (0.6, 0.9, 0.99):
            assert covering(numbered, share) == get_num_syllables_for_coverage(numbered, n_explained=share * 100)


def test_usage_order_matches_relabel_by_usage():
    """Most occurrences first, ``order[new] == old``; syllables that occur equally often keep their order."""
    from moseq2_viz.model.util import relabel_by_usage

    rng = np.random.default_rng(1)
    raw = [np.concatenate([LEAD, rng.integers(0, 12, size=300)]) for _ in range(4)]

    order = usage_order(raw)
    _, ordering = relabel_by_usage(raw, count="usage")

    assert order.tolist() == [int(s) for s in ordering]
    counts = occurrences(raw)[order]
    assert (np.diff(counts) <= 0).all()


def test_ties_keep_their_order():
    labels = [_runs((3, 1), (1, 1), (3, 1), (2, 1), (1, 1), (0, 1))]

    assert usage_order(labels, num_states=5).tolist() == [1, 3, 0, 2, 4]


def _contents() -> dict:
    """A model file's contents with three syllables: 2 occurs most, then 0, then 1."""
    labels = [_runs((2, 4), (0, 2), (2, 1), (1, 3), (2, 2)), _runs((0, 1), (2, 5))]
    return {
        "labels": labels,
        "model_parameters": {"ar_mat": [np.full((2, 4), s) for s in range(3)],
                             "sig": [np.full((2, 2), 10 + s) for s in range(3)], "nu": [20.0, 21.0, 22.0],
                             "kappa": 100.0},
        "expected_states": [np.tile(np.arange(3.0), (len(item), 1)) for item in labels],
        "keys": ["a", "b"],
    }


def test_renumbering_reorders_everything_indexed_by_syllable_and_records_it():
    before = _contents()
    after = renumbered(_contents())

    assert after[RENUMBERED] == {"by": "usage", "original": [2, 0, 1]}
    assert original_numbers(after) == [2, 0, 1]
    new = {2: 0, 0: 1, 1: 2}
    for old, relabelled in zip(before["labels"], after["labels"]):
        np.testing.assert_array_equal(relabelled, [new.get(int(s), int(s)) for s in old])
        assert relabelled.dtype == old.dtype
    for key in ("ar_mat", "sig"):
        for number, original in enumerate([2, 0, 1]):
            np.testing.assert_array_equal(after["model_parameters"][key][number],
                                          before["model_parameters"][key][original])
    assert after["model_parameters"]["nu"] == [22.0, 20.0, 21.0]
    assert after["model_parameters"]["kappa"] == 100.0
    for item in after["expected_states"]:
        np.testing.assert_array_equal(item[0], [2.0, 0.0, 1.0])
    assert after["keys"] == ["a", "b"]


def test_renumbered_contents_are_read_as_they_are():
    once = renumbered(_contents())
    labels = [item.copy() for item in once["labels"]]

    twice = renumbered(once)

    assert twice[RENUMBERED] == {"by": "usage", "original": [2, 0, 1]}
    for item, kept in zip(twice["labels"], labels):
        np.testing.assert_array_equal(item, kept)


def test_a_second_renumbering_keeps_each_syllables_first_number():
    contents = renumbered(_contents())

    renumber(contents, [2, 1, 0])

    assert original_numbers(contents) == [1, 0, 2]


def test_labels_by_recording_are_renumbered_by_recording():
    contents = _contents()
    contents["labels"] = dict(zip(contents["keys"], contents["labels"]))

    after = renumbered(contents)

    assert list(after["labels"]) == ["a", "b"]
    np.testing.assert_array_equal(after["labels"]["b"], LEAD + [1, 0, 0, 0, 0, 0])


def test_a_renumbering_must_give_every_syllable_one_number():
    with pytest.raises(ValueError, match=r"A renumbering gives every syllable one new number, and \[0, 0, 1\]"):
        renumber(_contents(), [0, 0, 1])


def test_what_is_not_a_model_file_is_left_as_it_is():
    assert renumbered(None) is None
    assert renumbered({"labels": None}) == {"labels": None}
    assert original_numbers({}) is None
