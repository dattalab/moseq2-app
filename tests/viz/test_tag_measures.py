"""Each recording's measures of each syllable tag (``moseq2_viz.syllable_results.tag_rows``), worked by hand.

A tag is measured from the recording's labels with every frame of a syllable
under it relabelled as the tag, by the function a syllable's row comes from:
syllables of the tag back to back make one bout of it, a syllable under two tags
counts in both, and a tag of one syllable is that syllable's row. The labels
below are twelve frames at 10 frames per second, then one frame with no
syllable:

    frame     0  1  2  3  4  5  6  7  8  9 10 11 12
    syllable  0  0  1  1  1  2  2  0  0  3  3  3  -
"""

from __future__ import annotations

import math

import numpy as np
import pytest

LABELS = np.array([0, 0, 1, 1, 1, 2, 2, 0, 0, 3, 3, 3, -1])
FPS = 10.0
#: Each frame's speed is its frame number, so a mean over frames is worked out from which frames they are.
MEASURES = {"speed_mm_s": np.arange(13, dtype=float)}
TAGS = {"walk": [0, 1], "turn": [1, 2], "rear": [3], "unseen": [5]}


def _rows():
    from moseq2_viz.syllable_results import tag_rows

    rows, pooled = tag_rows("a", "uuid-a", LABELS, np.arange(13, dtype=float), MEASURES, FPS, TAGS)
    return {row["tag"]: row for row in rows}, pooled


def test_syllables_of_a_tag_back_to_back_are_one_bout():
    rows, pooled = _rows()
    walk = rows["walk"]

    # relabelled: walk for frames 0-4, 2 for 5-6, walk for 7-8, 3 for 9-11: four bouts, two of them walk's
    assert (walk["bouts"], walk["frames"]) == (2, 7)
    assert walk["share_of_bouts"] == pytest.approx(2 / 4)
    assert walk["share_of_frames"] == pytest.approx(7 / 12)
    assert walk["mean_bout_s"] == pytest.approx((5 + 2) / 2 / FPS)
    assert walk["median_bout_s"] == pytest.approx(0.35)
    assert walk["speed_mm_s"] == pytest.approx((0 + 1 + 2 + 3 + 4 + 7 + 8) / 7)
    assert walk["syllables"] == "0 1"
    # the recording's own bouts and labelled frames, the frame with no syllable left out
    assert pooled == {"bouts": 5, "frames": 12}


def test_a_syllable_under_two_tags_counts_in_both():
    rows, _ = _rows()
    turn = rows["turn"]

    # relabelled: 0 for frames 0-1, turn for 2-6, 0 for 7-8, 3 for 9-11
    assert (turn["bouts"], turn["frames"]) == (1, 5)
    assert turn["share_of_bouts"] == pytest.approx(1 / 4)
    assert turn["mean_bout_s"] == pytest.approx(0.5)
    assert rows["walk"]["frames"] + turn["frames"] == 12  # syllable 1's three frames counted twice


def test_a_tag_of_one_syllable_is_that_syllables_row():
    from moseq2_viz.syllable_results import syllable_rows

    rows, _ = _rows()
    found, _, _ = syllable_rows("a", "uuid-a", LABELS, np.arange(13, dtype=float), MEASURES, FPS, range(4), 4)
    three = found[3]

    for column in ("bouts", "frames", "share_of_bouts", "share_of_frames", "mean_bout_s", "median_bout_s",
                   "speed_mm_s"):
        assert rows["rear"][column] == pytest.approx(three[column]), column


def test_a_tag_the_recording_never_uses_has_no_bouts():
    rows, _ = _rows()
    unseen = rows["unseen"]

    assert (unseen["bouts"], unseen["frames"], unseen["share_of_bouts"], unseen["share_of_frames"]) == (0, 0, 0, 0)
    assert math.isnan(unseen["mean_bout_s"]) and math.isnan(unseen["speed_mm_s"])


def test_only_the_syllables_shown_are_under_a_tag_and_tags_sort_alphabetically():
    from moseq2_viz.project import tag_members

    tags = {0: ["walk"], 1: ["walk", "Turn"], 2: ["turn"], 3: ["rear"], 50: ["walk", "far"]}

    assert tag_members(tags, 10) == {"rear": [3], "Turn": [1], "turn": [2], "walk": [0, 1]}
