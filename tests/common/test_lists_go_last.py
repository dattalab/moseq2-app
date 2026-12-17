"""Every message that names more than two things ends with them, one per line (walkthrough note N11).

The forms the six packages' messages take beyond one list after the fix
(``tests/common/test_message_lists.py``): a message naming several lists names
each by its place and ends with all of them under headings; a table's rows go
last however few; a status line's reasons name every recording, never "and 3
more"; a step's go-ahead note carries its reasons' lists; and the errors for
names a step or a project does not have list them last.
"""

from __future__ import annotations

import pytest

from moseq2_common.bookkeeping import check_given_exclude, exclude_line
from moseq2_common.errors import ExpectedError, in_sentence, several_lists, with_list
from moseq2_common.options import unknown_names
from moseq2_common.project import ChoiceNeeded, OutOfDateEarlier, exclude_note
from moseq2_common.up_to_date import Reason, named, reasons_text

KEYS = [f"saline_example_{n}/depth.avi" for n in range(4)]


# ------------------------------------------------------------------------------- several lists in one message


def test_one_list_among_the_texts_leaves_them_as_they_are():
    texts, lines = several_lists([("the 3 recordings listed below were extracted again", (["a", "b", "c"],)),
                                  ("the settings changed", ([],))])

    assert texts == ["the 3 recordings listed below were extracted again", "the settings changed"]
    assert lines == ["a", "b", "c"]


def test_several_lists_are_named_by_place_and_each_ends_the_message_under_its_heading():
    texts, lines = several_lists([("the 3 recordings listed below were extracted again", (["a", "b", "c"],)),
                                  ("the 4 settings listed below changed", (["w", "x", "y", "z"],))])

    assert texts == ["the 3 recordings in the first list below were extracted again",
                     "the 4 settings in the second list below changed"]
    assert with_list("; ".join(texts), lines).splitlines() == [
        "the 3 recordings in the first list below were extracted again; the 4 settings in the second list below "
        "changed",
        "  First list:", "    a", "    b", "    c",
        "  Second list:", "    w", "    x", "    y", "    z",
    ]


def test_a_table_goes_last_however_few_its_rows():
    rows = ["saline_example_0  80 x 80", "saline_example_1  64 x 64"]

    assert ExpectedError("The frame sizes are listed below.", items=rows, table=True).items == rows
    assert ExpectedError("The frame sizes are listed below.", items=rows).items == []


# ------------------------------------------------------------------------------- a status line names every one


def test_a_reason_names_every_recording_past_two_as_its_list():
    assert named(KEYS[:2]) == (f"{KEYS[0]} and {KEYS[1]}", ())
    assert named(KEYS) == ("the 4 recordings listed below", tuple(KEYS))
    assert named(KEYS, every=4) == ("all 4 recordings", ())


def test_reasons_said_together_end_with_every_list_they_name():
    extracted = Reason("made", ("made", "extract"), "the 4 recordings listed below were extracted again",
                       "extract", lists=(tuple(KEYS),))
    settings = Reason("settings", ("settings", "pca"), "the 3 changes listed below", "train-pca",
                      lists=(("a", "b", "c"),))

    assert reasons_text([extracted]) == ("the 4 recordings listed below were extracted again", KEYS)
    text, lines = reasons_text([extracted, settings])
    assert text == ("the 4 recordings in the first list below were extracted again; the 3 changes in the second "
                    "list below")
    assert lines == ["First list:", *(f"  {key}" for key in KEYS), "Second list:", "  a", "  b", "  c"]


def test_a_go_ahead_note_ends_with_the_lists_its_reasons_name():
    found = OutOfDateEarlier(step="scores-and-changepoints", earlier="train-pca",
                             why="the 4 recordings listed below were extracted again", items=tuple(KEYS))

    assert found.did_not_run.splitlines() == [
        "Scores and changepoints didn't run. Train PCA is out of date: the 4 recordings listed below were extracted "
        "again.",
        *(f"  {key}" for key in KEYS),
    ]
    assert found.ending(found.means).splitlines()[1:] == [f"  {key}" for key in KEYS]
    assert OutOfDateEarlier(step="scores-and-changepoints", earlier="train-pca", why="it changed").ending("x") == "x"


# ------------------------------------------------------------------------------- names a step doesn't have


def test_one_or_two_unknown_names_stay_in_the_sentence():
    error = unknown_names("Analysis", ["max_syllabel"])

    assert isinstance(error, TypeError)
    assert str(error) == "Analysis has no setting 'max_syllabel'."
    assert str(unknown_names("Analysis", ["a", "b"], known=["c"])) == (
        "Analysis has no settings 'a' and 'b'. Its settings are c.")


def test_unknown_names_and_the_known_ones_are_two_lists():
    error = unknown_names("Analysis", ["p", "q", "r"], known=["a", "b", "c", "d"], end="Pass only these names.")

    assert str(error).splitlines() == [
        "Analysis has none of the 3 settings in the first list below. Its settings are the 4 in the second list "
        "below. Pass only these names.",
        "  First list:", "    'p'", "    'q'", "    'r'",
        "  Second list:", "    a", "    b", "    c", "    d",
    ]


def test_a_choice_among_more_than_two_lists_them_last():
    assert str(ChoiceNeeded({"a.p": "", "b.p": ""}, what="model", step="Analysis")) == (
        "Analysis needs a choice of model: 0 a.p or 1 b.p. Call it again with selection= the number of the one to "
        "use.")
    assert str(ChoiceNeeded({"a.p": "", "b.p": "", "c.p": ""}, what="model", step="Analysis")).splitlines() == [
        "Analysis needs a choice of model: one of the 3 listed below. Call it again with selection= the number of "
        "the one to use.",
        "  0 a.p", "  1 b.p", "  2 c.p",
    ]


# ------------------------------------------------------------------------------- the sessions a run leaves out


def test_the_sessions_left_out_are_listed_last():
    assert exclude_note(KEYS[:3]).splitlines() == [
        "Leaving out the 3 recordings listed below, left out of the project (take one back with "
        "`moseq2 setup --include RECORDING`).",
        *(f"  {key}" for key in KEYS[:3]),
    ]
    assert exclude_note(KEYS[:1]) == (f"Leaving out {KEYS[0]}, left out of the project (take it back with "
                                      f"`moseq2 setup --include {KEYS[0]}`).")
    assert exclude_line(KEYS, given=True).splitlines() == [
        "Leaving out the 4 sessions listed below, given for this run, in place of config.yaml's exclude.",
        *(f"  {key}" for key in KEYS),
    ]


def test_a_notebook_run_says_to_take_left_out_recordings_back_in_setup(monkeypatch):
    """In a notebook, recordings are left out in Setup's list or in Diagnostics, and Setup's list takes them
    back, so the note names it instead of the command."""
    from moseq2_common import project

    monkeypatch.setattr(project, "started_from", lambda: "notebook")
    assert exclude_note(KEYS[:1]) == (f"Leaving out {KEYS[0]}, left out of the project (tick it in Setup's "
                                      "recording list, step 1, to take it back).")
    assert exclude_note(KEYS[:2]) == (f"Leaving out {KEYS[0]} and {KEYS[1]}, left out of the project (tick them in "
                                      "Setup's recording list, step 1, to take them back).")


def test_sessions_given_to_leave_out_that_are_not_sessions_here_and_the_sessions_are_two_lists():
    with pytest.raises(ExpectedError) as stopped:
        check_given_exclude(["x", "y", "z"], KEYS, "config.yaml")

    assert stopped.value.message == (
        "The sessions to leave out given for this run name the 3 in the first list below, which are not sessions "
        "here. A session is named by its recording's path in its project, as config.yaml lists it: the 4 in the "
        "second list below.")
    assert stopped.value.fix == "correct the names, or leave them out."
    assert stopped.value.items == ["First list:", "  x", "  y", "  z", "Second list:",
                                   *(f"  {key}" for key in KEYS)]


def test_one_session_given_that_is_not_one_here_stays_in_the_sentence():
    with pytest.raises(ExpectedError) as stopped:
        check_given_exclude(["x"], KEYS[:2], "config.yaml")

    assert stopped.value.message == (
        "The sessions to leave out given for this run name x, which is not a session here. A session is named by "
        f"its recording's path in its project, as config.yaml lists it: {in_sentence(KEYS[:2])}.")
    assert stopped.value.items == []
