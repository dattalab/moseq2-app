"""A long list in a message goes last, one item per line, after the fix (walkthrough note N11).

A message that names more than two things says what happened and the fix,
refers to "the list below" in its sentence, and ends with the list, one per
line, in the notebook's problem panel and on the command line alike. One or two
stay in the sentence. ``moseq2_common.errors`` builds both forms: ``in_sentence``
for the sentence, ``ExpectedError(items=...)`` for an error, ``with_list`` for a
warning or status line. W25 (Diagnostics' unfinished extractions) is the example
here, with its fixes as Diagnostics gives them; the step's own message is tested
with the step (``tests/pipeline/test_diagnostics_step.py``).
"""

from __future__ import annotations

import click
from click.testing import CliRunner

from moseq2_app.cli import run_step
from moseq2_app.notebook._widget import problem_of
from moseq2_common.errors import ExpectedError, in_sentence, listed_last, with_list

UNFINISHED = [f"{group}_example_{n}/depth.avi" for group in ("amphetamine", "saline") for n in range(5, 10)]
#: W25 as Diagnostics words it, built with the helper.
W25_FIX = ("wait for Extract to finish, or run it again for any that failed. To leave them out instead, untick "
           "them in Setup's recording list (the setup() cell). Then run this cell again.")
W25_COMMAND_LINE_FIX = ("wait for `moseq2 extract` to finish, or run it again for any that failed. To leave them "
                        "out instead, run `moseq2 setup --exclude RECORDING` for each. Then run "
                        "`moseq2 check-extractions` again.")


def w25(keys) -> ExpectedError:
    verb = "hasn't" if len(keys) == 1 else "haven't"
    return ExpectedError(f"Diagnostics compares every included recording, and {in_sentence(keys)} {verb} finished "
                         "extracting.", fix=W25_FIX, command_line_fix=W25_COMMAND_LINE_FIX, items=keys)


def test_one_or_two_stay_in_the_sentence():
    assert in_sentence(["a"]) == "a"
    assert in_sentence(["a", "b"]) == "a and b"
    assert listed_last(["a", "b"]) == []
    assert w25(["a/depth.avi"]).message == ("Diagnostics compares every included recording, and a/depth.avi "
                                            "hasn't finished extracting.")
    assert w25(["a/depth.avi", "b/depth.avi"]).items == []


def test_more_than_two_are_referred_to_and_listed_last():
    assert in_sentence(["a", "b", "c"]) == "the 3 listed below"
    assert in_sentence(["a", "b", "c"], below="the {n} sessions listed below") == "the 3 sessions listed below"
    assert listed_last(["a", "b", "c"]) == ["a", "b", "c"]

    error = w25(UNFINISHED)

    assert error.message == ("Diagnostics compares every included recording, and the 10 listed below haven't "
                             "finished extracting.")
    assert error.items == UNFINISHED


def test_the_command_line_prints_the_list_last_one_per_line():
    @click.command()
    def check():
        run_step(lambda reporter: (_ for _ in ()).throw(w25(UNFINISHED)))

    result = CliRunner().invoke(check, [])

    assert result.exit_code == 1
    assert result.stderr.splitlines() == [
        "Error: Diagnostics compares every included recording, and the 10 listed below haven't finished extracting.",
        f"To fix it: {W25_COMMAND_LINE_FIX}",
        *(f"  {key}" for key in UNFINISHED),
    ]


def test_the_problem_panel_carries_the_list_after_the_fix():
    panel = problem_of(w25(UNFINISHED))

    assert panel["title"] == ("Diagnostics compares every included recording, and the 10 listed below haven't "
                              "finished extracting.")
    assert panel["fix"] == W25_FIX
    assert panel["items"] == UNFINISHED
    assert "items" not in problem_of(w25(UNFINISHED[:2]))  # named in the sentence


def test_a_warning_ends_with_its_list_after_the_fix():
    text = with_list(f"Leaving out {in_sentence(UNFINISHED[:3], below='the {n} sessions listed below')}, "
                     "unticked in Setup's recording list.", UNFINISHED[:3], fix="tick them to include them.")

    assert text.splitlines() == [
        "Leaving out the 3 sessions listed below, unticked in Setup's recording list. To fix it: tick them to "
        "include them.",
        *(f"  {key}" for key in UNFINISHED[:3]),
    ]
    assert with_list(f"Leaving out {in_sentence(['a', 'b'])}.", ["a", "b"]) == "Leaving out a and b."


def test_str_of_an_error_keeps_its_list_where_only_the_text_travels():
    """A cluster job's progress file holds an error as its text, so the list goes with it."""
    error = w25(UNFINISHED[:3])

    assert str(error).splitlines() == [error.headline, *(f"  {key}" for key in UNFINISHED[:3])]
    assert str(ExpectedError("It went wrong.", title="Stopped")) == "Stopped. It went wrong."
