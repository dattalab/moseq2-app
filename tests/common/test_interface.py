"""A step that needs a person's decision raises it; the interface asks and calls again.

Neither the file layer nor the project layer prompts. Where a step needs a
person's decision (an output that already exists, a flip classifier to pick, an
earlier step out of date), it raises a ``DecisionNeeded`` (``OverwriteNeeded``,
``ChoiceNeeded``, ``EarlierOutOfDate``) before any work, and
``moseq2_common.interface`` asks in the command line's words, then calls the
step once more with the answer as a keyword argument. A script that meets the
exception unanswered reads what it found and how to answer it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from moseq2_common import report
from moseq2_common.interface import answered, ask_choice, ask_go_ahead, ask_overwrite
from moseq2_common.project import (ChoiceNeeded, DecisionNeeded, EarlierOutOfDate, OutOfDateEarlier, OverwriteNeeded,
                                   going_ahead)
from reporting import CollectingReporter

FLIPS = {
    "large mice with fibers (K2)": "https://example.org/k2_large.npz",
    "adult male c57s (K2)": "https://example.org/k2_c57.npz",
    "adult male c57s (Azure)": "https://example.org/azure.npz",
}


def answers(monkeypatch, *typed):
    """Stand in for ``input``, returning ``typed`` in turn."""
    queue = list(typed)
    monkeypatch.setattr("builtins.input", lambda *prompt: queue.pop(0))
    return queue


@pytest.mark.parametrize("typed, expected", [("y", True), ("Y", True), ("n", False), ("", False)])
def test_ask_overwrite_asks_as_before(monkeypatch, capsys, tmp_path, typed, expected):
    output = tmp_path / "_pca" / "pca.h5"
    answers(monkeypatch, typed)

    assert ask_overwrite(OverwriteNeeded(output, step="train_pca", option="overwrite_pca_train")) is expected
    assert capsys.readouterr().out == (f"The file {output} already exists.\n"
                                       "Would you like to overwrite it? [y -> yes, n -> no]\n\n")


def test_ask_choice_asks_until_a_listed_number(monkeypatch, capsys):
    left = answers(monkeypatch, "-1", "9", "1")

    assert ask_choice(ChoiceNeeded(FLIPS, what="flip classifier", step="download_flip_file")) == 1
    assert left == []
    assert capsys.readouterr().out == (
        "[0] large mice with fibers (K2) ---> https://example.org/k2_large.npz\n"
        "[1] adult male c57s (K2) ---> https://example.org/k2_c57.npz\n"
        "[2] adult male c57s (Azure) ---> https://example.org/azure.npz\n"
        "Please enter a valid number listed above\n"
        "Please enter a valid number listed above\n"
    )


def test_ask_choice_asks_again_after_text_that_is_not_a_number(monkeypatch, capsys):
    answers(monkeypatch, "x", "0")

    assert ask_choice(ChoiceNeeded(FLIPS, what="flip classifier", step="download_flip_file")) == 0
    assert capsys.readouterr().out.count("Please enter a valid number listed above") == 1


def test_answered_passes_the_answer_back_by_keyword(monkeypatch, tmp_path):
    output = tmp_path / "pca.h5"
    calls = []

    def step(folder, opts, *, replace_existing=None):
        calls.append((folder, opts, replace_existing))
        if replace_existing is None:
            raise OverwriteNeeded(output, step="train_pca", option="overwrite_pca_train")
        return "replaced" if replace_existing else "kept"

    answers(monkeypatch, "n")
    assert answered(step, "folder", "opts") == "kept"
    assert calls == [("folder", "opts", None), ("folder", "opts", False)]

    def choose(output_dir, selection=None):
        if selection is None:
            raise ChoiceNeeded(FLIPS, what="flip classifier", step="download_flip_file")
        return selection

    answers(monkeypatch, "2")
    assert answered(choose, "out", selection=None) == 2


def test_answered_calls_once_when_nothing_is_asked(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *prompt: pytest.fail("nothing should be asked"))
    assert answered(lambda a, *, b: a + b, 1, b=2) == 3


def test_answered_asks_only_once(monkeypatch, tmp_path):
    """A step that raises again after being answered stops with that decision, rather than asking forever."""
    def step(*, replace_existing=None):
        raise OverwriteNeeded(tmp_path / "pca.h5", step="train_pca", option="overwrite_pca_train")

    answers(monkeypatch, "y")
    with pytest.raises(OverwriteNeeded):
        answered(step)


def test_decisions_say_what_to_do(tmp_path):
    output = tmp_path / "_pca" / "pca.h5"
    overwrite = OverwriteNeeded(output, step="train_pca", option="overwrite_pca_train")
    assert str(overwrite) == (
        f"{output} already exists, and train_pca replaces an existing output only when told to. Call it again "
        "with replace_existing=True to replace it or replace_existing=False to keep it, or pass "
        "overwrite_pca_train=True in its options to replace it every time."
    )
    assert (overwrite.output, overwrite.step, overwrite.option) == (Path(output), "train_pca", "overwrite_pca_train")
    assert overwrite.keyword == "replace_existing"

    choice = ChoiceNeeded(FLIPS, what="flip classifier", step="download_flip_file")
    assert str(choice).splitlines() == [
        "download_flip_file needs a choice of flip classifier: one of the 3 listed below. Call it again with "
        "selection= the number of the one to use.",
        "  0 large mice with fibers (K2)",
        "  1 adult male c57s (K2)",
        "  2 adult male c57s (Azure)",
    ]
    assert choice.choices == FLIPS
    assert choice.keyword == "selection"
    assert isinstance(overwrite, DecisionNeeded) and isinstance(choice, DecisionNeeded)


#: Fit model's scores out of date: what the note names and what going ahead means.
STALE = OutOfDateEarlier("fit-model", "scores-and-changepoints",
                         why="Train PCA's settings changed since the PCA was trained: `pca.rank` 25 → 20",
                         run_first=("train-pca", "scores-and-changepoints"))
#: ``STALE``'s note.
NOTE = ("Scores and changepoints is out of date: Train PCA's settings changed since the PCA was trained: `pca.rank` "
        "25 → 20.")


@pytest.mark.parametrize("typed, expected", [("y", True), ("Y", True), (" y ", True), ("n", False), ("", False)])
def test_ask_go_ahead_says_what_is_out_of_date_and_asks(monkeypatch, capsys, typed, expected):
    answers(monkeypatch, typed)

    assert ask_go_ahead(EarlierOutOfDate(STALE)) is expected
    assert capsys.readouterr().out == (
        f"{NOTE} Going ahead uses its results as they are, and what Fit model makes will read out of date, for the "
        "same reasons, until Scores and changepoints is brought up to date and Fit model runs again.\n"
        "Go ahead anyway? [y -> yes, n -> no]\n\n")


def test_answered_asks_whether_to_go_ahead(monkeypatch):
    calls = []

    def step(*, even_if_out_of_date=None):
        calls.append(even_if_out_of_date)
        if even_if_out_of_date is None:
            raise EarlierOutOfDate(STALE)
        return "went" if even_if_out_of_date else "did nothing"

    answers(monkeypatch, "y")
    assert answered(step) == "went"
    answers(monkeypatch, "n")
    assert answered(step) == "did nothing"
    assert calls == [None, True, None, False]


def test_going_ahead_asks_only_while_an_earlier_step_is_out_of_date():
    assert going_ahead(None, None) is True
    assert going_ahead(None, False) is True
    assert going_ahead(STALE, True) is True

    with pytest.raises(EarlierOutOfDate) as asked:
        going_ahead(STALE, None)
    assert asked.value.found == STALE
    assert asked.value.keyword == "even_if_out_of_date"
    assert str(asked.value) == (
        f"{NOTE} Fit model goes ahead only when told to. Call it again with even_if_out_of_date=True to go ahead "
        "with what Scores and changepoints made before, or even_if_out_of_date=False to do nothing.")

    reporter = CollectingReporter()
    with report.reporting(reporter):
        assert going_ahead(STALE, False) is False
    assert reporter.statuses == [f"Fit model didn't run. {NOTE}"]


def test_the_note_names_what_is_out_of_date_and_a_running_step():
    """The note is "{earlier} is out of date: {why}.", ``why`` the reasons the judgement gives
    (``moseq2_common.up_to_date``), a reason ending in parentheses keeping them; a running step is named as running.
    Told not to go ahead, the step says so in a sentence of its own."""
    stale = OutOfDateEarlier("analyze", "fit-model", why="Scores and changepoints ran again since the model was "
                                                         "fitted (2:05 pm)", run_first=("fit-model",))
    assert stale.note == ("Fit model is out of date: Scores and changepoints ran again since the model was fitted "
                          "(2:05 pm).")
    assert stale.did_not_run == f"Analysis didn't run. {stale.note}"

    running = OutOfDateEarlier("analyze", "fit-model", running=True)
    assert (running.note, running.means, running.did_not_run) == (
        "Fit model is running now.",
        "Going ahead uses its results from before, and what Analysis makes will read out of date until Fit model "
        "finishes and Analysis runs again.",
        "Analysis didn't run. Fit model is running now.")
