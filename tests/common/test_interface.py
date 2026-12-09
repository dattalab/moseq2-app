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
                                   StepStatus, going_ahead)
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
    assert str(choice) == (
        "download_flip_file needs a choice of flip classifier: 0 large mice with fibers (K2), 1 adult male c57s "
        "(K2), 2 adult male c57s (Azure). Call it again with selection= the number of the one to use."
    )
    assert choice.choices == FLIPS
    assert choice.keyword == "selection"
    assert isinstance(overwrite, DecisionNeeded) and isinstance(choice, DecisionNeeded)


#: Fit model's scores out of date: what the note names and what going ahead means.
STALE = OutOfDateEarlier("fit-model", "scores-and-changepoints", why="it waits for Train PCA, which is out of date",
                         run_first=("train-pca", "scores-and-changepoints"))


@pytest.mark.parametrize("typed, expected", [("y", True), ("Y", True), (" y ", True), ("n", False), ("", False)])
def test_ask_go_ahead_says_what_is_out_of_date_and_asks(monkeypatch, capsys, typed, expected):
    answers(monkeypatch, typed)

    assert ask_go_ahead(EarlierOutOfDate(STALE)) is expected
    assert capsys.readouterr().out == (
        "Scores and changepoints is out of date: it waits for Train PCA, which is out of date. Going ahead uses its "
        "results as they are, and what Fit model makes will be out of date once Scores and changepoints runs again.\n"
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
        "Scores and changepoints is out of date: it waits for Train PCA, which is out of date. Fit model goes ahead "
        "only when told to. Call it again with even_if_out_of_date=True to go ahead with what Scores and "
        "changepoints made before, or even_if_out_of_date=False to do nothing.")

    reporter = CollectingReporter()
    with report.reporting(reporter):
        assert going_ahead(STALE, False) is False
    assert reporter.statuses == [
        "Fit model didn't run. Scores and changepoints is out of date: it waits for Train PCA, which is out of date."]


def test_what_is_out_of_date_reads_from_the_earlier_steps_status():
    """The note gives the earlier step's status line as its reason; a step blocked on one before it runs that one
    first; a running step is named as running."""
    stale = OutOfDateEarlier.of("analyze", "fit-model",
                                StepStatus("stale", "Out of date: the scores were computed again since it was fitted."))
    assert stale == OutOfDateEarlier("analyze", "fit-model", why="the scores were computed again since it was fitted",
                                     run_first=("fit-model",))
    assert stale.note == "Fit model is out of date: the scores were computed again since it was fitted."

    blocked = OutOfDateEarlier.of("fit-model", "scores-and-changepoints",
                                  StepStatus("blocked", "Waiting for Train PCA, which is out of date. Run it first.",
                                             OutOfDateEarlier("scores-and-changepoints", "train-pca", why="x",
                                                              run_first=("train-pca",))))
    assert blocked == STALE

    running = OutOfDateEarlier.of("analyze", "fit-model", StepStatus("running", "Getting ready…"))
    assert running == OutOfDateEarlier("analyze", "fit-model", running=True)
    assert (running.note, running.means, running.did_not_run) == (
        "Fit model is running now.",
        "Going ahead uses its results from before, and what Analysis makes will be out of date once Fit model "
        "finishes.",
        "Analysis didn't run. Fit model is running now.")


@pytest.mark.parametrize("state, text, note", [
    ("stale", "Out of date: its settings changed since it was fitted (kappa, num_iter).",
     "Fit model is out of date: its settings changed since it was fitted (kappa, num_iter)."),
    ("stale", "Out of date: rec. 1/depth.avi, rec. 2/depth.avi were left out after it was fitted.",
     "Fit model is out of date: rec. 1/depth.avi, rec. 2/depth.avi were left out after it was fitted."),
    ("blocked", "Waiting for Scores and changepoints, which is out of date. Run it first.",
     "Fit model is out of date: it waits for Scores and changepoints, which is out of date."),
], ids=["settings in parentheses", "labels holding a full stop", "waiting for the step before"])
def test_the_note_gives_the_reason_whole_in_one_sentence(state, text, note):
    """The note is "{earlier} is out of date: {reason}.": a reason that ends in parentheses keeps them, with none
    around it; one holding ". " inside a recording's label is not cut there; a waiting line gives what it waits for.
    Told not to go ahead, the step says so in a sentence of its own."""
    found = OutOfDateEarlier.of("analyze", "fit-model", StepStatus(state, text))

    assert found.note == note
    assert found.did_not_run == f"Analysis didn't run. {note}"
