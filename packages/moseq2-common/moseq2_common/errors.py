"""Errors a step expects, which every interface can tell from a bug, and how a message names a list.

An ``ExpectedError`` is a problem with the person's data, settings or project
that a step found and can explain: a missing input, a bad setting, a stale
record, a stop the step chose. It carries its ``message`` (what was found), and
optionally a ``fix`` (what to do), a ``help_page`` (the title of the help page
that explains more), a ``title`` (a problem panel's heading, when the message is
its text), a ``command_line_fix`` (the fix in the command line's words, where
the GUI's names a button or a cell) and ``items`` (the list the message ends
with, below; ``table`` when they are rows lined up in columns, which go last
however few). The step classes that report such problems derive from it and
keep their other bases (``ValueError``, ``FileNotFoundError`` and the like), so
code catching those still catches them.

The interfaces show an expected error and a bug differently. On the command line
an expected error prints ``Error: <message>``, then ``To fix it: <fix>`` when it
has one, then its list, one item per line, and the command exits 1; anything
else prints its traceback and the captured output (``details_for_bug``) with a
line asking for a bug report, and exits 3. In the notebook an expected error is
a problem panel, its list last; anything else is a panel saying something
unexpected went wrong, with the traceback and captured output folded under
"Details for a bug report".

**A list in a message goes last.** A message that names more than two things
(recordings, sessions, settings, files) says what happened and the fix,
refers to the list in its sentence, and ends with the list, one item per line.
One or two stay in the sentence. ``in_sentence(items)`` is how the sentence names
them: ``a``, ``a and b``, or "the 15 listed below". An error passes the same
items as ``items``, which keeps them only past two (``listed_last``), so the
panel and the command line show them after the fix. A warning or status line,
which is one text, is built with ``with_list(text, items, fix=...)``::

    keys = ["a/depth.avi", "b/depth.avi", "c/depth.avi"]
    ExpectedError(f"Diagnostics compares every included recording, and {in_sentence(keys)} haven't "
                  "finished extracting.", fix="wait for Extract to finish, then run this cell again.",
                  items=keys)
    reporter.warning(with_list(f"Leaving out {in_sentence(keys, below='the {n} sessions listed below')}.",
                               keys))

A message that names several lists (a status line whose reasons each name
recordings) names each by its place, "the 4 in the first list below", and ends
with every list under its heading ("First list:"), its items indented one step
further. ``several_lists`` turns texts that each say "listed below" into that
form; with one list among them it leaves them as they are. Nothing a message
names is ever cut short: every item of a list is in it.

The notebook shows a text's list (its lines that start with ``LIST_INDENT``)
one per line in a box under the text, as the problem panel shows an error's
``items`` (``messageParts`` in ``moseq2_app/notebook/static/kit.js``).
"""

from __future__ import annotations

import traceback
from collections.abc import Sequence

__all__ = ["INLINE_UP_TO", "LIST_BELOW", "ExpectedError", "StepRunning", "StepStopped", "details_for_bug",
           "in_sentence", "listed_last", "several_lists", "with_list"]

#: Up to this many things a message names in its sentence; more go last, one per line.
INLINE_UP_TO = 2
#: How a sentence refers to the list its message ends with; ``{n}`` is how many (Claude's draft, for John).
LIST_BELOW = "the {n} listed below"
#: The words of every ``below`` phrase that ``several_lists`` replaces when a message names several lists.
LISTED_BELOW = "listed below"
#: What replaces them, for one of several lists; ``{nth}`` is its place, "first" (Claude's draft, for John).
IN_NTH_LIST = "in the {nth} list below"
#: The line over each of several lists a message ends with (Claude's draft, for John).
NTH_LIST = "{nth} list:"
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
#: How a list's items are set off on the command line, under the message.
LIST_INDENT = "  "


def in_sentence(items: Sequence, *, below: str = LIST_BELOW) -> str:
    """How a message's sentence names ``items``: ``a`` or ``a and b`` when there are at most two
    (``INLINE_UP_TO``); otherwise ``below`` with ``{n}`` filled in, which refers to the list the message ends with
    (``listed_last``)."""
    names = [str(item) for item in items]
    if len(names) > INLINE_UP_TO:
        return below.format(n=len(names))
    return " and ".join(names)


def listed_last(items: Sequence) -> list[str]:
    """The items a message ends with, one per line: every one when there are more than two, none when
    ``in_sentence`` named them in the sentence."""
    names = [str(item) for item in items]
    return names if len(names) > INLINE_UP_TO else []


def with_list(text: str, items: Sequence, *, fix: str | None = None) -> str:
    """A message as one text, for a warning or a status line: ``text``, then ``To fix it: <fix>`` when there is
    one, then the items ``listed_last`` keeps, one per line. ``text`` names them with ``in_sentence``."""
    head = f"{text} To fix it: {fix}" if fix else text
    return "\n".join([head, *(f"{LIST_INDENT}{name}" for name in listed_last(items))])


def _ordinal(k: int) -> str:
    return _ORDINALS[k] if k < len(_ORDINALS) else f"number {k + 1}"


def several_lists(parts: Sequence[tuple[str, Sequence[Sequence]]]) -> tuple[list[str], list[str]]:
    """Texts that each name their lists as ``in_sentence`` does ("the 4 recordings listed below"), as they read
    together in one message, and the lines the message ends with.

    ``parts`` pairs each text with the lists it names, in the order it names them, each the items ``listed_last``
    keeps (empty for one named in the sentence). With at most one list among them all, the texts are as they are
    and the lines are that list's items. With more, each text's "listed below" names its list by its place ("the
    4 recordings in the first list below"), and the lines are every list under its heading ("First list:"), its
    items set off by ``LIST_INDENT``: ``with_list`` and ``ExpectedError(items=...)`` take them as they take items,
    and indent them once more."""
    lists = [list(items) for _, named in parts for items in named if items]
    if len(lists) <= 1:
        return [text for text, _ in parts], (lists[0] if lists else [])
    texts, lines, k = [], [], 0
    for text, named in parts:
        for items in named:
            if not items:
                continue
            nth = _ordinal(k)
            k += 1
            text = text.replace(LISTED_BELOW, IN_NTH_LIST.format(nth=nth), 1)
            lines += [NTH_LIST.format(nth=nth[0].upper() + nth[1:]), *(f"{LIST_INDENT}{item}" for item in items)]
        texts.append(text)
    return texts, lines


class ExpectedError(Exception):
    """A problem a step found and can explain. ``str()`` of it is ``headline``, then its ``items``, one per line."""

    def __init__(self, message: str = "", *, fix: str | None = None, help_page: str | None = None,
                 title: str | None = None, command_line_fix: str | None = None, items: Sequence = (),
                 table: bool = False):
        super().__init__(message)
        self.message = message
        self.fix = fix
        self.help_page = help_page
        self.title = title
        self.command_line_fix = command_line_fix
        #: The list the message ends with, after the fix (module docstring): empty when there are two or fewer,
        #: which the message names in its sentence; every one when they are the rows of a table (``table``), which
        #: no sentence can name.
        self.items = [str(item) for item in items] if table else listed_last(items)

    @property
    def headline(self) -> str:
        """The message, after ``title`` when it has one, without the list."""
        return f"{self.title}. {self.message}" if self.title else self.message

    def __str__(self) -> str:
        return "\n".join([self.headline, *(f"{LIST_INDENT}{item}" for item in self.items)])


class StepStopped(ExpectedError):
    """A step stopped because the person asked it to (``moseq2_common.report.checkpoint``)."""


class StepRunning(ExpectedError):
    """A step is already running in this project (``moseq2_common.project.step_lock``)."""


def details_for_bug(error: BaseException, captured: str = "") -> str:
    """What a bug report needs: ``error``'s traceback, then the output captured while the step ran."""
    text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    if captured:
        text += "\nOutput captured while it ran:\n" + captured
    return text
