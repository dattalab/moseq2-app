"""Errors a step expects, which every interface can tell from a bug, and how a message names a list.

An ``ExpectedError`` is a problem with the person's data, settings or project
that a step found and can explain: a missing input, a bad setting, a stale
record, a stop the step chose. It carries its ``message`` (what was found), and
optionally a ``fix`` (what to do), a ``help_page`` (the title of the help page
that explains more), a ``title`` (a problem panel's heading, when the message is
its text), a ``command_line_fix`` (the fix in the command line's words, where
the GUI's names a button or a cell) and ``items`` (the list the message ends
with, below). The step classes that report such problems derive from it and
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
"""

from __future__ import annotations

import traceback
from collections.abc import Sequence

__all__ = ["INLINE_UP_TO", "LIST_BELOW", "ExpectedError", "StepRunning", "StepStopped", "details_for_bug",
           "in_sentence", "listed_last", "with_list"]

#: Up to this many things a message names in its sentence; more go last, one per line.
INLINE_UP_TO = 2
#: How a sentence refers to the list its message ends with; ``{n}`` is how many (Claude's draft, for John).
LIST_BELOW = "the {n} listed below"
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


class ExpectedError(Exception):
    """A problem a step found and can explain. ``str()`` of it is ``headline``, then its ``items``, one per line."""

    def __init__(self, message: str = "", *, fix: str | None = None, help_page: str | None = None,
                 title: str | None = None, command_line_fix: str | None = None, items: Sequence = ()):
        super().__init__(message)
        self.message = message
        self.fix = fix
        self.help_page = help_page
        self.title = title
        self.command_line_fix = command_line_fix
        #: The list the message ends with, after the fix (module docstring): empty when there are two or fewer,
        #: which the message names in its sentence.
        self.items = listed_last(items)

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
