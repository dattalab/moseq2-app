"""Each file read once while a project's state is read.

A status read (a step's status line, ``moseq2 show-status``, Extract's plan, the
pages one save refreshes) asks the same files many times over: the bookkeeping
file for every session's folder, every extraction for its metadata and its
record. Inside ``reading``, ``once`` keeps what each read found, by what was read
and from which file, for the rest of the block, so ``moseq2-project.yaml`` is
parsed once and each extraction opened once however many questions ask about
them. Outside a block every call reads afresh, as a step that writes needs.

A block holds no file open and writes nothing; nothing inside one may write the
files it reads. ``moseq2_common.up_to_date.Walk`` opens one around each of its
questions, keeping what it read for its next question, and forgets it all when
told something was written (``Walk.forget``). Writing the bookkeeping file
(``moseq2_common.bookkeeping.update``) forgets its entry.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Hashable, Iterator
from contextvars import ContextVar
from typing import TypeVar

__all__ = ["forget", "once", "reading"]

T = TypeVar("T")

#: What the reads of the block going on in this thread found, by (what, which file); None outside a block.
_FOUND: ContextVar[dict | None] = ContextVar("moseq2_reading", default=None)


@contextlib.contextmanager
def reading(found: dict | None = None) -> Iterator[None]:
    """A block in which ``once`` reads each file once, keeping what it found in ``found`` (a new dict when None), so
    a later block given the same dict reads nothing again. Inside another block, the outer one's is used."""
    if _FOUND.get() is not None:
        yield
        return
    token = _FOUND.set({} if found is None else found)
    try:
        yield
    finally:
        _FOUND.reset(token)


def once(what: str, key: Hashable, read: Callable[[], T]) -> T:
    """``read()``, called once per ``what`` and ``key`` (a file's absolute path) inside a ``reading`` block, which
    keeps its value or the error it raised for the rest of the block; outside one, every time."""
    found = _FOUND.get()
    if found is None:
        return read()
    slot = (what, key)
    if slot not in found:
        try:
            found[slot] = (True, read())
        except Exception as error:  # noqa: BLE001 -- kept, and raised again to every caller, as reading it would
            found[slot] = (False, error)
    ok, value = found[slot]
    if not ok:
        raise value.with_traceback(None)
    return value


def forget(what: str | None = None, key: Hashable | None = None) -> None:
    """Read ``what`` of ``key`` afresh in the block going on (everything, when ``what`` is None)."""
    found = _FOUND.get()
    if found is None:
        return
    if what is None:
        found.clear()
    else:
        found.pop((what, key), None)
