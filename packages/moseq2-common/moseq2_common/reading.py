"""Each file read once while a project's state is read.

A status read (a step's status line, ``moseq2 show-status``, Extract's plan, the
pages one save refreshes) asks the same files many times over: the bookkeeping
file for every session's folder, every extraction for its metadata and its
record. Inside ``reading``, ``once`` keeps what each read found, by what was read
and from which file, for the rest of the block, so ``moseq2-project.yaml`` is
parsed once and each extraction opened once however many questions ask about
them. Outside a block every call reads afresh, as a step that writes needs.

Across blocks, ``kept`` keeps what was read from a file for as long as the file
is unchanged: the same inode, size, modification time and change time. The
records each recording's outputs carry (``moseq2_common.records.read_record``),
the attributes of each ``.h5`` (``moseq2_common.h5.opened``) and the
fingerprints of the inputs (``moseq2_common.records.fingerprint``) are read this
way, so a process that has judged the project once (a notebook's kernel, whose
windows judge it whenever they draw) judges it again without opening a file it
read before, only asking each file's ``stat``.

A block holds no file open and writes nothing; nothing inside one may write the
files it reads. ``moseq2_common.up_to_date.Walk`` opens one around each of its
questions, keeping what it read for its next question, and forgets it all when
told something was written (``Walk.forget``). Writing the bookkeeping file
(``moseq2_common.bookkeeping.update``) forgets its entry.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Hashable, Iterator
from contextvars import ContextVar
from typing import TypeVar

__all__ = ["forget", "kept", "once", "reading"]

T = TypeVar("T")

#: What ``kept`` read, by (what, which file): the file's ``signature`` when it was read, and what was read.
_KEPT: dict = {}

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


def signature(path: str | os.PathLike) -> tuple | None:
    """What says ``path`` is the file it was: its inode, size, modification time and change time (in
    nanoseconds); None when it doesn't exist."""
    try:
        found = os.stat(path)
    except OSError:
        return None
    return found.st_ino, found.st_size, found.st_mtime_ns, found.st_ctime_ns


def kept(what: str, path: str | os.PathLike, read: Callable[[], T]) -> T:
    """``read()``, called again only once ``path`` has changed (``signature``) since ``what`` was read from it in
    this process. An error is never kept; a file that doesn't exist is read every time."""
    key = (what, os.path.abspath(path))
    now = signature(path)
    found = _KEPT.get(key)
    if now is not None and found is not None and found[0] == now:
        return found[1]
    value = read()
    if now is not None and signature(path) == now:
        _KEPT[key] = (now, value)
    return value
