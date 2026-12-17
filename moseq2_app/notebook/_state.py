"""The step GUIs open on each project, so a change one makes shows in every other.

Each GUI registers itself when it opens (``opened``). When a GUI saves settings
or a run ends, ``changed(project)`` asks every GUI open on that project to read
it again (``StepWidget.refresh``), all from one judgement of the project
(``moseq2_common.up_to_date.one_walk``), so each step is judged and each file
read once however many GUIs are open. A GUI that saves shows its own save
first and is left out (``skip``). GUIs are held weakly: a closed one is
forgotten.

A step's GUI opened again on the same project (its cell run again) takes the
place of the one before: the earlier GUI, whose view the cell's new output
replaced but which the kernel's output history keeps, is closed and forgotten,
so a save refreshes one GUI per step. One whose run is still going on in the
kernel is kept until that run ends (``RunningStep``), then closed.
"""

from __future__ import annotations

import os
import weakref
from pathlib import Path

_OPEN: dict[str, weakref.WeakSet] = {}


def _key(project) -> str:
    return os.path.realpath(Path(project.folder))


def _step(widget) -> tuple[str, str]:
    """The step ``widget`` shows, by its class's name. Each GUI is an instance of a class made for it when it opens
    (``traitlets.HasTraits.add_traits``, which anywidget calls), named as its step's class, so two GUIs of one step
    are never of the same class."""
    made = type(widget)
    return made.__module__, made.__qualname__


def _running_here(widget) -> bool:
    """Whether ``widget`` has a run going on in the kernel (``RunningStep``)."""
    finished = getattr(widget, "_finished", None)
    return finished is not None and not finished.is_set()


def opened(widget) -> None:
    """Remember ``widget`` as open on its project, in place of an earlier GUI of the same step there: closed now,
    or, while its run goes on, once that run ends (``superseded``)."""
    found = _OPEN.setdefault(_key(widget.project), weakref.WeakSet())
    for earlier in [other for other in found if _step(other) == _step(widget)]:
        if _running_here(earlier):
            earlier._superseded = True
            continue
        found.discard(earlier)
        earlier.close()
    found.add(widget)


def superseded(widget) -> bool:
    """Whether a GUI of ``widget``'s step has opened on its project since, so ``widget`` closes once its run ends."""
    return bool(getattr(widget, "_superseded", False))


def forget(widget) -> None:
    """Close ``widget`` and forget it."""
    _OPEN.get(_key(widget.project), weakref.WeakSet()).discard(widget)
    widget.close()


def changed(project, *, skip=None) -> None:
    """Refresh every GUI open on ``project`` but ``skip``, from one judgement; one that cannot is left as it was."""
    from moseq2_common.up_to_date import one_walk

    with one_walk(project):
        for widget in list(_OPEN.get(_key(project), ())):
            if widget is skip:
                continue
            try:
                widget.refresh()
            except Exception as error:  # noqa: BLE001 -- shown in that GUI
                widget.report_problem(error)
