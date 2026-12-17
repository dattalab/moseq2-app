"""The step GUIs open on a project (``moseq2_app.notebook._state``): a step's GUI opened again takes the place of
the one before, which is closed, or, while its run goes on in the kernel, closed once that run ends; a change one
GUI makes refreshes every other GUI open on the project, once each; the GUI that saved shows its save first and
is left out."""

from __future__ import annotations

import os
import threading

import pytest

from group_projects import group_project, key
from moseq2_app.notebook import _state


class Gui:
    """A step's GUI as the registry sees it: its project, whether its run goes on, and what was asked of it."""

    def __init__(self, project, *, running=False):
        self.project = project
        self.closed = False
        self.read = 0
        self._finished = threading.Event()
        if not running:
            self._finished.set()

    def close(self):
        self.closed = True

    def refresh(self):
        self.read += 1

    def report_problem(self, error):
        raise error


class OtherStep(Gui):
    pass


@pytest.fixture
def project(tmp_path):
    return group_project(tmp_path / "project")


def test_a_steps_gui_opened_again_closes_the_one_before(project):
    first, other = Gui(project), OtherStep(project)
    _state.opened(first)
    _state.opened(other)
    second = Gui(project)
    _state.opened(second)

    assert (first.closed, other.closed, second.closed) == (True, False, False)
    _state.changed(project)
    assert (first.read, other.read, second.read) == (0, 1, 1)


def test_one_whose_run_goes_on_is_closed_once_the_run_ends(project):
    first = Gui(project, running=True)
    _state.opened(first)
    second = Gui(project)
    _state.opened(second)

    assert not first.closed and _state.superseded(first)
    assert not _state.superseded(second)
    _state.changed(project)
    assert (first.read, second.read) == (1, 1)

    first._finished.set()
    _state.forget(first)
    _state.changed(project)
    assert first.closed and (first.read, second.read) == (1, 2)


def test_the_gui_that_saved_is_left_out_of_the_refresh(project):
    saving, other = Gui(project), OtherStep(project)
    _state.opened(saving)
    _state.opened(other)

    _state.changed(project, skip=saving)

    assert (saving.read, other.read) == (0, 1)


@pytest.fixture
def in_folder():
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


def test_assign_groups_shows_its_save_before_the_other_guis_read_the_project(project, in_folder, monkeypatch):
    import moseq2_app.notebook as notebook

    in_folder(project.folder)
    widget = notebook.assign_groups()
    seen = []
    real = _state.changed

    def changed(project, *, skip=None):
        seen.append((widget.saved_at, dict(widget.groups), list(widget.changes), skip))
        real(project, skip=skip)

    monkeypatch.setattr(_state, "changed", changed)
    widget._handle_custom_msg({"action": "set", "id": key("saline_example_2"), "group": "saline"}, [])
    widget._handle_custom_msg({"action": "save"}, [])

    ((saved_at, groups, changes, skip),) = seen
    assert saved_at.startswith("at ")
    assert groups[key("saline_example_2")] == "saline"
    assert changes == []
    assert skip is widget
