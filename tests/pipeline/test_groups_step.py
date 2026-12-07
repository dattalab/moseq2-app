"""The notebook's Assign groups step: ``from moseq2_app.notebook import assign_groups`` then ``assign_groups()``.

Running the cell opens the GUI on the project in the notebook's folder: how many
recordings are in each group, a filter by name and a second box that gives the
group typed into it to every recording the filter shows, then the list of
included recordings, each with its group, ``default`` for one with none. The
footer lists the unsaved changes, those to one group summed in one line, and
Save writes ``config.yaml``'s ``groups``, after which every GUI open on the
project reads it again. The draft is kept on the Python side, so each edit the
page makes is a message: it reaches the widget as ``_handle_custom_msg``, the
way ipywidgets hands it on.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from moseq2_common.project import read_groups
from moseq2_common.yaml import read_yaml, write_config
from group_projects import RECORDINGS, group_project, key

#: The groups ``config.yaml`` holds: one included recording has none, and the left-out one has its own.
SAVED = {key("saline_example_1"): "sal", key("saline_example_2"): "sal", key("saline_example_3"): "sal",
         key("amphetamine_example_1"): "amph"}
LEFT_OUT = key("saline_example_3")
#: The included recordings, in the order the list shows them.
INCLUDED = ("amphetamine_example_1", "amphetamine_example_2", "saline_example_1", "saline_example_2")
#: Each included recording's group, as the GUI opens with them.
OPENED = {key("amphetamine_example_1"): "amph", key("amphetamine_example_2"): "default",
          key("saline_example_1"): "sal", key("saline_example_2"): "sal"}


@pytest.fixture
def in_folder():
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


@pytest.fixture
def project(tmp_path):
    return group_project(tmp_path / "project", groups=SAVED, exclude=[LEFT_OUT])


def _open(folder, in_folder, step="assign_groups"):
    import moseq2_app.notebook as notebook

    in_folder(folder)
    return getattr(notebook, step)()


def _send(widget, action, **content):
    widget._handle_custom_msg({"action": action, **content}, [])


def test_lists_each_included_recording_with_its_group(project, in_folder):
    before = project.config_file.read_bytes()

    widget = _open(project.folder, in_folder)

    assert widget.problem == {}
    assert widget.recordings == [{"id": key(name), "label": name} for name in INCLUDED]
    assert widget.groups == widget.draft == OPENED
    assert widget.shown == [key(name) for name in INCLUDED]
    assert widget.counts == [{"group": "amph", "count": 1, "default": False},
                             {"group": "default", "count": 1, "default": True},
                             {"group": "sal", "count": 2, "default": False}]
    assert widget.changes == []
    assert project.config_file.read_bytes() == before, "opening the GUI writes nothing"


def test_the_second_box_gives_its_group_to_every_recording_shown(project, in_folder):
    before = project.config_file.read_bytes()
    widget = _open(project.folder, in_folder)

    _send(widget, "filter", text="EXAMPLE_1")
    assert widget.shown == [key("amphetamine_example_1"), key("saline_example_1")], "matching ignores case"

    for typed in ("r", "re", "relabeled"):
        _send(widget, "group_shown", group=typed)
    relabeled = {**OPENED, key("amphetamine_example_1"): "relabeled", key("saline_example_1"): "relabeled"}
    assert widget.draft == relabeled
    assert widget.counts == [{"group": "default", "count": 1, "default": True},
                             {"group": "relabeled", "count": 2, "default": False},
                             {"group": "sal", "count": 1, "default": False}]

    _send(widget, "group_shown", group="")
    assert widget.draft == OPENED, "emptying the box gives the recordings shown back their groups"

    _send(widget, "group_shown", group="relabeled")
    _send(widget, "filter", text="")
    assert widget.shown == [key(name) for name in INCLUDED]
    assert widget.draft == relabeled, "changing the filter keeps what the box set"
    assert project.config_file.read_bytes() == before, "nothing is saved before Save"


def test_save_writes_groups_and_updates_other_guis(project, in_folder):
    from moseq2_app.groups import recording_groups

    widget = _open(project.folder, in_folder)
    other = _open(project.folder, in_folder)

    _send(widget, "filter", text="amphetamine")
    _send(widget, "group_shown", group="amphetamine 2 mg/kg")
    _send(widget, "set", id=key("saline_example_2"), group="saline ")
    _send(widget, "save")

    assert widget.problem == {}
    saved = {**OPENED, key("amphetamine_example_1"): "amphetamine 2 mg/kg",
             key("amphetamine_example_2"): "amphetamine 2 mg/kg", key("saline_example_2"): "saline"}
    assert read_groups(project) == {**saved, LEFT_OUT: "sal"}, "the left-out recording keeps its group"
    assert recording_groups(project) == saved
    assert widget.groups == widget.draft == saved
    assert widget.changes == []
    assert widget.saved_at.startswith("at ")
    assert other.groups == other.draft == saved
    assert other.counts == widget.counts


def test_the_footer_sums_up_matching_changes(project, in_folder):
    widget = _open(project.folder, in_folder)

    _send(widget, "set", id=key("amphetamine_example_2"), group="amph")
    assert widget.changes == ["amphetamine_example_2: default → amph"]
    assert widget.changes_title == "Unsaved: 1 recording's group"

    _send(widget, "filter", text="saline")
    _send(widget, "group_shown", group="control")
    assert widget.changes == ["amphetamine_example_2: default → amph", "2 recordings → control"]
    assert widget.changes_title == "Unsaved: 3 recordings' groups"

    _send(widget, "revert")
    assert widget.draft == OPENED
    assert widget.changes == []


def test_a_recording_with_no_group_is_default(tmp_path, in_folder):
    from moseq2_app.groups import recording_groups

    project = group_project(tmp_path / "project", RECORDINGS[:2])
    widget = _open(project.folder, in_folder)

    default = {key(name): "default" for name in RECORDINGS[:2]}
    assert widget.groups == widget.draft == default
    assert widget.counts == [{"group": "default", "count": 2, "default": True}]
    assert recording_groups(project) == default

    _send(widget, "set", id=key(RECORDINGS[0]), group="sal")
    _send(widget, "set", id=key(RECORDINGS[0]), group="   ")
    assert widget.draft == default, "a row emptied is default"
    assert widget.changes == []
    _send(widget, "save")
    assert "groups" not in read_yaml(str(project.config_file)), "nothing to save, so nothing written"


def test_a_recording_left_out_in_setup_leaves_the_list(project, in_folder, monkeypatch):
    monkeypatch.setattr("jax.devices", lambda *args, **kwargs: [SimpleNamespace(platform="cpu")])
    groups = _open(project.folder, in_folder)
    setup = _open(project.folder, in_folder, "setup")

    _send(setup, "save", draft={**setup.saved, "exclude": [*setup.saved["exclude"], key("saline_example_2")]})

    assert setup.problem == {}
    assert [item["id"] for item in groups.recordings] == [key(name) for name in INCLUDED if name != "saline_example_2"]
    assert key("saline_example_2") not in groups.draft
    assert read_groups(project) == SAVED, "leaving a recording out keeps its group"


def test_a_1_5_project_is_a_problem_panel(tmp_path, in_folder):
    from moseq2_common.yaml import write_yaml

    folder = tmp_path / "project"
    group_project(folder, RECORDINGS[:1])
    write_yaml({"bg_roi_depth_range": [650, 750]}, str(folder / "config.yaml"))  # 1.5.0's, with no sections

    widget = _open(folder, in_folder)

    assert widget.problem["kind"] == "expected"
    assert widget.problem["title"].startswith(f"{folder / 'config.yaml'} shows that {folder} is a project made with "
                                              "MoSeq2 1.5.0")
    assert widget.recordings == []


def test_saving_a_recording_left_out_meanwhile_shows_what_to_do(project, in_folder):
    widget = _open(project.folder, in_folder)
    _send(widget, "set", id=key("saline_example_1"), group="control")
    data = read_yaml(str(project.config_file))
    data["exclude"] = [LEFT_OUT, key("saline_example_1")]  # as `moseq2 setup --exclude` in a terminal does
    write_config(data, str(project.config_file))

    _send(widget, "save")

    assert widget.problem == {
        "kind": "expected", "text": "", "help": "",
        "title": "saline_example_1/depth.avi is left out of this project, so it isn't fitted or analyzed and has no "
                 "group.",
        "fix": "include it again in Setup's recording list (`moseq2 setup --include saline_example_1/depth.avi`) "
               "first."}
    assert read_groups(project) == SAVED
