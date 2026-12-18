"""``moseq2 assign-groups`` in a project folder.

With no arguments it lists each included recording and its group, ``default``
for one with none, then how many are in each group. ``RECORDING GROUP`` sets one
recording's group; ``--matching TEXT GROUP`` sets that of every included
recording whose name contains TEXT, ignoring case. Each prints one line per
recording whose group changed, then where it saved them. A name that is no
recording, a left-out recording and text no name contains each stop before
anything is written, saying what to do.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli
from moseq2_common.project import read_groups
from group_projects import group_project, key

SAVED = {key("saline_example_1"): "sal", key("saline_example_2"): "sal", key("saline_example_3"): "sal",
         key("amphetamine_example_1"): "amph"}
LEFT_OUT = key("saline_example_3")


@pytest.fixture
def project(tmp_path):
    return group_project(tmp_path / "project", groups=SAVED, exclude=[LEFT_OUT])


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


def test_no_arguments_lists_each_recordings_group(project):
    before = project.config_file.read_bytes()

    result = _run(["assign-groups"], project.folder)

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == [
        "amphetamine_example_1/depth.avi  amph",
        "amphetamine_example_2/depth.avi  default",
        "saline_example_1/depth.avi       sal",
        "saline_example_2/depth.avi       sal",
        "4 recordings in the 3 groups listed below.",
        "  amph: 1",
        "  default: 1",
        "  sal: 2",
    ]
    assert project.config_file.read_bytes() == before


def test_recording_and_group_set_one(project):
    result = _run(["assign-groups", key("amphetamine_example_2"), "amph"], project.folder)

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == ["amphetamine_example_2/depth.avi: default → amph",
                                          f"Saved to {project.config_file}."]
    assert read_groups(project) == {**SAVED, key("amphetamine_example_2"): "amph"}

    before = project.config_file.read_bytes()
    again = _run(["assign-groups", key("amphetamine_example_2"), "amph"], project.folder)
    assert again.exit_code == 0, again.output
    assert again.stderr.splitlines() == ["Nothing to save: amphetamine_example_2/depth.avi is already in amph."]
    assert project.config_file.read_bytes() == before


def test_matching_sets_every_recording_whose_name_contains_it(project):
    result = _run(["assign-groups", "--matching", "SALINE", "control"], project.folder)

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == ["saline_example_1/depth.avi: sal → control",
                                          "saline_example_2/depth.avi: sal → control",
                                          f"Saved to {project.config_file}."]
    assert read_groups(project) == {**SAVED, key("saline_example_1"): "control", key("saline_example_2"): "control"}, \
        "the left-out recording's group stays"

    example_1 = _run(["assign-groups", "--matching", "example_1", "relabeled"], project.folder)
    assert example_1.exit_code == 0, example_1.output
    assert example_1.stderr.splitlines() == ["amphetamine_example_1/depth.avi: amph → relabeled",
                                             "saline_example_1/depth.avi: control → relabeled",
                                             f"Saved to {project.config_file}."]


def _without_groups(text: str) -> list[str]:
    """The lines of a ``config.yaml`` outside its ``groups`` block."""
    kept, inside = [], False
    for line in text.splitlines():
        if line.startswith("groups:"):
            inside = True
            continue
        if inside and line.startswith((" ", "-")):
            continue
        inside = False
        kept.append(line)
    return kept


def test_saving_groups_leaves_the_rest_of_config_yaml_as_it_was(project):
    """Every other setting keeps its value, its place and its line, the left-out list included; no other file of
    the project changes."""
    from moseq2_common.options import read_config, save_settings
    from moseq2_viz.options import AnalysisOptions

    save_settings(project, AnalysisOptions, {"measure": "bouts", "test": "parametric"})
    text, data = project.config_file.read_text(), read_config(project.config_file)
    others = {path: path.read_bytes() for path in Path(project.folder).rglob("*")
              if path.is_file() and path != project.config_file}

    result = _run(["assign-groups", key("amphetamine_example_2"), "amph"], project.folder)

    assert result.exit_code == 0, result.output
    after = read_config(project.config_file)
    assert after["groups"] == {**SAVED, key("amphetamine_example_2"): "amph"}
    assert list(after) == list(data)
    assert {name: value for name, value in after.items() if name != "groups"} == {
        name: value for name, value in data.items() if name != "groups"}
    assert after["exclude"] == [LEFT_OUT] and after["analysis"]["test"] == "parametric"
    assert _without_groups(project.config_file.read_text()) == _without_groups(text)
    assert {path: path.read_bytes() for path in others} == others
    assert sorted(path for path in Path(project.folder).rglob("*") if path.is_file()) == sorted(
        [*others, project.config_file])


def test_an_unknown_recording_names_the_known_ones(project):
    before = project.config_file.read_bytes()

    result = _run(["assign-groups", "saline_example_9/depth.avi", "sal"], project.folder)

    assert result.exit_code == 1
    known = [key(name) for name in ("amphetamine_example_1", "amphetamine_example_2", "saline_example_1",
                                    "saline_example_2", "saline_example_3")]
    assert result.stderr.splitlines() == [
        "Error: saline_example_9/depth.avi is not a recording in this project. Its recordings are the 5 listed below.",
        *(f"  {name}" for name in known)]
    assert project.config_file.read_bytes() == before


def test_a_left_out_recording_says_to_include_it(project):
    before = project.config_file.read_bytes()

    result = _run(["assign-groups", LEFT_OUT, "control"], project.folder)

    assert result.exit_code == 1
    assert result.stderr == (
        "Error: saline_example_3/depth.avi is left out of this project, so it isn't fitted or analyzed and has no "
        "group.\n"
        "To fix it: include it again in Setup's recording list (`moseq2 setup --include saline_example_3/depth.avi`) "
        "first.\n")
    assert project.config_file.read_bytes() == before


def test_nothing_matching_says_so(project):
    before = project.config_file.read_bytes()

    result = _run(["assign-groups", "--matching", "Cocaine", "coc"], project.folder)

    assert result.exit_code == 1
    assert result.stderr == ('Error: No included recording\'s name contains "Cocaine" (matching ignores case).\n'
                             "To fix it: list the recordings and their groups with `moseq2 assign-groups`.\n")
    assert project.config_file.read_bytes() == before


@pytest.mark.parametrize("args", [[], [key("saline_example_1"), "sal"], ["--matching", "saline", "sal"]])
def test_a_1_5_project_stops_before_anything_is_written(tmp_path, args):
    from moseq2_common.yaml import write_yaml

    folder = tmp_path / "project"
    group_project(folder, ("saline_example_1",))
    write_yaml({"bg_roi_depth_range": [650, 750], "groups": {key("saline_example_1"): "sal"}},
               str(folder / "config.yaml"))  # 1.5.0's settings, with no sections
    before = (folder / "config.yaml").read_bytes()

    result = _run(["assign-groups", *args], folder)

    assert result.exit_code == 1
    assert f"{folder / 'config.yaml'} shows that {folder} is a project made with MoSeq2 1.5.0" in result.stderr
    assert 'python -m pip install "moseq2-app==1.5.0"' in result.stderr
    assert (folder / "config.yaml").read_bytes() == before


@pytest.mark.parametrize("args, given", [
    (["saline_example_1/depth.avi"], "1 argument (saline_example_1/depth.avi)"),
    (["--matching", "saline", "a", "b"], "--matching saline and 2 arguments (a b)"),
    (["--matching", "saline"], "--matching saline and 0 arguments"),
    (["--from-table", "groups.csv", "a", "b"], "--from-table groups.csv and 2 arguments (a b)"),
])
def test_other_arguments_are_a_usage_error_naming_the_four_forms(project, args, given):
    result = _run(["assign-groups", *args], project.folder)

    assert result.exit_code == 2
    assert (f"Error: `moseq2 assign-groups` was given {given}. It takes a recording and its group (`moseq2 "
            "assign-groups RECORDING GROUP`), text and a group (`moseq2 assign-groups --matching TEXT GROUP`), a "
            "table of groups (`moseq2 assign-groups --from-table FILE`), or nothing, to list each recording's "
            "group.") in " ".join(result.stderr.split())
