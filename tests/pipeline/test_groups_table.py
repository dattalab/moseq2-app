"""Assign groups from a table: a ``.csv`` or ``.xlsx`` file naming each recording's group.

The same table gives the same groups in the notebook's Assign groups step
("Import groups from a spreadsheet", the file's bytes sent from the page) and in
``moseq2 assign-groups --from-table``. The recording column is chosen as the one
matching the most recordings and the group column from the rest; a row matches a
recording by its folder or its session key, ignoring case and the spaces around
it. Rows that match no recording, rows naming a left-out recording and recordings
the table gives no group are reported. The window saves nothing until Save.
"""

from __future__ import annotations

import io
import os

import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli
from moseq2_app.groups import match_table, read_table, table_columns, table_summary
from moseq2_common.errors import ExpectedError
from moseq2_common.project import read_groups
from group_projects import group_project, key

SAVED = {key("saline_example_1"): "sal", key("amphetamine_example_1"): "amph"}
LEFT_OUT = key("saline_example_3")
INCLUDED = [key(name) for name in ("amphetamine_example_1", "amphetamine_example_2", "saline_example_1",
                                   "saline_example_2")]

#: Extra columns, the recordings not in the first, mixed case and spaces, a session key, a row for no recording,
#: a row for the left-out recording, and saline_example_2 given no row.
CSV = ("Mouse ID,Recording,Treatment,Notes\n"
       "m1, Saline_Example_1 ,saline,first day\n"
       "m2,AMPHETAMINE_EXAMPLE_1/depth.avi,amph 2,\n"
       "m3,amphetamine_example_2,amph 2 ,\n"
       "m4,mouse_99,saline,\n"
       "m5,saline_example_3,saline,\n")
#: What the table gives.
FROM_TABLE = {key("saline_example_1"): "saline", key("amphetamine_example_1"): "amph 2",
              key("amphetamine_example_2"): "amph 2"}


def _workbook(tmp_path):
    """An .xlsx file of two sheets: the first a two-column table, the second the CSV's table."""
    from openpyxl import Workbook

    book = Workbook()
    first = book.active
    first.title = "Cohort A"
    for row in [("Session", "Condition"), ("saline_example_2 ", "control"), ("Amphetamine_Example_2", "drug")]:
        first.append(row)
    second = book.create_sheet("Everything")
    for line in CSV.splitlines():
        second.append(line.split(","))
    path = tmp_path / "groups.xlsx"
    book.save(path)
    return path


@pytest.fixture
def project(tmp_path):
    return group_project(tmp_path / "project", groups=SAVED, exclude=[LEFT_OUT])


@pytest.fixture
def in_folder():
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


def test_a_csv_gives_the_right_groups_and_reports_what_it_missed():
    table = read_table(CSV.encode(), "groups.csv")

    assert table.columns == ["Mouse ID", "Recording", "Treatment", "Notes"]
    assert table_columns(table, INCLUDED) == ("Recording", "Treatment"), \
        "the recording column matches the most; the group column is the full one with the fewest values"
    match = match_table(table, INCLUDED, "Recording", "Treatment", [LEFT_OUT])
    assert match.groups == FROM_TABLE
    assert match.unmatched == ["row 5 (mouse_99)"]
    assert match.left_out_rows == ["row 6 (saline_example_3)"]
    assert match.without == [key("saline_example_2")]
    assert table_summary(table, match, len(INCLUDED)) == [
        "3 of 4 recordings matched a row of groups.csv and take the group it gives.",
        "No recording matches row 5 (mouse_99). A row matches a recording when its cell is the recording's name "
        "as the list shows it, or its path in the project.",
        "Row 6 (saline_example_3) names a recording left out in Setup, which gets no group.",
        "1 recording has no group in the table and keeps its group."]


def test_an_xlsx_reads_its_first_sheet_unless_another_is_named(tmp_path):
    path = _workbook(tmp_path)

    first = read_table(path)
    assert (first.sheets, first.sheet, first.columns) == (["Cohort A", "Everything"], "Cohort A",
                                                          ["Session", "Condition"])
    assert table_columns(first, INCLUDED) == ("Session", "Condition")
    assert match_table(first, INCLUDED, "Session", "Condition").groups == {
        key("saline_example_2"): "control", key("amphetamine_example_2"): "drug"}

    second = read_table(path, sheet="Everything")
    assert table_columns(second, INCLUDED) == ("Recording", "Treatment")
    assert match_table(second, INCLUDED, "Recording", "Treatment").groups == FROM_TABLE


@pytest.mark.parametrize("data, name, says", [
    (b"a\tb\n", "groups.txt", "groups.txt is not a .csv or .xlsx file"),
    (b"Recording\nsaline_example_1\n", "groups.csv", "groups.csv has 1 column"),
    (b"Recording,Group\n", "groups.csv", "groups.csv has a header row and no rows under it."),
    (b"not a workbook", "groups.xlsx", "groups.xlsx could not be read as a table"),
])
def test_a_table_that_cannot_be_used_says_what_to_do(data, name, says):
    with pytest.raises(ExpectedError) as caught:
        read_table(data, name)
    assert says in caught.value.message
    assert caught.value.fix


def test_the_window_imports_a_table_into_the_draft_and_saves_only_on_save(project, in_folder, tmp_path):
    import moseq2_app.notebook as notebook

    in_folder(project.folder)
    widget = notebook.assign_groups()
    before = project.config_file.read_bytes()
    opened = dict(widget.draft)

    widget._handle_custom_msg({"action": "import_table", "name": "groups.csv"}, [CSV.encode()])
    assert widget.problem == {}
    assert (widget.table["recording_column"], widget.table["group_column"]) == ("Recording", "Treatment")
    assert widget.table["sheets"] == [] and widget.table["rows"] == 5 and len(widget.table["preview"]) == 5
    assert widget.table["matched"] == 3
    assert widget.draft == {**opened, **FROM_TABLE}
    assert widget.changes_title == "Unsaved: 3 recordings' groups"
    assert project.config_file.read_bytes() == before, "nothing is saved on import"

    widget._handle_custom_msg({"action": "table_choice", "group_column": "Mouse ID"}, [])
    assert widget.draft[key("saline_example_1")] == "m1", "another column reads again over the draft before"
    widget._handle_custom_msg({"action": "table_choice", "group_column": "Treatment"}, [])
    assert widget.draft == {**opened, **FROM_TABLE}

    widget._handle_custom_msg({"action": "close_table"}, [])
    assert widget.table == {} and widget.draft == {**opened, **FROM_TABLE}, "Done keeps what the table gave"

    widget._handle_custom_msg({"action": "import_table", "name": "groups.xlsx"}, [_workbook(tmp_path).read_bytes()])
    assert widget.table["sheets"] == ["Cohort A", "Everything"]
    widget._handle_custom_msg({"action": "table_choice", "sheet": "Everything"}, [])
    assert (widget.table["sheet"], widget.table["recording_column"]) == ("Everything", "Recording")

    widget._handle_custom_msg({"action": "save"}, [])
    assert widget.table == {}
    assert read_groups(project) == {**SAVED, **FROM_TABLE}


def test_a_table_the_window_cannot_read_is_a_problem_panel(project, in_folder):
    import moseq2_app.notebook as notebook

    in_folder(project.folder)
    widget = notebook.assign_groups()
    widget._handle_custom_msg({"action": "import_table", "name": "groups.pdf"}, [b"%PDF"])
    assert "groups.pdf is not a .csv or .xlsx file" in widget.problem["title"] + widget.problem.get("text", "")
    assert widget.table == {}


def test_the_command_line_gives_the_same_groups_as_the_window(project, tmp_path):
    table = tmp_path / "groups.csv"
    table.write_text(CSV)

    result = _run(["assign-groups", "--from-table", table], project.folder)

    assert result.exit_code == 0, result.output
    assert read_groups(project) == {**SAVED, **FROM_TABLE}
    lines = result.stderr.splitlines()
    assert lines[0] == "Reading the recordings from column Recording and their groups from column Treatment of " \
                       "groups.csv."
    assert "3 of 4 recordings matched a row of groups.csv and take the group it gives." in lines
    assert f"{key('saline_example_1')}: sal → saline" in lines
    assert lines[-1] == f"Saved to {project.config_file}."


def test_the_command_line_takes_the_columns_and_sheet_named(project, tmp_path):
    path = _workbook(tmp_path)

    result = _run(["assign-groups", "--from-table", path, "--sheet", "Everything", "--recording-column", "Recording",
                   "--group-column", "Mouse ID"], project.folder)
    assert result.exit_code == 0, result.output
    assert read_groups(project)[key("amphetamine_example_2")] == "m3"

    result = _run(["assign-groups", "--from-table", path, "--group-column", "Cage"], project.folder)
    assert result.exit_code == 1
    assert "groups.xlsx has no column named Cage to read the groups from" in result.stderr


def test_the_column_options_need_a_table(project):
    result = _run(["assign-groups", "--group-column", "Treatment"], project.folder)
    assert result.exit_code == 2
    assert "without --from-table" in result.stderr
