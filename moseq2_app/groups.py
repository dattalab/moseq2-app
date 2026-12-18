"""Each included recording's experimental group: the Assign groups step's project layer.

Groups are a setting, ``config.yaml``'s top-level ``groups``
(``moseq2_common.project``): it maps each recording's session key (its path in
the project) to its group, and a recording it names no group for is in group
``default``. The recordings are those the project includes, Setup's ticked ones
(``moseq2_extract.project.included_recordings``); a left-out recording has no
group to set.

The notebook's Assign groups step (``moseq2_app.notebook.groups``) and ``moseq2
assign-groups`` both read the groups with ``recording_groups`` and save them
with ``assign_groups``. ``matching`` finds the included recordings whose session
key contains some text, ignoring case: ``moseq2 assign-groups --matching`` sets
those, and the GUI's filter shows those (``contains``). Neither function
prompts or reports; a name that is no recording, or a left-out one, stops before
anything is written.

A table of groups, a ``.csv`` or ``.xlsx`` file with a header row, gives many
recordings their groups at once: ``read_table`` reads it (the first sheet of a
workbook unless another is named), ``table_columns`` chooses its recording column
(the one whose values match the most recordings) and its group column, and
``match_table`` pairs its rows with the recordings. A row matches a recording
when its recording cell equals the recording's folder as the lists show it
(``session_labels``) or its session key, ignoring case and the spaces around it.
The notebook's Assign groups step puts what matched into its draft, and ``moseq2
assign-groups --from-table`` saves it through ``assign_groups``; both say what
matched with ``table_summary``.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from moseq2_common.bookkeeping import DEFAULT_GROUP, session_labels
from moseq2_common.errors import INLINE_UP_TO, ExpectedError, in_sentence, with_list
from moseq2_common.project import Project, check_not_old, read_exclude, read_groups, write_groups

__all__ = ["DEFAULT_GROUP", "TABLE_SUFFIXES", "GroupsTable", "TableMatch", "assign_groups", "contains",
           "group_counts", "left_out_error", "match_table", "matching", "natural_key", "nothing_matching",
           "read_table", "recording_groups", "summary_line", "table_columns", "table_summary", "typed_group"]

#: The kinds of file a table of groups can be.
TABLE_SUFFIXES = (".csv", ".xlsx")


def natural_key(text: str) -> list:
    """Sort key putting ``example_2`` before ``example_10``, ignoring case."""
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", text)]


def recording_groups(project: Project) -> dict[str, str]:
    """Each included recording's group, by session key in natural order: ``config.yaml``'s ``groups``, with
    ``default`` for a recording it names none for. Nothing is written."""
    from moseq2_extract.project import included_recordings

    check_not_old(project.folder)
    saved = read_groups(project)
    keys = sorted((key for key, _ in included_recordings(project)), key=natural_key)
    return {key: saved.get(key, DEFAULT_GROUP) for key in keys}


def contains(keys: Iterable[str], text: str) -> list[str]:
    """The ``keys`` that contain ``text``, ignoring case, in their order."""
    wanted = str(text).casefold()
    return [key for key in keys if wanted in key.casefold()]


def matching(project: Project, text: str) -> list[str]:
    """The session keys of the included recordings whose key contains ``text``, ignoring case."""
    return contains(recording_groups(project), text)


def left_out_error(key: str) -> ExpectedError:
    """A recording named to be given a group that ``exclude`` leaves out (W42)."""
    return ExpectedError(f"{key} is left out of this project, so it isn't fitted or analyzed and has no group.",
                         fix=f"include it again in Setup's recording list (`moseq2 setup --include {key}`) first.")


def nothing_matching(text: str) -> ExpectedError:
    """No included recording's key contains ``text`` (W42)."""
    return ExpectedError(f'No included recording\'s name contains "{text}" (matching ignores case).',
                         fix="list the recordings and their groups with `moseq2 assign-groups`.")


def typed_group(value) -> str:
    """A group as typed: its text without the spaces around it; ``default`` when that leaves nothing."""
    text = "" if value is None else str(value).strip()
    return text or DEFAULT_GROUP


def assign_groups(project: Project, assignments: Mapping[str, str]) -> dict[str, tuple[str, str]]:
    """Put each recording ``assignments`` names in its group, and save the groups in ``config.yaml``.

    A recording is named by its session key, or by its path from the working
    folder; a group given as blank text is ``default``. Every name is checked
    before anything is written: one that is no recording of the project stops
    with the recordings it has (W26), and a left-out one stops saying to include
    it again (W42). The groups ``config.yaml`` holds for other recordings, left
    out ones too, stay as they were, and nothing is written when no group
    changes.

    Returns ``{key: (group before, group now)}`` for each recording whose group
    changed, in the order named.
    """
    from moseq2_extract.project import recording_keys

    check_not_old(project.folder)
    names = list(assignments)
    keys = recording_keys(project, names)
    left_out = set(read_exclude(project))
    for key in keys:
        if key in left_out:
            raise left_out_error(key)
    saved = read_groups(project)
    changes = {}
    for name, key in zip(names, keys):
        before, after = saved.get(key, DEFAULT_GROUP), typed_group(assignments[name])
        if after != before:
            changes[key] = (before, after)
        elif key in changes:  # named twice, back to where it was
            del changes[key]
    if changes:
        write_groups(project, {**saved, **{key: after for key, (_, after) in changes.items()}})
    return changes


def group_counts(groups: Mapping[str, str]) -> list[tuple[str, int]]:
    """How many recordings ``groups`` puts in each group, the groups in natural order."""
    return sorted(Counter(groups.values()).items(), key=lambda item: natural_key(item[0]))


def summary_line(groups: Mapping[str, str]) -> str:
    """How many recordings are in how many groups, and in which (W41): "20 recordings in 2 groups: amph 10 and
    sal 10."; more than two groups listed last, one per line ("amph: 10")."""
    counts = group_counts(groups)
    if not counts:
        return "The project includes no recordings, so there are no groups to list."
    n, k = len(groups), len(counts)
    recordings = f"{n} {'recording' if n == 1 else 'recordings'}"
    if k > INLINE_UP_TO:
        return with_list(f"{recordings} in the {k} groups listed below.",
                         [f"{group}: {count}" for group, count in counts])
    return (f"{recordings} in {k} {'group' if k == 1 else 'groups'}: "
            + in_sentence(f"{group} {count}" for group, count in counts) + ".")


# ---- a table of groups


@dataclass
class GroupsTable:
    """A table of groups as read from its file: its header's column names and its rows, every cell as text."""

    #: The file's name, as messages name it.
    name: str
    columns: list[str]
    rows: list[list[str]]
    #: A workbook's sheets, in order, and the one read; empty and ``None`` for a CSV file.
    sheets: list[str] = field(default_factory=list)
    sheet: str | None = None


@dataclass
class TableMatch:
    """What a table's rows matched (``match_table``)."""

    #: Each matched recording's group from the table, by session key.
    groups: dict[str, str]
    #: The rows whose recording cell matches no recording, each as "row 5 (mouse_23)", the row as the
    #: spreadsheet numbers it (its header is row 1).
    unmatched: list[str]
    #: The rows naming a recording Setup leaves out, as ``unmatched`` lists rows.
    left_out_rows: list[str]
    #: The recordings the table gives no group: no row names them, or their row's group cell is blank.
    without: list[str]


def _cell(value) -> str:
    return "" if value is None else str(value).strip()


def read_table(source, name: str | None = None, *, sheet: str | None = None) -> GroupsTable:
    """Read a table of groups: ``source`` is the file's path, or its bytes with ``name`` its file name.

    The file is a ``.csv`` (comma, semicolon or tab between cells) or an ``.xlsx`` workbook, whose first sheet
    is read unless ``sheet`` names another; its first row is the header. A file of another kind, one that
    cannot be read, a sheet the workbook lacks, and a table without two columns and a row stop with what to do.
    """
    import pandas as pd

    if isinstance(source, (str, Path)):
        path = Path(source)
        name = name or path.name
        if not path.is_file():
            raise ExpectedError(f"The table of groups {path} does not exist.",
                                fix="check the path, and give the file's path from the project folder or in full.")
        data = path.read_bytes()
    else:
        data = bytes(source)
    name = name or "the table"
    suffix = Path(name).suffix.casefold()
    if suffix not in TABLE_SUFFIXES:
        raise ExpectedError(f"{name} is not a .csv or .xlsx file, so it can't be read as a table of groups.",
                            fix="save the table from your spreadsheet program as CSV (.csv) or as an Excel "
                                "workbook (.xlsx), with a header row, then import that file.")
    sheets: list[str] = []
    try:
        if suffix == ".csv":
            text = data.decode("utf-8-sig")
            try:
                sep = csv.Sniffer().sniff(text[:4096], delimiters=",;\t").delimiter
            except csv.Error:
                sep = ","
            frame = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
        else:
            book = pd.ExcelFile(io.BytesIO(data), engine="openpyxl")
            sheets = [str(each) for each in book.sheet_names]
            if sheet is not None and sheet not in sheets:
                raise ExpectedError(f"{name} has no sheet named {sheet}. Its sheets are {in_sentence(sheets)}.",
                                    fix="name one of its sheets.", items=sheets)
            sheet = sheet if sheet is not None else sheets[0]
            frame = book.parse(sheet, dtype=str, keep_default_na=False)
    except ExpectedError:
        raise
    except Exception as error:  # noqa: BLE001 -- any reader's complaint means the same thing to the person
        raise ExpectedError(f"{name} could not be read as a table ({type(error).__name__}: {error}).",
                            fix="open it in your spreadsheet program, check it has a header row and one row per "
                                "recording, and save it again as .csv or .xlsx.") from error
    columns = [_cell(column) for column in frame.columns]
    rows = [[_cell(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    rows = [row for row in rows if any(row)]
    where = f"{name}'s sheet {sheet}" if sheets and len(sheets) > 1 else name
    if len(columns) < 2:
        raise ExpectedError(f"{where} has {len(columns)} column, but a table of groups needs two: one naming each "
                            "recording and one giving its group.",
                            fix="add a header row and a column for each, or check the file is the table meant.")
    if not rows:
        raise ExpectedError(f"{where} has a header row and no rows under it.",
                            fix="give each recording a row: its name in one column and its group in another.")
    return GroupsTable(name=name, columns=columns, rows=rows, sheets=sheets, sheet=sheet if sheets else None)


def _lookup(keys: Sequence[str]) -> dict[str, str]:
    """Each way a cell can name a recording, its folder or its session key in casefold, to its session key."""
    labels = session_labels(list(keys))
    found = {}
    for key in keys:
        found[labels[key].casefold()] = key
        found[key.casefold()] = key
    return found


def _check_column(table: GroupsTable, column: str, what: str) -> int:
    if column not in table.columns:
        raise ExpectedError(f"{table.name} has no column named {column} to read the {what} from. Its columns are "
                            f"{in_sentence(table.columns)}.", fix="name one of its columns.", items=table.columns)
    return table.columns.index(column)


def table_columns(table: GroupsTable, keys: Sequence[str]) -> tuple[str, str]:
    """The table's recording column and group column, as chosen for the person.

    The recording column is the one whose values match the most of the recordings ``keys``, the leftmost on a
    tie. The group column is the other one when there are two. With more, it is the first whose name contains
    "group", ignoring case; failing that, the one filled in on the most of the rows that match a recording, and
    of those the one with the fewest different values, since a group is shared by many recordings and an
    identifier or a note is not.
    """
    lookup = _lookup(keys)

    def matched(i):
        return len({lookup[row[i].casefold()] for row in table.rows if row[i].casefold() in lookup})

    counts = [matched(i) for i in range(len(table.columns))]
    r = counts.index(max(counts))
    others = [i for i in range(len(table.columns)) if i != r]
    named = [i for i in others if "group" in table.columns[i].casefold()]
    if len(others) == 1 or named:
        return table.columns[r], table.columns[(named or others)[0]]
    rows = [row for row in table.rows if row[r].casefold() in lookup] or table.rows

    def fit(i):
        values = [row[i] for row in rows if row[i]]
        return (len(values), -len(set(values)))

    return table.columns[r], table.columns[max(others, key=fit)]


def match_table(table: GroupsTable, keys: Sequence[str], recording_column: str, group_column: str,
                left_out: Sequence[str] = ()) -> TableMatch:
    """Pair the table's rows with the recordings ``keys`` (module docstring) and read each one's group.

    A row whose recording cell is blank is skipped; one that names a recording of ``left_out`` (those Setup
    leaves out) is listed in ``left_out_rows``, and one that names no recording in ``unmatched``. A recording
    named by several rows takes the last one's group, and one whose row's group cell is blank keeps its group.
    Naming one column for both stops with what to do.
    """
    r = _check_column(table, recording_column, "recordings")
    g = _check_column(table, group_column, "groups")
    if r == g:
        raise ExpectedError(f"The recordings and the groups are both to be read from {table.name}'s column "
                            f"{recording_column}.", fix="choose a different column for each.")
    lookup = _lookup(keys)
    excluded = _lookup(left_out)
    groups, unmatched, left_out_rows = {}, [], []
    for number, row in enumerate(table.rows, start=2):
        if not row[r]:
            continue
        key = lookup.get(row[r].casefold())
        if key is not None:
            if row[g]:
                groups[key] = row[g]
        elif row[r].casefold() in excluded:
            left_out_rows.append(f"row {number} ({row[r]})")
        else:
            unmatched.append(f"row {number} ({row[r]})")
    return TableMatch(groups=groups, unmatched=unmatched, left_out_rows=left_out_rows,
                      without=[key for key in keys if key not in groups])


def table_summary(table: GroupsTable, match: TableMatch, total: int) -> list[str]:
    """What a table matched, one message a line (Claude's draft, for John): how many recordings took a group from
    it, the rows that match no recording, and how many recordings keep their group."""
    lines = [f"{len(match.groups)} of {total} {'recording' if total == 1 else 'recordings'} matched a row of "
             f"{table.name} and take the group it gives."]
    if match.unmatched:
        lines.append(with_list(
            f"No recording matches {in_sentence(match.unmatched, below='the {n} rows of the table listed below')}. "
            "A row matches a recording when its cell is the recording's name as the list shows it, or its path "
            "in the project.", match.unmatched))
    if match.left_out_rows:
        rows = in_sentence(match.left_out_rows, below="the {n} rows of the table listed below")
        one = len(match.left_out_rows) == 1
        lines.append(with_list(
            f"{rows[0].upper()}{rows[1:]} {'names a recording' if one else 'name recordings'} left out in Setup, "
            f"which {'gets' if one else 'get'} no group.", match.left_out_rows))
    if match.without:
        n = len(match.without)
        lines.append(f"{n} {'recording has' if n == 1 else 'recordings have'} no group in the table and "
                     f"{'keeps its group' if n == 1 else 'keep their groups'}.")
    return lines
