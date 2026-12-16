"""What a step exports: the numbers behind everything it shows, as files a spreadsheet opens.

Each step writes its exports to one fixed place in the project, ``exports/<step>/``
(``export_folder``; ``<step>`` is the step as ``moseq2_common.up_to_date.STEPS``
keys it, ``train-pca`` or ``fit-model``), one CSV file per table, named
``<table>.csv``. A step's project layer calls ``write_exports(project, step,
tables)`` whenever the step runs or what it shows changes, so the GUI and the
command line, which call the same project layer, write the same files. Each call
replaces everything the step exported before: the tables are written into a
folder beside it and swapped into place, so the folder only ever holds one call's
tables, all of them. When another program holds a file there open (a spreadsheet,
on Windows), the swap cannot happen; the previous files stay, and the step's
reporter warns (``IN_USE``) rather than failing a run whose results are saved.

A table is rows of plain values: a sequence of mappings, one per row, from column
name to value. The columns are the keys in the order they first appear; a row
without a key leaves that cell empty. Values are numbers, text, booleans and
None; NumPy scalars, dates and paths are written as their values, and anything
else (a list, a mapping) is a ``TypeError``, a bug in the step. ``Table`` names
the columns of a table that may have no rows, and a pandas DataFrame is written
with its columns (not its index: ``reset_index()`` first to keep it). Each file
holds a header row of column names and then a row per row; an empty cell is a
missing value (None or NaN). Files are UTF-8 with a byte-order mark, which
spreadsheet programs need to read anything beyond ASCII, such as a syllable's
name typed with an accent.

``export_files(project, step)`` lists what the step exported, and
``export_zip(project, step)`` packs it into one zip, which the notebook's Export
button downloads (``moseq2_app.notebook._widget``).
"""

from __future__ import annotations

import csv
import io
import math
import os
import re
import shutil
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple

__all__ = ["EXPORTS", "IN_USE", "Packed", "Table", "export_files", "export_folder", "export_zip", "write_exports"]

#: The project folder holding every step's exports.
EXPORTS = "exports"
#: What a step says when another program holds one of its exports open (Claude's draft, for John).
IN_USE = ("The exports in {folder} weren't updated: another program has a file there open, so they still hold "
          "what this step exported before. To fix it: close the files from that folder (a spreadsheet program may "
          "have them open), then run this step again.")

#: A step's or a table's name: letters, digits, spaces, ``-``, ``_`` and ``.``, starting with a letter or digit.
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]*")
_ENCODING = "utf-8-sig"


@dataclass(frozen=True)
class Table:
    """A table whose columns are named even when it has no rows: ``columns`` in order, then ``rows`` as mappings
    (a key not in ``columns`` is a ``ValueError``)."""

    columns: Sequence[str]
    rows: Sequence[Mapping] = field(default_factory=tuple)


class Packed(NamedTuple):
    """A step's exports in one zip: the name to download it as, and its bytes."""

    name: str
    data: bytes


def export_folder(project, step: str) -> Path:
    """Where ``step`` keeps its exports in ``project``: ``exports/<step>/``."""
    return Path(project.folder) / EXPORTS / _checked(step, "step")


def export_files(project, step: str) -> list[Path]:
    """The files ``step`` exported in ``project``, by name; empty when it has exported nothing."""
    folder = export_folder(project, step)
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix == ".csv")


def write_exports(project, step: str, tables: Mapping[str, object], *, reporter=None) -> list[Path]:
    """Write ``tables`` (table name to table, module docstring) as ``exports/<step>/<name>.csv`` in ``project``,
    replacing everything ``step`` exported before; the files written, by name. When another program holds one of
    the previous files open, nothing changes, ``reporter`` (the step's, ``moseq2_common.report.current()`` when
    None) warns with ``IN_USE``, and the result is empty."""
    folder = export_folder(project, step)
    names = {name: _checked(name, "table") for name in tables}
    folder.parent.mkdir(parents=True, exist_ok=True)
    staging = _beside(folder, "writing")
    staging.mkdir()  # as any folder is made, so the exports are as readable as the rest of the project
    try:
        for name, table in tables.items():
            _write_table(staging / f"{names[name]}.csv", table, name)
        if not _swap(staging, folder):
            if reporter is None:
                from moseq2_common import report

                reporter = report.current()
            reporter.warning(IN_USE.format(folder=folder))
            return []
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return export_files(project, step)


def export_zip(project, step: str) -> Packed | None:
    """``step``'s exports in ``project`` as one zip, each file in a folder named after the project folder and the
    step (``<project>-<step>/<table>.csv``), downloaded as ``<project>-<step>.zip``; None when it has exported
    nothing."""
    base = f"{Path(os.path.abspath(project.folder)).name}-{step}"
    for _attempt in range(3):  # a write swapping the folder in between lists files that are gone: list again
        files = export_files(project, step)
        if not files:
            return None
        buffer = io.BytesIO()
        try:
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                for path in files:
                    archive.write(path, f"{base}/{path.name}")
        except FileNotFoundError:
            continue
        return Packed(f"{base}.zip", buffer.getvalue())
    return None


# ------------------------------------------------------------------ writing


def _checked(name: str, kind: str) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name) or name.lower().endswith(".csv"):
        raise ValueError(f"An export's {kind} name is letters, digits, spaces, '-', '_' and '.', starting with a "
                         f"letter or digit and without '.csv'; {name!r} is not one.")
    return name


def _beside(folder: Path, what: str) -> Path:
    """A name no file has, for a hidden folder beside ``folder``."""
    while True:
        path = folder.with_name(f".{folder.name}-{what}-{uuid.uuid4().hex[:12]}")
        if not os.path.lexists(path):
            return path


def _swap(staging: Path, folder: Path) -> bool:
    """Put ``staging`` in ``folder``'s place; False, with nothing changed, when ``folder`` cannot be moved aside
    (another program holds a file in it open)."""
    aside = None
    if folder.exists():
        aside = _beside(folder, "replaced")
        try:
            folder.rename(aside)
        except PermissionError:
            return False
    staging.rename(folder)
    if aside is not None:
        shutil.rmtree(aside, ignore_errors=True)
    return True


def _write_table(path: Path, table, name: str) -> None:
    if hasattr(table, "to_csv") and hasattr(table, "columns"):  # a pandas DataFrame
        with open(path, "w", encoding=_ENCODING, newline="") as handle:
            table.to_csv(handle, index=False, lineterminator="\n")
        return
    if isinstance(table, Table):
        columns, rows = [str(column) for column in table.columns], list(table.rows)
        for row in rows:
            extra = [key for key in row if str(key) not in columns]
            if extra:
                raise ValueError(f"Export table {name!r} names its columns {columns}, and a row holds {extra}.")
    else:
        rows = list(table)
        columns = list(dict.fromkeys(str(key) for row in rows for key in row))
    with open(path, "w", encoding=_ENCODING, newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            values = {str(key): value for key, value in row.items()}
            writer.writerow([_cell(values.get(column), name, column) for column in columns])


def _cell(value, table: str, column: str):
    """``value`` as a CSV cell: empty for None and NaN, a NumPy scalar as its value, a date as ISO text."""
    if value is None:
        return ""
    if hasattr(value, "item") and not isinstance(value, (str, bytes)) and getattr(value, "ndim", 1) == 0:
        value = value.item()  # a NumPy scalar
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise TypeError(f"Export table {table!r}, column {column!r}: a cell holds {type(value).__name__} "
                    f"({value!r:.60}), not a plain value.")
