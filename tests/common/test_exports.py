"""Every step exports the numbers behind what it shows, as CSV files at one fixed place (walkthrough note N23).

``moseq2_common.exports.write_exports(project, step, tables)`` writes each named
table as ``exports/<step>/<table>.csv`` in the project, replacing what the step
exported before, and ``export_zip`` packs them for the notebook's Export button.
A table is rows of plain values (mappings), a ``Table`` with named columns, or a
pandas DataFrame.
"""

from __future__ import annotations

import csv
import io
import math
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moseq2_common.exports import IN_USE, Table, export_files, export_folder, export_zip, write_exports
from moseq2_common.project import Project
from reporting import CollectingReporter


def _read(path: Path) -> list[list[str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def test_each_table_is_a_csv_with_a_header_row_at_the_steps_place(tmp_path):
    project = Project.at(tmp_path)
    durations = [{"syllable": 3, "recording": "saline_example_0", "duration (s)": 0.4},
                 {"syllable": 3, "recording": "saline_example_1", "duration (s)": 0.25}]

    written = write_exports(project, "fit-model", {"bout durations": durations, "usage": [{"syllable": 3}]})

    folder = tmp_path / "exports" / "fit-model"
    assert export_folder(project, "fit-model") == folder
    assert written == export_files(project, "fit-model") == [folder / "bout durations.csv", folder / "usage.csv"]
    assert _read(folder / "bout durations.csv") == [["syllable", "recording", "duration (s)"],
                                                     ["3", "saline_example_0", "0.4"],
                                                     ["3", "saline_example_1", "0.25"]]
    assert sorted(p.name for p in (tmp_path / "exports").iterdir()) == ["fit-model"]  # nothing left beside it
    # as readable as any folder made in the project, for others sharing it
    (tmp_path / "made by mkdir").mkdir()
    assert folder.stat().st_mode == (tmp_path / "made by mkdir").stat().st_mode


def test_values_are_written_as_plain_values(tmp_path):
    rows = [{"n": np.int64(4), "share": np.float32(0.5), "missing": None, "nan": float("nan"), "npnan": np.nan,
             "flag": True, "when": datetime(2026, 12, 15, 9, 30), "file": Path("a") / "b.h5", "name": "café"},
            {"n": 5, "extra": "only here"}]

    write_exports(Project.at(tmp_path), "analyze", {"values": rows})

    header, first, second = _read(tmp_path / "exports" / "analyze" / "values.csv")
    assert header == ["n", "share", "missing", "nan", "npnan", "flag", "when", "file", "name", "extra"]
    assert first == ["4", "0.5", "", "", "", "True", "2026-12-15T09:30:00", str(Path("a") / "b.h5"), "café", ""]
    assert second == ["5", "", "", "", "", "", "", "", "", "only here"]
    # a byte-order mark first, so a spreadsheet program reads the accent
    assert (tmp_path / "exports" / "analyze" / "values.csv").read_bytes().startswith(b"\xef\xbb\xbf")


def test_a_table_with_no_rows_keeps_its_header_and_a_dataframe_its_columns(tmp_path):
    frame = pd.DataFrame({"syllable": [1, 2], "usage": [0.75, math.nan]})

    write_exports(Project.at(tmp_path), "analyze", {"empty": Table(["syllable", "usage"]), "frame": frame})

    folder = tmp_path / "exports" / "analyze"
    assert _read(folder / "empty.csv") == [["syllable", "usage"]]
    assert _read(folder / "frame.csv") == [["syllable", "usage"], ["1", "0.75"], ["2", ""]]


def test_writing_again_replaces_everything_the_step_exported_before(tmp_path):
    project = Project.at(tmp_path)
    write_exports(project, "train-pca", {"variance": [{"component": 1}], "old table": [{"x": 1}]})
    write_exports(project, "fit-model", {"usage": [{"syllable": 1}]})

    write_exports(project, "train-pca", {"variance": [{"component": 2}]})

    assert [p.name for p in export_files(project, "train-pca")] == ["variance.csv"]
    assert _read(tmp_path / "exports" / "train-pca" / "variance.csv") == [["component"], ["2"]]
    assert [p.name for p in export_files(project, "fit-model")] == ["usage.csv"]  # another step's are its own
    assert sorted(p.name for p in (tmp_path / "exports").iterdir()) == ["fit-model", "train-pca"]


def test_a_file_held_open_elsewhere_keeps_the_previous_exports_and_warns(tmp_path, monkeypatch):
    """On Windows a folder holding a file a spreadsheet program has open cannot be moved; the run's results are
    saved, so the step warns rather than fails."""
    project = Project.at(tmp_path)
    write_exports(project, "train-pca", {"variance": [{"component": 1}]})
    real_rename = Path.rename

    def refused(self, target):
        if self.name == "train-pca":
            raise PermissionError(13, "The process cannot access the file", str(self))
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", refused)
    reporter = CollectingReporter()

    assert write_exports(project, "train-pca", {"variance": [{"component": 2}]}, reporter=reporter) == []

    assert _read(tmp_path / "exports" / "train-pca" / "variance.csv") == [["component"], ["1"]]
    assert reporter.warnings == [IN_USE.format(folder=tmp_path / "exports" / "train-pca")]
    assert sorted(p.name for p in (tmp_path / "exports").iterdir()) == ["train-pca"]


def test_a_cell_that_is_not_a_plain_value_is_a_bug(tmp_path):
    with pytest.raises(TypeError, match="'usage', column 'per recording'"):
        write_exports(Project.at(tmp_path), "analyze", {"usage": [{"per recording": [0.1, 0.2]}]})
    with pytest.raises(ValueError, match="names its columns"):
        write_exports(Project.at(tmp_path), "analyze", {"usage": Table(["syllable"], [{"other": 1}])})
    for bad in ("../outside", "usage.csv", ""):
        with pytest.raises(ValueError, match="name is letters"):
            write_exports(Project.at(tmp_path), "analyze", {bad: []})
    assert not export_files(Project.at(tmp_path), "analyze")


def test_the_zip_holds_the_steps_files_in_a_folder_named_for_the_project(tmp_path):
    project = Project.at(tmp_path / "my_project")
    assert export_zip(project, "fit-model") is None
    write_exports(project, "fit-model", {"usage": [{"syllable": 1}], "durations": [{"syllable": 1, "s": 0.3}]})

    packed = export_zip(project, "fit-model")

    assert packed.name == "my_project-fit-model.zip"
    archive = zipfile.ZipFile(io.BytesIO(packed.data))
    assert sorted(archive.namelist()) == ["my_project-fit-model/durations.csv", "my_project-fit-model/usage.csv"]
    assert archive.read("my_project-fit-model/usage.csv") == (project.folder / "exports" / "fit-model" /
                                                              "usage.csv").read_bytes()
