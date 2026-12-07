"""``moseq2 find-roi`` in a project, and ``moseq2 standalone find-roi`` on recordings named.

``moseq2 find-roi RECORDING`` finds one recording's arena in the project in the
working folder (``moseq2_extract.project.find_roi``): the settings are
``config.yaml``'s with the recording's entry in ``session_config.yaml`` over
them, settings typed as options are saved first (arena settings to the
recording's entry), and the background and arena images go into the
recording's session folder, with a record naming the project. ``moseq2
standalone find-roi RECORDING ...`` reads and writes no project file and writes
each recording's images into ``proc/`` beside it.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from click.testing import CliRunner

from moseq2_app.cli import cli
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml
from extract_projects import small_project
from layers import TRAP_EXTRACT, trap_project

TWO = ("saline_example_0", "saline_example_1")
KEY = "saline_example_0/depth.avi"


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


def test_moseq2_find_roi_writes_into_the_session_folder_and_records_the_project(tmp_path, raw_sessions):
    project = small_project(tmp_path / "project", raw_sessions)
    folder = Path(project.folder)
    config_bytes = project.config_file.read_bytes()

    result = _run(["find-roi", KEY], folder)

    assert result.exit_code == 0, result.output
    session = folder / "aggregate_results" / "saline_example_0"
    record = read_record(session / "roi_00.tiff")
    assert (session / "bground.tiff").is_file()
    assert record["project"] == str(folder.resolve())
    assert record["inputs"][0]["relative_path"] == KEY
    assert "config.yaml" in [item["relative_path"] for item in record["inputs"]]
    assert not (folder / "saline_example_0" / "proc").exists()
    assert project.config_file.read_bytes() == config_bytes
    assert not project.session_config_file.exists()


def test_moseq2_find_roi_hands_the_step_the_recordings_full_path(tmp_path, raw_sessions, monkeypatch):
    """A recording named relative to the working folder reaches the file layer as its full path, as ``moseq2
    extract`` hands its recordings on."""
    project = small_project(tmp_path / "project", raw_sessions)
    seen = []
    monkeypatch.setattr("moseq2_extract.steps.find_roi",
                        lambda input_file, output_dir, opts, **kwargs: seen.append(input_file))

    result = _run(["find-roi", KEY], project.folder)

    assert result.exit_code == 0, result.output
    assert len(seen) == 1 and Path(seen[0]).is_absolute(), seen
    assert Path(seen[0]).resolve() == (Path(project.folder) / KEY).resolve()


def test_typed_arena_settings_are_saved_to_the_recordings_entry(tmp_path, raw_sessions):
    project = small_project(tmp_path / "project", raw_sessions)
    folder = Path(project.folder)
    config_bytes = project.config_file.read_bytes()

    result = _run(["find-roi", KEY, "--noise-tolerance", 20, "--bg-roi-depth-range", 600, 800], folder)

    assert result.exit_code == 0, result.output
    entry = read_yaml(str(project.session_config_file))[KEY]
    assert entry["noise_tolerance"] == 20
    assert list(entry["bg_roi_depth_range"]) == [600, 800]
    assert entry["manual_set_depth_range"] is True
    record = read_record(folder / "aggregate_results" / "saline_example_0" / "roi_00.tiff")
    assert record["options"]["noise_tolerance"] == 20
    assert record["options"]["manual_set_depth_range"] is True
    assert project.config_file.read_bytes() == config_bytes


def test_moseq2_find_roi_outside_a_project_says_how_to_start_one(tmp_path, raw_sessions):
    folder = tmp_path / "recordings"
    shutil.copytree(Path(raw_sessions) / TWO[0], folder / TWO[0])

    result = _run(["find-roi", KEY], folder)

    assert result.exit_code == 1
    assert result.stderr == (f"Error: `moseq2 find-roi` runs in a project folder, and {folder} has no config.yaml.\n"
                             "To fix it: run it from your project folder, or start a project here with "
                             "`moseq2 setup`.\n")
    assert sorted(p.name for p in folder.iterdir()) == [TWO[0]]


def test_standalone_find_roi_writes_beside_each_recording(tmp_path, raw_sessions):
    folder = tmp_path / "project"
    for name in TWO:
        shutil.copytree(Path(raw_sessions) / name, folder / name)
    trap = trap_project(folder, entries={f"{name}/depth.avi": {"noise_tolerance": 98} for name in TWO},
                        sessions={f"{name}/depth.avi": f"elsewhere/{name}" for name in TWO})

    result = _run(["standalone", "find-roi", *(f"{name}/depth.avi" for name in TWO), "--noise-tolerance", 25],
                  folder)

    assert result.exit_code == 0, result.output
    assert trap.unchanged()
    for name in TWO:
        record = read_record(folder / name / "proc" / "roi_00.tiff")
        assert record["project"] is None
        assert record["options"]["noise_tolerance"] == 25
        assert record["options"]["noise_tolerance"] != TRAP_EXTRACT["noise_tolerance"]
    assert not (folder / "aggregate_results").exists() and not (folder / "elsewhere").exists()


def test_standalone_find_roi_output_dir_with_several_recordings_is_refused(tmp_path, raw_sessions):
    for name in TWO:
        shutil.copytree(Path(raw_sessions) / name, tmp_path / name)

    result = _run(["standalone", "find-roi", *(f"{name}/depth.avi" for name in TWO), "--output-dir", "arena"],
                  tmp_path)

    assert result.exit_code == 1
    assert result.stderr == ("Error: `--output-dir` names one recording's output folder, and 2 recordings were "
                             "given.\nTo fix it: leave out --output-dir to write each recording's outputs into proc/ "
                             "beside it, or find one recording's arena per command.\n")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(TWO)
