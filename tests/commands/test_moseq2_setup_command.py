"""``moseq2 setup`` in a project folder, and ``moseq2 standalone generate-config``.

``moseq2 setup`` starts a project in the working folder (writing its
``config.yaml``) or saves the settings typed to it, then prints the
installation checks and the recordings found. It reads no recording, and a new
project given neither ``--cable`` nor ``--no-cable`` is set to ``--no-cable``.
``--exclude KEY`` leaves a
recording out and ``--include KEY`` takes it back, each named by its session
key; a key that is no recording of the project stops before anything is
written. ``moseq2 standalone generate-config`` writes the one file named and
reads no project file.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli
from moseq2_common.yaml import read_yaml
from layers import listing, trap_project

TWO = ("saline_example_0", "saline_example_1")
KEYS = tuple(f"{name}/depth.avi" for name in TWO)


def _run(args, cwd):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2")
    finally:
        os.chdir(before)


def _recordings(folder: Path, raw_sessions) -> Path:
    folder.mkdir(parents=True)
    for name in TWO:
        shutil.copytree(Path(raw_sessions) / name, folder / name)
    return folder


def test_moseq2_setup_writes_config_yaml_and_prints_the_checks(tmp_path, raw_sessions, monkeypatch):
    from moseq2_extract.depth import run as depth_run

    monkeypatch.setattr(depth_run, "measure", lambda *a, **k: pytest.fail("moseq2 setup measured a recording"))
    folder = _recordings(tmp_path / "project", raw_sessions)

    result = _run(["setup"], folder)

    assert result.exit_code == 0, result.output
    data = read_yaml(str(folder / "config.yaml"))
    assert (data["tethered"], data["exclude"]) == (False, [])
    assert "camera_type" not in data
    assert {"extract", "pca", "computing"} <= set(data)
    lines = result.stderr.splitlines()
    assert f"Started a project in {folder}, set to --no-cable; its settings are in config.yaml." in lines
    assert "Recordings: 2 found, all included." in lines
    assert not any(line.startswith("Animals:") or "measuring the animal" in line.lower() for line in lines)
    assert any(line.startswith("MoSeq2: ") for line in lines)
    assert not any("Model fitting" in line or "GPU" in line for line in lines)
    assert sorted(p.name for p in folder.iterdir()) == ["config.yaml", *TWO], "nothing downloaded or measured"

    again = _run(["setup", "--cable"], folder)
    assert again.exit_code == 0, again.output
    data = read_yaml(str(folder / "config.yaml"))
    assert data["tethered"] is True
    lines = again.stderr.splitlines()
    assert f"Saved the cable setting (--cable) in {folder / 'config.yaml'}." in lines
    assert not any(line.startswith("Warning:") and "cable" in line for line in lines)


#: One command of each module of ``moseq2_app.commands``, as typed.
EVERY_MODULE = (["setup"], ["standalone", "generate-config"], ["extract"], ["check-extractions"], ["train-pca"],
                ["standalone", "train-pca"], ["fit-model"], ["standalone", "fit-model"], ["assign-groups"], ["analyze"], ["show-status"], ["print-record"])


@pytest.mark.parametrize("first", ["moseq2_app.commands.setup", "moseq2_app.commands.extract",
                                   "moseq2_app.commands.diagnostics", "moseq2_app.commands.pca", "moseq2_app.commands.model",
                                   "moseq2_app.commands.groups", "moseq2_app.commands.analysis",
                                   "moseq2_app.commands.status", "moseq2_app.commands.records"])
def test_every_step_is_a_command_whichever_module_is_imported_first(first):
    """A command module imported before ``moseq2_app.cli`` (as a script, or a check that a module exists, may do)
    still has its commands in ``moseq2``, and so does every other module."""
    script = (f"import {first}\n"
              "from click.testing import CliRunner\n"
              "from moseq2_app.cli import cli\n"
              f"for args in {EVERY_MODULE!r}:\n"
              "    result = CliRunner().invoke(cli, [*args, '--help'])\n"
              "    print(' '.join(args), result.exit_code)\n")

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [f"{' '.join(args)} 0" for args in EVERY_MODULE]


def test_exclude_and_include_name_recordings_by_key(tmp_path, raw_sessions):
    folder = _recordings(tmp_path / "project", raw_sessions)

    unknown = _run(["setup", "--exclude", "saline_example_9/depth.avi"], folder)
    assert unknown.exit_code == 1
    assert unknown.stderr == ("Error: saline_example_9/depth.avi is not a recording in this project. Its recordings "
                              f"are {KEYS[0]} and {KEYS[1]}.\n")
    assert not (folder / "config.yaml").exists()

    left_out = _run(["setup", "--exclude", KEYS[1]], folder)
    assert left_out.exit_code == 0, left_out.output
    assert read_yaml(str(folder / "config.yaml"))["exclude"] == [KEYS[1]]
    assert f"Recordings: 2 found, 1 left out ({KEYS[1]})." in left_out.stderr.splitlines()

    before = (folder / "config.yaml").read_bytes()
    unknown = _run(["setup", "--include", "elsewhere/depth.avi"], folder)
    assert unknown.exit_code == 1
    assert "elsewhere/depth.avi is not a recording in this project." in unknown.stderr
    assert (folder / "config.yaml").read_bytes() == before

    back = _run(["setup", "--include", KEYS[1]], folder)
    assert back.exit_code == 0, back.output
    assert read_yaml(str(folder / "config.yaml"))["exclude"] == []
    assert "Recordings: 2 found, all included." in back.stderr.splitlines()


def test_standalone_generate_config_writes_only_the_given_file(tmp_path, raw_sessions):
    folder = _recordings(tmp_path / "project", raw_sessions)
    trap = trap_project(folder)
    before = listing(folder)

    result = _run(["standalone", "generate-config", "settings.yaml"], folder)

    assert result.exit_code == 0, result.output
    assert trap.unchanged()
    assert listing(folder) - before == {folder / "settings.yaml"}
    data = read_yaml(str(folder / "settings.yaml"))
    assert (data["tethered"], data["exclude"]) == (False, [])
    assert "camera_type" not in data
    assert data["extract"]["frame_trim"] == [0, 0]


@pytest.mark.parametrize("args", [["setup", "--camera-type", "azure"],
                                  ["standalone", "generate-config", "settings.yaml", "--camera-type", "azure"]],
                         ids=["setup", "generate-config"])
def test_there_is_no_camera_option(tmp_path, args):
    """Extraction reads each recording's lens from the recording, so neither command takes a camera."""
    result = _run(args, tmp_path)

    assert result.exit_code == 2
    assert "No such option '--camera-type'" in result.output
    assert list(tmp_path.iterdir()) == []
