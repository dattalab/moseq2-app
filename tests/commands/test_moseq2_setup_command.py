"""``moseq2 setup`` in a project folder, and ``moseq2 standalone generate-config`` and ``download-flip-classifier``.

``moseq2 setup`` starts a project in the working folder (writing its
``config.yaml``) or saves the settings typed to it, then prints the
installation checks, the recordings found and the head/tail detection
extraction will use. ``--exclude KEY`` leaves a recording out and ``--include
KEY`` takes it back, each named by its session key; a key that is no recording
of the project stops before anything is written. ``moseq2 standalone
generate-config`` writes the one file named and reads no project file;
``moseq2 standalone download-flip-classifier`` downloads the published
classifier for the animals and camera given. Downloads and jax's devices are
stood in for.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli
from moseq2_common.yaml import read_yaml
from moseq2_extract.steps import FLIP_CLASSIFIERS
from extract_projects import CLASSIFIER
from layers import listing, trap_project

TWO = ("saline_example_0", "saline_example_1")
KEYS = tuple(f"{name}/depth.avi" for name in TWO)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    """Model fitting's check sees one CPU, as on a computer without a GPU."""
    monkeypatch.setattr("jax.devices", lambda *args, **kwargs: [SimpleNamespace(platform="cpu")])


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


def test_moseq2_setup_writes_config_yaml_and_prints_the_checks(tmp_path, raw_sessions):
    folder = _recordings(tmp_path / "project", raw_sessions)

    result = _run(["setup"], folder)

    assert result.exit_code == 0, result.output
    data = read_yaml(str(folder / "config.yaml"))
    assert (data["camera_type"], data["animals"], data["exclude"]) == ("auto", "c57", [])
    assert {"extract", "pca", "computing"} <= set(data)
    lines = result.stderr.splitlines()
    assert f"Started a project in {folder}; its settings are in config.yaml." in lines
    assert "Recordings: 2 found, all included." in lines
    assert "Head/tail detection: adult C57 mice." in lines
    assert any(line.startswith("MoSeq2: ") for line in lines)
    assert "Model fitting: CPU" in lines
    assert ("Warning: Model fitting will use the CPU. No GPU was found, so fitting works but takes much longer."
            in lines)
    assert sorted(p.name for p in folder.iterdir()) == ["config.yaml", *TWO], "nothing downloaded"

    again = _run(["setup", "--animals", "fiber", "--camera-type", "kinect"], folder)
    assert again.exit_code == 0, again.output
    data = read_yaml(str(folder / "config.yaml"))
    assert (data["camera_type"], data["animals"]) == ("kinect", "fiber")
    assert f"Saved camera_type, animals in {folder / 'config.yaml'}." in again.stderr.splitlines()
    assert "Head/tail detection: large mice with fiber implants." in again.stderr.splitlines()


#: One command of each module of ``moseq2_app.commands``, as typed.
EVERY_MODULE = (["setup"], ["standalone", "generate-config"], ["find-roi"], ["standalone", "find-roi"], ["extract"],
                ["check-extractions"], ["train-pca"], ["standalone", "train-pca"], ["fit-model"],
                ["standalone", "fit-model"], ["assign-groups"], ["analyze"], ["show-status"], ["print-record"])


@pytest.mark.parametrize("first", ["moseq2_app.commands.setup", "moseq2_app.commands.arena",
                                   "moseq2_app.commands.extract", "moseq2_app.commands.diagnostics",
                                   "moseq2_app.commands.pca", "moseq2_app.commands.model",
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
                              f"are: {KEYS[0]}, {KEYS[1]}.\n")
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

    result = _run(["standalone", "generate-config", "settings.yaml", "--camera-type", "azure"], folder)

    assert result.exit_code == 0, result.output
    assert trap.unchanged()
    assert listing(folder) - before == {folder / "settings.yaml"}
    data = read_yaml(str(folder / "settings.yaml"))
    assert (data["camera_type"], data["animals"], data["exclude"]) == ("azure", "c57", [])
    assert data["extract"]["crop_size"] == [120, 120]


def test_standalone_download_flip_classifier_downloads_the_animals_one(tmp_path, raw_sessions, monkeypatch):
    calls = []

    def urlretrieve(url, target):
        calls.append(url)
        shutil.copy(Path(raw_sessions) / CLASSIFIER, target)

    monkeypatch.setattr("urllib.request.urlretrieve", urlretrieve)

    result = _run(["standalone", "download-flip-classifier", "classifiers", "--animals", "fiber"], tmp_path)

    assert result.exit_code == 0, result.output
    assert calls == [FLIP_CLASSIFIERS["large mice with fibers (K2)"]]
    assert sorted(p.name for p in (tmp_path / "classifiers").iterdir()) == ["flip_classifier_k2_largemicewithfiber.npz"]

    result = _run(["standalone", "download-flip-classifier", "classifiers", "--animals", "inscopix",
                   "--camera-type", "azure"], tmp_path)
    assert result.exit_code == 0, result.output
    assert calls[-1] == FLIP_CLASSIFIERS["adult male c57s (Azure)"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["classifiers"]


def test_standalone_download_flip_classifier_without_a_network_says_what_to_do(tmp_path, monkeypatch):
    """A download that fails (no network, a proxy, the server unreachable) is W18, not a bug, and leaves no
    half-written file behind."""
    import urllib.error

    offline = urllib.error.URLError("[Errno -3] Temporary failure in name resolution")

    def urlretrieve(url, target):
        Path(target).write_bytes(b"half a classifier")
        raise offline

    monkeypatch.setattr("urllib.request.urlretrieve", urlretrieve)

    result = _run(["standalone", "download-flip-classifier", "classifiers"], tmp_path)

    assert result.exit_code == 1, result.output
    assert result.stderr == (
        f"Error: Couldn't get head/tail detection for adult male c57s (K2). The download didn't finish "
        f"({offline}).\n"
        "To fix it: check this computer's internet connection and run the command again.\n")
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []
