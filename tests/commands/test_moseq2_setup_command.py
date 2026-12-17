"""``moseq2 setup`` in a project folder, and ``moseq2 standalone generate-config``.

``moseq2 setup`` starts a project in the working folder (writing its
``config.yaml``) or saves the settings typed to it, then prints the
installation checks, the recordings found, and what the recordings show about
cables with whether ``--cable/--no-cable`` agrees: the first time it sees a
recording it measures the animal in it and caches that in the project
(``moseq2_extract.project.measure_probes``). A new project given neither
``--cable`` nor ``--no-cable`` takes what the recordings show. A setting the
recordings disagree with, recordings that look mixed, and ``--cable`` over
rat-sized recordings (extracting them stops) are warnings, and so is each
recording whose animal could not be measured, with what to do. What it says
names its own flags (``moseq2 setup --cable``), where the notebook's Setup names
the page's choices. ``--exclude KEY`` leaves a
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
#: What ``moseq2 setup`` says about cables in the two fixture recordings, which show none.
NO_CABLE = ("Animals: No cable or implant shows in any of the 2 recordings. A thin dark cable can go unseen; if your "
            "animals wear one, run `moseq2 setup --cable`.")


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
    assert (data["tethered"], data["exclude"]) == (False, [])
    assert "camera_type" not in data
    assert {"extract", "pca", "computing"} <= set(data)
    lines = result.stderr.splitlines()
    assert (f"Started a project in {folder}, set to --no-cable from what its recordings show; its settings are in "
            "config.yaml.") in lines
    assert "Recordings: 2 found, all included." in lines
    assert [line for line in lines if "measuring the animal" in line] == [
        f"{key}: measuring the animal (first time only)…" for key in KEYS]
    assert NO_CABLE in lines
    assert any(line.startswith("MoSeq2: ") for line in lines)
    assert not any("Model fitting" in line or "GPU" in line for line in lines)
    assert sorted(p.name for p in folder.iterdir()) == [".moseq2", "config.yaml", *TWO], "nothing downloaded"
    assert len(list((folder / ".moseq2" / "probes").glob("*.yaml"))) == 2

    again = _run(["setup", "--cable"], folder)
    assert again.exit_code == 0, again.output
    data = read_yaml(str(folder / "config.yaml"))
    assert data["tethered"] is True
    lines = again.stderr.splitlines()
    assert f"Saved the cable setting (--cable) in {folder / 'config.yaml'}." in lines
    assert not any("measuring the animal" in line for line in lines), "the probes are cached"
    assert f"Warning: {NO_CABLE} The project is set to --cable, so the recordings are extracted as that says." in lines


def test_a_new_project_takes_what_its_recordings_show(tmp_path, raw_sessions):
    """With neither ``--cable`` nor ``--no-cable``, a new project's cable setting is the detector's suggestion, as
    the notebook's Setup defaults to it, measured before ``config.yaml`` is written."""
    from extract_projects import cache_probe
    from moseq2_common.project import Project

    folder = _recordings(tmp_path / "project", raw_sessions)
    for key in KEYS:
        cache_probe(Project.at(folder), key, cable_score=0.9)

    result = _run(["setup"], folder)

    assert result.exit_code == 0, result.output
    assert read_yaml(str(folder / "config.yaml"))["tethered"] is True
    lines = result.stderr.splitlines()
    assert (f"Started a project in {folder}, set to --cable from what its recordings show; its settings are in "
            "config.yaml.") in lines
    assert "Animals: A cable or implant shows in 2 of the 2 recordings." in lines


def test_a_setting_typed_against_the_recordings_is_kept_with_a_warning(tmp_path, raw_sessions):
    from extract_projects import cache_probe
    from moseq2_common.project import Project

    folder = _recordings(tmp_path / "project", raw_sessions)
    for key in KEYS:
        cache_probe(Project.at(folder), key, cable_score=0.9)

    result = _run(["setup", "--no-cable"], folder)

    assert result.exit_code == 0, result.output
    assert read_yaml(str(folder / "config.yaml"))["tethered"] is False
    lines = result.stderr.splitlines()
    assert f"Started a project in {folder}; its settings are in config.yaml." in lines
    assert ("Warning: Animals: A cable or implant shows in 2 of the 2 recordings. The project is set to --no-cable, "
            "so the recordings are extracted as that says.") in lines


def test_mixed_recordings_are_a_warning_whichever_the_setting(tmp_path, raw_sessions):
    from extract_projects import cache_probe
    from moseq2_common.project import Project

    folder = _recordings(tmp_path / "project", raw_sessions)
    cache_probe(Project.at(folder), KEYS[0], grid_scale=0.45, pixel_size_mm=4.5)
    cache_probe(Project.at(folder), KEYS[1], cable_score=0.0)

    result = _run(["setup"], folder)

    assert result.exit_code == 0, result.output
    assert read_yaml(str(folder / "config.yaml"))["tethered"] is False
    assert ("Warning: Animals: 1 of the 2 recordings shows a rat and the rest mice. The cable repair is for mice "
            "only, so the project is extracted without it. A project holding rats and mice is cut at the rats' "
            "scale, which shows the mice in less than half the detail. To keep the mice's detail, extract the rats "
            "in a separate project.") in result.stderr.splitlines()


def test_a_recording_whose_animal_cannot_be_measured_is_named_with_its_fix(tmp_path, raw_sessions):
    folder = _recordings(tmp_path / "project", raw_sessions)
    (folder / "broken").mkdir()
    (folder / "broken" / "depth.avi").write_bytes(b"not a video")

    result = _run(["setup"], folder)

    assert result.exit_code == 0, result.output
    (line,) = [line for line in result.stderr.splitlines() if line.startswith("Warning: broken/depth.avi")]
    assert line.startswith(f"Warning: broken/depth.avi: measuring the animal failed. "
                           f"{folder / 'broken' / 'depth.avi'} could not be opened as a video")
    assert line.endswith("Extract stops at this recording, and the Animals suggestion leaves it out. To fix it: "
                         "check that the file finished copying and plays in a video player such as VLC. If it is "
                         "damaged, copy it again from where it was recorded.")
    assert "Recordings: 3 found, all included." in result.stderr.splitlines()

    again = _run(["setup"], folder)
    assert not any("measuring the animal (first time only)" in line for line in again.stderr.splitlines())
    assert [line for line in again.stderr.splitlines() if line.startswith("Warning: broken/depth.avi")] == [line]


def test_an_empty_recording_is_named_as_empty_before_it_is_measured(tmp_path, raw_sessions, monkeypatch):
    """The input check that says a file is empty comes before the startup probe, which would say only that the
    file can't be opened as a video."""
    from moseq2_extract.depth import run as depth_run

    folder = _recordings(tmp_path / "project", raw_sessions)
    (folder / "empty").mkdir()
    (folder / "empty" / "depth.avi").write_bytes(b"")
    measured = []
    real = depth_run.measure_probe
    monkeypatch.setattr(depth_run, "measure_probe",
                        lambda recording, **kwargs: measured.append(str(recording)) or real(recording, **kwargs))

    result = _run(["setup"], folder)

    assert result.exit_code == 0, result.output
    assert f"Warning: empty/depth.avi: measuring the animal failed. extract needs {folder / 'empty' / 'depth.avi'}, " \
           "which is empty. Check that it is the recording you meant and that it was copied completely, or copy it " \
           "again from where it was recorded. Extract stops at this recording, and the Animals suggestion leaves it " \
           "out." in result.stderr.splitlines()
    assert str(folder / "empty" / "depth.avi") not in measured


def test_cable_or_implant_with_rats_is_a_warning(tmp_path, raw_sessions):
    """The cabled track refuses a rat-sized recording when it extracts it; ``moseq2 setup --cable`` says so
    first."""
    from extract_projects import cache_probe
    from moseq2_common.project import Project

    folder = _recordings(tmp_path / "project", raw_sessions)
    for key in KEYS:
        cache_probe(Project.at(folder), key, grid_scale=0.45, cable_score=0.9)

    result = _run(["setup", "--cable"], folder)

    assert result.exit_code == 0, result.output
    assert ("Warning: Animals: The recordings show rats, and the cable repair was trained on mice and can't be used "
            "on a rat's recording, so with the project set to --cable, extracting them stops with an error. Run "
            "`moseq2 setup --no-cable` to extract them without the cable repair.") in result.stderr.splitlines()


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
