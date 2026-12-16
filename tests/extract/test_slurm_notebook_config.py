"""The Extract step's SLURM path extracts with the project's config file.

With ``cluster_type: slurm`` in config.yaml's ``computing.extract`` block, the
notebook's Extract step writes each recording's job settings file in its
session folder and submits one job per recording, running ``moseq2 run-job``
on that file, instead of extracting. Each job has to extract with the project's
config file. ``threads`` and ``compress_threads`` are the CPUs the job asks for,
whatever the file holds. A config written by Setup names no config file of its
own, and no ``--config-file`` reaches the written lines.

The jobs go to the stand-ins in ``tests/fake_slurm``, which hold them in the
queue, and nothing is extracted while they are submitted: each submitted job's
command, from its submission record, is then run through ``moseq2 run-job``
with the extraction of one recording (``moseq2_extract.depth.run.extract``)
recorded, so what is checked is what the job would extract with. The
recording's startup probe is cached, so nothing is measured.

``split_command`` (``tests/commands.py``) splits a command line written with a
platform's paths back into its arguments.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from commands import split_command
from extract_projects import cache_probe
from moseq2_app.cli import cli
from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_yaml
from moseq2_extract.depth import run as depth_run
from moseq2_extract.project import set_up
from slurm_fakes import fake_slurm, job_file_of, submitted_lines  # noqa: F401 -- the fixture

SESSION = "session_1"
#: The CPUs, and so the threads, each cluster job asks for.
JOB_CPUS = 4


def run(group, *args):
    result = CliRunner().invoke(group, [str(a) for a in args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result


@pytest.fixture
def project(tmp_path):
    """One recording, its probe cached, and a config from Setup, set to SLURM and with values changed from their
    defaults."""
    session = tmp_path / SESSION
    session.mkdir()
    (session / "depth.avi").write_bytes(b"\0")  # a placeholder: the work functions are stubbed, and an empty input stops a step
    (session / "metadata.json").write_text("{}")

    config = tmp_path / "config.yaml"
    set_up(tmp_path)
    data = read_yaml(str(config))
    # paths are not settings: config.yaml names no config file of its own
    assert "config_file" not in data["extract"]
    data["extract"].update(compress_threads=20, frame_trim=[4, 6])
    # a placeholder recording has no length to measure a job's time from
    data["computing"]["extract"].update(cluster_type="slurm", wall_time="1:00:00")
    write_yaml(data, str(config))
    cache_probe(Project.at(tmp_path), f"{SESSION}/depth.avi")
    return tmp_path, config


@pytest.fixture
def jobs(monkeypatch, fake_slurm):
    """Run the notebook's Extract step on SLURM, which submits the jobs and extracts nothing, then run each
    submitted job through ``moseq2 run-job``; the submitted lines and the options each job extracted with."""
    fake_slurm.hold()
    received = []

    def record(path, folder, options, **kwargs):
        received.append(options)
        return Path(folder) / "results.h5"

    monkeypatch.setattr(depth_run, "extract", record)

    def go(root, config):
        from moseq2_app.notebook import extract

        before = os.getcwd()
        os.chdir(root)
        try:
            widget = extract()
            widget.start()
            ran = widget.wait()
        finally:
            os.chdir(before)
        assert (ran["state"], ran["where"]) == ("running", "the cluster"), widget.problem
        assert received == [], "the Extract step extracted a recording itself on SLURM"
        lines = submitted_lines(Project.at(root))
        for line in lines:
            run(cli, "run-job", job_file_of(line))
        return lines, received

    return go


def test_notebook_slurm_jobs_read_the_config_file(project, jobs):
    root, config = project
    commands, received = jobs(root, config)

    assert len(commands) == 1
    assert "--config-file" not in commands[0]
    (opts,) = received
    assert opts.compress_threads == opts.threads == JOB_CPUS
    assert tuple(opts.frame_trim) == (4, 6)


#: The arguments of a command line, as a Windows runner's temporary folder makes them.
WINDOWS_CONFIG = r"C:\Users\runneradmin\AppData\Local\Temp\pytest-0\project\session_0\proc\config.yaml"
WINDOWS_RECORDING = r"C:\Users\runneradmin\AppData\Local\Temp\pytest-0\project\session_0\depth.dat"


def test_a_written_command_splits_to_its_windows_paths():
    """On Windows a command line's paths are written with backslashes, which a
    POSIX split reads as escapes and drops."""
    command = f" --config-file {WINDOWS_CONFIG} --num-frames 30 {WINDOWS_RECORDING}"
    assert split_command(command, windows=True) == [
        "--config-file", WINDOWS_CONFIG, "--num-frames", "30", WINDOWS_RECORDING,
    ]


def test_a_quoted_windows_path_loses_only_its_quotes():
    spaced = r"C:\Users\run neradmin\depth.avi"
    assert split_command(f' --num-frames 30 "{spaced}"', windows=True) == [
        "--num-frames", "30", spaced,
    ]


def test_a_written_command_splits_to_its_posix_paths():
    command = " --config-file /tmp/pytest-0/project/config.yaml /tmp/pytest-0/project/depth.avi"
    assert split_command(command, windows=False) == [
        "--config-file", "/tmp/pytest-0/project/config.yaml", "/tmp/pytest-0/project/depth.avi",
    ]
