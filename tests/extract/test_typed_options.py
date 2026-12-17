"""Options typed on the command line outrank the config file.

``moseq2 standalone extract FILE --config-file FILE`` merges the options typed
with the config file's. An option typed on the command line wins, including
when the typed value happens to equal the option's default (moseq2-extract#24):
``--frame-trim 0 0`` over a config holding ``[5, 5]`` extracts every frame. An
option not typed takes the config file's value where it has one.

``moseq2 extract`` in a project saves the settings typed before the run, into
``config.yaml`` (``tethered`` at its top level, the others in its ``extract``
section), and each recording is extracted with those settings, so what was
typed reaches the extraction, and ``--num-frames`` with it (moseq2-extract#158).
``threads`` and ``compress_threads`` are one-run switches the file does not
set: a local run uses the ``cores`` of ``computing.extract`` for both, a cluster
job the 4 CPUs it asks for.

The extraction of one recording (``moseq2_extract.depth.run.extract``) is
replaced by a recorder of the options it is handed, and each recording's
startup probe is cached first, so nothing is measured.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli
from moseq2_common.project import Project
from moseq2_common.slurm import job_settings_file
from moseq2_common.yaml import read_yaml, write_yaml
from moseq2_extract.depth import run as depth_run
from extract_projects import cache_probe, stand_in_cable_model
from slurm_fakes import fake_slurm, job_file_of, submitted_lines  # noqa: F401 -- the fixture

#: The cores ``computing.extract`` gives a local run.
CORES = 2
#: The CPUs, and so the threads, a cluster job asks for.
JOB_CPUS = 4


def run(*args, cwd=None):
    """``moseq2 ARGS``, from ``cwd`` as the working folder when given."""
    before = os.getcwd()
    if cwd is not None:
        os.chdir(cwd)
    try:
        result = CliRunner().invoke(cli, [str(a) for a in args], catch_exceptions=False)
    finally:
        os.chdir(before)
    assert result.exit_code == 0, result.output
    return result


@pytest.fixture
def received(monkeypatch):
    """The options each extraction of one recording is handed, instead of running it."""
    calls = []

    def record(path, folder, options, **kwargs):
        calls.append(options)
        Path(folder).mkdir(parents=True, exist_ok=True)
        return Path(folder) / "results.h5"

    monkeypatch.setattr(depth_run, "extract", record)
    return calls


@pytest.mark.parametrize(
    "typed, expected",
    [
        (("--frame-trim", "0", "0"), (0, 0)),
        (("--frame-trim", "10", "20"), (10, 20)),
        ((), (5, 5)),
    ],
    ids=["typed-default", "typed-other", "not-typed"],
)
def test_extract_frame_trim(typed, expected, tmp_path, received):
    recording = tmp_path / "depth.avi"
    recording.write_bytes(b"\0")  # a placeholder: the work functions are stubbed, and an empty input stops a step
    config = tmp_path / "config.yaml"
    write_yaml({"extract": {"frame_trim": [5, 5]}}, str(config))

    run("standalone", "extract", str(recording), "--config-file", str(config), *typed)

    assert tuple(received[0].frame_trim) == expected


SESSION = "session_1"
KEY = f"{SESSION}/depth.avi"


@pytest.fixture
def project(tmp_path):
    """A project of one recording, whose config.yaml disagrees with the defaults. Extraction runs locally on
    ``CORES`` cores; the recording's probe is cached."""
    session = tmp_path / SESSION
    session.mkdir()
    (session / "depth.avi").write_bytes(b"\0")  # a placeholder: the work functions are stubbed, and an empty input stops a step
    (session / "metadata.json").write_text("{}")
    config = tmp_path / "config.yaml"
    write_yaml(
        {
            "extract": {"frame_trim": [3, 3], "num_frames": None},
            "computing": {"extract": {"cluster_type": "local", "cores": CORES, "wall_time": "1:00:00"}},
        },
        str(config),
    )
    cache_probe(Project.at(tmp_path), KEY)
    return tmp_path, config


def batch(root, *typed):
    """``moseq2 extract`` in the project ``root``, with ``typed`` (flags, and recordings named)."""
    return run("extract", "--extensions", ".avi", *typed, cwd=root)


def test_batch_extract_typed_options_reach_each_recording(project, received):
    root, config = project
    batch(root, "--num-frames", "50", "--frame-trim", "10", "10", "--cable", KEY)

    (opts,) = received
    assert (opts.num_frames, tuple(opts.frame_trim), opts.tethered) == (50, (10, 10), True)
    # saved where they belong: the cable at config.yaml's top level, the others in its extract section
    saved = read_yaml(str(config))
    assert saved["tethered"] is True
    assert (saved["extract"]["num_frames"], saved["extract"]["frame_trim"]) == (50, [10, 10])
    # a one-run switch the file does not set: the run's cores
    assert (opts.threads, opts.compress_threads) == (CORES, CORES)


def test_batch_extract_without_typed_options_uses_the_config_file(project, received):
    root, _ = project
    batch(root)

    (opts,) = received
    assert (opts.num_frames, tuple(opts.frame_trim), opts.tethered) == (None, (3, 3), False)
    assert opts.compress_threads == CORES


# ``moseq2 extract`` on SLURM (``computing.extract.cluster_type: slurm``) writes
# each recording's job settings file in its session folder and submits one job
# per recording instead of extracting (to the stand-ins in ``tests/fake_slurm``,
# which hold it in the queue). The options typed on its command line reach each
# of those extractions with the same precedence as the local path
# (moseq2-extract#158). Each test runs the submitted command,
# ``moseq2 run-job JOB_FILE``, with the extraction recorded instead of run, so
# what is checked is what the job would extract with.


def jobs_in(root: Path) -> list[str]:
    """The job settings file each submitted job of the project in ``root`` runs ``moseq2 run-job`` on."""
    return [job_file_of(line) for line in submitted_lines(Project.at(root))]


@pytest.fixture
def slurm_extracted(received, fake_slurm):
    """Run ``moseq2 extract`` on SLURM, which submits the jobs, then run each submitted job through
    ``moseq2 run-job`` and return the options each extraction was handed."""
    fake_slurm.hold()

    def go(root, *typed):
        data = read_yaml(str(root / "config.yaml"))
        data["computing"]["extract"]["cluster_type"] = "slurm"
        write_yaml(data, str(root / "config.yaml"))
        batch(root, *typed)
        assert received == [], "moseq2 extract on SLURM extracted a recording itself"
        for job_file in jobs_in(root):
            run("run-job", job_file)
        return list(received)

    return go


def test_slurm_batch_extract_typed_options_reach_each_recording(project, slurm_extracted, monkeypatch,
                                                                 tmp_path_factory):
    root, _ = project
    stand_in_cable_model(monkeypatch, tmp_path_factory.mktemp("models"))  # the cabled run fetches it to submit
    (opts,) = slurm_extracted(root, "--num-frames", "50", "--frame-trim", "10", "10", "--cable", KEY)

    assert (opts.num_frames, tuple(opts.frame_trim), opts.tethered) == (50, (10, 10), True)
    # a one-run switch the file does not set: the CPUs the job asks for
    assert (opts.threads, opts.compress_threads) == (JOB_CPUS, JOB_CPUS)


def test_slurm_batch_extract_without_typed_options_uses_the_config_file(project, slurm_extracted):
    root, _ = project
    (opts,) = slurm_extracted(root)

    assert (opts.num_frames, tuple(opts.frame_trim), opts.tethered) == (None, (3, 3), False)
    assert opts.compress_threads == JOB_CPUS


def test_slurm_job_file_holds_the_settings_and_the_project_crop(project, slurm_extracted):
    """Each job's settings file holds the settings it extracts with and the project's crop, so the job reads
    neither from the project again."""
    from moseq2_extract.project import project_crop

    root, _ = project
    slurm_extracted(root, "--frame-trim", "10", "10", KEY)
    job_file = read_yaml(str(job_settings_file(root / "aggregate_results" / SESSION, "extract")))
    crop = project_crop(Project.at(root))

    assert tuple(job_file["extract"]["frame_trim"]) == (10, 10)
    assert job_file["tethered"] is False
    assert (job_file["job"]["pixel_size_mm"], job_file["job"]["crop_size_px"]) == (crop.pixel_size_mm,
                                                                                   crop.crop_size_px)


def test_extract_file_typed_options_win_over_the_config_file(project, received):
    root, _ = project
    run("extract", KEY, "--frame-trim", "0", "0", cwd=root)

    (opts,) = received
    assert tuple(opts.frame_trim) == (0, 0)
    assert opts.compress_threads == CORES


def test_threads_help_says_it_is_for_reading_the_recording():
    """On ``moseq2 standalone extract`` ``--threads`` reads the recording; ``--compress-threads`` compresses it.
    ``moseq2 extract`` takes neither: a local run uses its ``--cores`` for both."""
    standalone = {p.name: p for p in cli.commands["standalone"].commands["extract"].params}
    assert "read" in standalone["threads"].help
    assert "compress" not in standalone["threads"].help
    assert "compress" in standalone["compress_threads"].help

    in_project = {p.name for p in cli.commands["extract"].params}
    assert "cores" in in_project
    assert not {"threads", "compress_threads"} & in_project
