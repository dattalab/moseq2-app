"""What extraction says about a recording's frame count and its own options.

A Kinect v2 ``.dat`` knows its frame count from its size and an ``.avi``
usually records one, but an Azure ``.mkv`` stores a duration rather than a
count. Extraction then takes the number of frame timestamps as the count: the
container's own frame times when no ``depth_ts.txt`` sits beside the ``.mkv``,
and the file's lines when one does. The message names the recording, the count
and where the count came from.

``-t`` is the short flag of ``--temporal-filter-size`` on ``moseq2 extract``
and ``moseq2 standalone extract``, as it has been on extraction since 2018.
``--threads``, which only ``moseq2 standalone extract`` takes, carries no short
flag there; it keeps ``-t`` on ``moseq2 standalone convert-raw-to-avi`` and
``copy-slice``, where nothing else claims it.

``-c`` is the short flag of ``--crop-size`` on both extraction commands.
``moseq2 extract``'s ``--cores``, the cores a local run uses, has no short flag.
No ``moseq2`` command, ``standalone`` and hidden ones included, defines a flag
twice.
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli

from fixtures import fetch_azure_mkv


# ---------------------------------------------------------------- frame count


@pytest.fixture
def azure_recording(tmp_path):
    """A copy of the synthetic Azure recording (60 frames), no depth_ts.txt beside it."""
    session = tmp_path / "azure"
    session.mkdir()
    shutil.copy(Path(fetch_azure_mkv()) / "depth.mkv", session / "depth.mkv")
    (session / "metadata.json").write_text("{}")
    return session


def extract(recording):
    """Extract a recording with ``moseq2 standalone extract``; return its status lines and every warning it
    gave, both on standard error (a warning as a ``Warning: <text>`` line). A repeat from the same line is
    shown too, so a warning given twice is counted twice."""
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        result = CliRunner().invoke(
            cli,
            ["standalone", "extract", str(recording), "--output-dir", str(recording.parent / "proc"),
             "--camera-type", "azure"],
        )
    assert result.exit_code == 0, result.output + repr(result.exception)
    lines = result.stderr.splitlines()
    caught = [line.removeprefix("Warning: ") for line in lines if line.startswith("Warning: ")]
    return "\n".join(line for line in lines if not line.startswith("Warning: ")), caught


def test_an_mkv_counts_its_frames_from_its_own_timestamps(azure_recording):
    """The count is the video's own, so nothing is said about depth_ts.txt
    and nothing is left to check by hand."""
    mkv = azure_recording / "depth.mkv"
    output, caught = extract(mkv)
    everything = output + "\n".join(caught)

    assert "depth_ts.txt" not in everything
    assert not any("frame count" in m.lower() for m in caught), caught
    assert (
        f"{mkv} records no frame count of its own; extracting the 60 frames "
        f"counted from the frame timestamps inside {mkv}." in output
    )


def test_an_mkv_beside_a_depth_ts_names_that_file(azure_recording):
    """With a depth_ts.txt beside it, that file's lines are the count, and
    they cannot be checked against the video."""
    mkv = azure_recording / "depth.mkv"
    depth_ts = azure_recording / "depth_ts.txt"
    depth_ts.write_text("".join(f"{1000 * i / 30:.4f} 0\n" for i in range(60)))

    _, caught = extract(mkv)
    message = [m for m in caught if "frame count" in m]
    assert len(message) == 1, caught
    assert message[0] == (
        f"{mkv} records no frame count of its own, so extraction takes the 60 "
        f"timestamps in {depth_ts} as its number of frames. That count cannot be "
        f"checked against the video. If {depth_ts} is not this recording's own "
        f"timestamp file, or the extraction stops early or comes out shorter than "
        f"the recording, check that the file belongs to {mkv}."
    )


# ---------------------------------------------------------------- -t


def options(command):
    return {p.name: p for p in command.params}


#: The ``moseq2`` commands that read a recording, by the words that run them.
MOSEQ2_COMMANDS = ["extract", "standalone extract", "standalone convert-raw-to-avi", "standalone copy-slice",
                   "run-job", "find-roi", "standalone find-roi"]
#: The two extraction commands: in a project, and on recordings named.
EXTRACTION_COMMANDS = ["extract", "standalone extract"]


def moseq2_command(words):
    """The ``moseq2`` command ``words`` (``"standalone extract"``) runs."""
    command = cli
    for word in words.split():
        command = command.commands[word]
    return command


def duplicate_flag_warnings(group, words):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = CliRunner().invoke(group, [*words.split(), "--help"])
    assert result.exit_code == 0, result.output
    return [str(w.message) for w in caught if "used more than once" in str(w.message)]


@pytest.mark.parametrize("words", EXTRACTION_COMMANDS)
def test_extract_help_does_not_warn_about_a_duplicate_flag(words):
    assert duplicate_flag_warnings(cli, words) == []


def every_moseq2_command():
    """The words that run each ``moseq2`` command, the hidden ones and each ``standalone`` one included."""
    import click

    words = []
    for name, command in sorted(cli.commands.items()):
        if isinstance(command, click.Group):
            words += [f"{name} {sub}" for sub in sorted(command.commands)]
        else:
            words.append(name)
    return words


def test_every_command_is_checked_for_a_duplicate_flag():
    """The list below is every command, so a command added later is checked too."""
    checked = every_moseq2_command()
    assert {*MOSEQ2_COMMANDS, "print-record", "setup", "standalone generate-config",
            "standalone download-flip-classifier", "check-extractions", "train-pca", "scores-and-changepoints",
            "standalone train-pca", "standalone scores-and-changepoints", "standalone clip-scores"} <= set(checked)


@pytest.mark.parametrize("words", every_moseq2_command(), ids=lambda w: f"moseq2 {w}")
def test_no_command_warns_about_a_duplicate_flag(words):
    assert duplicate_flag_warnings(cli, words) == []


@pytest.mark.parametrize("words", EXTRACTION_COMMANDS)
def test_c_is_the_crop_size_on_extraction_commands(words):
    command = moseq2_command(words)
    ctx = command.make_context(command.name, ["-c", "100", "100"], resilient_parsing=True)
    assert ctx.params["crop_size"] == (100, 100)


def test_extract_cores_has_no_short_flag():
    command = moseq2_command("extract")
    params = options(command)
    assert params["cores"].opts == ["--cores"] and params["cores"].secondary_opts == []
    ctx = command.make_context("extract", ["-c", "100", "100"], resilient_parsing=True)
    assert ctx.params["cores"] is None
    assert ctx.params["crop_size"] == (100, 100)


@pytest.mark.parametrize("words", EXTRACTION_COMMANDS)
def test_t_is_the_temporal_filter_on_extraction_commands(words):
    command = moseq2_command(words)
    params = options(command)
    assert "-t" in params["temporal_filter_size"].opts
    ctx = command.make_context(command.name, ["-t", "5"], resilient_parsing=True)
    assert ctx.params["temporal_filter_size"] == (5,)
    if words == "extract":
        # a local run reads with its cores; a cluster job with the CPUs it asks for
        assert "threads" not in params
        return
    assert params["threads"].opts == ["--threads"]
    assert ctx.params["threads"] == 8


@pytest.mark.parametrize("name", ["convert-raw-to-avi", "copy-slice"])
def test_t_is_still_threads_on_the_video_commands(name):
    command = moseq2_command(f"standalone {name}")
    assert options(command)["threads"].opts == ["-t", "--threads"]
