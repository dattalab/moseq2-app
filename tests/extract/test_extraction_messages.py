"""The flags of the extraction commands.

``--threads``, which only ``moseq2 standalone extract`` takes, carries no short
flag there; it keeps ``-t`` on ``moseq2 standalone convert-raw-to-avi`` and
``copy-slice``, where nothing else claims it. ``moseq2 extract``'s ``--cores``,
the cores a local run uses, has no short flag. No ``moseq2`` command,
``standalone`` and hidden ones included, defines a flag twice.
"""

from __future__ import annotations

import warnings

import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli


# ---------------------------------------------------------------- flags


def options(command):
    return {p.name: p for p in command.params}


#: The ``moseq2`` commands that read a recording, by the words that run them.
MOSEQ2_COMMANDS = ["extract", "standalone extract", "standalone convert-raw-to-avi", "standalone copy-slice",
                   "run-job"]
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
    assert {*MOSEQ2_COMMANDS, "print-record", "setup", "standalone generate-config", "check-extractions", "train-pca",
            "scores-and-changepoints", "standalone train-pca", "standalone scores-and-changepoints", "standalone clip-scores"} <= set(checked)


@pytest.mark.parametrize("words", every_moseq2_command(), ids=lambda w: f"moseq2 {w}")
def test_no_command_warns_about_a_duplicate_flag(words):
    assert duplicate_flag_warnings(cli, words) == []


def test_extract_cores_has_no_short_flag():
    command = moseq2_command("extract")
    params = options(command)
    assert params["cores"].opts == ["--cores"] and params["cores"].secondary_opts == []
    assert "threads" not in params, "a local run reads with its cores; a cluster job with the CPUs it asks for"


def test_standalone_extract_threads_has_no_short_flag():
    command = moseq2_command("standalone extract")
    assert options(command)["threads"].opts == ["--threads"]
    ctx = command.make_context(command.name, [], resilient_parsing=True)
    assert ctx.params["threads"] == 4


@pytest.mark.parametrize("name", ["convert-raw-to-avi", "copy-slice"])
def test_t_is_still_threads_on_the_video_commands(name):
    command = moseq2_command(f"standalone {name}")
    assert options(command)["threads"].opts == ["-t", "--threads"]
