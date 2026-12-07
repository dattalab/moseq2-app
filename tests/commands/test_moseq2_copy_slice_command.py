"""``moseq2 standalone copy-slice`` onto a file that already exists.

The command asks before replacing its output, as Train PCA does, and asks only
on a terminal: without one (a script, a job) it stops before any work, saying
which flag replaces the file (W21). ``--overwrite`` replaces it without asking.
"""

from __future__ import annotations

import os
import shutil

import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli

FRAMES = ["-c", "0", "10"]


def _run(args, cwd, **kwargs):
    before = os.getcwd()
    os.chdir(cwd)
    try:
        return CliRunner().invoke(cli, [str(a) for a in args], prog_name="moseq2", **kwargs)
    finally:
        os.chdir(before)


@pytest.fixture
def existing(tmp_path, raw_sessions):
    """A copy of a fixture recording, and a slice of it written before: (the recording, the slice)."""
    shutil.copy(raw_sessions / "saline_example_0" / "depth.avi", tmp_path / "depth.avi")
    output = tmp_path / "slice.avi"
    output.write_bytes(b"an earlier slice")
    return tmp_path / "depth.avi", output


def test_without_a_terminal_it_stops_before_any_work_naming_the_flag(tmp_path, existing, monkeypatch):
    recording, output = existing

    def no_input(*args):
        raise AssertionError("input() was called")

    monkeypatch.setattr("builtins.input", no_input)

    result = _run(["standalone", "copy-slice", recording, "-o", output, *FRAMES], tmp_path)

    assert result.exit_code == 1, result.output
    assert result.stderr == (
        f"Error: {output} already exists, and `moseq2 standalone copy-slice` replaces it only when told to.\n"
        "To fix it: run it again with `--overwrite` to replace it, or move the file aside to keep it.\n")
    assert output.read_bytes() == b"an earlier slice"


def test_on_a_terminal_it_asks_and_keeps_or_replaces(tmp_path, existing, monkeypatch):
    recording, output = existing
    monkeypatch.setattr("moseq2_app.cli.on_a_terminal", lambda: True)

    kept = _run(["standalone", "copy-slice", recording, "-o", output, *FRAMES], tmp_path, input="n\n")

    assert kept.exit_code == 0, kept.output
    assert f"The file {output} already exists.\nWould you like to overwrite it?" in kept.stderr
    assert output.read_bytes() == b"an earlier slice"

    replaced = _run(["standalone", "copy-slice", recording, "-o", output, *FRAMES], tmp_path, input="y\n")

    assert replaced.exit_code == 0, replaced.output
    assert output.read_bytes() != b"an earlier slice"


def test_overwrite_replaces_without_asking(tmp_path, existing):
    recording, output = existing

    result = _run(["standalone", "copy-slice", recording, "-o", output, *FRAMES, "--overwrite"], tmp_path)

    assert result.exit_code == 0, result.output
    assert "already exists" not in result.stderr
    assert output.read_bytes() != b"an earlier slice"
