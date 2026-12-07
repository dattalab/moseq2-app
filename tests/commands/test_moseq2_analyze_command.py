"""``moseq2 analyze`` in a project folder; the ``moseq2-viz`` program is gone.

``moseq2 analyze`` runs Analysis in the project in the working folder
(``moseq2_viz.project.analyze``): it says when Fit model is out of date and goes
on (W48), writes each part of the analysis into the model's analysis folder,
saying which it wrote and which were up to date, and ends with where they are
(W49). The ``moseq2-viz`` program and its commands are removed; ``moseq2
analyze`` is what replaces them.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import sys
from importlib.metadata import entry_points
from pathlib import Path

from click.testing import CliRunner

from moseq2_app.cli import cli


def _lines(output: str) -> list[str]:
    """The lines of ``output`` a person reads, progress bars left out."""
    return [line for line in output.replace("\r", "\n").splitlines() if line.strip() and "|" not in line]


def test_moseq2_analyze_writes_its_outputs_and_says_where(analyzed):
    from moseq2_viz.project import MODEL_OUT_OF_DATE_FIX, PARTS, WROTE

    result = analyzed.result
    lines = _lines(result.output)

    assert result.exit_code == 0, result.output
    # said once, before any result is written (the test suite also shows libraries' deprecation warnings, which a
    # person's command line does not)
    (stale,) = [i for i, line in enumerate(lines) if line.startswith("Warning: The model is out of date (")]
    assert lines[stale].endswith(f"To fix it: {MODEL_OUT_OF_DATE_FIX}"), lines[stale]
    wrote = [i for i, line in enumerate(lines) if line.startswith("Wrote ")]
    assert stale < wrote[0]
    assert [lines[i] for i in wrote] == [WROTE.format(title=t) for t in PARTS.values()]
    assert re.fullmatch(
        r"Analyzed 20 recordings in 2 groups \(47 syllables\) in [0-9a-z ]+: 12 results written, 0 already up to "
        rf"date\. They are in {re.escape(str(analyzed.folder))}\.", lines[-1]), lines[-1]
    assert analyzed.folder == Path(analyzed.project.folder) / "models" / "model"
    assert (analyzed.folder / "moseq_df.parquet").is_file() and (analyzed.folder / "stats_df.csv").is_file()


def test_the_moseq2_viz_script_is_gone():
    assert [ep.name for ep in entry_points(group="console_scripts") if ep.name == "moseq2-viz"] == []
    assert shutil.which("moseq2-viz", path=os.path.dirname(sys.executable)) is None
    for module in ("moseq2_viz.cli", "moseq2_viz.gui"):
        assert importlib.util.find_spec(module) is None, module

    result = CliRunner().invoke(cli, ["--help"], prog_name="moseq2")
    assert result.exit_code == 0, result.output
    assert re.search(r"^\s+analyze\s", result.output, re.MULTILINE), result.output
