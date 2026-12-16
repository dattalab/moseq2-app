"""``moseq2 analyze`` in a project folder; the ``moseq2-viz`` program is gone.

``moseq2 analyze`` runs Analysis in the project in the working folder
(``moseq2_viz.project.analyze``): told to go ahead while Fit model is out of
date (``--even-if-out-of-date``; the question itself is
``tests/steps/test_going_ahead.py``'s), it writes each part of the analysis
into the model's analysis folder, the group comparisons' figures and their
exports last, saying which it wrote and which were up to date, and ends with
where they are (W49). The view settings typed as options are saved to
``config.yaml``'s ``analysis`` section and redraw only the group comparisons;
settings that don't go together stop it before anything is saved. The
``moseq2-viz`` program and its commands are removed; ``moseq2 analyze`` is what
replaces them.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from analysis_projects import light_copy
from moseq2_app.cli import cli
from moseq2_common.yaml import read_yaml


def _lines(output: str) -> list[str]:
    """The lines of ``output`` a person reads, progress bars left out."""
    return [line for line in output.replace("\r", "\n").splitlines() if line.strip() and "|" not in line]


def test_moseq2_analyze_writes_its_outputs_and_says_where(analyzed):
    from moseq2_viz.project import EXPORTS, PARTS, WROTE

    result = analyzed.result
    lines = _lines(result.output)

    assert result.exit_code == 0, result.output
    # told to go ahead, it asks nothing and warns nothing about the model
    assert not [line for line in lines if "Go ahead anyway?" in line or "model is out of date" in line], lines
    wrote = [i for i, line in enumerate(lines) if line.startswith("Wrote ")]
    assert [lines[i] for i in wrote] == [WROTE.format(title=t) for t in PARTS.values()]
    assert re.fullmatch(
        r"Analyzed 20 recordings in 2 groups \(47 syllables\) in [0-9a-z ]+: 10 results written, 0 already up to "
        rf"date\. They are in {re.escape(str(analyzed.folder))}\.", lines[-1]), lines[-1]
    assert analyzed.folder == Path(analyzed.project.folder) / "models" / "model"
    assert (analyzed.folder / "moseq_df.parquet").is_file() and (analyzed.folder / "stats_df.csv").is_file()
    # the group comparisons' figures, and the numbers behind them in exports/analyze; the bundle's model was fitted
    # before Fit model grouped syllables by how alike they move, so there are none of those
    for stem in ("group_comparison", "behavioral_summary", "transitions_by_group"):
        for suffix in (".png", ".pdf", ".yaml"):
            assert (analyzed.folder / "plots" / f"{stem}{suffix}").is_file(), (stem, suffix)
    assert not list((analyzed.folder / "plots").glob("syllables_that_move_alike.*"))
    exports = Path(analyzed.project.folder) / "exports" / "analyze"
    assert sorted(path.stem for path in exports.glob("*.csv")) == sorted(
        set(EXPORTS) - {"syllable_groups", "coassignment"})


def _analyze_in(folder, *args):
    before = os.getcwd()
    os.chdir(folder)
    try:
        return CliRunner().invoke(cli, ["analyze", "--even-if-out-of-date", *args], prog_name="moseq2")
    finally:
        os.chdir(before)


def test_view_settings_typed_are_saved_and_redraw_only_the_group_comparisons(analyzed, tmp_path):
    from moseq2_viz.project import PARTS, SKIPPED, WROTE

    project = light_copy(analyzed.project.folder, tmp_path / "project")

    result = _analyze_in(project.folder, "--measure", "bouts", "--test", "parametric", "--correction", "holm")

    assert result.exit_code == 0, result.output
    lines = _lines(result.output)
    assert [line for line in lines if line.startswith(("Wrote ", "Up to date, so not"))] == [
        *(SKIPPED.format(title=title) for key, title in PARTS.items() if key != "views"),
        WROTE.format(title=PARTS["views"])]
    folder = Path(project.folder) / "models" / "model"
    assert lines[-1].endswith(f"1 result written, 9 already up to date. They are in {folder}."), lines[-1]
    saved = read_yaml(str(project.config_file))["analysis"]
    assert (saved["measure"], saved["test"], saved["correction"]) == ("bouts", "parametric", "holm")
    tests = pd.read_csv(Path(project.folder) / "exports" / "analyze" / "group_tests.csv", encoding="utf-8-sig")
    assert set(tests["test"]) == {"Welch's t-test"}
    assert set(tests["correction"]) == {"holm"}
    assert set(tests["comparison"]) == {"amph vs saline"}


def test_view_settings_that_dont_go_together_stop_before_anything_is_saved(analyzed, tmp_path):
    from moseq2_viz.project import SETTINGS_CLASH, SETTINGS_CLASH_FIX

    project = light_copy(analyzed.project.folder, tmp_path / "project")
    before = project.config_file.read_bytes()

    result = _analyze_in(project.folder, "--point-estimate", "median", "--spread", "sem")

    assert result.exit_code != 0, result.output
    problem = "The standard error is the standard error of the mean, so it goes with the mean, not the median."
    assert f"Error: {SETTINGS_CLASH.format(config=project.config_file, problem=problem)}" in result.output
    assert f"To fix it: {SETTINGS_CLASH_FIX}" in result.output
    assert project.config_file.read_bytes() == before


def test_the_moseq2_viz_script_is_gone():
    assert [ep.name for ep in entry_points(group="console_scripts") if ep.name == "moseq2-viz"] == []
    assert shutil.which("moseq2-viz", path=os.path.dirname(sys.executable)) is None
    for module in ("moseq2_viz.cli", "moseq2_viz.gui"):
        assert importlib.util.find_spec(module) is None, module

    result = CliRunner().invoke(cli, ["--help"], prog_name="moseq2")
    assert result.exit_code == 0, result.output
    assert re.search(r"^\s+analyze\s", result.output, re.MULTILINE), result.output
