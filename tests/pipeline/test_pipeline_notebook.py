"""The version 2 pipeline notebook, and the 1.x Extract-Modeling notebook cut to its model cells.

Every step cell of ``MoSeq2-Pipeline.ipynb`` is two lines, the step's import from
``moseq2_app.notebook`` and its call. The notebooks carry one version. No cell of
the cut 1.x notebooks calls a notebook function stage 2 removed, or runs a
command that is not installed.
"""

from __future__ import annotations

import json
import re
from importlib.metadata import entry_points

import pytest

from cells import NOTEBOOKS

STEPS = ("setup", "arena_tool", "extract", "diagnostics", "train_pca", "scores_and_changepoints")

#: The 1.x notebook functions stage 2 removes: extraction's (its first pull request), then PCA's (``v2-pca``).
REMOVED = ("extract_found_sessions", "extract_command", "aggregate_extract_results_command", "get_selected_sessions",
           "batch_extract", "run_local_extract", "aggregate_results", "train_pca_command", "apply_pca_command",
           "compute_changepoints_command")


def _code(name):
    notebook = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_each_step_cell_is_two_lines():
    cells = _code("MoSeq2-Pipeline.ipynb")

    assert cells == [f"from moseq2_app.notebook import {step}\n{step}()" for step in STEPS]


def test_the_notebook_version_matches_the_others():
    versions = {path.name: json.loads(path.read_text(encoding="utf-8"))["metadata"].get("moseq2", {}).get("version")
                for path in NOTEBOOKS.glob("*.ipynb")}

    assert versions["MoSeq2-Pipeline.ipynb"] is not None
    assert set(versions.values()) == {versions["MoSeq2-Pipeline.ipynb"]}


@pytest.mark.parametrize("name", ["MoSeq2-Extract-Modeling-Notebook.ipynb",
                                  "[OPTIONAL]MoSeq2-Apply-Pre-Trained-Model-Notebook.ipynb"])
def test_the_cut_notebook_calls_no_removed_function(name):
    code = "\n".join(_code(name))

    for function in REMOVED:
        assert not re.search(rf"\b{function}\b", code), function


@pytest.mark.parametrize("name", ["MoSeq2-Extract-Modeling-Notebook.ipynb",
                                  "[OPTIONAL]MoSeq2-Apply-Pre-Trained-Model-Notebook.ipynb"])
def test_the_cut_notebook_runs_only_installed_commands(name):
    installed = {script.name for script in entry_points(group="console_scripts")}
    commands = [line.strip()[1:].split()[0] for cell in _code(name) for line in cell.splitlines()
                if line.strip().startswith("!moseq2")]

    assert [command for command in commands if command not in installed] == []
