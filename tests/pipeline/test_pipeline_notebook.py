"""The version 2 pipeline notebook, the one notebook a person runs from recordings to comparing their groups.

``MoSeq2-Pipeline.ipynb`` is the Welcome cell and then, for each of the nine
steps in order, its header and a two-line cell: the step's import from
``moseq2_app.notebook`` and its call. Beside it in ``notebooks/`` is only the
Flip-Classifier-Training notebook; the 1.x Extract-Modeling, Analysis and Apply
notebooks are removed. The notebooks carry one version.

Four steps share their name with the module that defines them in
``moseq2_app.notebook`` (``setup``, ``extract``, ``diagnostics``, ``analysis``),
and the cell's import gives the step's function whichever was imported first.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

from cells import NOTEBOOKS

PIPELINE = "MoSeq2-Pipeline.ipynb"

#: Each step's function, its module in ``moseq2_app.notebook``, and the title its header gives it, in order.
STEPS = (
    ("setup", "setup", "Setup"),
    ("arena_tool", "arena", "Arena tool"),
    ("extract", "extract", "Extract"),
    ("diagnostics", "diagnostics", "Extraction diagnostics"),
    ("train_pca", "pca", "Train PCA"),
    ("scores_and_changepoints", "scores", "Scores and changepoints"),
    ("fit_model", "fit", "Fit model"),
    ("assign_groups", "groups", "Assign groups"),
    ("analysis", "analysis", "Analysis"),
)


def _cells(name=PIPELINE):
    return json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))["cells"]


def _code(name=PIPELINE):
    return ["".join(cell["source"]) for cell in _cells(name) if cell["cell_type"] == "code"]


def _text(cell):
    """A markdown cell's words, without its markup."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", "".join(cell["source"]))).strip()


def test_each_step_cell_is_two_lines():
    assert _code() == [f"from moseq2_app.notebook import {step}\n{step}()" for step, _, _ in STEPS]


def test_the_steps_are_numbered_1_to_9_in_order():
    """After the Welcome cell, each step's header comes right before its cell, says which of the nine it is, and
    carries its number and the title ``moseq2 show-status`` gives the step (``moseq2_app.status.STEPS``)."""
    from moseq2_app.status import STEPS as STATUS_STEPS

    assert [title for _, _, title in STEPS] == list(STATUS_STEPS.values())
    cells = _cells()
    assert cells[0]["cell_type"] == "markdown"
    pairs = list(zip(cells[1::2], cells[2::2]))

    assert len(cells) == 1 + 2 * len(STEPS) and len(pairs) == len(STEPS)
    for number, ((step, _, title), (header, code)) in enumerate(zip(STEPS, pairs), start=1):
        assert header["cell_type"] == "markdown" and code["cell_type"] == "code", step
        assert re.search(rf", step {number} of 9 {number} {re.escape(title)} ", _text(header)), _text(header)
        assert "".join(code["source"]).endswith(f"{step}()"), step


def test_only_the_pipeline_and_flip_notebooks_ship():
    assert sorted(path.name for path in NOTEBOOKS.glob("*.ipynb")) == [
        "Flip-Classifier-Training-Notebook.ipynb", PIPELINE]


def test_the_notebook_version_matches_the_others():
    versions = {path.name: json.loads(path.read_text(encoding="utf-8"))["metadata"].get("moseq2", {}).get("version")
                for path in NOTEBOOKS.glob("*.ipynb")}

    assert versions[PIPELINE] is not None
    assert set(versions.values()) == {versions[PIPELINE]}


#: Run in a fresh interpreter, so nothing the suite imported decides the order: each step's module imported
#: first and then the step's name, then (in a second interpreter) the name first and then the module.
ORDER_CHECK = """
import importlib, json, sys
steps = json.loads(sys.argv[1])
module_first = sys.argv[2] == "module"
found = {}
for step, module in steps:
    if module_first:
        importlib.import_module(f"moseq2_app.notebook.{module}")
    namespace = {}
    exec(f"from moseq2_app.notebook import {step}", namespace)
    if not module_first:
        importlib.import_module(f"moseq2_app.notebook.{module}")
        exec(f"from moseq2_app.notebook import {step}", namespace)
    function = namespace[step]
    found[step] = [type(function).__name__, getattr(function, "__module__", None),
                   type(importlib.import_module(f"moseq2_app.notebook.{module}")).__name__]
print(json.dumps(found))
"""


def test_each_step_name_is_its_function_whichever_is_imported_first():
    """``from moseq2_app.notebook import analysis`` gives the function after anything imported
    ``moseq2_app.notebook.analysis``, and the module stays importable as itself."""
    steps = json.dumps([[step, module] for step, module, _ in STEPS])
    for order in ("module", "name"):
        run = subprocess.run([sys.executable, "-c", ORDER_CHECK, steps, order], capture_output=True, text=True,
                             timeout=600)
        assert run.returncode == 0, run.stderr
        found = json.loads(run.stdout.strip().splitlines()[-1])

        assert found == {step: ["function", f"moseq2_app.notebook.{module}", "module"]
                         for step, module, _ in STEPS}, order
