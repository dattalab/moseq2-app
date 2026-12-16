"""A notebook saved with its GUIs open reopens with no "Error displaying widget: model not found" (note N12).

Jupyter saves each output as displayed, and a new kernel has none of the
widgets a saved view of a step's GUI points to: such a view shows the error until
its cell runs again, and the widget renderer shows nothing else of the output.
So each GUI's output carries its step's sentence ("Run this cell to open
Setup.") and a mark, and a Jupyter server extension
(``moseq2_app.notebook._saving``), enabled by installing moseq2-app, saves each
step cell as that sentence alone.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest
from IPython.core.formatters import DisplayFormatter

from moseq2_app.notebook import _saving
from moseq2_app.notebook._saving import SAVED_MARK, keep_text_of_step_guis
from moseq2_app.notebook._widget import StepWidget
from moseq2_common.project import Project

VIEW = "application/vnd.jupyter.widget-view+json"
#: Each step's GUI class, as its module defines it.
STEP_GUIS = {"setup": "SetupWidget", "arena": "ArenaFrame", "extract": "ExtractWidget",
             "diagnostics": "DiagnosticsWidget", "pca": "TrainPCAWidget", "scores": "ScoresWidget",
             "fit": "FitWidget", "names": "NamesWidget", "apply": "ApplyWidget", "groups": "GroupsWidget",
             "analysis": "AnalysisWidget"}


def _view(model_id: str) -> dict:
    return {"model_id": model_id, "version_major": 2, "version_minor": 1}


def _step_output(step: str, text: str, kind: str = "execute_result") -> dict:
    output = {"output_type": kind, "metadata": {SAVED_MARK: {"step": step}},
              "data": {VIEW: _view(step), "text/plain": text, "text/markdown": f"_{text}_"}}
    if kind == "execute_result":
        output["execution_count"] = 1
    return output


def _notebook() -> dict:
    """A notebook as Jupyter's page asks the server to save it after the first GUI cells ran, as the walkthrough
    copy was: Setup; the Arena tool, whose cell also holds a progress bar a library drew as a widget and panel's
    scripts and layout; a cell of the person's own with a widget of its own; and a markdown cell."""
    tqdm_bar = {"output_type": "display_data", "metadata": {},
                "data": {VIEW: _view("bar"), "text/plain": "Setting camera parameters:   0%|  | 0/20"}}
    panel_load = {"output_type": "display_data", "metadata": {},
                  "data": {"application/javascript": "(function(root) {})",
                           "application/vnd.holoviews_load.v0+json": ""}}
    panel_layout = {"output_type": "display_data", "metadata": {"application/vnd.holoviews_exec.v0+json": {"id": "x"}},
                    "data": {"application/vnd.holoviews_exec.v0+json": "", "text/html": "<div id='x'></div>",
                             "text/plain": "<moseq2_app.roi.widget.ArenaMaskWidget at 0x7f>"}}
    own_widget = {"output_type": "execute_result", "execution_count": 4, "metadata": {},
                  "data": {VIEW: _view("slider"), "text/plain": "IntSlider(value=3)"}}
    cell = lambda cell_id, source, outputs: {"cell_type": "code", "execution_count": 1, "id": cell_id,
                                             "metadata": {}, "source": source, "outputs": outputs}
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
        {"cell_type": "markdown", "id": "header", "metadata": {}, "source": "## Setup"},
        cell("setup", "from moseq2_app.notebook import setup\nsetup()",
             [_step_output("setup", "Run this cell to open Setup.")]),
        cell("arena", "from moseq2_app.notebook import arena_tool\narena_tool()",
             [tqdm_bar, _step_output("arena", "Run this cell to open Arena tool.", "display_data"), panel_load,
              panel_layout, {"output_type": "display_data", "metadata": {}, "data": {}}]),
        cell("own", "import ipywidgets\nipywidgets.IntSlider(3)", [own_widget]),
    ]}


@pytest.fixture
def project(tmp_path):
    (tmp_path / "config.yaml").write_text("{}\n")
    return Project.at(tmp_path)


def test_every_step_gui_is_a_step_widget_with_the_shared_display():
    for module, name in STEP_GUIS.items():
        cls = getattr(importlib.import_module(f"moseq2_app.notebook.{module}"), name)
        assert issubclass(cls, StepWidget), name
        assert "_repr_mimebundle_" not in vars(cls), f"{name} replaces the display every step shares"


def test_a_step_guis_output_says_running_its_cell_opens_it_and_carries_the_mark(project):
    class TrainPCA(StepWidget):
        STEP = "train-pca"
        _esm = "export default { render() {} };"

    widget = TrainPCA(project)

    data, metadata = DisplayFormatter().format(widget)  # as IPython displays the cell's result

    assert data[VIEW]["model_id"] == widget.model_id
    assert data["text/plain"] == "Run this cell to open Train PCA."
    assert data["text/markdown"] == "_Run this cell to open Train PCA._"
    assert metadata[SAVED_MARK] == {"step": "train-pca"}


def test_saving_keeps_each_step_cell_as_its_sentence_alone():
    model = {"type": "notebook", "content": _notebook()}

    keep_text_of_step_guis(model=model, path="MoSeq2-Pipeline.ipynb")

    markdown, setup, arena, own = model["content"]["cells"]
    assert setup["outputs"] == [{"output_type": "execute_result", "execution_count": 1,
                                 "metadata": {SAVED_MARK: {"step": "setup"}},
                                 "data": {"text/plain": "Run this cell to open Setup.",
                                          "text/markdown": "_Run this cell to open Setup._"}}]
    assert [output["data"] for output in arena["outputs"]] == [
        {"text/plain": "Run this cell to open Arena tool.", "text/markdown": "_Run this cell to open Arena tool._"}]
    assert own == _notebook()["cells"][3]  # a widget of the person's own is saved as it was
    assert markdown == _notebook()["cells"][0]


def test_saving_leaves_anything_but_a_notebook_alone():
    for model in ({"type": "file", "content": "text"}, {"type": "notebook", "content": None},
                  {"type": "notebook", "content": {"cells": [{"cell_type": "code"}]}}):
        before = copy.deepcopy(model)
        keep_text_of_step_guis(model=model, path="x")
        assert model == before


@pytest.mark.parametrize("manager", ["FileContentsManager", "AsyncLargeFileManager"])
def test_a_notebook_saved_through_jupyter_holds_no_view_of_a_step_gui(tmp_path, manager):
    """The extension registers the hook with the server's contents manager, which runs it on every save."""
    from jupyter_server.services.contents import filemanager, largefilemanager

    cls = getattr(filemanager, manager, None) or getattr(largefilemanager, manager)
    contents = cls(root_dir=str(tmp_path))
    _saving._load_jupyter_server_extension(SimpleNamespace(contents_manager=contents))

    saved = contents.save({"type": "notebook", "format": "json", "content": _notebook()}, "MoSeq2-Pipeline.ipynb")
    if inspect.isawaitable(saved):
        asyncio.run(saved)

    notebook = nbformat.read(tmp_path / "MoSeq2-Pipeline.ipynb", as_version=4)
    views = [cell.source for cell in notebook.cells if cell.cell_type == "code"
             for output in cell.outputs if VIEW in output.get("data", {})]
    assert views == ["import ipywidgets\nipywidgets.IntSlider(3)"]
    assert notebook.cells[1].outputs[0].data["text/plain"] == "Run this cell to open Setup."


def test_installing_moseq2_app_enables_the_extension_in_jupyter():
    """Jupyter reads every ``jupyter_server_config.d/*.json`` in its config path, the environment's
    ``etc/jupyter`` among them, as it starts."""
    from jupyter_core.paths import jupyter_config_path

    found = [Path(folder) / "jupyter_server_config.d" / "moseq2_app.json" for folder in jupyter_config_path()]
    found = [path for path in found if path.is_file()]
    assert found, f"no jupyter_server_config.d/moseq2_app.json in {jupyter_config_path()}"
    config = json.loads(found[0].read_text())
    assert config["ServerApp"]["jpserver_extensions"] == {"moseq2_app.notebook._saving": True}
    assert _saving._jupyter_server_extension_points() == [{"module": "moseq2_app.notebook._saving"}]
