"""What a saved notebook keeps of a step's GUI: the sentence saying its cell opens it, not the widget.

A step's GUI is a widget that lives in the notebook's kernel. Jupyter saves each
output as it was displayed, so a notebook saved with GUIs open keeps a view of
each widget; reopened with a new kernel, which holds none of them, every such
output shows "Error displaying widget: model not found" until its cell runs
again. The widget renderer shows nothing else of an output in that case (an
output whose widget is missing never falls back to its text), so the saved
notebook must keep no view of a step's GUI.

Each step's GUI output carries its step's sentence as text ("Run this cell to
open Setup.", ``StepWidget._repr_mimebundle_``) and ``SAVED_MARK`` in its
metadata. This module is a Jupyter server extension whose pre-save hook
(``keep_text_of_step_guis``) saves each code cell holding such an output as that
sentence alone: the marked output keeps only its text, and the cell's other
outputs are left out, since everything else a step's cell shows needs the
kernel too (the Arena tool's arena widget and its scripts, a progress bar a
library drew as a widget). A reopened notebook shows the sentence until the cell
runs again. The page keeps showing the live GUIs, since only the file changes.
Cells holding no step GUI, other widgets' included, are saved as they were.

Installing moseq2-app puts ``jupyter_server_config.d/moseq2_app.json`` in the
environment's Jupyter configuration (``etc/jupyter``), which enables the
extension in every Jupyter server started from that environment, ``jupyter
notebook`` as the instructions say, or ``jupyter lab``. A server started from
another environment does not load it, and a notebook it saves keeps the views.

The module imports nothing beyond the standard library, since the server imports
it as it starts.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["SAVED_MARK", "TEXT", "keep_text_of_step_guis"]

#: The key a step GUI's output carries in its metadata, holding ``{"step": <step>}``.
SAVED_MARK = "moseq2_app"
#: What a step GUI's output keeps when saved: its sentence, as plain text and as Markdown.
TEXT = ("text/markdown", "text/plain")


def _marked(output) -> bool:
    return isinstance(output, Mapping) and isinstance(output.get("metadata"), Mapping) and SAVED_MARK in output[
        "metadata"]


def keep_text_of_step_guis(model: Mapping, **_kwargs) -> None:
    """The pre-save hook: in the notebook ``model`` (as the server is asked to save it), each code cell holding an
    output that carries ``SAVED_MARK`` keeps only those outputs, each with only its ``TEXT``; changed in place.
    Anything that is not a notebook is left alone."""
    if model.get("type") != "notebook" or not isinstance(model.get("content"), Mapping):
        return
    for cell in model["content"].get("cells") or ():
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        marked = [output for output in cell.get("outputs") or () if _marked(output)]
        if not marked:
            continue
        for output in marked:
            data = output.get("data") if isinstance(output.get("data"), Mapping) else {}
            output["data"] = {key: value for key, value in data.items() if key in TEXT}
        cell["outputs"] = marked


def _jupyter_server_extension_points() -> list[dict]:
    return [{"module": __name__}]


def _load_jupyter_server_extension(serverapp) -> None:
    """Register the pre-save hook with the server's contents manager."""
    serverapp.contents_manager.register_pre_save_hook(keep_text_of_step_guis)
