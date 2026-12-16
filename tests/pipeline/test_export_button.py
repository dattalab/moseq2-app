"""A step's GUI offers its exports for download as one zip (walkthrough note N23).

Every step GUI (``moseq2_app.notebook._widget.StepWidget``) says whether its
step has exports (``exportable``, read again with the project), and answers the
Export button's ``{"action": "export", "id": ...}`` with the step's exports
zipped, in pieces, each a message carrying its bytes. A test step stands in
for the steps that draw the button, so these tests hold for each of them.
"""

from __future__ import annotations

import io
import zipfile

import pytest

from moseq2_app.notebook import _state
from moseq2_app.notebook._widget import StepWidget, static_text
from moseq2_common.exports import export_files, write_exports
from moseq2_common.project import Project


class ExportingStep(StepWidget):
    """A step whose GUI draws only the Export button."""

    STEP = "train-pca"
    PHASE = "pca"
    _esm = static_text("kit.js") + (
        "\nexport default { render({ model, el }) { el.append(exportButton(model) || ''); } };")


@pytest.fixture
def project(tmp_path):
    (tmp_path / "config.yaml").write_text("{}\n")
    return Project.at(tmp_path)


def _sent(widget):
    sent = []
    widget.send = lambda content, buffers=None: sent.append((content, buffers or []))
    return sent


def _press_export(widget, request="1"):
    widget._handle_custom_msg({"action": "export", "id": request}, [])


def test_the_button_shows_once_the_step_has_exports(project):
    widget = ExportingStep(project)
    widget.refresh()
    assert widget.exportable is False

    write_exports(project, "train-pca", {"variance": [{"component": 1, "share": 0.4}]})
    _state.changed(project)  # as a run ending, or another GUI saving, makes every open GUI read the project

    assert widget.exportable is True


def test_export_sends_the_zip_in_pieces_that_join_to_the_steps_files(project):
    write_exports(project, "train-pca", {"variance": [{"component": n, "share": 1 / n} for n in range(1, 400)],
                                         "components": [{"component": 1, "pixel": p} for p in range(300)]})
    widget = ExportingStep(project)
    widget.EXPORT_PIECE = 1000
    sent = _sent(widget)

    _press_export(widget, "abc")

    assert len(sent) > 2
    assert [content["part"] for content, _ in sent] == list(range(len(sent)))
    assert {(content["export"], content["name"], content["parts"]) for content, _ in sent} == {
        ("abc", f"{project.folder.name}-train-pca.zip", len(sent))}
    assert all(len(buffers) == 1 and len(buffers[0]) <= 1000 for _, buffers in sent)
    archive = zipfile.ZipFile(io.BytesIO(b"".join(bytes(buffers[0]) for _, buffers in sent)))
    folder = f"{project.folder.name}-train-pca"
    assert sorted(archive.namelist()) == [f"{folder}/components.csv", f"{folder}/variance.csv"]
    for path in export_files(project, "train-pca"):
        assert archive.read(f"{folder}/{path.name}") == path.read_bytes()


def test_export_with_nothing_to_export_says_so(project):
    widget = ExportingStep(project)
    sent = _sent(widget)

    _press_export(widget)

    assert sent == [({"export": "1", "missing": True}, [])]


def test_export_that_fails_tells_the_page_and_shows_the_problem(project, monkeypatch):
    import moseq2_app.notebook._widget as shared

    def broken(_project, _step):
        raise OSError("disk unreadable")

    monkeypatch.setattr(shared, "export_zip", broken)
    widget = ExportingStep(project)
    sent = _sent(widget)

    _press_export(widget)

    assert sent == [({"export": "1", "failed": True}, [])]
    assert widget.problem["kind"] == "bug"
    assert "disk unreadable" in widget.problem["details"]


def test_a_gui_can_offer_another_steps_exports(project):
    write_exports(project, "fit-model", {"usage": [{"syllable": 1}]})

    class FitResults(ExportingStep):
        EXPORTS = "fit-model"

    widget = FitResults(project)
    widget.refresh()
    sent = _sent(widget)
    _press_export(widget)

    assert widget.export_step == "fit-model" and widget.exportable
    assert sent[0][0]["name"] == f"{project.folder.name}-fit-model.zip"
