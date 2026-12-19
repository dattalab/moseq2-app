"""The notebook's Syllable explorer: ``from moseq2_app.notebook import syllable_explorer`` then
``syllable_explorer()``.

Running the cell only opens the GUI: its status (how many syllables have tags,
or waiting for Fit model, when it shows nothing else), then the page
``moseq2_viz.explorer.page`` gives, with each syllable's tags. A tag changed on
the page is saved where every later step reads tags, and the exports are
written again shortly after; the Export button writes them first. A crowd movie
is sent as the page asks for it, in pieces. A model fitted before its run
computed the syllables' results shows the four stages with the button that
computes them, in the background.

The fits are of the small synthetic projects of ``apply_projects`` (PCA run, so
every step before the Syllable explorer is up to date) and ``model_projects``
(a synthetic PCA, for a model with no syllables' results), in this process.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import pytest

from apply_projects import fitted_project
from model_projects import model_project
from reporting import CollectingReporter

from moseq2_common.project import Project
from moseq2_common.syllables import AFTER_FIT

#: What the GUI's page holds, all of which reaches the browser as JSON.
SYNCED = ("status", "data", "stages", "picked", "tags", "words", "run", "lines", "problem", "phase", "exportable")


@pytest.fixture
def in_folder():
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A synthetic project run through Train PCA, Scores and changepoints and Fit model, its syllables' results
    computed after the fit, so that every step before the Syllable explorer is up to date."""
    from moseq2_viz.explorer import after_fit

    return fitted_project(tmp_path_factory.mktemp("explorer_step") / "project", after=after_fit)


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    """A synthetic project whose model was fitted with no syllables' results, as before the run computed them."""
    from moseq2_model import project as model

    project = model_project(tmp_path_factory.mktemp("explorer_step_bare") / "project")
    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())
    return project


def _copy(project: Project, tmp_path) -> Project:
    shutil.copytree(project.folder, tmp_path / "project")
    return Project.at(tmp_path / "project")


def _open(project, in_folder):
    from moseq2_app.notebook import syllable_explorer

    in_folder(project.folder)
    return syllable_explorer()


def _files(project) -> dict:
    return {path: path.stat().st_mtime_ns for path in Path(project.folder).rglob("*") if path.is_file()}


def _until(check, timeout: float = 60.0, what: str = "it"):
    end = time.monotonic() + timeout
    while not check():
        if time.monotonic() > end:
            raise AssertionError(f"{what} never happened")
        time.sleep(0.05)


def _sent(widget, monkeypatch) -> list:
    """What the widget sends the page from now on, as (message, buffers)."""
    sent = []
    monkeypatch.setattr(widget, "send", lambda content, buffers=None: sent.append((content, buffers or [])))
    return sent


def test_running_the_cell_only_opens_the_gui(fitted, tmp_path, in_folder):
    from moseq2_viz import explorer

    project = _copy(fitted, tmp_path)
    before = _files(project)
    widget = _open(project, in_folder)

    assert _files(project) == before
    assert widget._repr_mimebundle_()[0]["text/plain"] == "Run this cell to open Syllable explorer."
    json.dumps({name: widget.get_state()[name] for name in SYNCED})
    assert widget.phase == "modeling"
    assert widget.data == explorer.page(project) and widget.stages == [] and widget.exportable
    assert widget.tags == {str(s): tags for s, tags in explorer.syllable_tags(project).tags.items()}
    assert widget.status["text"].endswith("have tags drawn from the data; none changed yet.")


def test_waits_for_fit_model_and_shows_nothing_else(tmp_path, in_folder):
    widget = _open(model_project(tmp_path / "project"), in_folder)

    assert widget.status == {"state": "blocked", "blocked": True, "made": False,
                             "text": "Waiting for Fit model, which hasn't been run yet. Run it first."}
    assert (widget.data, widget.stages, widget.tags, widget.exportable) == ({}, [], {}, False)


def test_a_tag_changed_on_the_page_is_saved_and_the_exports_written_again(fitted, tmp_path, in_folder,
                                                                          monkeypatch):
    from moseq2_app.notebook import explorer as step
    from moseq2_viz import explorer

    monkeypatch.setattr(step, "EXPORT_AFTER", 0.05)
    project = _copy(fitted, tmp_path)
    widget = _open(project, in_folder)
    n = len(widget.data["syllables"])

    widget.tags = {**widget.tags, "0": ["rear", "up"]}

    found = explorer.syllable_tags(project)
    assert found.saved and found.tags[0] == ["rear", "up"]
    k = sum(1 for tags in found.tags.values() if tags)
    assert widget.status["text"] == f"{k} of the {n} syllables tagged."
    sheet = explorer.spreadsheet_file(project)
    _until(lambda: sheet.is_file() and "rear, up" in sheet.read_text(encoding="utf-8-sig"),
           what="the exports being written again")


def test_a_crowd_movie_is_sent_in_pieces(fitted, tmp_path, in_folder, monkeypatch):
    from moseq2_viz.syllable_results import crowd_movie

    project = _copy(fitted, tmp_path)
    widget = _open(project, in_folder)
    sent = _sent(widget, monkeypatch)
    widget.EXPORT_PIECE = 20_000
    syllable = next(item["id"] for item in widget.data["syllables"] if crowd_movie(project, item["id"]))

    widget._on_msg(widget, {"action": "movie", "syllable": syllable}, [])
    widget._on_msg(widget, {"action": "movie", "syllable": 999}, [])
    _until(lambda: any(message.get("movie") == 999 for message, _ in sent), what="both movies being sent")

    pieces = [(message, buffers) for message, buffers in sent if message.get("movie") == syllable]
    data = b"".join(bytes(buffers[0]) for _, buffers in sorted(pieces, key=lambda item: item[0]["part"]))
    assert data == crowd_movie(project, syllable).read_bytes()
    assert {message["parts"] for message, _ in pieces} == {len(pieces)} and len(pieces) > 1
    assert ({"movie": 999, "missing": True}, []) in sent


def test_export_writes_the_exports_first_so_they_hold_the_tags(fitted, tmp_path, in_folder, monkeypatch):
    from moseq2_viz import explorer

    project = _copy(fitted, tmp_path)
    widget = _open(project, in_folder)
    explorer.save_syllable_tags(project, {1: ["dart"]})
    sent = _sent(widget, monkeypatch)

    widget._on_msg(widget, {"action": "export", "id": "x"}, [])
    data = b"".join(bytes(buffers[0]) for message, buffers in sent if message.get("export") == "x")
    with zipfile.ZipFile(io.BytesIO(data)) as packed:
        sheet = packed.read(next(name for name in packed.namelist() if name.endswith("/syllables.csv")))
    assert "\n1,dart," in sheet.decode("utf-8-sig").replace("\r\n", "\n")


def test_a_model_without_results_offers_to_compute_them(bare, tmp_path, in_folder):
    from moseq2_viz import explorer
    from moseq2_viz.syllable_files import STAGES

    project = _copy(bare, tmp_path)
    widget = _open(project, in_folder)

    assert [(stage["name"], stage["state"]) for stage in widget.stages] == [(label, "none") for label in AFTER_FIT]
    assert [stage["stage"] for stage in widget.stages] == list(STAGES)
    assert widget.data == {} and widget.words["compute"] == "Compute"
    widget.start({})
    run = widget.wait(600)

    assert run["state"] == "finished", widget.problem
    assert [run["items"][label]["state"] for label in AFTER_FIT] == ["done"] * len(AFTER_FIT)
    assert widget.stages == [] and widget.data["syllables"]
    assert explorer.missing_results(project) == []
    assert explorer.spreadsheet_file(project).is_file()
