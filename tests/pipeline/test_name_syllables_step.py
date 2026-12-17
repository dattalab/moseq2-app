"""The notebook's Name syllables step: ``from moseq2_app.notebook import name_syllables`` then ``name_syllables()``.

Running the cell only opens the GUI: its status (how many syllables have names,
or waiting for Fit model, when it shows nothing else), then the syllables group
by group, each syllable with its key numbers and a name box, and a threshold
over the groups for exploring. Each group's movie is sent as the page asks for
it, in pieces. A name typed is saved where every later step reads names, and the
exports are written again shortly after; the Export button writes them first.
Names saved for an earlier fit grey the boxes until they are cleared. A model
fitted before its run computed the syllables' results shows the four stages
with the button that computes them, in the background. Recordings labelled
after the fit are named in a note.

The fits are of the small synthetic projects of ``apply_projects`` (PCA run, so
every step before Name syllables is up to date) and ``model_projects`` (a
synthetic PCA, for a model with no syllables' results), in this process.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from apply_projects import fitted_project
from model_projects import model_project
from reporting import CollectingReporter

from moseq2_common.project import Project
from moseq2_common.syllables import AFTER_FIT
from moseq2_common.yaml import read_yaml, write_yaml

#: What the GUI's page holds, all of which reaches the browser as JSON.
SYNCED = ("status", "page", "stages", "names", "naming", "decision", "words", "run", "lines", "problem", "phase",
          "exportable")


@pytest.fixture
def in_folder():
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A synthetic project run through Train PCA, Scores and changepoints and Fit model, its syllables' results
    computed after the fit, so that every step before Name syllables is up to date."""
    from moseq2_viz.names import after_fit

    return fitted_project(tmp_path_factory.mktemp("name_step") / "project", after=after_fit)


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    """A synthetic project whose model was fitted with no syllables' results, as before the run computed them."""
    from moseq2_model import project as model

    project = model_project(tmp_path_factory.mktemp("name_step_bare") / "project")
    model.fit_model(project, even_if_out_of_date=True, reporter=CollectingReporter())
    return project


def _copy(project: Project, tmp_path) -> Project:
    shutil.copytree(project.folder, tmp_path / "project")
    return Project.at(tmp_path / "project")


def _open(project, in_folder):
    from moseq2_app.notebook import name_syllables

    in_folder(project.folder)
    return name_syllables()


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


def _age_names(project) -> None:
    """Make the saved names read as given for an earlier fit: their record names the model as it ended a minute
    before it did."""
    from moseq2_common.records import sidecar_path
    from moseq2_viz.labels import names_file

    record_file = sidecar_path(names_file(project))
    record = read_yaml(str(record_file))
    run = record["inputs"][0]["run"]
    run["ended"] = (datetime.fromisoformat(str(run["ended"])) - timedelta(minutes=1)).isoformat()
    write_yaml(record, str(record_file))


def test_running_the_cell_only_opens_the_gui(fitted, tmp_path, in_folder):
    project = _copy(fitted, tmp_path)
    before = _files(project)
    widget = _open(project, in_folder)

    assert _files(project) == before
    assert widget._repr_mimebundle_()[0]["text/plain"] == "Run this cell to open Name syllables."
    json.dumps({name: widget.get_state()[name] for name in SYNCED})
    assert widget.phase == "modeling"


def test_waits_for_fit_model_and_shows_nothing_else(tmp_path, in_folder):
    widget = _open(model_project(tmp_path / "project"), in_folder)

    assert widget.status == {"state": "blocked", "blocked": True, "made": False,
                             "text": "Waiting for Fit model, which hasn't been run yet. Run it first."}
    assert (widget.page, widget.stages, widget.naming, widget.exportable) == ({}, [], False, False)


def test_the_groups_show_with_their_key_numbers_and_a_name_is_saved_as_typed(fitted, tmp_path, in_folder,
                                                                              monkeypatch):
    from moseq2_app.notebook import names as step
    from moseq2_viz import labels, names

    monkeypatch.setattr(step, "EXPORT_AFTER", 0.05)
    project = _copy(fitted, tmp_path)
    widget = _open(project, in_folder)
    shown = names.page(project)

    assert widget.page["syllables"] == shown.syllables and widget.page["groups"] == shown.groups
    assert widget.page["tau"] == widget.page["fitted_tau"] == pytest.approx(0.9)
    assert (widget.stages, widget.naming, widget.exportable, widget.decision) == ([], True, True, {})
    assert widget.status["text"] == "No syllables named yet."

    widget._on_msg(widget, {"action": "name", "syllable": 0, "name": " rear "}, [])
    assert widget.names == {"0": "rear"}
    assert labels.syllable_names(project).names == {0: "rear"}
    assert widget.status["text"] == f"1 of the {len(shown.syllables)} syllables named."
    sheet = names.spreadsheet_file(project)
    _until(lambda: "rear" in sheet.read_text(encoding="utf-8-sig"), what="the exports being written again")

    widget._on_msg(widget, {"action": "name", "syllable": 999, "name": "nothing"}, [])
    assert widget.names == {"0": "rear"}, "a syllable the page doesn't show takes no name"


def test_the_groups_cut_at_another_threshold_are_shown_and_nothing_is_saved(fitted, tmp_path, in_folder):
    project = _copy(fitted, tmp_path)
    widget = _open(project, in_folder)
    before = _files(project)

    widget._on_msg(widget, {"action": "cut", "tau": 0.5}, [])
    assert widget.page["tau"] == pytest.approx(0.5) and widget.page["fitted_tau"] == pytest.approx(0.9)
    widget._on_msg(widget, {"action": "cut", "tau": None}, [])
    assert widget.page["tau"] == pytest.approx(0.9)
    assert _files(project) == before


def test_a_groups_movie_is_sent_in_pieces(fitted, tmp_path, in_folder, monkeypatch):
    from moseq2_viz.syllable_results import group_movie

    project = _copy(fitted, tmp_path)
    widget = _open(project, in_folder)
    sent = _sent(widget, monkeypatch)
    widget.EXPORT_PIECE = 20_000
    group = widget.page["groups"][0]

    widget._on_msg(widget, {"action": "movie", "key": "first", "syllables": group["syllables"]}, [])
    widget._on_msg(widget, {"action": "movie", "key": "none", "syllables": []}, [])
    _until(lambda: any(message.get("movie") == "none" for message, _ in sent), what="both movies being sent")

    pieces = [(message, buffers) for message, buffers in sent if message.get("movie") == "first"]
    data = b"".join(bytes(buffers[0]) for _, buffers in sorted(pieces, key=lambda item: item[0]["part"]))
    assert data == group_movie(project, group["syllables"]).read_bytes()
    assert {message["parts"] for message, _ in pieces} == {len(pieces)} and len(pieces) > 1
    assert ({"movie": "none", "missing": True}, []) in sent


def test_export_writes_the_exports_first_so_they_hold_the_names(fitted, tmp_path, in_folder, monkeypatch):
    from moseq2_viz import labels

    project = _copy(fitted, tmp_path)
    widget = _open(project, in_folder)
    labels.save_syllable_names(project, {1: "dart"})
    sent = _sent(widget, monkeypatch)

    widget._on_msg(widget, {"action": "export", "id": "x"}, [])
    data = b"".join(bytes(buffers[0]) for message, buffers in sent if message.get("export") == "x")
    with zipfile.ZipFile(io.BytesIO(data)) as packed:
        sheet = packed.read(next(name for name in packed.namelist() if name.endswith("syllables.csv")))
    assert "1,dart," in sheet.decode("utf-8-sig")


def test_names_from_an_earlier_fit_grey_the_boxes_until_cleared(fitted, tmp_path, in_folder):
    from moseq2_viz import labels

    project = _copy(fitted, tmp_path)
    labels.save_syllable_names(project, {0: "rear", 1: "dart"})
    _age_names(project)
    widget = _open(project, in_folder)

    assert widget.naming is False and widget.names == {}
    assert widget.decision["title"] == "Syllable names from an earlier fit"
    assert widget.decision["text"].startswith(f"The names of 2 syllables saved in {labels.names_file(project)} were "
                                              "given for the model fitted ")
    assert widget.decision["choices"] == [{"action": "clear_names", "label": "Clear the old names"}]
    assert widget.status["state"] == "stale"
    widget._on_msg(widget, {"action": "name", "syllable": 2, "name": "groom"}, [])
    assert not labels.syllable_names(project).names

    widget._on_msg(widget, {"action": "clear_names"}, [])
    assert (widget.decision, widget.naming) == ({}, True)
    assert not labels.names_file(project).exists()


def test_a_model_without_results_offers_to_compute_them(bare, tmp_path, in_folder):
    from moseq2_viz import names
    from moseq2_viz.syllable_files import STAGES

    project = _copy(bare, tmp_path)
    widget = _open(project, in_folder)

    assert [(stage["name"], stage["state"]) for stage in widget.stages] == [(label, "none") for label in AFTER_FIT]
    assert [stage["stage"] for stage in widget.stages] == list(STAGES)
    assert widget.page == {} and widget.words["compute"] == "Compute"
    widget.start({})
    run = widget.wait(600)

    assert run["state"] == "finished", widget.problem
    assert [run["items"][label]["state"] for label in AFTER_FIT] == ["done"] * 4
    assert widget.stages == [] and widget.page["syllables"]
    assert names.missing_results(project) == []
    assert names.spreadsheet_file(project).is_file()


def test_recordings_labelled_after_the_fit_are_named_in_a_note(fitted, tmp_path, in_folder):
    from moseq2_viz.project import _index

    project = _copy(fitted, tmp_path)
    files = _index(project, quiet=True)["files"]
    record_file = Path(project.folder) / "models" / "model.yaml"
    record = read_yaml(str(record_file))
    record.setdefault("notes", {})["applied"] = {"notes": {"uuids": [str(files[0]["uuid"])]}}
    write_yaml(record, str(record_file))
    widget = _open(project, in_folder)

    label = files[0]["key"].split("/")[0]
    assert widget.page["added"] == [label]
    assert widget.page["added_text"] == (
        f"The numbers and movies here come from the recordings the model was fitted to. {label} was labelled with "
        "the model afterwards (Apply model), so it is not in them.")
