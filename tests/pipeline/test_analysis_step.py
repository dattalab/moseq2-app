"""The notebook's Analysis step: ``from moseq2_app.notebook import analysis`` then ``analysis()``.

Running the cell only opens the GUI: "Computed", the step's status and each
part of the analysis with whether it is up to date, then the dashboard of what
the saved analysis gives: the syllables, each with a name box, its share of
frames, its median length and Watch once its crowd movie is ready; how the
groups differ; transitions; and the fingerprints and the dendrogram, drawn from
the numbers saved beside their figures. Opening it computes
nothing. Its button runs ``moseq2_viz.project.analyze`` in the background, each
part's row following the run and Watch appearing beside each syllable as its
crowd movie is done. A name typed is saved with a record naming the model;
names saved for an earlier fit are a decision first (W50). With no model the
step waits (W51), showing nothing else. While Fit model is out of date or
running, the step says why it is out of date and shows what it computed
before, its button asking first whether to go ahead (decision 9).

Every test works on a light copy (``analysis_projects.light_copy``) of the
project ``moseq2 analyze`` ran in (``conftest.analyzed``). Fit model's status
there is out of date (the bundle was made by 1.5.0, before records), so the
tests of the dashboard hold every step before Analysis up to date
(``fit_up_to_date``). A part is made to run by deleting
its record, and is stood in for by a step that waits for the test, then puts
the record ``moseq2 analyze`` wrote back, so the part ends up to date.

The step's function shares its module's name in ``moseq2_app.notebook``, and
``from moseq2_app.notebook import analysis`` gives the function whichever was
imported first (``test_pipeline_notebook.py``).
"""

from __future__ import annotations

import collections
import dataclasses
import io
import json
import os
import shutil
import sys
import threading
import time
import warnings
from pathlib import Path

import pytest

from analysis_projects import light_copy
from moseq2_common.yaml import read_yaml, write_yaml

#: Each part's record in the analysis folder, for the parts the tests make run.
RECORDS = {"fingerprints": "plots/moseq_fingerprint.yaml", "dendrogram": "plots/syllable_dendrogram.yaml",
           "usage": "plots/syll_stat.yaml", "crowd_movies": "crowd_movies.yaml"}

#: What the GUI's page holds, all of which reaches the browser as JSON.
SYNCED = ("status", "parts", "run", "lines", "problem", "results", "names", "labeler", "decision", "movies",
          "figures", "phase")


@pytest.fixture
def in_folder():
    """Run a block with the working folder set, as a notebook in that folder runs."""
    before = os.getcwd()
    yield os.chdir
    os.chdir(before)


def _hold_up_to_date(monkeypatch) -> None:
    """Every step before Analysis that has run judged up to date (``moseq2_common.up_to_date``), so Analysis reads
    only its own record and asks nothing."""
    from moseq2_common import up_to_date

    real = up_to_date.Walk.step

    def step(walk, key):
        judged = real(walk, key)
        if key == "analyze" or judged is None or not judged.has_output:
            return judged
        return dataclasses.replace(judged, state="current", own=(), reasons=(), earlier=None, line="")

    monkeypatch.setattr(up_to_date.Walk, "step", step)


@pytest.fixture
def fit_up_to_date(monkeypatch):
    """Fit model up to date, and every step before it, so Analysis reads only its own record."""
    _hold_up_to_date(monkeypatch)


@pytest.fixture
def project(analyzed, tmp_path):
    """A light copy of the analyzed project: every part up to date."""
    return light_copy(analyzed.project.folder, tmp_path / "project")


@pytest.fixture
def gates():
    """Events the stand-in parts wait on, by name; all let go when the test ends."""
    made = collections.defaultdict(threading.Event)
    yield made
    for gate in made.values():
        gate.set()


def _open(project, in_folder):
    from moseq2_app.notebook import analysis

    in_folder(project.folder)
    return analysis()


def _until(check, timeout: float = 120.0, what: str = "the run"):
    end = time.monotonic() + timeout
    while True:
        found = check()
        if found:
            return found
        if time.monotonic() > end:
            raise AssertionError(f"{what} never got there")
        time.sleep(0.05)


def _folder(project) -> Path:
    from moseq2_viz.project import analysis_folder

    return analysis_folder(project)


def _forget(project, *keys) -> None:
    """Delete the records of the parts ``keys``, so a run computes them again."""
    for key in keys:
        (_folder(project) / RECORDS[key]).unlink()


def _put_back(analyzed, part, ctx) -> None:
    """Put ``part``'s record back as ``moseq2 analyze`` wrote it."""
    shutil.copyfile(analyzed.folder / part.record.relative_to(ctx.folder), part.record)


def _stand_in(monkeypatch, runs) -> None:
    """Run each part named in ``runs`` as ``runs[key](part, ctx)`` instead of computing it."""
    from moseq2_viz import project as analysis

    real = analysis._parts

    def parts(ctx, crowd):
        return [dataclasses.replace(part, run=lambda record, part=part: runs[part.key](part, ctx))
                if part.key in runs else part for part in real(ctx, crowd)]

    monkeypatch.setattr(analysis, "_parts", parts)


def _waits_for(gate, analyzed):
    def run(part, ctx):
        assert gate.wait(60), f"the test never let {part.key} go"
        _put_back(analyzed, part, ctx)
    return run


def _items(widget) -> dict:
    return {key: item["state"] for key, item in widget.run.get("items", {}).items()}


def _files(folder) -> dict:
    return {path.relative_to(folder): (path.lstat().st_size, path.lstat().st_mtime_ns)
            for path in Path(folder).rglob("*")}


def test_opening_shows_saved_results_without_computing(project, in_folder, fit_up_to_date, monkeypatch):
    from moseq2_viz import project as analysis

    ran = []
    monkeypatch.setattr(analysis, "analyze", lambda *args, **kwargs: ran.append(args))
    before = _files(project.folder)

    widget = _open(project, in_folder)
    from moseq2_app.notebook.analysis import PART_NAMES

    assert widget.problem == {}
    assert widget.status["state"] == "current", widget.status
    assert widget.status["text"].startswith("Up to date")
    assert widget.parts == [{"key": key, "name": PART_NAMES[key], "state": "current"} for key in analysis.PARTS]
    results = analysis.analysis_results(project)
    shown = {key: value for key, value in results.items() if key not in ("names", "earlier_names")}
    assert widget.results == {**shown, "group_chart": analysis.GROUP_CHART}
    assert len(results["syllables"]) > analysis.GROUP_CHART
    assert (widget.labeler, widget.decision, widget.names) == (True, {}, {})
    # each syllable's crowd movie that `moseq2 analyze` rendered can be watched
    assert widget.movies == [s for s in results["syllables"] if analysis.crowd_movie(project, s) is not None]
    assert widget.movies[:3] == [0, 1, 2]
    # the fingerprints and the dendrogram, as the numbers saved beside their figures
    assert widget.figures == {key: analysis.figure_data(project, key) for key in ("fingerprints", "dendrogram")}
    assert widget.figures["fingerprints"]["rows"] and widget.figures["dendrogram"]["leaves"]
    assert widget.run["state"] == "idle"
    assert widget.phase == "analysis"
    # nothing ran and nothing was written
    assert (ran, _files(project.folder)) == ([], before)
    json.dumps({name: getattr(widget, name) for name in SYNCED})


def test_analyze_runs_in_the_background_and_the_rows_follow(analyzed, project, in_folder, fit_up_to_date, monkeypatch,
                                                          gates):
    from moseq2_viz import project as analysis

    _forget(project, "fingerprints", "usage")
    _stand_in(monkeypatch, {key: _waits_for(gates[key], analyzed) for key in ("fingerprints", "usage")})
    widget = _open(project, in_folder)
    assert {part["key"]: part["state"] for part in widget.parts} == {
        key: "none" if key in ("fingerprints", "usage") else "current" for key in analysis.PARTS}
    assert widget.status["state"] == "stale"
    # out of date, the dashboard shows what is saved; a figure shows only while its part is up to date
    assert widget.results and sorted(widget.figures) == ["dendrogram"]

    widget.start()

    # the button returns at once: the analysis runs in the background
    assert widget.run["state"] == "running"
    keys = list(analysis.PARTS)
    _until(lambda: _items(widget).get("fingerprints") == "running")
    assert _items(widget) == {**dict.fromkeys(keys[:2], "done"), "fingerprints": "running",
                              **dict.fromkeys(keys[3:], "waiting")}
    gates["fingerprints"].set()
    _until(lambda: _items(widget).get("usage") == "running")
    assert _items(widget) == {**dict.fromkeys(keys[:-2], "done"), "usage": "running", "crowd_movies": "waiting"}
    # the fingerprints are up to date, so their figure shows
    assert sorted(widget.figures) == ["dendrogram", "fingerprints"]
    gates["usage"].set()
    run = widget.wait(60)

    assert run["state"] == "finished", widget.problem
    assert set(_items(widget).values()) == {"done"}
    assert widget.status["state"] == "current", widget.status
    assert {part["state"] for part in widget.parts} == {"current"}
    ended = [line["text"] for line in widget.lines if line["text"].startswith(("Wrote ", "Up to date, so"))]
    assert ended == [(analysis.WROTE if key in ("fingerprints", "usage") else analysis.SKIPPED).format(title=title)
                     for key, title in analysis.PARTS.items()]


def test_watch_appears_per_syllable_as_its_movie_is_ready(analyzed, project, in_folder, fit_up_to_date, monkeypatch,
                                                        gates):
    from moseq2_common import report

    made = sorted((analyzed.folder / "crowd_movies").glob("syllable_sorted-id-*.mp4"))
    assert len(made) > 2
    movies = _folder(project) / "crowd_movies"

    def render(part, ctx):
        """Render as ``moseq2_viz.io.video.write_crowd_movies`` does, most used first, the bar advanced as each
        movie is written; the first waits for the test, and the second is half written before it waits."""
        with report.progress("Rendering crowd movies", len(made), unit="syllable") as bar:
            for i, movie in enumerate(made):
                report.checkpoint()
                target = movies / movie.name
                target.unlink(missing_ok=True)
                if i == 1:
                    target.write_bytes(movie.read_bytes()[:movie.stat().st_size // 2])
                if i < 2:
                    assert gates[i].wait(60)
                    report.checkpoint()
                shutil.copyfile(movie, target)
                bar.advance()
        _put_back(analyzed, part, ctx)

    _forget(project, "crowd_movies")
    _stand_in(monkeypatch, {"crowd_movies": render})
    widget = _open(project, in_folder)
    from moseq2_app.notebook.analysis import _whole

    sent = []
    monkeypatch.setattr(widget, "send", lambda content, buffers=None: sent.append((content, buffers)))

    widget.start()

    _until(lambda: widget.run["items"]["crowd_movies"].get("total") == len(made))
    assert widget.run["items"]["crowd_movies"]["state"] == "running"
    # the movies of the earlier render are gone, so there is nothing to watch until a movie is done
    assert widget.movies == []
    gates[0].set()
    _until(lambda: widget.movies == [0])
    assert widget.run["items"]["crowd_movies"]["done"] == 1
    widget._on_msg(widget, {"action": "movie", "syllable": 0}, [])
    widget._on_msg(widget, {"action": "movie", "syllable": 1}, [])
    assert sent == [({"movie": 0}, [made[0].read_bytes()]), ({"movie": 1, "missing": True}, None)]

    # stopped while the second movie is half written: that movie is not offered
    _until(lambda: (movies / made[1].name).is_file(), what="the second movie")
    widget.stop()
    gates[1].set()
    run = widget.wait(60)
    assert run["state"] == "stopped", widget.problem
    assert run["items"]["crowd_movies"]["state"] == "stopped"
    assert (_whole(movies / made[1].name), _whole(made[1])) == (False, True)
    assert widget.movies == [0]

    # rendered again to the end, every movie can be watched
    widget.start()
    run = widget.wait(60)
    assert run["state"] == "finished", widget.problem
    assert widget.movies == list(range(min(len(made), len(widget.results["syllables"]))))
    assert widget.status["state"] == "current", widget.status


def test_names_are_saved_as_typed_with_their_record(project, in_folder, fit_up_to_date):
    from moseq2_common.records import sidecar_path
    from moseq2_viz import project as analysis
    from moseq2_viz.labels import labelled_in

    names = _folder(project) / analysis.NAMES_FILE
    # a note the 1.x labeler saved beside a syllable stays as it is
    write_yaml({3: {"label": "", "desc": "turns left", "crowd_movie_path": "crowd_movies/three.mp4"}}, str(names))
    widget = _open(project, in_folder)
    assert widget.labeler is True

    widget._on_msg(widget, {"action": "name", "syllable": 0, "name": "rear"}, [])
    widget._on_msg(widget, {"action": "name", "syllable": 3, "name": " groom "}, [])

    assert widget.names == {"0": "rear", "3": "groom"}
    assert read_yaml(str(names)) == {
        0: {"label": "rear"},
        3: {"label": "groom", "desc": "turns left", "crowd_movie_path": "crowd_movies/three.mp4"}}
    # the record beside the names names the model whose syllables they name
    assert sidecar_path(names).is_file()
    assert len(labelled_in(names)) == 1
    assert analysis._names_fit(names, analysis.model_file(project), project)
    assert analysis.analysis_results(project)["names"] == {0: "rear", 3: "groom"}
    assert _open(project, in_folder).names == {"0": "rear", "3": "groom"}

    # an emptied box clears the name
    widget._on_msg(widget, {"action": "name", "syllable": 0, "name": ""}, [])
    assert widget.names == {"3": "groom"}
    assert read_yaml(str(names))[0] == {"label": ""}
    # a syllable the table doesn't list is not named
    widget._on_msg(widget, {"action": "name", "syllable": 999, "name": "walk"}, [])
    assert 999 not in read_yaml(str(names))
    assert widget.problem == {}


def test_names_from_an_earlier_fit_ask_before_clearing(project, in_folder, fit_up_to_date):
    from moseq2_common.records import read_record, sidecar_path, write_sidecar
    from moseq2_viz import project as analysis
    from moseq2_viz.labels import SYLLABLE_LABELS_STEP, save_record

    names = _folder(project) / analysis.NAMES_FILE
    write_yaml({0: {"label": "rear"}, 1: {"label": "groom"}}, str(names))
    save_record(names, SYLLABLE_LABELS_STEP, [analysis.model_file(project)], project=project)
    # the names were given to an earlier fit of the model, which ended on 1 November
    record = read_record(names)
    record["inputs"][0]["run"] = {"step": "fit-model", "started": "2026-11-01T09:00:00",
                                  "ended": "2026-11-01T10:00:00"}
    write_sidecar(names, record)

    widget = _open(project, in_folder)
    from moseq2_app.notebook.analysis import CLEAR, EARLIER_TITLE, NOT_NOW

    assert widget.decision == {
        "title": EARLIER_TITLE,
        "text": "2 syllables have names you gave them for the model fitted on 2026-11-01 at 10:00 am. The model was "
                "fitted again since then, so each number may now be a different movement.",
        "choices": [{"action": "clear_names", "label": CLEAR}, {"action": "not_now", "label": NOT_NOW}]}
    assert (widget.labeler, widget.names) == (False, {})
    assert widget.results["syllables"]
    # no name box shows, so nothing is saved over the old names
    widget._on_msg(widget, {"action": "name", "syllable": 0, "name": "walk"}, [])
    assert read_yaml(str(names))[0] == {"label": "rear"}

    widget._on_msg(widget, {"action": "not_now"}, [])
    assert (widget.decision, widget.labeler) == ({}, False)
    assert names.is_file()
    # opened again, it asks again
    assert _open(project, in_folder).decision["title"] == EARLIER_TITLE

    widget._on_msg(widget, {"action": "clear_names"}, [])
    assert (names.exists(), sidecar_path(names).exists()) == (False, False)
    assert (widget.decision, widget.labeler, widget.names) == ({}, True, {})
    assert widget.problem == {}


def test_goes_ahead_when_told_while_fit_model_is_out_of_date_and_waits_while_there_is_no_model(project, in_folder,
                                                                                               monkeypatch):
    """Fit model out of date or running: the step says why it is out of date, shows what it computed before, and
    its button asks before any work, going ahead only once told to. With no model, it waits with nothing else
    shown."""
    import socket
    from datetime import datetime

    from moseq2_app import status
    from moseq2_common.up_to_date import earlier_out_of_date
    from moseq2_viz import project as analysis

    ran = []  # the analysis' work, once nothing stops it
    monkeypatch.setattr(analysis, "_analyze", lambda project: ran.append(project.folder))
    # the bundle's model was fitted before records: Fit model is not up to date
    assert status.step_status(project, "fit-model").state not in ("current", "running")
    label = status.gui_labels(project)
    found = earlier_out_of_date(project, "analyze", label=label)
    assert (found.step, found.earlier, found.running) == ("analyze", "fit-model", False)

    widget = _open(project, in_folder)

    judged = status.step_status(project, "analyze", label=label)
    assert (judged.state, judged.text, judged.earlier) == ("stale", f"Out of date: {found.why}.", found)
    assert widget.status == {"state": "stale", "text": judged.text, "blocked": False, "behind": found.note}
    # what was computed before shows, each part as up to date as its own record says
    assert {part["state"] for part in widget.parts} == {"current"}
    assert widget.results["syllables"] and widget.movies and sorted(widget.figures) == ["dendrogram", "fingerprints"]
    widget.start()
    widget.wait(60)
    assert widget.status["question"] == {"title": found.note, "text": found.means}
    assert found.means == ("Going ahead uses its results as they are, and what Analysis makes will read out of date, "
                           "for the same reasons, until Fit model is brought up to date and Analysis runs again.")
    assert (widget.run["state"], ran) == ("idle", [])
    widget._on_msg(widget, {"action": "cancel"}, [])
    assert "question" not in widget.status
    assert (widget.run["state"], ran) == ("idle", [])

    widget.start()
    widget.wait(60)
    widget._on_msg(widget, {"action": "go_ahead"}, [])
    assert widget.wait(60)["state"] == "finished", widget.problem
    assert len(ran) == 1
    assert "question" not in widget.status

    # a fit running, as its submission file says
    models = Path(project.folder) / "models"
    write_yaml({"where": "notebook", "pid": os.getpid(), "host": socket.gethostname(), "rounds": 100, "log": None,
                "started": datetime.now().astimezone().isoformat(timespec="seconds")},
               str(models / "fit-submitted.yaml"))
    widget.refresh()
    assert (widget.status["state"], widget.status["blocked"], widget.status["behind"]) == (
        "stale", False, "Fit model is running now.")
    widget.start()
    widget.wait(60)
    assert widget.status["question"] == {
        "title": "Fit model is running now.",
        "text": "Going ahead uses its results from before, and what Analysis makes will read out of date until Fit "
                "model finishes and Analysis runs again."}
    widget._on_msg(widget, {"action": "cancel"}, [])
    (models / "fit-submitted.yaml").unlink()

    # Fit model never run: it waits, with nothing to go ahead on
    model = analysis.model_file(project)
    aside = model.with_name("set_aside.p")
    model.rename(aside)
    widget.refresh()
    assert widget.status == {"state": "blocked", "text": "Waiting for Fit model, which hasn't been run yet. Run it "
                                                         "first.", "blocked": True}
    assert (widget.parts, widget.results, widget.movies, widget.figures, widget.decision, widget.labeler) == (
        [], {}, [], {}, {}, False)
    widget.start()
    widget.wait(60)
    # nothing starts or asks
    assert ("question" in widget.status, len(ran)) == (False, 1)
    # once Fit model is up to date, nothing is out of date
    aside.rename(model)
    _hold_up_to_date(monkeypatch)
    widget.refresh()
    assert widget.status["state"] == "current"
    assert widget.results["syllables"]


def test_nothing_printed_reaches_the_cell(analyzed, project, in_folder, fit_up_to_date, monkeypatch):
    import IPython.display

    import moseq2_viz.labels
    from moseq2_viz import project as analysis

    shown = []
    monkeypatch.setattr(IPython.display, "display", lambda *objects, **kwargs: shown.append(objects))
    cell_out, cell_err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", cell_out)
    monkeypatch.setattr(sys, "stderr", cell_err)

    def noisy(function):
        def run(*args, **kwargs):
            print(f"printed by {function.__name__}")
            print(f"printed to stderr by {function.__name__}", file=sys.stderr)
            warnings.warn(f"a warning from {function.__name__}", stacklevel=1)
            return function(*args, **kwargs)
        return run

    def usage(part, ctx):
        print("printed by a part")
        _put_back(analyzed, part, ctx)

    _forget(project, "usage")
    _stand_in(monkeypatch, {"usage": usage})
    # reading the project, the run, and saving a name each print
    monkeypatch.setattr(analysis, "analysis_results", noisy(analysis.analysis_results))
    monkeypatch.setattr(moseq2_viz.labels, "save_record", noisy(moseq2_viz.labels.save_record))

    widget = _open(project, in_folder)
    widget._on_msg(widget, {"action": "start", "settings": {}}, [])
    run = widget.wait(60)
    assert run["state"] == "finished", widget.problem
    monkeypatch.setattr(widget, "send", lambda *args, **kwargs: None)
    for content in ({"action": "name", "syllable": 0, "name": "rear"}, {"action": "movie", "syllable": 0},
                    {"action": "not_now"}, {"action": "clear_names"}):
        widget._on_msg(widget, content, [])

    assert widget.problem == {}
    assert (cell_out.getvalue(), cell_err.getvalue(), shown) == ("", "", [])


def test_every_chart_shown_is_saved(project, in_folder, fit_up_to_date):
    from moseq2_viz import project as analysis

    plots = _folder(project) / analysis.PLOTS
    widget = _open(project, in_folder)
    results = widget.results

    # the page draws the syllables (saved as the usage plot), how the groups differ with two groups or more, the
    # transitions, and the fingerprints and the dendrogram from the numbers saved beside their figures
    drawn = ["usage", "share_of_frames", "transition_grids", *sorted(widget.figures)]
    assert len(results["groups"]) > 1 and results["transition_syllables"]
    assert sorted(widget.figures) == ["dendrogram", "fingerprints"]
    for key in drawn:
        stem = plots / analysis.FIGURES[key]
        for suffix in (".png", ".pdf", ".yaml"):
            assert stem.with_name(f"{stem.name}{suffix}").is_file(), (key, suffix)
    for key, data in widget.figures.items():
        stem = plots / analysis.FIGURES[key]
        assert data == json.loads(stem.with_name(f"{stem.name}.json").read_text(encoding="utf-8"))
    # each chart covers what its saved figure covers
    assert results["group_chart"] == analysis.GROUP_CHART
    assert results["transition_syllables"] == list(range(analysis.TRANSITION_CHART))

    # a figure out of date is not shown
    _forget(project, "dendrogram")
    widget.refresh()
    assert sorted(widget.figures) == ["fingerprints"]
