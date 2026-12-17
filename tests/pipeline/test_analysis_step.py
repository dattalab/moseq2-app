"""The notebook's Analysis step: ``from moseq2_app.notebook import analysis`` then ``analysis()``.

Running the cell only opens the GUI: "Computed", the step's status and each
part of the analysis with whether it is up to date, then the group comparisons
the saved analysis gives (``moseq2_viz.project.views``) with the view settings'
controls, offering only the choices that go together, and the fingerprints,
drawn from the numbers saved beside their figure. Opening it computes nothing.
Its button runs ``moseq2_viz.project.analyze`` in the background, each part's
row following the run. A view setting chosen is saved to ``config.yaml``, the
comparisons drawn again at once, and their figures and exports written again a
moment later. With no model the step waits (W51), showing nothing else. While
Fit model is out of date or running, the step says why it is out of date and
shows what it computed before, its button asking first whether to go ahead
(decision 9).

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
import importlib
import io
import json
import os
import shutil
import sys
import threading
import time
import warnings
from pathlib import Path

import pandas as pd
import pytest

from analysis_projects import light_copy
from moseq2_common.yaml import read_yaml, write_config, write_yaml

#: Each part's record in the analysis folder, for the parts the tests make run.
RECORDS = {"fingerprints": "plots/moseq_fingerprint.yaml", "usage": "plots/syll_stat.yaml",
           "views": "plots/group_comparison.yaml"}

#: What the GUI's page holds, all of which reaches the browser as JSON.
SYNCED = ("status", "parts", "run", "lines", "problem", "views", "controls", "values", "figures", "phase",
          "exportable")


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

    def parts(ctx):
        return [dataclasses.replace(part, run=lambda record, part=part: runs[part.key](part, ctx))
                if part.key in runs else part for part in real(ctx)]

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


def test_opening_shows_the_saved_comparisons_without_computing(project, in_folder, fit_up_to_date, monkeypatch):
    from moseq2_common.options import to_gui
    from moseq2_viz import project as analysis

    ran = []
    monkeypatch.setattr(analysis, "analyze", lambda *args, **kwargs: ran.append(args))
    before = _files(project.folder)

    widget = _open(project, in_folder)
    from moseq2_app.notebook.analysis import PART_NAMES, VIEW_SETTINGS

    assert widget.problem == {}
    assert widget.status["state"] == "current", widget.status
    assert widget.status["text"].startswith("Up to date")
    assert set(PART_NAMES) == set(analysis.PARTS)
    assert widget.parts == [{"key": key, "name": PART_NAMES[key], "state": "current"} for key in analysis.PARTS]
    settings = analysis.view_settings(project)
    assert widget.views == analysis.views(analysis.view_inputs(project), settings)
    assert [group["name"] for group in widget.views["groups"]] == ["amph", "saline"]
    assert len(widget.views["comparison"]["rows"]) == 47
    assert widget.values == to_gui(settings, VIEW_SETTINGS)
    # with no test chosen there is no post-hoc test or correction to choose
    assert settings.test == "none"
    assert list(widget.controls) == ["point_estimate", "spread", "show_recordings", "test", "measure", "transitions",
                                     "grouping_cut"]
    # the fingerprints, as the numbers saved beside their figure
    assert widget.figures == {"fingerprints": analysis.figure_data(project, "fingerprints")}
    assert widget.figures["fingerprints"]["rows"]
    assert widget.exportable is True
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
    # out of date, the comparisons show what is saved; a figure shows only while its part is up to date
    assert widget.views["comparison"]["rows"] and widget.figures == {}

    widget.start()

    # the button returns at once: the analysis runs in the background
    assert widget.run["state"] == "running"
    keys = list(analysis.PARTS)
    assert keys.index("fingerprints") == 3 and keys[-2:] == ["usage", "views"]
    _until(lambda: _items(widget).get("fingerprints") == "running")
    assert _items(widget) == {**dict.fromkeys(keys[:3], "done"), "fingerprints": "running",
                              **dict.fromkeys(keys[4:], "waiting")}
    gates["fingerprints"].set()
    _until(lambda: _items(widget).get("usage") == "running")
    assert _items(widget) == {**dict.fromkeys(keys[:-2], "done"), "usage": "running", "views": "waiting"}
    # the fingerprints are up to date, so their figure shows
    assert sorted(widget.figures) == ["fingerprints"]
    gates["usage"].set()
    run = widget.wait(60)

    assert run["state"] == "finished", widget.problem
    assert set(_items(widget).values()) == {"done"}
    assert widget.status["state"] == "current", widget.status
    assert {part["state"] for part in widget.parts} == {"current"}
    ended = [line["text"] for line in widget.lines if line["text"].startswith(("Wrote ", "Up to date, so"))]
    assert ended == [(analysis.WROTE if key in ("fingerprints", "usage") else analysis.SKIPPED).format(title=title)
                     for key, title in analysis.PARTS.items()]


def test_a_view_setting_chosen_is_saved_drawn_at_once_and_written_a_moment_later(project, in_folder,
                                                                                fit_up_to_date, monkeypatch):
    page = importlib.import_module("moseq2_app.notebook.analysis")
    from moseq2_viz import project as analysis

    monkeypatch.setattr(page, "WRITE_AFTER", 0.05)
    tests_file = Path(project.folder) / "exports" / "analyze" / "group_tests.csv"
    widget = _open(project, in_folder)
    assert pd.read_csv(tests_file, encoding="utf-8-sig").empty

    widget._on_msg(widget, {"action": "view", "key": "test", "value": "parametric"}, [])

    assert read_yaml(str(project.config_file))["analysis"]["test"] == "parametric"
    assert widget.values["test"] == "parametric"
    assert widget.views["test_name"] == "Welch's t-test"
    assert all(len(row["tests"]) == 1 for row in widget.views["comparison"]["rows"])
    # a test chosen: the correction can be chosen; with two groups there is no post-hoc test
    assert "correction" in widget.controls and "post_hoc" not in widget.controls
    assert [c["label"] for c in widget.controls["test"]["choices"]][1:] == [
        "Welch's t-test (parametric)", "Mann-Whitney U (nonparametric)"]
    # the views went out of date with the setting, and are written again a moment later
    _until(lambda: not pd.read_csv(tests_file, encoding="utf-8-sig").empty, what="the exports")
    _until(lambda: widget._timer is not None and not widget._timer.is_alive(), what="the writing")
    assert widget.problem == {}
    assert analysis.status_by_part(project).parts["views"] == "current"
    assert {part["key"]: part["state"] for part in widget.parts}["views"] == "current"
    assert set(pd.read_csv(tests_file, encoding="utf-8-sig")["test"]) == {"Welch's t-test"}

    # the median chosen while the spread is the standard error: the spread becomes the interquartile range
    widget._on_msg(widget, {"action": "view", "key": "point_estimate", "value": "median"}, [])
    saved = read_yaml(str(project.config_file))["analysis"]
    assert (saved["point_estimate"], saved["spread"]) == ("median", "iqr")
    assert (widget.values["point_estimate"], widget.values["spread"]) == ("median", "iqr")
    assert "sem" not in [c["value"] for c in widget.controls["spread"]["choices"]]

    # the same choice again, or a key that is no view setting, saves nothing
    before = project.config_file.read_bytes()
    widget._on_msg(widget, {"action": "view", "key": "spread", "value": "iqr"}, [])
    widget._on_msg(widget, {"action": "view", "key": "exclude", "value": ["x"]}, [])
    assert project.config_file.read_bytes() == before
    _until(lambda: not widget._timer.is_alive(), what="the writing")
    assert widget.problem == {}


def test_only_choices_that_go_together_are_offered():
    from moseq2_app.notebook.analysis import TEST_LABELS, controls, fitting
    from moseq2_viz.options import AnalysisOptions

    chosen = AnalysisOptions(test="parametric", correction="holm")

    # one group: nothing to test
    assert {"test", "post_hoc", "correction"} & set(controls(chosen, 1)) == set()
    # two groups: the tests named for two, the correction, no post-hoc test
    two = controls(chosen, 2)
    assert "post_hoc" not in two and "correction" in two
    assert {c["value"]: c["label"] for c in two["test"]["choices"]}["parametric"] == TEST_LABELS[True]["parametric"]
    # more: the post-hoc tests that follow the test chosen
    three = controls(chosen, 3)
    labels = {c["value"]: c["label"] for c in three["test"]["choices"]}
    assert labels["nonparametric"] == "Kruskal-Wallis (nonparametric)"
    assert [c["value"] for c in three["post_hoc"]["choices"]] == ["none", "welch", "tukey"]
    nonparametric = AnalysisOptions(test="nonparametric")
    assert [c["value"] for c in controls(nonparametric, 3)["post_hoc"]["choices"]] == ["none", "dunn"]
    # no test, no post-hoc test or correction
    assert {"post_hoc", "correction"} & set(controls(AnalysisOptions(test="none"), 3)) == set()
    # the standard error goes with the mean only
    assert "sem" in [c["value"] for c in controls(chosen, 2)["spread"]["choices"]]
    median = AnalysisOptions(point_estimate="median", spread="iqr")
    assert "sem" not in [c["value"] for c in controls(median, 2)["spread"]["choices"]]

    # choices that don't go together become ones that do
    assert fitting(AnalysisOptions(point_estimate="median", spread="sem"), 2).spread == "iqr"
    assert fitting(AnalysisOptions(test="nonparametric", post_hoc="tukey"), 3).post_hoc == "none"
    assert fitting(AnalysisOptions(test="parametric", post_hoc="tukey"), 3).post_hoc == "tukey"
    kept = AnalysisOptions(test="parametric", post_hoc="welch")
    assert fitting(kept, 3) is kept


def test_with_one_group_every_recording_is_summarized_and_there_is_nothing_to_test(project, in_folder,
                                                                                 fit_up_to_date):
    data = read_yaml(str(project.config_file))
    data["groups"] = {key: "saline" for key in data["groups"]}
    data["analysis"] = {**dict(data.get("analysis") or {}), "test": "parametric"}
    write_config(data, str(project.config_file))

    widget = _open(project, in_folder)

    assert widget.views["groups"] == [{"name": "saline", "n": 20}]
    assert all(row["tests"] == [] for row in widget.views["comparison"]["rows"])
    assert {"test", "post_hoc", "correction"} & set(widget.controls) == set()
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
    monkeypatch.setattr(analysis, "_analyze", lambda project, typed: ran.append(project.folder))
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
    assert widget.views["comparison"]["rows"] and sorted(widget.figures) == ["fingerprints"]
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
                                                         "first.", "blocked": True, "made": False}
    assert (widget.parts, widget.views, widget.controls, widget.figures) == ([], {}, {}, {})
    widget.start()
    widget.wait(60)
    # nothing starts or asks
    assert ("question" in widget.status, len(ran)) == (False, 1)
    # once Fit model is up to date, nothing is out of date
    aside.rename(model)
    _hold_up_to_date(monkeypatch)
    widget.refresh()
    assert widget.status["state"] == "current"
    assert widget.views["comparison"]["rows"]


def test_nothing_printed_reaches_the_cell(analyzed, project, in_folder, fit_up_to_date, monkeypatch):
    import IPython.display

    page = importlib.import_module("moseq2_app.notebook.analysis")
    from moseq2_viz import project as analysis

    shown = []
    monkeypatch.setattr(IPython.display, "display", lambda *objects, **kwargs: shown.append(objects))
    monkeypatch.setattr(page, "WRITE_AFTER", 0.05)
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
    # reading the project, the run, and writing the views after a choice each print
    monkeypatch.setattr(analysis, "view_inputs", noisy(analysis.view_inputs))
    monkeypatch.setattr(analysis, "write_views", noisy(analysis.write_views))

    widget = _open(project, in_folder)
    widget._on_msg(widget, {"action": "start", "settings": {}}, [])
    run = widget.wait(60)
    assert run["state"] == "finished", widget.problem
    monkeypatch.setattr(widget, "send", lambda *args, **kwargs: None)
    for content in ({"action": "view", "key": "test", "value": "parametric"}, {"action": "export"}):
        widget._on_msg(widget, content, [])
    _until(lambda: widget._timer is not None and not widget._timer.is_alive(), what="the writing")

    assert widget.problem == {}
    assert (cell_out.getvalue(), cell_err.getvalue(), shown) == ("", "", [])


def test_every_chart_shown_is_saved(project, in_folder, fit_up_to_date):
    from moseq2_viz import project as analysis

    plots = _folder(project) / analysis.PLOTS
    widget = _open(project, in_folder)

    # the page draws the group comparisons, saved as their figures with their numbers in exports/analyze, and the
    # fingerprints from the numbers saved beside their figure
    assert len(widget.views["groups"]) > 1
    for view in ("comparison", "summary", "transitions"):
        stem = plots / analysis.VIEW_FIGURES[view]
        for suffix in (".png", ".pdf", ".yaml"):
            assert stem.with_name(f"{stem.name}{suffix}").is_file(), (view, suffix)
    exports = Path(project.folder) / "exports" / "analyze"
    assert {path.stem for path in exports.glob("*.csv")} == set(analysis.EXPORTS) - {"syllable_groups",
                                                                                     "coassignment"}
    assert sorted(widget.figures) == ["fingerprints"]
    stem = plots / analysis.FIGURES["fingerprints"]
    assert widget.figures["fingerprints"] == json.loads(stem.with_name(f"{stem.name}.json").read_text(encoding="utf-8"))

    # a figure out of date is not shown
    _forget(project, "fingerprints")
    widget.refresh()
    assert widget.figures == {}
