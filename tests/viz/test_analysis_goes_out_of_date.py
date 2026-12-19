"""When Analysis goes out of date, and what a run then computes again.

Each part of the analysis keeps a record of what it was made from
(``moseq2_viz.project``), which the judgement of whether each step's output is
up to date compares (``moseq2_common.up_to_date``). Fitting the model again or extracting a recording
again puts every part out of date (the fingerprints, drawn from the syllable
statistics, and the views, drawn from each recording's measures, record what
those are made from too); changing a view setting puts only the views out of
date, and so does naming syllables, since the views' figures and exports carry
the names. A view's figure deleted by hand puts the views out of date, so the
next run draws them again. Each test works on a light copy (``analysis_projects.light_copy``) of the
project ``moseq2 analyze`` ran in (``conftest.analyzed``), where every part is up
to date, and a run's parts are recorders (``analysis_projects.only_parts``) unless
the test needs what a part writes. The model there was fitted by 1.5.0, before
records, so Fit model is out of date and Analysis says so too; each test reads
Analysis's own reasons (``Judged.own``) and its parts' states.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import pytest

from analysis_projects import light_copy, only_parts

#: A time of day as a reason says it (``moseq2_common.clock.time_of_day``).
T = r"(\d{4}-\d\d-\d\d at )?(1[0-2]|[1-9]):[0-5]\d [ap]m"


@pytest.fixture
def project(analyzed, tmp_path):
    """A light copy of the analyzed project: every part up to date."""
    return light_copy(analyzed.project.folder, tmp_path / "project")


def _own_copy(path: Path) -> Path:
    """``path`` in a light copy as a file of its own, no longer a link to the original's, so it can be changed."""
    path = Path(path)
    if path.is_symlink():
        source = Path(os.path.realpath(path))
        path.unlink()
        shutil.copyfile(source, path)
    return path


def _states(project) -> dict[str, str]:
    from moseq2_viz.project import status_by_part

    return status_by_part(project).parts


def _own(project) -> list[str]:
    """Analysis's own reasons for being out of date, leaving out those of the steps before it."""
    from moseq2_common.up_to_date import judge

    return [reason.text for reason in judge(project, "analyze").own]


def _own_matches(project, *patterns) -> bool:
    """Whether Analysis's own reasons are ``patterns``, each a regular expression, ``{T}`` a time of day."""
    own = _own(project)
    return len(own) == len(patterns) and all(re.fullmatch(pattern.replace("{T}", T), reason)
                                             for pattern, reason in zip(patterns, own))


def _real_parts_only(monkeypatch, keys):
    """Make a run write only the parts ``keys``, for real."""
    from moseq2_viz import project as analysis

    real = analysis._parts
    monkeypatch.setattr(analysis, "_parts", lambda ctx: [part for part in real(ctx) if part.key in keys])


def test_every_part_is_up_to_date_to_begin_with(project):
    from moseq2_viz.project import PARTS

    assert _own(project) == []
    assert _states(project) == dict.fromkeys(PARTS, "current")


def test_fitting_the_model_again_puts_every_part_out_of_date(project, monkeypatch):
    """A fit writes the model with its record; every part reads the model, so every part is computed again."""
    import joblib

    from moseq2_common.records import start_record, write_record
    from moseq2_viz.project import PARTS, analyze, model_file

    model = _own_copy(model_file(project))
    fitted = joblib.load(model)
    fitted["fitted_again"] = True
    joblib.dump(fitted, model)
    write_record(model, start_record("fit-model", {}, [], project=project).finish({"files": [str(model)]}))

    assert _own_matches(project, r"Fit model ran again since the analysis ran \({T}\)")
    assert _states(project) == dict.fromkeys(PARTS, "stale")
    ran = only_parts(monkeypatch)
    analyze(project, even_if_out_of_date=True)
    assert ran == list(PARTS)


def test_extracting_a_recording_again_puts_every_part_out_of_date(project, monkeypatch):
    """An extraction carries the record of the run that wrote it, and every part is made from the extractions."""
    from moseq2_common.bookkeeping import session_index
    from moseq2_common.records import start_record, write_record
    from moseq2_viz.project import PARTS, analyze

    entry = session_index(project)["files"][0]
    extraction = _own_copy(entry["path"][0])
    write_record(extraction, start_record("extract", {}, [], project=project).finish({"files": [str(extraction)]}))

    assert _own_matches(project, re.escape(entry["key"]) + r" was extracted again since the analysis ran \({T}\)")
    assert _states(project) == dict.fromkeys(PARTS, "stale")
    ran = only_parts(monkeypatch)
    analyze(project, even_if_out_of_date=True)
    assert ran == list(PARTS)


def test_changing_a_view_setting_puts_only_the_views_out_of_date(project, monkeypatch):
    """The view settings say how the groups are compared; no other part reads them."""
    from moseq2_common.options import save_settings
    from moseq2_viz.options import AnalysisOptions
    from moseq2_viz.project import PARTS, analyze

    save_settings(project, AnalysisOptions, {"test": "parametric"})

    assert _own(project) == ["Analysis's settings changed since the analysis ran: `analysis.test` none → parametric"]
    assert _states(project) == {key: "stale" if key == "views" else "current" for key in PARTS}
    ran = only_parts(monkeypatch)
    analyze(project, even_if_out_of_date=True)
    assert ran == ["views"]


def test_tagging_or_retagging_a_syllable_puts_only_the_views_out_of_date(project, monkeypatch):
    """The views' figures and exports carry the syllable tags; no other part does."""
    import pandas as pd

    from analysis_projects import tag_syllables
    from moseq2_common.exports import export_folder
    from moseq2_viz.project import PARTS, analyze

    tags_changed = r"the syllable tags changed since the analysis ran( \({T}\))?"
    tag_syllables(project, {0: ["rear"]})
    assert _own_matches(project, tags_changed)
    assert _states(project) == {key: "stale" if key == "views" else "current" for key in PARTS}

    with monkeypatch.context() as patch:
        _real_parts_only(patch, {"views"})
        analyze(project, even_if_out_of_date=True)
    assert _own(project) == []
    order = pd.read_csv(export_folder(project, "analyze") / "transition_order.csv")
    assert dict(zip(order["syllable"], order["tags"].fillna("")))[0] == "rear"

    tag_syllables(project, {0: ["rear", "up"]})
    assert _own_matches(project, tags_changed)
    assert _states(project) == {key: "stale" if key == "views" else "current" for key in PARTS}
    ran = only_parts(monkeypatch)
    analyze(project, even_if_out_of_date=True)
    assert ran == ["views"]


def test_a_view_figure_deleted_by_hand_is_drawn_again(project, monkeypatch):
    """The views' record lists their figures; one gone puts the views out of date, as unfinished, and the next run
    draws them again."""
    from moseq2_viz.project import PARTS, PLOTS, UNFINISHED, VIEW_FIGURES, analysis_folder, analyze

    (analysis_folder(project) / PLOTS / f"{VIEW_FIGURES['summary']}.png").unlink()

    assert _own(project) == [UNFINISHED]
    assert _states(project) == {key: "stale" if key == "views" else "current" for key in PARTS}
    ran = only_parts(monkeypatch)
    run = analyze(project, even_if_out_of_date=True)
    assert ran == ["views"] and run.written == ["views"]
