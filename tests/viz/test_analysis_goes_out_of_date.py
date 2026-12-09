"""When Analysis goes out of date, and what a run then computes again.

Each part of the analysis keeps a record of what it was made from
(``moseq2_viz.project``), which the judgement of whether each step's output is
up to date compares (``moseq2_common.up_to_date``). Fitting the model again or extracting a recording
again puts every part out of date (the fingerprints, drawn from the syllable
statistics, record what those are made from too); changing the crowd-movie settings puts the crowd movies out of date, and
renaming syllables the dendrogram, whose leaves carry the names. A crowd movie
deleted by hand puts the crowd movies out of date, so the next run renders them
again. Each test works on a light copy (``analysis_projects.light_copy``) of the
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
    monkeypatch.setattr(analysis, "_parts", lambda ctx, crowd: [part for part in real(ctx, crowd) if part.key in keys])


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


def test_changing_a_crowd_movie_setting_puts_only_the_crowd_movies_out_of_date(project, monkeypatch):
    """A setting that changes what the movies show puts them out of date; one that says only how they are rendered
    (how many processes) does not."""
    from moseq2_common.options import save_settings
    from moseq2_viz.options import CrowdMovieOptions
    from moseq2_viz.project import PARTS, _crowd_options, analyze

    save_settings(project, CrowdMovieOptions, {"processes": 3})
    assert _own(project) == []

    before = _crowd_options(project).max_examples
    save_settings(project, CrowdMovieOptions, {"max_examples": before + 1})

    assert _own(project) == [f"Analysis's settings changed since the analysis ran: `crowd_movies.max_examples` "
                             f"{before} → {before + 1}"]
    assert _states(project) == {key: "stale" if key == "crowd_movies" else "current" for key in PARTS}
    ran = only_parts(monkeypatch)
    analyze(project, even_if_out_of_date=True)
    assert ran == ["crowd_movies"]


def test_naming_or_renaming_a_syllable_puts_only_the_dendrogram_out_of_date(project, monkeypatch):
    """The dendrogram's leaves carry the syllable names; no other saved part does."""
    from moseq2_app.notebook.analysis import _save_name
    from moseq2_viz.project import PARTS, analyze, figure_data

    names_changed = r"the syllable names changed since the analysis ran( \({T}\))?"
    assert _save_name(project, 0, "rear")
    assert _own_matches(project, names_changed)
    assert _states(project) == {key: "stale" if key == "dendrogram" else "current" for key in PARTS}

    with monkeypatch.context() as patch:
        _real_parts_only(patch, {"dendrogram"})
        analyze(project, even_if_out_of_date=True)
    assert _own(project) == []
    assert figure_data(project, "dendrogram")["names"] == {"0": "rear"}

    assert _save_name(project, 0, "rear up")
    assert _own_matches(project, names_changed)
    assert _states(project) == {key: "stale" if key == "dendrogram" else "current" for key in PARTS}
    ran = only_parts(monkeypatch)
    analyze(project, even_if_out_of_date=True)
    assert ran == ["dendrogram"]


def test_a_crowd_movie_deleted_by_hand_is_rendered_again(project, monkeypatch):
    """The crowd movies' record lists each movie; one gone puts the crowd movies out of date, as missing, and the
    next run renders them again."""
    from moseq2_viz.project import CROWD_MOVIES, PARTS, UNFINISHED, analysis_folder, analyze, crowd_movie

    movie = crowd_movie(project, 3)
    assert movie is not None and movie.parent == analysis_folder(project) / CROWD_MOVIES
    movie.unlink()

    assert crowd_movie(project, 3) is None
    assert _own(project) == [UNFINISHED]
    assert _states(project) == {key: "stale" if key == "crowd_movies" else "current" for key in PARTS}
    ran = only_parts(monkeypatch)
    run = analyze(project, even_if_out_of_date=True)
    assert ran == ["crowd_movies"] and run.written == ["crowd_movies"]
