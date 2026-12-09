"""When Analysis goes out of date, and what a run then computes again.

Each part of the analysis keeps a record of what it was made from
(``moseq2_viz.project``). Fitting the model again or extracting a recording
again puts every part out of date (the fingerprints, drawn from the syllable
statistics, record what those are made from too); changing the crowd-movie settings puts the crowd movies out of date, and
renaming syllables the dendrogram, whose leaves carry the names. A crowd movie
deleted by hand puts the crowd movies out of date, so the next run renders them
again. Each test works on a light copy (``analysis_projects.light_copy``) of the
project ``moseq2 analyze`` ran in (``conftest.analyzed``), where every part is up
to date, and a run's parts are recorders (``analysis_projects.only_parts``) unless
the test needs what a part writes.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from analysis_projects import light_copy, only_parts
from moseq2_common.project import StepStatus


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


def _real_parts_only(monkeypatch, keys):
    """Make a run write only the parts ``keys``, for real."""
    from moseq2_viz import project as analysis

    real = analysis._parts
    monkeypatch.setattr(analysis, "_parts", lambda ctx, crowd: [part for part in real(ctx, crowd) if part.key in keys])


def test_every_part_is_up_to_date_to_begin_with(project):
    from moseq2_viz.project import PARTS, status

    assert status(project).state == "current"
    assert _states(project) == dict.fromkeys(PARTS, "current")


def test_fitting_the_model_again_puts_every_part_out_of_date(project, monkeypatch):
    """A fit writes the model with its record; every part reads the model, so every part is computed again."""
    import joblib

    from moseq2_common.records import start_record, write_record
    from moseq2_viz.project import MODEL_AGAIN, PARTS, analyze, model_file, status

    model = _own_copy(model_file(project))
    fitted = joblib.load(model)
    fitted["fitted_again"] = True
    joblib.dump(fitted, model)
    write_record(model, start_record("fit-model", {}, [], project=project).finish({"files": [str(model)]}))

    assert status(project) == StepStatus("stale", MODEL_AGAIN)
    assert _states(project) == dict.fromkeys(PARTS, "stale")
    ran = only_parts(monkeypatch)
    analyze(project, even_if_out_of_date=True)
    assert ran == list(PARTS)


def test_extracting_a_recording_again_puts_every_part_out_of_date(project, monkeypatch):
    """An extraction carries the record of the run that wrote it, and every part is made from the extractions."""
    from moseq2_common.bookkeeping import session_index
    from moseq2_common.records import start_record, write_record
    from moseq2_viz.project import EXTRACTED_AGAIN, PARTS, analyze, status

    extraction = _own_copy(session_index(project)["files"][0]["path"][0])
    write_record(extraction, start_record("extract", {}, [], project=project).finish({"files": [str(extraction)]}))

    assert status(project) == StepStatus("stale", EXTRACTED_AGAIN)
    assert _states(project) == dict.fromkeys(PARTS, "stale")
    ran = only_parts(monkeypatch)
    analyze(project, even_if_out_of_date=True)
    assert ran == list(PARTS)


def test_changing_a_crowd_movie_setting_puts_only_the_crowd_movies_out_of_date(project, monkeypatch):
    """A setting that changes what the movies show puts them out of date; one that says only how they are rendered
    (how many processes) does not."""
    from moseq2_common.options import save_settings
    from moseq2_viz.options import CrowdMovieOptions
    from moseq2_viz.project import PARTS, SETTINGS_AGAIN, _crowd_options, analyze, status

    save_settings(project, CrowdMovieOptions, {"processes": 3})
    assert status(project).state == "current"

    save_settings(project, CrowdMovieOptions, {"max_examples": _crowd_options(project).max_examples + 1})

    assert status(project) == StepStatus("stale", SETTINGS_AGAIN.format(names="max_examples"))
    assert _states(project) == {key: "stale" if key == "crowd_movies" else "current" for key in PARTS}
    ran = only_parts(monkeypatch)
    analyze(project, even_if_out_of_date=True)
    assert ran == ["crowd_movies"]


def test_naming_or_renaming_a_syllable_puts_only_the_dendrogram_out_of_date(project, monkeypatch):
    """The dendrogram's leaves carry the syllable names; no other saved part does."""
    from moseq2_app.notebook.analysis import _save_name
    from moseq2_viz.project import NAMES_AGAIN, PARTS, analyze, figure_data, status

    assert _save_name(project, 0, "rear")
    assert status(project) == StepStatus("stale", NAMES_AGAIN)
    assert _states(project) == {key: "stale" if key == "dendrogram" else "current" for key in PARTS}

    with monkeypatch.context() as patch:
        _real_parts_only(patch, {"dendrogram"})
        analyze(project, even_if_out_of_date=True)
    assert status(project).state == "current"
    assert figure_data(project, "dendrogram")["names"] == {"0": "rear"}

    assert _save_name(project, 0, "rear up")
    assert status(project) == StepStatus("stale", NAMES_AGAIN)
    assert _states(project) == {key: "stale" if key == "dendrogram" else "current" for key in PARTS}
    ran = only_parts(monkeypatch)
    analyze(project, even_if_out_of_date=True)
    assert ran == ["dendrogram"]


def test_a_crowd_movie_deleted_by_hand_is_rendered_again(project, monkeypatch):
    """The crowd movies' record lists each movie; one gone puts the crowd movies out of date, as missing, and the
    next run renders them again."""
    from moseq2_viz.project import CROWD_MOVIES, PARTS, UNFINISHED, analysis_folder, analyze, crowd_movie, status

    movie = crowd_movie(project, 3)
    assert movie is not None and movie.parent == analysis_folder(project) / CROWD_MOVIES
    movie.unlink()

    assert crowd_movie(project, 3) is None
    assert status(project) == StepStatus("stale", UNFINISHED)
    assert _states(project) == {key: "stale" if key == "crowd_movies" else "current" for key in PARTS}
    ran = only_parts(monkeypatch)
    run = analyze(project, even_if_out_of_date=True)
    assert ran == ["crowd_movies"] and run.written == ["crowd_movies"]
