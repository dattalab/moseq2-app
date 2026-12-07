"""A project with a model fitted before, and new projects that label their recordings with it.

``fitted_project`` runs what a person runs before labelling new recordings with
a model: Train PCA, Scores and changepoints and Fit model (``FAST``) on
``pca_projects``' three synthetic recordings, with ``TRAINED_SETTING`` in its
``pca`` section, away from its default, so a project that copies the PCA shows
where its trained settings came from. ``new_project`` is another project, of
the two recordings ``NEW``, as extraction leaves it; ``name_model`` names a
model fitted before (and its PCA) in a project's Setup, as Setup's Save does.
The PCA steps run with dask's memory and cores stood in for (``pca_machine``),
as the PCA step tests run them.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import pytest

import moseq2_pca.util as pca_util
from model_projects import FAST, set_section
from moseq2_common.project import Project
from pca_projects import pca_project
from reporting import CollectingReporter

#: Two recordings no model was fitted to: (session key, folder in aggregate_results/, uuid, start time).
NEW = (
    ("ant/depth.avi", "ant", "uuid-ant", "2021-01-01T10:00:00.000000-05:00"),
    ("bee/depth.avi", "bee", "uuid-bee", "2021-01-02T10:00:00.000000-05:00"),
)
#: A setting Train PCA trains with, set away from its default in the fitted project.
TRAINED_SETTING = {"gaussfilter_time": 2.0}


@contextlib.contextmanager
def pca_machine() -> Iterator[None]:
    """For the block, dask sees 2 GB and two cores, as the PCA step tests have it."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pca_util, "get_env_cpu_and_mem", lambda: (2e9, 2))
        yield


def model_file(project: Project) -> Path:
    return Path(project.folder) / "models" / "model.p"


def pca_file(project: Project) -> Path:
    return Path(project.folder) / "_pca" / "pca.h5"


def fitted_project(folder: Path) -> Project:
    """A project whose model was fitted: its PCA trained, its scores and changepoints computed, its model fitted."""
    from moseq2_model import project as model
    from moseq2_pca.project import scores_and_changepoints, train_pca

    project = pca_project(folder)
    set_section(project, "model", FAST)
    set_section(project, "pca", TRAINED_SETTING)
    reporter = CollectingReporter()
    with pca_machine():
        train_pca(project, reporter=reporter)
        scores_and_changepoints(project, reporter=reporter)
    model.fit_model(project, reporter=reporter)
    return project


def new_project(folder: Path) -> Project:
    """A project of the recordings ``NEW``, as extraction leaves it."""
    return pca_project(folder, NEW)


def name_model(project: Project, model: str | Path | None, pca: str | Path | None = None) -> None:
    """Name ``model`` (and ``pca``) in ``project``'s Setup, as Setup's Save does; None goes back to learning the
    syllables from the recordings."""
    from moseq2_common.trained import normalized
    from moseq2_extract.project import set_up

    values = {"trained_model": model}
    if pca is not None:
        values["trained_pca"] = pca
    set_up(project.folder, settings=normalized(project, values))


def copied_and_scored(project: Project) -> None:
    """Train PCA (which copies the named model's PCA) and Scores and changepoints, in ``project``."""
    from moseq2_pca.project import scores_and_changepoints, train_pca

    reporter = CollectingReporter()
    with pca_machine():
        train_pca(project, reporter=reporter)
        scores_and_changepoints(project, reporter=reporter)
