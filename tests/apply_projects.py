"""A project whose model was fitted, and recordings extracted into it after, for the tests of Apply model.

``fitted_project`` runs what a person runs before adding recordings to a
project: Train PCA, Scores and changepoints and Fit model (``FAST``) on
``pca_projects``' three synthetic recordings. ``add_recordings`` then puts the
two recordings ``NEW`` (or others) into it as Setup and Extract leave them:
each extraction written with its record and listed in ``moseq2-project.yaml``.
``copied`` copies a project for one test to change. The PCA steps run with
dask's memory and cores stood in for (``pca_machine``), as the PCA step tests
run them.
"""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest

import moseq2_pca.util as pca_util
from model_projects import FAST, set_groups, set_section
from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_yaml
from pca_projects import pca_project, record_extraction, write_extraction
from reporting import CollectingReporter

#: Two recordings the model was not fitted to: (session key, folder in aggregate_results/, uuid, start time).
NEW = (
    ("ant/depth.avi", "ant", "uuid-ant", "2021-01-01T10:00:00.000000-05:00"),
    ("bee/depth.avi", "bee", "uuid-bee", "2021-01-02T10:00:00.000000-05:00"),
)
#: One more, for a third batch or a recording left out.
CAT = ("cat/depth.avi", "cat", "uuid-cat", "2021-01-03T10:00:00.000000-05:00")


@contextlib.contextmanager
def pca_machine() -> Iterator[None]:
    """For the block, dask sees 2 GB and two cores, as the PCA step tests have it."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pca_util, "get_env_cpu_and_mem", lambda: (2e9, 2))
        yield


def model_file(project: Project) -> Path:
    return Path(project.folder) / "models" / "model.p"


def scores_file(project: Project) -> Path:
    return Path(project.folder) / "_pca" / "pca_scores.h5"


def fitted_project(folder: Path, *, model: Mapping | None = None, groups: Mapping[str, str] | None = None,
                   after: Callable[[Project], None] | None = None) -> Project:
    """A project whose model was fitted: its PCA trained, its scores and changepoints computed, its model fitted
    with ``FAST`` and ``model`` over it, its recordings in ``groups`` when given. ``after`` is what Fit model's run
    does once the fit is saved (``moseq2_model.project.fit_model``). numpy's global generator is seeded before the
    fit, which draws its sampler's seed from it, so the fit is the same whatever tests ran before."""
    from moseq2_model import project as fit
    from moseq2_pca.project import scores_and_changepoints, train_pca

    project = pca_project(folder)
    set_section(project, "model", {**FAST, **(model or {})})
    if groups:
        set_groups(project, groups)
    reporter = CollectingReporter()
    with pca_machine():
        train_pca(project, reporter=reporter)
        scores_and_changepoints(project, reporter=reporter)
    np.random.seed(0)  # the sampler's seed comes from numpy's global generator: the same fit whatever ran before
    fit.fit_model(project, after=after, reporter=reporter)
    return project


def add_recordings(project: Project, recordings: Sequence[tuple] = NEW) -> None:
    """Put ``recordings`` into ``project`` as Setup and Extract leave them: each extraction with its record, listed
    in ``moseq2-project.yaml``."""
    folder = Path(project.folder)
    bookkeeping = read_yaml(str(project.bookkeeping_file))
    for key, where, uuid, start in recordings:
        write_extraction(folder / "aggregate_results" / where / "results.h5", uuid, where, start)
        bookkeeping["sessions"][key] = {"recording": key, "folder": f"aggregate_results/{where}", "uuid": uuid}
    write_yaml(bookkeeping, str(project.bookkeeping_file))
    for key, where, *_ in recordings:
        record_extraction(project, key, folder / "aggregate_results" / where / "results.h5")


def copied(project: Project, folder: Path) -> Project:
    """A copy of ``project`` in ``folder``, for one test to change."""
    shutil.copytree(project.folder, folder)
    return Project.at(folder)
