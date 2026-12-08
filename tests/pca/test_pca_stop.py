"""Stopping Train PCA, or Scores and changepoints, keeps what was there before.

A PCA step stops at its reporter's next checkpoint once the person asks it to
(the GUI's Stop; ``moseq2_common.report.checkpoint``): at the next extraction
read, recording scored or changepoints set up or found, missing-data
iteration, and, while dask computes the components, at the progress bar's
next redraw. Each output is written whole or not at all, so the outputs from
before are kept, and the settings the run saved are put back as they were.
Scores and changepoints writes the scores first: stopped while it finds the
changepoints, it keeps the new scores and the changepoints from before, and
puts back only the settings the scores were not computed with.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

import moseq2_pca.util as util
from moseq2_common.errors import StepStopped
from moseq2_common.records import read_record
from moseq2_common.yaml import read_yaml
from pca_projects import pca_project
from reporting import CollectingReporter


class StopAt(CollectingReporter):
    """A reporter whose Stop is pressed as the step opens the bar ``label``."""

    def __init__(self, label: str):
        super().__init__()
        self.label = label

    def progress(self, label, total=None, *, unit=""):
        if label == self.label:
            self.request_stop()
        return super().progress(label, total, unit=unit)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    return pca_project(tmp_path / "project")


def _config(project) -> dict:
    return read_yaml(str(project.config_file))


def _made(path: Path) -> tuple:
    record = read_record(path)
    return record["step"], record["started"]


def _leftovers(project) -> list[str]:
    folder = Path(project.folder) / "_pca"
    return sorted(p.name for p in folder.iterdir() if "partial" in p.name) if folder.is_dir() else []


def test_stopping_training_keeps_the_pca_and_the_settings_from_before(project):
    from moseq2_pca.project import train_pca

    train_pca(project)
    components = Path(project.folder) / "_pca" / "pca.h5"
    made, config = _made(components), _config(project)
    reporter = StopAt("Reading the extractions")

    with pytest.raises(StepStopped):
        train_pca(project, settings={"rank": 5, "missing_data": True, "cores": 2}, replace_existing=True,
                  reporter=reporter)

    assert _made(components) == made
    assert _config(project) == config
    assert _leftovers(project) == []
    assert not any(line.startswith("Training interrupted.") for line in reporter.statuses)  # before dask started


def test_stopping_the_first_training_leaves_no_pca_and_takes_out_the_settings_it_added(project):
    from moseq2_common.yaml import write_config
    from moseq2_pca.project import train_pca

    config = _config(project)
    del config["pca"]["rank"]
    write_config(config, str(project.config_file))

    with pytest.raises(StepStopped):
        train_pca(project, settings={"rank": 5}, reporter=StopAt("Reading the extractions"))

    assert not (Path(project.folder) / "_pca" / "pca.h5").exists()
    assert _config(project) == config


def test_stopping_while_dask_computes_the_components_closes_dask_and_keeps_the_pca(project):
    from moseq2_pca.pca.util import TRAINING_BAR
    from moseq2_pca.project import train_pca

    train_pca(project)
    components = Path(project.folder) / "_pca" / "pca.h5"
    made, config = _made(components), _config(project)
    reporter = StopAt(TRAINING_BAR)

    with pytest.raises(StepStopped):
        train_pca(project, settings={"rank": 5}, replace_existing=True, reporter=reporter)

    assert _made(components) == made
    assert _config(project) == config
    assert [bar.closed for bar in reporter.bars if bar.label == TRAINING_BAR] == [True]
    assert any(line.startswith("Training interrupted. Closing Dask Client.") for line in reporter.statuses)


def test_the_progress_bar_ends_the_wait_once_stop_is_pressed():
    """dask's progress through a computation is the step's checkpoint while it waits: Stop pressed before the
    computation ends raises ``StepStopped`` out of the wait at the next redraw, with the bar closed."""
    import dask
    from dask.distributed import Client, LocalCluster

    from moseq2_pca.pca.util import TRAINING_BAR, _ReportedProgress

    with LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None) as cluster, \
            Client(cluster) as client:
        futures = client.compute([dask.delayed(time.sleep)(3)])
        reporter = StopAt(TRAINING_BAR)
        started = time.monotonic()
        with pytest.raises(StepStopped):
            _ReportedProgress(futures, TRAINING_BAR, reporter)
        assert time.monotonic() - started < 2.5
        assert [(bar.label, bar.closed) for bar in reporter.bars] == [(TRAINING_BAR, True)]
        client.cancel(futures)


def _scored(project):
    from moseq2_pca.project import scores_and_changepoints, train_pca

    train_pca(project)
    scores_and_changepoints(project)
    folder = Path(project.folder) / "_pca"
    return folder / "pca_scores.h5", folder / "changepoints.h5"


def test_stopping_the_scores_keeps_the_scores_changepoints_and_settings_from_before(project):
    from moseq2_pca.project import scores_and_changepoints

    scores, changepoints = _scored(project)
    made, config = (_made(scores), _made(changepoints)), _config(project)

    with pytest.raises(StepStopped):
        scores_and_changepoints(project, settings={"threshold": 0.8, "chunk_size": 100, "cores": 2},
                                replace_existing=True, reporter=StopAt("Loading Data"))

    assert (_made(scores), _made(changepoints)) == made
    assert _config(project) == config
    assert _leftovers(project) == []


def test_stopping_while_finding_changepoints_keeps_the_new_scores_and_the_changepoints_from_before(project):
    from moseq2_pca.project import scores_and_changepoints, status

    scores, changepoints = _scored(project)
    made_scores, made_changepoints = _made(scores), _made(changepoints)
    config = _config(project)

    with pytest.raises(StepStopped):
        scores_and_changepoints(project, settings={"threshold": 0.8, "chunk_size": 100, "cores": 2},
                                replace_existing=True, reporter=StopAt("Setting up calculation"))

    assert _made(scores) != made_scores
    assert _made(changepoints) == made_changepoints
    now = _config(project)
    # the scores were computed with chunk_size 100, so it stays; the changepoints' threshold and where it runs
    # go back
    assert now["pca"]["chunk_size"] == 100
    assert (now["pca"].get("threshold"), now["computing"]["scores-and-changepoints"]["cores"]) == \
        (config["pca"].get("threshold"), config["computing"]["scores-and-changepoints"]["cores"])
    assert _leftovers(project) == []
    assert status(project, "scores-and-changepoints").state == "current"
