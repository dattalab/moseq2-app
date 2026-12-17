"""Stopping Train PCA, or Scores and changepoints, keeps the outputs from before and the settings typed.

A PCA step stops at its reporter's next checkpoint once the person asks it to
(the GUI's Stop; ``moseq2_common.report.checkpoint``): at the next extraction
read, recording scored or changepoints set up or found, and, while dask
computes the components, at the progress bar's next redraw. Each output is written whole or not at all, so the outputs from
before are kept, and the settings the run saved stay in ``config.yaml`` as
typed, for the next run. Scores and changepoints writes the scores first:
stopped while it finds the changepoints, it keeps the new scores and the
changepoints from before.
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


def _typed(config: dict, pca: dict, computing: dict, step: str) -> dict:
    """``config``, ``config.yaml`` as read, with the ``pca`` settings ``pca`` and the step's ``computing`` settings
    ``computing`` saved over it, as a run typed with them saves them."""
    blocks = dict(config.get("computing") or {})
    return {**config, "pca": {**config["pca"], **pca},
            "computing": {**blocks, step: {**dict(blocks.get(step) or {}), **computing}}}


def _leftovers(project) -> list[str]:
    folder = Path(project.folder) / "_pca"
    return sorted(p.name for p in folder.iterdir() if "partial" in p.name) if folder.is_dir() else []


def test_stopping_training_keeps_the_pca_from_before_and_the_settings_typed(project):
    from moseq2_common.up_to_date import step_status
    from moseq2_pca.project import train_pca

    train_pca(project)
    components = Path(project.folder) / "_pca" / "pca.h5"
    made, config = _made(components), _config(project)
    reporter = StopAt("Reading the extractions")

    with pytest.raises(StepStopped):
        train_pca(project, settings={"rank": 5, "cores": 2}, replace_existing=True, reporter=reporter)

    assert _made(components) == made
    assert _config(project) == _typed(config, {"rank": 5}, {"cores": 2}, "train-pca")
    assert _leftovers(project) == []
    # the PCA from before was trained without the settings now saved
    assert step_status(project, "train-pca").text == (
        "Out of date: Train PCA's settings changed since the PCA was trained: Components to compute (`pca.rank`) "
        "25 → 5.")
    assert not any(line.startswith("Training interrupted.") for line in reporter.statuses)  # before dask started


def test_stopping_the_first_training_leaves_no_pca_and_keeps_the_settings_it_added(project):
    from moseq2_common.yaml import write_config
    from moseq2_pca.project import train_pca

    config = _config(project)
    del config["pca"]["rank"]
    write_config(config, str(project.config_file))

    with pytest.raises(StepStopped):
        train_pca(project, settings={"rank": 5}, reporter=StopAt("Reading the extractions"))

    assert not (Path(project.folder) / "_pca" / "pca.h5").exists()
    assert _config(project)["pca"] == {**config["pca"], "rank": 5}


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
    assert _config(project)["pca"] == {**config["pca"], "rank": 5}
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


def test_the_progress_bar_ends_the_wait_once_sigterm_has_reached_the_step(monkeypatch):
    """A cluster job's SIGTERM whose interrupt was lost (``moseq2_common.slurm.terminated``) ends the wait at the next
    redraw with ``KeyboardInterrupt``, as a checkpoint does, with the bar closed."""
    import dask
    from dask.distributed import Client, LocalCluster

    from moseq2_pca.pca import util as pca_util

    with LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None) as cluster, \
            Client(cluster) as client:
        futures = client.compute([dask.delayed(time.sleep)(3)])
        reporter = CollectingReporter()
        monkeypatch.setattr(pca_util, "terminated", lambda: True)
        started = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            pca_util._ReportedProgress(futures, pca_util.TRAINING_BAR, reporter)
        monkeypatch.undo()
        assert time.monotonic() - started < 2.5
        assert all(bar.closed for bar in reporter.bars)
        client.cancel(futures)


def _scored(project):
    from moseq2_pca.project import scores_and_changepoints, train_pca

    train_pca(project)
    scores_and_changepoints(project)
    folder = Path(project.folder) / "_pca"
    return folder / "pca_scores.h5", folder / "changepoints.h5"


def test_stopping_the_scores_keeps_the_scores_and_changepoints_from_before_and_the_settings_typed(project):
    from moseq2_pca.project import scores_and_changepoints

    scores, changepoints = _scored(project)
    made, config = (_made(scores), _made(changepoints)), _config(project)

    with pytest.raises(StepStopped):
        scores_and_changepoints(project, settings={"threshold": 0.8, "chunk_size": 100, "cores": 2},
                                replace_existing=True, reporter=StopAt("Loading Data"))

    assert (_made(scores), _made(changepoints)) == made
    assert _config(project) == _typed(config, {"threshold": 0.8, "chunk_size": 100}, {"cores": 2},
                                      "scores-and-changepoints")
    assert _leftovers(project) == []


def test_stopping_while_finding_changepoints_keeps_the_new_scores_and_the_changepoints_from_before(project):
    from moseq2_common.up_to_date import step_status
    from moseq2_pca.project import scores_and_changepoints

    scores, changepoints = _scored(project)
    made_scores, made_changepoints = _made(scores), _made(changepoints)
    config = _config(project)

    with pytest.raises(StepStopped):
        scores_and_changepoints(project, settings={"threshold": 0.8, "chunk_size": 100, "cores": 2},
                                replace_existing=True, reporter=StopAt("Setting up calculation"))

    assert _made(scores) != made_scores
    assert _made(changepoints) == made_changepoints
    assert _config(project) == _typed(config, {"threshold": 0.8, "chunk_size": 100}, {"cores": 2},
                                      "scores-and-changepoints")
    assert _leftovers(project) == []
    # the changepoints from before were found from the scores from before, with the threshold from before
    found = step_status(project, "scores-and-changepoints")
    assert (found.state, found.text) == (
        "stale", "Out of date: a run stopped after computing the scores, before finding the changepoints; Scores and "
                 "changepoints' settings changed since the changepoints were found: How big a change counts (`pca.threshold`) 0.5 → 0.8.")
