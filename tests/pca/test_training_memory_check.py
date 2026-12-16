"""Train PCA says before it starts when the training data will not fit in its workers.

``train_on_subset`` defaults to 1, so a large project trains on every frame:
178 sessions of about 36,000 frames at 80 x 80 is about 160 GB as float32,
and the run died hours in (moseq2-app#193). How big the training data is,
and how much memory the dask workers will have, are both known before any
work starts.

Training holds every training frame, cleaned and as float32, in the workers'
memory at once: the mean over all frames has to finish before any frame can
be centred. What does not fit, dask spills to disk at ``dask_cache_path``,
which is slower but finishes, so the check warns, however far over, with the
estimate and what to change, in numbers. It stops only when the disk under
``dask_cache_path`` has less free space than would be spilled, since then the
run would fail partway. A step about to be submitted as a cluster job is
checked against the job's memory, 80% of which its workers share.

Each test trains on three small sessions (600 frames of 80 x 80, 15.36 MB as
float32) with the workers' memory faked, and stops the run where dask would
start; the memory suggested for a cluster job is checked on a project large
enough to need more than its 2 GB floor.
"""

from __future__ import annotations

import re
import shutil

import h5py
import numpy as np
import pytest

import moseq2_pca.helpers.wrappers as wrappers
import moseq2_pca.util as util
from moseq2_pca.options import TrainPCAComputing, TrainPCAOptions, dask_settings
from moseq2_pca.util import write_yaml
from pca_projects import record_extractions
from slurm_fakes import fake_slurm  # noqa: F401 -- the fixture

FRAMES = 200
SESSIONS = 3
ESTIMATE = SESSIONS * FRAMES * 80 * 80 * 4


class ReachedDask(Exception):
    """Raised in place of starting dask: the run got past every check."""


@pytest.fixture
def sessions(tmp_path):
    for i in range(SESSIONS):
        folder = tmp_path / "input" / f"session-{i}"
        folder.mkdir(parents=True)
        with h5py.File(folder / "results.h5", "w") as f:
            f["frames"] = np.zeros((FRAMES, 80, 80), dtype="uint8")
            f["timestamps"] = np.arange(FRAMES) * 33.3
        with h5py.File(folder / "results.h5", "a") as f:
            f["metadata/uuid"] = f"uuid-{i}"
    return tmp_path / "input"


@pytest.fixture
def workers_have(monkeypatch):
    """Fake the memory the local workers are given, and stop where dask would start. The step runs outside a
    SLURM job, whatever session runs the tests."""
    for name in ("SLURM_JOB_ID", "SLURM_JOBID"):
        monkeypatch.delenv(name, raising=False)

    def fake(memory):
        monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (memory, 4))

    def stop(*args, **kwargs):
        raise ReachedDask

    monkeypatch.setattr(wrappers, "initialize_dask", stop)
    return fake


def config(tmp_path, **extra):
    """What Train PCA hands its wrapper at its defaults, on this computer with one dask worker."""
    defaults = {**TrainPCAOptions().as_dict(), **dask_settings(TrainPCAComputing(cores=1))}
    return {**defaults, "overwrite_pca_train": True, "dask_cache_path": str(tmp_path / "cache"), **extra}


def train(sessions, tmp_path, cfg):
    return wrappers.train_pca_wrapper(str(sessions), cfg, str(tmp_path / "_pca"), "pca")


def memory_warnings(recwarn):
    return [w for w in recwarn if "the dask workers have" in str(w.message)]


def suggested_subset(message):
    return float(re.search(r"train_on_subset to ([0-9.]+)", message).group(1))


def warned(sessions, tmp_path, cfg):
    """Train, expecting a memory warning and the run to go on to dask; the warning's text."""
    with pytest.warns(Warning) as record, pytest.raises(ReachedDask):
        train(sessions, tmp_path, cfg)
    messages = [str(w.message) for w in record if "the dask workers have" in str(w.message)]
    assert messages
    return "\n".join(messages)


def suggested_memory(message):
    """The memory per cluster job the warning suggests, run here (as a cluster job) or in a job (raised)."""
    match = re.search(r"(?:set cluster_type slurm, memory|set memory to) (\d+GB)", message)
    return match.group(1)


def extractions(sessions):
    return sorted(str(path / "results.h5") for path in sessions.iterdir())


def test_training_that_fits_says_nothing(tmp_path, sessions, workers_have, recwarn):
    workers_have(ESTIMATE * 2)
    with pytest.raises(ReachedDask):
        train(sessions, tmp_path, config(tmp_path))
    assert not memory_warnings(recwarn)


def test_a_little_over_warns_and_goes_on(tmp_path, sessions, workers_have):
    """At 1.5 times what the workers have, dask spills to disk: slower, but it finishes."""
    workers_have(ESTIMATE / 1.5)
    with pytest.warns(Warning) as record, pytest.raises(ReachedDask):
        train(sessions, tmp_path, config(tmp_path))
    message = "\n".join(str(w.message) for w in record)
    assert "15.36 MB" in message
    assert "10.24 MB" in message
    assert "600 frames" in message
    assert str(tmp_path / "cache") in message
    assert suggested_subset(message) < 1
    assert "run it as a SLURM cluster job: set cluster_type slurm, memory 2GB and partition" in message
    assert suggested_memory(message) == "2GB"


def test_far_over_with_disk_room_only_warns(tmp_path, sessions, workers_have):
    """At 50 times what the workers have, with room on disk for the spill, the run goes on."""
    workers_have(ESTIMATE / 50)
    message = warned(sessions, tmp_path, config(tmp_path))
    assert "15.36 MB" in message and "307.20 kB" in message
    assert "50.0 times" in message
    assert suggested_subset(message) < 1


def test_the_suggested_subset_fits(tmp_path, sessions, workers_have, recwarn):
    workers_have(ESTIMATE / 5)
    subset = suggested_subset(warned(sessions, tmp_path, config(tmp_path)))
    with pytest.raises(ReachedDask):
        train(sessions, tmp_path, config(tmp_path, train_on_subset=subset))
    assert not memory_warnings(recwarn)


def test_a_cluster_job_with_the_suggested_memory_fits(tmp_path, sessions, workers_have, recwarn):
    workers_have(ESTIMATE / 5)
    memory = suggested_memory(warned(sessions, tmp_path, config(tmp_path)))
    util.check_training_memory(extractions(sessions), config(tmp_path), job_memory=memory)
    assert not memory_warnings(recwarn)


def test_no_disk_room_to_spill_to_stops(tmp_path, sessions, workers_have, monkeypatch):
    """At 1.5 times, dask would spill 5.12 MB; with 1 MB free on the cache's disk the run would fail."""
    workers_have(ESTIMATE / 1.5)
    real = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda path: real(path)._replace(free=1_000_000))
    with pytest.raises(RuntimeError) as e:
        train(sessions, tmp_path, config(tmp_path))
    message = str(e.value)
    assert "5.12 MB" in message and "1.00 MB free" in message
    assert str(tmp_path / "cache") in message
    assert suggested_subset(message) < 1
    assert not (tmp_path / "_pca" / "pca.yaml").exists()


def test_far_over_without_disk_room_stops(tmp_path, sessions, workers_have, monkeypatch):
    """At 5 times, dask would spill 12.29 MB; with 10 MB free the run would fail."""
    workers_have(ESTIMATE / 5)
    real = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda path: real(path)._replace(free=10_000_000))
    with pytest.raises(RuntimeError) as e:
        train(sessions, tmp_path, config(tmp_path))
    assert "12.29 MB" in str(e.value) and "10.00 MB free" in str(e.value)


def test_a_cluster_jobs_workers_have_80_percent_of_its_memory(tmp_path, sessions, workers_have):
    """Checked before the step is submitted as a cluster job, the workers have 80% of the memory the job asks for,
    whatever this process may use, and the warning says to raise the job's memory."""
    workers_have(ESTIMATE * 100)
    with pytest.warns(Warning) as record:
        util.check_training_memory(extractions(sessions), config(tmp_path), job_memory="10MB")
    message = "\n".join(str(w.message) for w in record if "the dask workers have" in str(w.message))
    assert "needs about 15.36 MB of memory, and the dask workers have 8.39 MB (80% of the 10MB the cluster job " \
           "asks for): 1.8 times what they have." in message
    assert "Give the workers more memory: set memory to 2GB." in message


def test_the_estimate_counts_the_subset(tmp_path, sessions, workers_have, recwarn):
    """train_on_subset 0.1 trains on 60 frames, 1.536 MB, which fits in 2 MB."""
    workers_have(2e6)
    with pytest.raises(ReachedDask):
        train(sessions, tmp_path, config(tmp_path, train_on_subset=0.1))
    assert not memory_warnings(recwarn)


def test_the_project_step_gets_the_same_check(tmp_path, sessions, workers_have):
    """Train PCA in a project (``moseq2 train-pca`` and the notebook's step call it) reads its config.yaml."""
    from moseq2_common.project import Project
    from moseq2_pca.project import train_pca

    workers_have(ESTIMATE / 5)
    config_file = tmp_path / "config.yaml"
    write_yaml({"pca": {"dask_cache_path": str(tmp_path / "cache")},
                "computing": {"train-pca": {"cores": 1}}}, str(config_file))
    from configs import write_bookkeeping

    write_bookkeeping(tmp_path, sorted(path.relative_to(tmp_path) for path in sessions.iterdir()))
    record_extractions(Project.at(tmp_path))
    with pytest.warns(Warning) as record, pytest.raises(ReachedDask):
        train_pca(Project.at(tmp_path))
    message = "\n".join(str(w.message) for w in record if "the dask workers have" in str(w.message))
    assert "15.36 MB" in message
    assert suggested_subset(message) < 1
    assert "In the notebook's Train PCA step these are Frames to train on" in message
    assert "on the command line, `moseq2 train-pca` with --train-on-subset" in message


def test_a_large_project_is_suggested_the_memory_its_training_data_needs(tmp_path, workers_have, monkeypatch,
                                                                          recwarn):
    """200,000 frames of 80 x 80 are 5.12 GB as float32. A job's workers get 80% of its memory and the suggestion
    aims at 90% of theirs, so the job needs 5.12 GB / 0.72 = 7.11 GB, 6.62 GB as SLURM counts (binary), rounded up
    to 7GB; 6GB would leave the workers more than 90% full. The frames are declared and never written, so the files
    are small: only the frames' count and size are read."""
    for i in range(2):
        folder = tmp_path / "input" / f"session-{i}"
        folder.mkdir(parents=True)
        with h5py.File(folder / "results.h5", "w") as f:
            f.create_dataset("frames", shape=(100_000, 80, 80), dtype="uint8")
    real = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage", lambda path: real(path)._replace(free=10 ** 12))
    workers_have(ESTIMATE)
    h5s = extractions(tmp_path / "input")

    with pytest.warns(Warning) as record:
        util.check_training_memory(h5s, config(tmp_path))
    message = "\n".join(str(w.message) for w in record if "the dask workers have" in str(w.message))
    assert "200,000 frames of 80 x 80 pixels from 2 sessions" in message and "5.12 GB" in message, message
    assert suggested_memory(message) == "7GB"
    recwarn.clear()

    util.check_training_memory(h5s, config(tmp_path), job_memory="7GB")
    assert not memory_warnings(recwarn)


def test_the_project_step_checks_a_cluster_job_against_the_jobs_memory(tmp_path, sessions, workers_have,
                                                                       fake_slurm):
    """Train PCA in a project, set to run as a cluster job, checks the training data against 80% of the memory its
    computing block gives the job, not this process's, before it submits the job."""
    from configs import write_bookkeeping
    from moseq2_common.project import Project
    from moseq2_pca.project import train_pca

    fake_slurm.hold()
    workers_have(ESTIMATE * 100)
    write_yaml({"pca": {"dask_cache_path": str(tmp_path / "cache")},
                "computing": {"train-pca": {"cluster_type": "slurm", "memory": "10MB", "cores": 1}}},
               str(tmp_path / "config.yaml"))
    write_bookkeeping(tmp_path, sorted(path.relative_to(tmp_path) for path in sessions.iterdir()))
    record_extractions(Project.at(tmp_path))

    with pytest.warns(Warning) as record:
        train_pca(Project.at(tmp_path))

    message = "\n".join(str(w.message) for w in record if "the dask workers have" in str(w.message))
    assert "the dask workers have 8.39 MB (80% of the 10MB the cluster job asks for)" in message, message
    assert "Give the workers more memory: set memory to 2GB." in message
    assert len(fake_slurm.calls("sbatch")) == 1
