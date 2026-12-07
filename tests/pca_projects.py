"""Small projects of synthetic extractions, for the tests of Train PCA and Scores and changepoints.

``pca_project`` writes a project folder as extraction leaves it: a
``config.yaml`` at its defaults (``moseq2_extract.steps.generate_config``), one
synthetic ``results.h5`` per session in ``aggregate_results/``, and a
``moseq2-project.yaml`` listing them. Each extraction holds 200 frames of
80 x 80 pixels with timestamps at 30 frames per second: a few poses, each held
for a third to half a second before the next, with a little noise, so dask has
something to train on and changepoints are found where the pose switches. Both
PCA steps' ``computing`` blocks are given one core, so a local run starts one
dask worker.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np

from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_config, write_yaml

#: (session key, folder in aggregate_results/, uuid, start time), in the order they were recorded.
SESSIONS = (
    ("xerus/depth.avi", "xerus", "uuid-xerus", "2020-01-01T10:00:00.000000-05:00"),
    ("yak/depth.avi", "yak", "uuid-yak", "2020-01-02T10:00:00.000000-05:00"),
    ("zebra/depth.avi", "zebra", "uuid-zebra", "2020-01-03T10:00:00.000000-05:00"),
)

#: The two PCA steps, as their ``computing`` blocks are keyed.
STEPS = ("train-pca", "scores-and-changepoints")


def write_extraction(path: Path, uuid: str, name: str, start: str, frames: int = 200) -> Path:
    """A synthetic extraction at ``path``: ``frames`` frames of 80 x 80 pixels, timestamps, fps and uuid. The
    frames hold one of six poses at a time, each for 10 to 15 frames, with noise."""
    rng = np.random.default_rng(sum(map(ord, uuid)))
    poses = rng.integers(0, 60, (6, 80, 80))
    held = []
    while len(held) < frames:
        held += [int(rng.integers(len(poses)))] * int(rng.integers(10, 16))
    data = poses[held[:frames]] + rng.integers(0, 4, (frames, 80, 80))
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f["frames"] = data.astype("uint8")
        f["timestamps"] = np.arange(frames) * 1000 / 30
        f["metadata/fps"] = 30.0
        f["metadata/uuid"] = uuid
        f["metadata/acquisition/SessionName"] = name
        f["metadata/acquisition/StartTime"] = start
    return path


def set_computing(project: Project, step: str, **values) -> None:
    """``values`` written into ``config.yaml``'s ``computing.<step>`` block, as a person edits the file."""
    data = read_yaml(str(project.config_file))
    computing = dict(data.get("computing") or {})
    computing[step] = {**dict(computing.get(step) or {}), **values}
    data["computing"] = computing
    write_config(data, str(project.config_file))


def set_exclude(project: Project, keys: Sequence[str]) -> None:
    """``config.yaml``'s ``exclude`` set to ``keys``."""
    data = read_yaml(str(project.config_file))
    data["exclude"] = list(keys)
    write_config(data, str(project.config_file))


def pca_project(folder: Path, sessions: Sequence[tuple] = SESSIONS, *, exclude: Sequence[str] = ()) -> Project:
    """A project in ``folder`` holding the extractions of ``sessions`` and nothing PCA wrote."""
    from moseq2_extract.steps import generate_config

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    generate_config(str(folder / "config.yaml"), "kinect", overwrite=True)
    project = Project.at(folder)
    for step in STEPS:
        set_computing(project, step, cores=1)
    if exclude:
        set_exclude(project, exclude)
    for key, where, uuid, start in sessions:
        write_extraction(folder / "aggregate_results" / where / "results.h5", uuid, where, start)
    write_yaml({"sessions": {key: {"recording": key, "folder": f"aggregate_results/{where}", "uuid": uuid}
                             for key, where, uuid, _ in sessions},
                "pca": {}, "models": {"fitted": [], "current": None, "analysis": {}}, "applied_models": []},
               str(folder / "moseq2-project.yaml"))
    return project


def extraction_files(project: Project, sessions: Sequence[tuple] = SESSIONS) -> list[str]:
    """The ``results.h5`` of each of ``sessions`` in ``project``, in their order."""
    return [str(Path(project.folder) / "aggregate_results" / where / "results.h5") for _, where, *_ in sessions]
