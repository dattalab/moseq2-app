"""Small projects of synthetic extractions, for the tests of Train PCA and Scores and changepoints.

``pca_project`` writes a project folder as extraction leaves it: a
``config.yaml`` at its defaults (``moseq2_extract.steps.generate_config``), one
synthetic ``results.h5`` per session in ``aggregate_results/``, each with the
record of an extraction run with the settings the project resolves for it now
(``record_extraction``), so Extract reads up to date, and a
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


def record_extraction(project: Project, key: str, h5: Path) -> Path:
    """Give the extraction ``h5`` of session ``key`` the record of an extraction run with the settings ``project``
    resolves for the recording now (their defaults before it has a ``config.yaml``) and its head/tail detection,
    as Extract writes it, so the judgement of whether it is up to date (``moseq2_common.up_to_date``) finds it so.
    Returns ``h5``."""
    from dataclasses import replace

    from moseq2_common.project import settings_files
    from moseq2_common.records import record_text, start_record
    from moseq2_extract.project import head_tail_detection
    from moseq2_extract.session_config import extract_settings, read_entries, recording_entry, recording_options

    recording = Path(project.folder) / key
    detection = head_tail_detection(project)
    config = extract_settings(project.config_file) if Path(project.config_file).is_file() else {}
    opts = recording_options(config, recording_entry(project, recording, read_entries(project), quiet=True))
    run = start_record("extract", replace(opts, flip_classifier=str(detection.path)), settings_files(project),
                       project=project)
    run.add_inputs([{"path": str(recording)}])
    with h5py.File(h5, "a") as f:
        f.attrs["provenance"] = record_text(run.finish({"files": [str(h5)]}))
    return h5


def record_extractions(project: Project) -> None:
    """Give each extraction ``project``'s ``moseq2-project.yaml`` lists its record (``record_extraction``), for a
    project whose ``results.h5`` files were written without one: an extraction with no record was not made by the
    project's steps, so Extract reads out of date and every step after it asks before it runs."""
    from moseq2_common.bookkeeping import load, session_h5

    for key, session in load(project).sessions.items():
        h5 = session_h5(project, session)
        if h5.is_file():
            record_extraction(project, key, h5)


def pca_project(folder: Path, sessions: Sequence[tuple] = SESSIONS, *, exclude: Sequence[str] = (),
                recorded: bool = True) -> Project:
    """A project in ``folder`` holding the extractions of ``sessions`` and nothing PCA wrote; with ``recorded``,
    each extraction carries its record (``record_extraction``)."""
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
    if recorded:
        for key, where, *_ in sessions:
            record_extraction(project, key, folder / "aggregate_results" / where / "results.h5")
    return project


def extraction_files(project: Project, sessions: Sequence[tuple] = SESSIONS) -> list[str]:
    """The ``results.h5`` of each of ``sessions`` in ``project``, in their order."""
    return [str(Path(project.folder) / "aggregate_results" / where / "results.h5") for _, where, *_ in sessions]
