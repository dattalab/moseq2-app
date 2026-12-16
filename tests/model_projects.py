"""Small projects ready for Fit model, and scores files to fit, for the tests of fitting.

``model_project`` writes a project as Scores and changepoints leaves it: the
synthetic extractions of ``pca_projects.pca_project``, the PCA's components
(``_pca/pca.h5``, ``write_components``), a scores file
(``_pca/pca_scores.h5``) and a changepoints file (``_pca/changepoints.h5``),
all three named in ``moseq2-project.yaml``. Each recording's scores hold 200
frames of 10 components: one of six poses at a time, each held for 10 to 15
frames, with a little noise, so a fit finds a few syllables. Its changepoints
are the frames where the pose switches, in seconds at 30 frames per second, so
the median time between them is about 0.4 s. A fit run as ``moseq2 fit-model``
runs it goes on to the syllables' results (``moseq2_viz.syllable_results``),
which read the scalars, the arena and the components.

The project's ``model`` section holds ``FAST``: a few rounds and ten states.
Every fit in a test process has the same shapes, so after the first one
compiles (about half a minute) each takes a few seconds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import h5py
import numpy as np

from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_config, write_yaml
from pca_projects import SESSIONS, pca_project

#: The fit settings every test project holds: few rounds, ten states.
FAST = {"num_iter": 3, "max_states": 10}
#: The frames of each recording's scores, and the frame rate of its changepoints.
FRAMES = 200
FPS = 30.0


def _poses(uuid: str, frames: int = FRAMES, npcs: int = 10) -> tuple[np.ndarray, list[int]]:
    """``frames`` frames of ``npcs`` scores holding one of six poses at a time, and the frames where the pose
    switches."""
    rng = np.random.default_rng(sum(map(ord, uuid)))
    poses = rng.normal(scale=3, size=(6, npcs))
    held, switches = [], []
    while len(held) < frames:
        if held:
            switches.append(len(held))
        held += [int(rng.integers(len(poses)))] * int(rng.integers(10, 16))
    scores = poses[held[:frames]] + rng.normal(scale=0.2, size=(frames, npcs))
    return scores.astype("float32"), [s for s in switches if s < frames]


def write_components(path: Path, *, npcs: int = 10, pixels: int = 80 * 80) -> Path:
    """The PCA's components at ``path``, as Train PCA writes them (``components``, one row per PC over the
    extractions' 80 x 80 pixels), orthonormal; written with no record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(pixels, npcs)))
    with h5py.File(path, "w") as f:
        f["components"] = rows.T.astype("float32")
    return path


def write_scores(path: Path, uuids: Sequence[str], *, frames: int = FRAMES, npcs: int = 10) -> Path:
    """A scores file at ``path``, as Scores and changepoints writes one: ``scores/<uuid>`` and
    ``scores_idx/<uuid>`` for each of ``uuids``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for uuid in uuids:
            scores, _ = _poses(uuid, frames, npcs)
            f[f"scores/{uuid}"] = scores
            f[f"scores_idx/{uuid}"] = np.arange(frames, dtype="float32")
    return path


def write_changepoints(path: Path, uuids: Sequence[str], *, fps: float = FPS, frames: int = FRAMES) -> Path:
    """A changepoints file at ``path``: each recording's pose switches, in seconds, at ``fps`` (``cps/<uuid>``,
    its ``fps`` attribute, and ``metadata/fps``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for uuid in uuids:
            _, switches = _poses(uuid, frames)
            f[f"cps/{uuid}"] = np.asarray(switches, dtype="float64") / fps
            f[f"cps/{uuid}"].attrs["fps"] = np.float32(fps)
        f["metadata/fps"] = np.float32(fps)
    return path


def changepoints_median(uuids: Sequence[str], *, fps: float = FPS) -> float:
    """The median time between the changepoints ``write_changepoints`` writes for ``uuids``, in seconds."""
    durations = np.concatenate([np.diff(np.asarray(_poses(uuid)[1]) / fps) for uuid in uuids])
    return float(np.median(durations))


def set_section(project: Project, section: str, values: Mapping) -> None:
    """``values`` written into ``config.yaml``'s ``section``, as a person edits the file."""
    data = read_yaml(str(project.config_file))
    data[section] = {**dict(data.get(section) or {}), **values}
    write_config(data, str(project.config_file))


def set_groups(project: Project, groups: Mapping[str, str]) -> None:
    """``config.yaml``'s ``groups`` set to ``groups``, by session key."""
    data = read_yaml(str(project.config_file))
    data["groups"] = dict(groups)
    write_config(data, str(project.config_file))


def model_project(folder: Path, sessions: Sequence[tuple] = SESSIONS, *, exclude: Sequence[str] = (),
                  groups: Mapping[str, str] | None = None, scores: bool = True, changepoints: bool = True) -> Project:
    """A project in ``folder`` as Scores and changepoints leaves it (module docstring); without ``scores`` or
    ``changepoints`` the project has not got that far, and without ``scores`` it has no PCA either.

    Its components and scores were written with no record, so Fit model counts Train PCA and Scores and
    changepoints as out of date (``moseq2_common.up_to_date``) and asks whether to go ahead with them; a test that
    fits answers yes (``even_if_out_of_date``, ``--even-if-out-of-date``)."""
    project = pca_project(folder, sessions, exclude=exclude)
    set_section(project, "model", FAST)
    if groups:
        set_groups(project, groups)
    uuids = [uuid for _, _, uuid, _ in sessions]
    pca = {}
    if scores:
        write_components(Path(folder) / "_pca" / "pca.h5")
        pca["components"] = "_pca/pca.h5"
        write_scores(Path(folder) / "_pca" / "pca_scores.h5", uuids)
        pca["scores"] = "_pca/pca_scores.h5"
    if changepoints:
        write_changepoints(Path(folder) / "_pca" / "changepoints.h5", uuids)
        pca["changepoints"] = "_pca/changepoints.h5"
    bookkeeping = read_yaml(str(project.bookkeeping_file))
    bookkeeping["pca"] = pca
    write_yaml(bookkeeping, str(project.bookkeeping_file))
    return project


def keys(sessions: Sequence[tuple] = SESSIONS) -> list[str]:
    """The session keys of ``sessions``."""
    return [key for key, *_ in sessions]
