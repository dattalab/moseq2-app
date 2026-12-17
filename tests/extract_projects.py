"""Small projects for the extraction tests: a few of the fixture recordings, cut short.

``small_project`` copies the named recordings of the raw-sessions fixture into a
new project folder and writes its ``config.yaml`` as
``moseq2_extract.steps.generate_config`` does. ``num_frames`` keeps each
extraction to a few seconds.
``dat_recording`` writes a short Kinect v2 ``.dat`` recording from a fixture
``.avi``, with its timestamps and metadata. ``walking_recording`` writes a
synthetic recording of an animal walking a circle in an arena
(``tests/depth/depth_scenes.py``), in any of the file kinds extraction reads.
``mouse_probe`` is a mouse's startup probe, and ``cache_probe`` caches one for a
recording of a project, so the project's extraction measures nothing;
``cache_probes`` caches one for every recording the project includes.
``stand_in_cable_model`` puts a small file in the cable model's place, so a cabled
cluster run, which fetches the model before it submits, reaches no network.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

from moseq2_common.project import Project
from moseq2_common.yaml import read_yaml, write_config

def small_project(folder: Path, raw_sessions: Path, recordings=("saline_example_0",), *, num_frames: int | None = 60,
                  extract: dict | None = None) -> Project:
    """A project in ``folder`` holding ``recordings`` from the fixture, with its ``config.yaml``."""
    from moseq2_extract.steps import generate_config

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in recordings:
        shutil.copytree(Path(raw_sessions) / name, folder / name)
    project = Project.at(folder)
    generate_config(str(project.config_file), overwrite=True)
    settings = {"num_frames": num_frames, **(extract or {})}
    data = read_yaml(str(project.config_file))
    data["extract"].update(settings)
    write_config(data, str(project.config_file))
    return project


def dat_recording(folder: Path, raw_sessions: Path, n_frames: int = 100, source: str = "saline_example_0") -> Path:
    """``folder/depth.dat``: the first ``n_frames`` of a fixture recording, with its timestamps and metadata."""
    from moseq2_extract.io.video import get_movie_info, load_movie_data

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    original = Path(raw_sessions) / source
    avi = str(original / "depth.avi")
    finfo = get_movie_info(avi)
    frames = load_movie_data(avi, range(n_frames), frame_size=finfo["dims"], finfo=finfo)
    frames.astype("<u2").tofile(folder / "depth.dat")
    lines = (original / "depth_ts.txt").read_text().splitlines(keepends=True)[:n_frames]
    (folder / "depth_ts.txt").write_text("".join(lines))
    shutil.copy(original / "metadata.json", folder / "metadata.json")
    return folder / "depth.dat"


def mouse_probe(**changes):
    """A mouse's startup probe: ``tests/depth/cable_scenes.probe``'s, ``changes`` over it."""
    from dataclasses import replace

    sys.path.insert(0, str(Path(__file__).parent / "depth"))
    from cable_scenes import probe

    return replace(probe(), **changes)


def cache_probe(project: Project, key: str, **changes) -> Path:
    """Cache a mouse's startup probe for ``key`` in ``project``, as a run measuring it would
    (``moseq2_extract.project.probe_file``): ``mouse_probe(**changes)``. Returns the cached file."""
    from moseq2_extract.depth.probe import write_probe
    from moseq2_extract.project import probe_file

    path = probe_file(project, Path(project.folder) / key)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_probe(mouse_probe(**changes), path)
    return path


def cache_probes(project: Project, **changes) -> list[Path]:
    """Cache a mouse's startup probe (``cache_probe``) for every recording ``project`` includes
    (``moseq2_extract.project.included_recordings``, as its ``config.yaml`` says). Returns the cached files."""
    from moseq2_extract.project import included_recordings

    return [cache_probe(project, key, **changes) for key, _ in included_recordings(project)]


def recorded_extraction(project: Project, key: str, *, record: bool = True, options: dict | None = None,
                        listed: bool = True) -> Path:
    """Write ``key``'s session folder as an extraction would leave it, without extracting: a ``results.h5``
    holding a uuid and, with ``record``, the record of a run with the options the project resolves now
    (``options`` over them, which may also set what the run settled: ``models``, ``pixel_size_mm``,
    ``crop_size_px``), the networks the track runs on, the project's crop when its probes decide one, and the
    recording as its input. With ``listed`` the session is listed in ``moseq2-project.yaml``. Returns the
    ``results.h5``."""
    from dataclasses import fields, replace

    import h5py

    from moseq2_common.bookkeeping import Session, relative_path, update
    from moseq2_common.project import settings_files
    from moseq2_common.records import record_text, start_record
    from moseq2_extract.depth.models import model_fingerprints
    from moseq2_extract.options import ExtractOptions
    from moseq2_extract.project import _extract_options, project_crop
    from moseq2_extract.recordings import session_outputs

    recording = Path(project.folder) / key
    outputs = session_outputs(project, key)
    outputs.folder.mkdir(parents=True, exist_ok=True)
    uuid = f"uuid-of-{key}"
    with h5py.File(outputs.h5, "w") as f:
        f.create_dataset("metadata/uuid", data=uuid)
        if record:
            declared = {field.name for field in fields(ExtractOptions)}
            options = dict(options or {})
            opts = replace(_extract_options(project), **{k: v for k, v in options.items() if k in declared})
            run = start_record("extract", opts, settings_files(project), project=project)
            run.add_inputs([{"path": str(recording)}])
            settled = {"models": model_fingerprints(opts.tethered)}
            crop = project_crop(project)
            if crop is not None:
                settled.update(pixel_size_mm=crop.pixel_size_mm, crop_size_px=crop.crop_size_px)
            settled.update({k: v for k, v in options.items() if k not in declared})
            run.ran_with(settled)
            f.attrs["provenance"] = record_text(run.finish({}))
    if listed:
        update(project, lambda b: b.sessions.__setitem__(key, Session(
            key=key, recording=key, folder=relative_path(project, outputs.folder), uuid=uuid)))
    return outputs.h5


#: The circle ``walking_recording``'s animal walks: its radius in pixels and the frames a turn takes.
WALK_RADIUS, WALK_PERIOD = 45.0, 90


def walking_frames(n_frames: int = 60, seed: int = 0):
    """``(frames, positions)``: ``n_frames`` uint16 depth frames of ``depth_scenes.Scene`` with an animal walking a
    circle round the arena's centre, facing along its path, and its centre in pixels in each."""
    sys.path.insert(0, str(Path(__file__).parent / "depth"))
    from depth_scenes import CX, CY, Animal, Scene

    scene = Scene()
    frames, positions = [], []
    for k in range(n_frames):
        a = 2 * np.pi * k / WALK_PERIOD
        x, y = CX + WALK_RADIUS * np.cos(a), CY + WALK_RADIUS * np.sin(a)
        frames.append(scene.frame([Animal(x, y, angle=a + np.pi / 2)], rng=np.random.default_rng(seed + k)))
        positions.append((x, y))
    return np.stack(frames), np.array(positions)


def walking_recording(folder: Path, kind: str = "avi", n_frames: int = 60, *, timestamps: bool | None = None,
                      raw: bool = False) -> Path:
    """``folder/depth.<kind>`` (``dat``, ``avi``, ``mkv`` or ``tar.gz``): ``walking_frames``, with a
    ``depth_ts.txt`` beside it when ``timestamps`` (by default for a ``.dat`` or ``.avi``; a ``.tar.gz`` holds its
    own inside, and an ``.mkv`` carries its own frame times) and a ``metadata.json``. An ``.mkv``'s calibration is
    the scene's own lens (``depth_scenes.FX``, ``CX``, ``CY``) as the Azure Kinect's NFOV unbinned mode states it,
    so its heights and sizes come out as the other kinds', and with ``raw`` its depth is stored as the raw
    samples an Azure Kinect stores (``depth_scenes.write_mkv``). Returns the recording."""
    import json

    sys.path.insert(0, str(Path(__file__).parent / "depth"))
    from depth_scenes import (CX, CY, FX, azure_calibration, timestamps_text, write_avi, write_dat, write_mkv,
                              write_tar)

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frames, _ = walking_frames(n_frames)
    path = folder / f"depth.{kind}"
    if kind == "dat":
        write_dat(path, frames)
    elif kind == "avi":
        write_avi(path, frames)
    elif kind == "mkv":
        # normalized by the 1024-pixel sensor, on which the NFOV image starts 192 pixels across and 180 down
        lens = azure_calibration(fx_n=FX / 1024, fy_n=FX / 1024, cx_n=(CX + 192) / 1024, cy_n=(CY + 180) / 1024)
        write_mkv(path, frames, calibration=lens, raw=raw)
    elif kind == "tar.gz":
        write_tar(path, frames)
    else:
        raise ValueError(kind)
    if timestamps if timestamps is not None else kind in ("dat", "avi"):
        (folder / "depth_ts.txt").write_text(timestamps_text(n_frames))
    if not (folder / "metadata.json").exists():
        (folder / "metadata.json").write_text(json.dumps({"SessionName": folder.name, "SubjectName": "mouse"}))
    return path


def stand_in_cable_model(monkeypatch, folder: Path, *, cached: bool = True) -> tuple[Path, bytes]:
    """Stand a small file in for the cable model, in a model cache of its own in ``folder``, with the model list
    given the file's SHA-256 and size. With ``cached`` the file is in the cache already, as after a download;
    without, the cache is empty. A download fails the test unless the test replaces
    ``moseq2_extract.depth.models._download``. Returns where the model is cached, and the file's bytes."""
    import hashlib
    from dataclasses import replace

    import pytest

    from moseq2_extract.depth import models

    cache = Path(folder) / "model-cache"
    cache.mkdir(parents=True, exist_ok=True)
    data = b"a stand-in for the cable network " * 32
    entry = replace(models.MODELS["cable_refiner"], sha256=hashlib.sha256(data).hexdigest(), size=len(data))
    monkeypatch.setitem(models.MODELS, "cable_refiner", entry)
    monkeypatch.setattr(models, "cache_dir", lambda: cache)
    monkeypatch.setattr(models, "_download", lambda *args: pytest.fail("reached the network"))
    if cached:
        (cache / entry.filename).write_bytes(data)
    return cache / entry.filename, data
