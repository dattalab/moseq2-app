"""Extraction's project layer gives each step its project's folders, settings files, probes, crop and record.

``moseq2_extract.project`` resolves where a recording's outputs go in the
project (its session's folder in ``aggregate_results/``) and the uuid
``moseq2-project.yaml`` gave the session, starts the run's record with the
project (so its inputs are described relative to the project folder and include
``config.yaml``), and hands both to the file layer with the recording's cached
startup probe and the project's output crop. The Extract step (``extract``) is
the project's alone: it measures each included recording's probe the first
time (cached under ``.moseq2/probes``), decides the project's crop from all of
them before extracting any, and lists every recording it plans as a session in
``moseq2-project.yaml``, keeping the uuid an extraction already holds. Writing a
config file stops on a 1.5.0 project.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from extract_projects import cache_probe
from fixtures import fetch_raw_sessions

from moseq2_app.cli import cli
from moseq2_common.bookkeeping import Session, load
from moseq2_common.options import read_settings
from moseq2_common.project import OldProjectError, Project
from moseq2_common.records import read_record
from moseq2_common.yaml import write_yaml
from moseq2_extract import project as project_steps
from moseq2_extract.options import EXTRACT_STAGE, ExtractOptions
from moseq2_extract.recordings import session_outputs
from reporting import CollectingReporter

SESSION = "saline_example_0"
KEY = f"{SESSION}/depth.avi"
#: The uuid ``moseq2-project.yaml`` lists the session under.
LISTED_UUID = "5e55105-listed"


def call_extract(project, recording, opts, output_dir=None):
    """One recording's extraction in ``project``, through the project layer (``extract_recording``)."""
    return project_steps.extract_recording(project, recording, opts, output_dir=output_dir)


def call_generate_config(output_file):
    """``generate_config`` writing a project's config file, through the project layer."""
    return project_steps.generate_config(output_file, overwrite=True)


def copy_session(folder: Path, name: str = SESSION, source: str = SESSION) -> Path:
    """A copy of the fixture recording ``source`` in ``folder``/``name``; its ``depth.avi``."""
    session = folder / name
    session.mkdir(parents=True)
    for file in ("depth.avi", "depth_ts.txt", "metadata.json"):
        shutil.copy(Path(fetch_raw_sessions()) / source / file, session / file)
    return session / "depth.avi"


@pytest.fixture
def project(tmp_path):
    """A project holding one fixture recording, a config.yaml, and a moseq2-project.yaml listing nothing
    yet."""
    folder = tmp_path / "proj"
    copy_session(folder)
    project_steps.generate_config(str(folder / "config.yaml"), overwrite=True)
    write_yaml({"sessions": {}, "pca": {}, "models": {"fitted": [], "current": None, "analysis": {}},
                "applied_models": []}, str(folder / "moseq2-project.yaml"))
    return Project.at(folder)


def resolved(project):
    """The extraction options ``project`` resolves."""
    return ExtractOptions.resolve(config=read_settings(project.config_file, ExtractOptions,
                                                       stage_classes=EXTRACT_STAGE))


def list_session(project, key=KEY, uuid=LISTED_UUID):
    """List ``key`` in ``project``'s moseq2-project.yaml with ``uuid``, in its default folder."""
    write_yaml({"sessions": {key: {"recording": key, "folder": f"aggregate_results/{key.split('/')[0]}",
                                   "uuid": uuid}},
                "pca": {}, "models": {"fitted": [], "current": None, "analysis": {}}, "applied_models": []},
               str(project.bookkeeping_file))


def h5_uuid(h5_file) -> str:
    with h5py.File(h5_file, "r") as h5:
        value = h5["metadata/uuid"][()]
    return value.decode() if isinstance(value, bytes) else str(value)


def test_extract_in_a_project_keeps_the_listed_uuid_and_records_the_project(project, monkeypatch):
    list_session(project)
    recording = project.folder / KEY
    opts = replace(resolved(project), num_frames=20)
    config_bytes = project.config_file.read_bytes()
    bookkeeping_bytes = project.bookkeeping_file.read_bytes()
    monkeypatch.chdir(project.folder)

    result = call_extract(project, str(recording), opts)

    folder = project.folder / "aggregate_results" / SESSION
    assert result.h5_file == folder / "results.h5"
    assert h5_uuid(result.h5_file) == LISTED_UUID
    record = read_record(result.h5_file)
    assert record["project"] == str(project.folder.resolve())
    assert record["inputs"][0]["path"] == str(project.config_file)
    assert record["inputs"][0]["relative_path"] == "config.yaml"
    assert KEY in [item["relative_path"] for item in record["inputs"]]
    assert record["options"]["num_frames"] == 20
    assert not (recording.parent / "proc").exists()
    assert project.config_file.read_bytes() == config_bytes
    assert project.bookkeeping_file.read_bytes() == bookkeeping_bytes


def test_extract_with_a_typed_output_dir_in_a_project_keeps_the_uuid_and_record(project, monkeypatch):
    """A typed ``--output-dir`` is relative to the recording's folder; the extraction is still the project's
    session, with its listed uuid and the project's record."""
    list_session(project)
    recording = project.folder / KEY
    opts = replace(resolved(project), num_frames=20)
    monkeypatch.chdir(project.folder)

    result = call_extract(project, str(recording), opts, output_dir="proc_typed")

    assert result.h5_file == recording.parent / "proc_typed" / "results.h5"
    assert h5_uuid(result.h5_file) == LISTED_UUID
    record = read_record(result.h5_file)
    assert record["project"] == str(project.folder.resolve())
    assert record["inputs"][0]["relative_path"] == "config.yaml"
    assert not (project.folder / "aggregate_results").exists()


def test_moseq2_extract_from_the_project_folder_writes_into_the_session_folder(project, monkeypatch):
    """``moseq2 extract session/depth.avi`` from the project folder takes the project from the working folder
    as an absolute path, so the outputs go into the session folder in the project's ``aggregate_results/``,
    not one joined under the recording's folder (dattalab/moseq2-app#518)."""
    monkeypatch.chdir(project.folder)
    result = CliRunner().invoke(cli, ["extract", KEY, "--num-frames", "20"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    written = project.folder / "aggregate_results" / SESSION
    assert (written / "results.h5").is_file()
    assert read_record(written / "results.h5")["project"] == str(project.folder.resolve())
    assert not (project.folder / SESSION / "aggregate_results").exists()


def test_batch_extract_measures_each_probe_once_and_cuts_every_recording_at_the_project_crop(project, monkeypatch):
    """The run measures each included recording before extracting any, keeps its probe and its background and
    arena, and extracts every recording at the crop decided from all of them; a second run measures nothing."""
    other = "saline_example_1"
    copy_session(project.folder, other, source=other)
    monkeypatch.chdir(project.folder)
    reporter = CollectingReporter()

    run = project_steps.extract(project, settings={"num_frames": 20, "cluster_type": "local"}, reporter=reporter)

    keys = [KEY, f"{other}/depth.avi"]
    assert run.failed == {}
    assert sorted(run.extracted) == keys
    assert [line for line in reporter.statuses if "measuring the animal" in line.lower()] == [
        f"Measuring the animal in {key} ({k} of 2)." for k, key in enumerate(keys, 1)]
    probes = {key: project_steps.cached_probe(project, project.folder / key) for key in keys}
    assert None not in probes.values()
    kept = sorted(path.name.split(".", 1)[1] for path in (project.folder / ".moseq2" / "probes").iterdir())
    assert kept == ["stage1.pkl.gz", "stage1.pkl.gz", "yaml", "yaml"]
    crop = project_steps.project_crop(project)
    assert crop.pixel_size_mm == max(probe.pixel_size_mm for probe in probes.values())
    for key in keys:
        record = read_record(session_outputs(project, key).h5)
        assert record["project"] == str(project.folder.resolve())
        assert (record["options"]["pixel_size_mm"], record["options"]["crop_size_px"]) == (
            crop.pixel_size_mm, crop.crop_size_px)
        with h5py.File(session_outputs(project, key).h5, "r") as h5:
            assert h5["frames"].shape == (20, crop.crop_size_px, crop.crop_size_px)
    assert reporter.statuses[-1] == "Extracted 2 of 2 recordings."

    again = CollectingReporter()
    assert project_steps.extract(project, reporter=again).extracted == []
    assert not any("measuring the animal" in line.lower() for line in again.statuses)


def fake_extraction(project, name, uuid):
    """A recording ``name`` in ``project`` and the ``results.h5`` a finished extraction leaves in its session
    folder: frames deep enough to hold a mouse, and its uuid."""
    session = project.folder / name
    session.mkdir(parents=True)
    (session / "depth.avi").write_bytes(b"\0")
    folder = project.folder / "aggregate_results" / name
    folder.mkdir(parents=True)
    with h5py.File(folder / "results.h5", "w") as h5:
        h5.create_dataset("frames", data=np.full((4, 8, 8), 30, dtype="uint8"))
        h5.create_dataset("metadata/uuid", data=uuid)


def test_extraction_lists_each_session_with_the_uuid_its_extraction_holds(tmp_path, monkeypatch):
    """Before extracting anything, the Extract step lists every recording it plans in ``moseq2-project.yaml``:
    one extracted already keeps the uuid its ``results.h5`` holds, and one not yet extracted gets a new uuid."""
    folder = tmp_path / "proj"
    folder.mkdir()
    project_steps.generate_config(str(folder / "config.yaml"), overwrite=True)
    project = Project.at(folder)
    fake_extraction(project, "session_a", "uuid-a")
    fake_extraction(project, "session_b", "uuid-b")
    (folder / "session_c").mkdir()
    (folder / "session_c" / "depth.avi").write_bytes(b"\0")
    cache_probe(project, "session_c/depth.avi")   # the three stand-ins are one file, which can't be measured
    monkeypatch.chdir(folder)
    listed_at_extraction = []
    monkeypatch.setattr(project_steps, "extract_recording",
                        lambda project_, input_file, opts, **kwargs: listed_at_extraction.append(
                            dict(load(project_).sessions)))

    run = project_steps.extract(project)

    keys = ["session_a/depth.avi", "session_b/depth.avi", "session_c/depth.avi"]
    assert sorted(run.extracted) == keys
    sessions = load(project).sessions
    assert {key: sessions[key] for key in keys[:2]} == {
        "session_a/depth.avi": Session(key="session_a/depth.avi", recording="session_a/depth.avi",
                                       folder="aggregate_results/session_a", uuid="uuid-a"),
        "session_b/depth.avi": Session(key="session_b/depth.avi", recording="session_b/depth.avi",
                                       folder="aggregate_results/session_b", uuid="uuid-b"),
    }
    new = sessions["session_c/depth.avi"]
    assert (new.recording, new.folder) == ("session_c/depth.avi", "aggregate_results/session_c")
    assert new.uuid not in (None, "", "uuid-a", "uuid-b")
    assert sorted(sessions) == keys
    assert listed_at_extraction == [sessions] * 3


def test_generate_config_stops_on_a_1_5_project(tmp_path):
    folder = tmp_path / "old"
    folder.mkdir()
    write_yaml({"bg_roi_depth_range": [650, 750], "chunk_size": 1000, "camera_type": "k2"},
               str(folder / "config.yaml"))
    before = {path: path.read_bytes() for path in folder.iterdir()}

    with pytest.raises(OldProjectError):
        call_generate_config(str(folder / "config.yaml"))
    with pytest.raises(OldProjectError):
        call_generate_config(str(folder / "new.yaml"))

    assert {path: path.read_bytes() for path in folder.iterdir()} == before
