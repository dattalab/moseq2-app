"""What each step checks before its work.

Each step checks its inputs before any work (``moseq2_common.records.check_inputs``
and the step's own checks): a file it needs that does not exist, is empty or
cannot be read stops it with a message naming the step, the file and what to do,
and so does an extraction whose frames and timestamps disagree in number. 1.5.0
went on and failed later, inside a library, with a message naming neither.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

import moseq2_pca.util as pca_util
from moseq2_common.yaml import read_yaml, write_yaml

#: (session key, folder in aggregate_results/, uuid, start time).
SESSIONS = (
    ("cohort/xerus/depth.avi", "cohort_xerus", "uuid-x", "2020-01-01T10:00:00.000000-05:00"),
    ("cohort/yak/depth.avi", "cohort_yak", "uuid-y", "2020-01-02T10:00:00.000000-05:00"),
)


def write_session(path, uuid, key, start, *, frames=200, timestamps=None, seed=0):
    """A small extraction file: random 80 x 80 frames, 30 Hz timestamps, and the record of the extraction
    that wrote it."""
    from moseq2_common.records import start_record, write_h5_record

    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f["frames"] = rng.integers(0, 60, (frames, 80, 80)).astype("uint8")
        f["timestamps"] = np.arange(frames if timestamps is None else timestamps) * 1000 / 30
        f["metadata/fps"] = 30.0
        f["metadata/uuid"] = uuid
        f["metadata/acquisition/SessionName"] = key.split("/")[1]
        f["metadata/acquisition/StartTime"] = start
        write_h5_record(f, start_record("extract", {}, []).finish({}))


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project of two extracted sessions, listed in its moseq2-project.yaml."""
    from moseq2_extract.project import generate_config

    monkeypatch.setattr(pca_util, "get_env_cpu_and_mem", lambda: (2e9, 2))
    root = tmp_path / "project"
    root.mkdir()
    generate_config(str(root / "config.yaml"), "k2", overwrite=True)
    config = read_yaml(str(root / "config.yaml"))
    config["pca"].update({"dask_cache_path": str(tmp_path / "cache")})
    for step in ("train-pca", "scores-and-changepoints"):
        config["computing"][step]["cores"] = 1
    write_yaml(config, str(root / "config.yaml"))
    for i, (key, folder, uuid, start) in enumerate(SESSIONS):
        write_session(root / "aggregate_results" / folder / "results.h5", uuid, key, start, seed=i)
    write_yaml({"sessions": {key: {"recording": key, "folder": f"aggregate_results/{folder}", "uuid": uuid}
                             for key, folder, uuid, _ in SESSIONS}},
               str(root / "moseq2-project.yaml"))
    return root


def no_dask(monkeypatch):
    """Fail the test if a PCA step starts its work (its Dask cluster)."""
    import moseq2_pca.helpers.wrappers as wrappers

    def started(*args, **kwargs):
        raise AssertionError("the step started its work")

    monkeypatch.setattr(wrappers, "initialize_dask", started)


# ------------------------------------------------------------------ frame counts


def test_a_frame_count_that_disagrees_with_the_timestamps_stops_before_work(project, monkeypatch):
    """A session whose extraction holds 200 frames and 199 timestamps cannot have its dropped frames placed;
    train-pca stops before it starts its work, naming the file and both counts."""
    from moseq2_common.project import Project
    from moseq2_pca import project as project_steps

    key, folder, uuid, start = SESSIONS[1]
    h5 = project / "aggregate_results" / folder / "results.h5"
    write_session(h5, uuid, key, start, timestamps=199)
    no_dask(monkeypatch)
    with pytest.raises(ValueError) as error:
        project_steps.train_pca(Project.at(project))
    assert str(error.value) == (
        f"The extraction {h5} holds 200 frames (/frames) and 199 timestamps (/timestamps). Each frame needs "
        "one timestamp, so its dropped frames cannot be placed and its timing is unknown. Extract that "
        "session again, then run this step again."
    )
    assert not (project / "_pca" / "pca.h5").exists()


def moseq2_extract_in(root, raw_sessions):
    """``moseq2 extract`` run from the project ``root`` after ``moseq2 setup``, its config naming the
    fixture's head/tail classifier so nothing is downloaded."""
    from moseq2_app.cli import cli as moseq2

    before = os.getcwd()
    os.chdir(root)
    try:
        CliRunner().invoke(moseq2, ["setup"])
        config = read_yaml(str(root / "config.yaml"))
        config["extract"]["flip_classifier"] = str(Path(raw_sessions) / "flip_classifier_k2_c57_10to13weeks.npz")
        write_yaml(config, str(root / "config.yaml"))
        return CliRunner().invoke(moseq2, ["extract"])
    finally:
        os.chdir(before)


def test_extraction_stops_on_a_frame_count_mismatch_before_writing(tmp_path, raw_sessions):
    """The recording's video and its timestamps disagree: extraction stops before writing anything into the
    session's folder."""
    root = tmp_path / "project"
    session = root / "saline_example_0"
    session.mkdir(parents=True)
    source = Path(raw_sessions) / "saline_example_0"
    for name in ("depth.avi", "metadata.json"):
        shutil.copy(source / name, session / name)
    lines = (source / "depth_ts.txt").read_text().splitlines(keepends=True)
    (session / "depth_ts.txt").write_text("".join(lines[:-1]))
    result = moseq2_extract_in(root, raw_sessions)
    assert result.exit_code != 0, result.output
    assert f"Frame count mismatch for {session / 'depth.avi'}" in result.stderr, result.stderr
    assert not (root / "aggregate_results").exists()


# ------------------------------------------------------------------ empty and unreadable inputs


def test_an_empty_input_file_stops_before_work(tmp_path, raw_sessions):
    """An empty recording stops extraction before any work, with a message naming the step, the file and
    what to do."""
    root = tmp_path / "project"
    session = root / "session_1"
    session.mkdir(parents=True)
    (session / "depth.avi").write_bytes(b"")
    (session / "metadata.json").write_text("{}")
    result = moseq2_extract_in(root, raw_sessions)
    assert result.exit_code == 1, result.output
    assert (
        f"extract needs {session / 'depth.avi'}, which is empty. Check that it is the recording you meant "
        "and that it was copied completely, or copy it again from where it was recorded.\n"
    ) in result.stderr, result.stderr
    assert not (root / "aggregate_results").exists()


def test_an_empty_session_extraction_stops_pca_before_work(project, monkeypatch):
    from moseq2_common.project import Project
    from moseq2_pca import project as project_steps

    h5 = project / "aggregate_results" / SESSIONS[0][1] / "results.h5"
    h5.write_bytes(b"")
    no_dask(monkeypatch)
    with pytest.raises(ValueError) as error:
        project_steps.train_pca(Project.at(project))
    assert str(error.value) == (
        f"train-pca needs {h5}, which is empty. Extract that session again (`moseq2 extract`, or the "
        "notebook's Extract step), then run this step again; or, to leave the session out, untick its recording in "
        "Setup's recording list (or `moseq2 setup --exclude`)."
    )


def test_an_unreadable_components_file_stops_apply_pca_before_work(project, monkeypatch):
    from moseq2_common.project import Project
    from moseq2_pca import project as project_steps

    components = project / "_pca" / "pca.h5"
    components.parent.mkdir()
    components.write_bytes(b"not an h5 file")
    no_dask(monkeypatch)
    with pytest.raises(ValueError) as error:
        project_steps.scores_and_changepoints(Project.at(project), components_file=str(components))
    message = str(error.value)
    assert message.startswith(f"apply-pca needs {components}, which could not be read: "), message
    assert message.endswith("Train PCA again (`moseq2 train-pca`, or the notebook's Train PCA step)."), message
    assert not (project / "_pca" / "pca_scores.h5").exists()


def test_a_missing_scores_file_stops_fit_model_before_work(tmp_path):
    from moseq2_model import steps
    from moseq2_model.options import FitOptions

    scores = tmp_path / "_pca" / "pca_scores.h5"
    with pytest.raises(ValueError) as error:
        steps.fit_model(scores, tmp_path / "models" / "model.p", FitOptions(), target_frames=12)
    assert str(error.value) == (
        f"fit-model needs {scores}, which does not exist. Compute the PC scores again (`moseq2 "
        "scores-and-changepoints`, or the notebook's Scores and changepoints step), or give the scores file it "
        "wrote."
    )
    assert not (tmp_path / "models").exists()
