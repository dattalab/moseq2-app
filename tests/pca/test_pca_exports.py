"""What Train PCA and Scores and changepoints export: the numbers behind what each step's GUI shows.

Every finished run writes its step's exports (``moseq2_common.exports``) into
``exports/<step>/``, whichever front end ran it. Train PCA writes ``variance``,
a row per component (its share of how the mouse's shape changes, the share up to
it, its explained variance and singular value: the variance curve's numbers),
and ``components``, a row per pixel of the crop with the average shape and every
component's value there (the components drawn as images). Scores and
changepoints writes ``changepoints``, a row per changepoint of every recording
with its time and how long the movement before it was held (the histogram's
times), ``recordings``, a row per recording, and ``example``, the frames of the
GUI's example with their first three components' scores as computed. Each
export is checked against the outputs of the run that wrote it.
"""

from __future__ import annotations

import csv
import os

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

import moseq2_pca.util as util
from pca_projects import SESSIONS, pca_project

from moseq2_common.changepoints import read_changepoints
from moseq2_common.exports import export_files
from moseq2_pca import project as pca

#: The recordings' frames, frame rate and the size of their crop (``pca_projects``).
FRAMES, RATE, SIDE = 200, 30.0, 80


@pytest.fixture(autouse=True)
def _small_machine(monkeypatch):
    monkeypatch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))


@pytest.fixture(scope="module")
def computed(tmp_path_factory):
    """A project whose PCA was trained and whose scores and changepoints were computed, here."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(util, "get_env_cpu_and_mem", lambda: (2e9, 2))
        project = pca_project(tmp_path_factory.mktemp("exports") / "project")
        pca.train_pca(project)
        pca.scores_and_changepoints(project)
    return project


def _rows(project, step, name):
    path = next(path for path in export_files(project, step) if path.name == f"{name}.csv")
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _number(text):
    return float(text) if text != "" else None


def assert_train_pca_exports(project):
    """Train PCA's exports hold the variance curve and every component of ``project``'s components file."""
    with h5py.File(pca.components_path(project), "r") as f:
        ratio = f["explained_variance_ratio"][()]
        explained = f["explained_variance"][()]
        singular = f["singular_values"][()]
        components = f["components"][()]
        mean = f["mean"][()].reshape(-1)

    assert [path.name for path in export_files(project, "train-pca")] == ["components.csv", "variance.csv"]
    variance = _rows(project, "train-pca", "variance")
    assert list(variance[0]) == ["component", "share_of_shape_change", "cumulative_share", "explained_variance",
                                 "singular_value"]
    assert [int(row["component"]) for row in variance] == list(range(1, len(ratio) + 1))
    np.testing.assert_allclose([_number(row["share_of_shape_change"]) for row in variance], ratio, rtol=1e-6)
    np.testing.assert_allclose([_number(row["cumulative_share"]) for row in variance], np.cumsum(ratio), rtol=1e-6)
    np.testing.assert_allclose([_number(row["explained_variance"]) for row in variance], explained, rtol=1e-6)
    np.testing.assert_allclose([_number(row["singular_value"]) for row in variance], singular, rtol=1e-6)

    pixels = _rows(project, "train-pca", "components")
    n = len(components)
    assert list(pixels[0]) == ["row", "column", "average_shape", *(f"component_{k + 1}" for k in range(n))]
    assert len(pixels) == SIDE * SIDE
    pixel = 41 * SIDE + 37
    row = pixels[pixel]
    assert (int(row["row"]), int(row["column"])) == (41, 37)
    assert _number(row["average_shape"]) == pytest.approx(mean[pixel], rel=1e-6)
    np.testing.assert_allclose([_number(row[f"component_{k + 1}"]) for k in range(n)], components[:, pixel],
                               rtol=1e-6, atol=1e-12)


def test_train_pca_exports_the_variance_curve_and_every_component(computed):
    assert_train_pca_exports(computed)


def assert_scores_and_changepoints_exports(project):
    """Scores and changepoints' exports hold every changepoint of ``project``'s changepoints file and a row per
    recording."""
    found = read_changepoints(pca.changepoints_path(project))
    keys = [key for key, *_ in SESSIONS]
    uuids = [uuid for _, _, uuid, _ in SESSIONS]

    assert [path.name for path in export_files(project, "scores-and-changepoints")] == [
        "changepoints.csv", "example.csv", "recordings.csv"]
    changepoints = _rows(project, "scores-and-changepoints", "changepoints")
    assert list(changepoints[0]) == ["recording", "session", "changepoint", "seconds", "seconds_held"]
    for key, uuid in zip(keys, uuids):
        rows = [row for row in changepoints if row["session"] == key]
        times = found.times[uuid]
        assert [int(row["changepoint"]) for row in rows] == list(range(1, len(times) + 1))
        np.testing.assert_allclose([_number(row["seconds"]) for row in rows], times)
        held = [_number(row["seconds_held"]) for row in rows]
        assert held[0] is None
        np.testing.assert_allclose(held[1:], np.diff(times))
    # the times held are the ones the GUI's histogram counts
    held = [_number(row["seconds_held"]) for row in changepoints if row["seconds_held"] != ""]
    np.testing.assert_allclose(sorted(held), sorted(found.durations()))

    recordings = _rows(project, "scores-and-changepoints", "recordings")
    assert [row["session"] for row in recordings] == keys
    for row, uuid in zip(recordings, uuids):
        assert (int(row["frames"]), int(row["dropped_frames"]), int(row["changepoints"])) == (
            FRAMES, 0, len(found.times[uuid]))
        assert _number(row["minutes"]) == pytest.approx(FRAMES / RATE / 60)
        assert _number(row["frame_rate"]) == RATE
        assert _number(row["median_seconds_held"]) == pytest.approx(np.median(np.diff(found.times[uuid])))


def test_scores_and_changepoints_export_every_changepoint_and_recording(computed):
    assert_scores_and_changepoints_exports(computed)


def assert_example_exported(project):
    """The example export holds the frames the GUI draws with their scores in ``project``'s scores file."""
    results = pca.scores_results(project)
    with h5py.File(pca.scores_path(project), "r") as f:
        scores = f["scores"][SESSIONS[0][2]][()]

    example = _rows(project, "scores-and-changepoints", "example")

    window = round(pca.EXAMPLE_SECONDS * RATE)
    start = (FRAMES - window) // 2
    assert results["session"] == SESSIONS[0][0]
    assert list(example[0]) == ["seconds", "seconds_into_recording", "component_1", "component_2", "component_3"]
    assert len(example) == window == len(results["scores"][0])
    assert _number(example[0]["seconds"]) == 0
    np.testing.assert_allclose([_number(row["seconds_into_recording"]) for row in example],
                               np.arange(start, start + window) / RATE)
    np.testing.assert_allclose([[_number(row[f"component_{k + 1}"]) for k in range(3)] for row in example],
                               scores[start:start + window, :3], rtol=1e-6)


def test_the_example_holds_the_frames_the_gui_draws_with_their_scores(computed):
    assert_example_exported(computed)


def test_moseq2_writes_the_same_exports(tmp_path):
    """The command line's runs write the same exports, each holding the numbers of the outputs its run wrote."""
    from moseq2_app.cli import cli

    project = pca_project(tmp_path / "project")
    before = os.getcwd()
    os.chdir(project.folder)
    try:
        for step in ("train-pca", "scores-and-changepoints"):
            result = CliRunner().invoke(cli, [step], prog_name="moseq2")
            assert result.exit_code == 0, result.output
    finally:
        os.chdir(before)

    assert_train_pca_exports(project)
    assert_scores_and_changepoints_exports(project)
    assert_example_exported(project)
