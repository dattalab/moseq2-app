"""Train PCA, the scores and the changepoints read the extracted frames as they are.

Extraction saves each frame as heights in millimetres, already clipped, so PCA
reads them as float32 and does nothing else to them: no Gaussian or median
filter over each frame or over time, no tail filter, no height floor or
ceiling. The extractions here hold heights across the whole uint8 range,
single-pixel specks and one-pixel lines, all of which those filters and the
height range used to change, so a step that still cleaned would see other
numbers.

Each step runs through the file layer (``moseq2_pca.steps``) on two synthetic
extractions, on one core. Training is checked on the rows of pixels its
covariance is added up from and on the mean it saves; the scores against each
frame projected on the saved components by hand; the changepoints on the
frames their random projections are drawn from.

Components an earlier version trained on frames it cleaned first carry those
cleaning settings, and the scores refuse them before writing anything.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

import moseq2_pca.pca.util as pca_util
from pca_projects import SESSIONS, write_extraction

from moseq2_common.yaml import dump_block_yaml
from moseq2_pca import steps
from moseq2_pca.options import (ApplyPCAOptions, ChangepointsOptions, ScoresComputing, TrainPCAComputing,
                                TrainPCAOptions)

FRAMES = 60

def raw_frames(uuid: str) -> np.ndarray:
    """Frames no cleaning would leave alone: heights anywhere from 0 to 255 mm (below the old 10 mm floor and above
    its 120 mm ceiling), a speck of one pixel and a line one pixel wide on a flat body."""
    rng = np.random.default_rng(sum(map(ord, uuid)))
    frames = rng.integers(0, 256, (FRAMES, 80, 80)).astype("uint8")
    frames[:, 20:40, 20:60] = 30
    frames[:, 30, 30] = 250
    frames[:, 35, 10:50] = 5
    return frames


@pytest.fixture
def extractions(tmp_path, monkeypatch):
    """Two extractions holding ``raw_frames``; (their files, their frames)."""
    files, frames = [], []
    for _, where, uuid, start in SESSIONS[:2]:
        path = write_extraction(tmp_path / "aggregate_results" / where / "results.h5", uuid, where, start,
                                frames=FRAMES)
        with h5py.File(path, "a") as f:
            del f["frames"]
            f["frames"] = raw_frames(uuid)
        files.append(str(path))
        frames.append(raw_frames(uuid))
    return files, frames


def as_matrix(frames: np.ndarray) -> np.ndarray:
    """Frames as PCA reads them: float32, one row per frame."""
    return frames.reshape(len(frames), -1).astype("float32")


def rows_given(monkeypatch) -> list[np.ndarray]:
    """The rows of pixels every chunk becomes before it is computed with (``_as_rows``), in the order read."""
    given = []
    as_rows = pca_util._as_rows

    def recording(frames, use_fft=False):
        rows = as_rows(frames, use_fft)
        given.append(rows.copy())
        return rows

    monkeypatch.setattr(pca_util, "_as_rows", recording)
    return given


def train(files, output):
    return steps.train_pca(files, str(output), TrainPCAOptions(rank=5), computing=TrainPCAComputing(cores=1))


def test_training_reads_the_frames_as_they_are(extractions, tmp_path, monkeypatch):
    """Training is given every frame exactly as extraction saved it, as float32, and the average shape the PCA saves
    is the plain mean of those frames."""
    files, frames = extractions
    given = rows_given(monkeypatch)

    components = train(files, tmp_path / "out" / "pca.h5").components_file

    matrix = np.concatenate(given)
    expected = np.concatenate([as_matrix(f) for f in frames])
    assert matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix, expected)
    with h5py.File(components, "r") as f:
        np.testing.assert_allclose(f["mean"][()], expected.mean(axis=0), rtol=1e-5)


def test_scores_read_the_frames_as_they_are(extractions, tmp_path):
    """Each frame's scores are that frame, as float32, projected on the components: nothing filtered first."""
    files, frames = extractions
    components = train(files, tmp_path / "out" / "pca.h5").components_file
    scores = tmp_path / "out" / "pca_scores.h5"

    steps.apply_pca(files, str(components), str(scores), ApplyPCAOptions(), computing=ScoresComputing(cores=1))

    with h5py.File(components, "r") as f:
        pcs = f["components"][()]
    with h5py.File(scores, "r") as f:
        for (_, _, uuid, _), raw in zip(SESSIONS, frames):
            np.testing.assert_allclose(f[f"scores/{uuid}"][()], as_matrix(raw).dot(pcs.T), rtol=1e-4, atol=1e-2)


def test_changepoints_read_the_frames_as_they_are(extractions, tmp_path, monkeypatch):
    """The random projections the changepoints come from are drawn from each recording's frames as they are."""
    files, frames = extractions
    components = train(files, tmp_path / "out" / "pca.h5").components_file
    given = rows_given(monkeypatch)

    steps.compute_changepoints(files, str(components), str(tmp_path / "out" / "changepoints.h5"),
                               ChangepointsOptions(), computing=ScoresComputing(cores=1))

    # one chunk per recording, in order
    assert len(given) == len(frames)
    for rows, raw in zip(given, frames):
        assert rows.dtype == np.float32
        np.testing.assert_array_equal(rows, as_matrix(raw))


def test_components_trained_on_cleaned_frames_are_refused_before_any_scores(extractions, tmp_path):
    """The scores, given components an earlier version trained on cleaned frames, stop before computing, naming
    the cleaning they carry and saying to train again, and write no scores."""
    from moseq2_pca.helpers.data import SETTINGS_ATTRIBUTE, TrainedSettingsError

    files, _ = extractions
    components = tmp_path / "earlier" / "pca.h5"
    components.parent.mkdir()
    with h5py.File(components, "w") as f:
        f["components"] = np.zeros((5, 6400), dtype="float32")
        f.attrs[SETTINGS_ATTRIBUTE] = dump_block_yaml({"use_fft": False, "gaussfilter_space": [1.5, 1],
                                                       "min_height": 10})
    scores = tmp_path / "out" / "pca_scores.h5"

    with pytest.raises(TrainedSettingsError) as raised:
        steps.apply_pca(files, str(components), str(scores), ApplyPCAOptions(), computing=ScoresComputing(cores=1))

    assert raised.value.message == (
        f"The PCA components in {components} were trained by an earlier version of MoSeq2, on frames it cleaned "
        "first with gaussfilter_space [1.5, 1] and min_height 10. This version trains and scores on the extracted "
        "frames as they are, with no filters and no height range, so these components cannot score them the way "
        "they were trained.")
    assert raised.value.fix == "train PCA again: `moseq2 train-pca` (or the notebook's Train PCA step)."
    assert not scores.exists()
