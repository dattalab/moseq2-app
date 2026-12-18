"""Writing PC scores for extractions that carry no timestamps.

``compute_scores``, the computation ``apply-pca`` runs,
reads each session's timestamps to know where dropped frames go. An extraction
without a ``/timestamps`` dataset falls back to one frame every 1 / its
recorded frame rate (``/metadata/fps``), counted from that session's own
frames, so each session's scores keep its own length, and the step warns,
naming the file, that its dropped frames can't be placed.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from moseq2_common.report import reporting
from moseq2_pca.pca.util import MISSING_TIMESTAMPS, compute_scores
from reporting import CollectingReporter


LENGTHS = {"short": 5, "long": 9}


@pytest.fixture
def sessions(tmp_path):
    """Two extractions of different lengths at 30 fps, neither with timestamps."""
    h5s, yamls = [], []
    for uuid, length in LENGTHS.items():
        with h5py.File(tmp_path / f"{uuid}.h5", "w") as f:
            f["frames"] = np.random.default_rng(0).random((length, 4, 4))
            f["metadata/fps"] = np.float32(30)
            f["metadata/uuid"] = uuid
        h5s.append(str(tmp_path / f"{uuid}.h5"))
        yamls.append(str(tmp_path / f"{uuid}.h5"))
    return h5s, yamls


def test_each_session_keeps_its_own_length(tmp_path, sessions):
    """Scores and their frame index are as long as the session they came from."""
    h5s, yamls = sessions
    save_file = str(tmp_path / "pca_scores")
    reporter = CollectingReporter()
    with reporting(reporter):
        compute_scores(
            np.ones((2, 16)), h5s, yamls, use_fft=False,
            save_file=save_file, chunk_size=4,
            h5_path="/frames",
        )
    assert reporter.warnings == [MISSING_TIMESTAMPS.format(h5=h5) for h5 in h5s]
    with h5py.File(save_file + ".h5") as f:
        for uuid, length in LENGTHS.items():
            assert f[f"scores/{uuid}"].shape[0] == length
            assert f[f"scores_idx/{uuid}"].shape[0] == length
