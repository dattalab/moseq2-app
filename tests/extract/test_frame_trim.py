"""Trimming frames off the start or end of a recording.

``--frame-trim A B`` (``moseq2 standalone extract``) extracts a recording without its first ``A`` and last
``B`` frames. The output holds only the kept frames, so frame ``A`` of the
recording is frame 0 of the extraction, and every per-frame dataset and the
timestamps line up on that numbering (moseq2-extract#157).

The recording is ``extract_projects.walking_recording``'s: an animal walking a
circle in the synthetic arena of ``tests/depth/depth_scenes.py``, so where the
animal was drawn in each frame of the recording is known, and frame ``i`` of a
trimmed extraction has to find it where frame ``A + i`` drew it.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli
from moseq2_common.records import read_record
from moseq2_extract.depth.timestamps import parse

from extract_projects import walking_frames, walking_recording

N_FRAMES = 60


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    return walking_recording(tmp_path_factory.mktemp("frame_trim") / "session", "avi", N_FRAMES)


def extract(recording, start, end):
    """Extract with the given trim and return what the results file holds."""
    output_dir = recording.parent / f"proc_{start}_{end}"
    result = CliRunner().invoke(
        cli,
        ["standalone", "extract", str(recording), "--frame-trim", str(start), str(end),
         "--output-dir", str(output_dir)],
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    results = output_dir / "results.h5"
    with h5py.File(results, "r") as f:
        rows, cols = np.nonzero(f["metadata/extraction/roi"][()])
        return {
            "frames": f["frames"][()],
            "frames_mask": f["frames_mask"][()],
            "flips": f["metadata/extraction/flips"][()],
            "timestamps": f["timestamps"][()],
            "scalars": {k: f["scalars"][k][()] for k in f["scalars"]},
            "corner": (cols.min(), rows.min()),
            "record": read_record(results),
        }


@pytest.fixture(scope="module", params=[(0, 0), (10, 0), (10, 5)], ids=lambda t: f"trim{t[0]}-{t[1]}")
def trimmed(request, recording):
    start, end = request.param
    return start, end, extract(recording, start, end)


def test_a_trimmed_extraction_holds_only_the_kept_frames(recording, trimmed):
    start, end, result = trimmed
    kept = N_FRAMES - start - end

    assert len(result["frames"]) == kept
    assert len(result["frames_mask"]) == kept
    assert len(result["flips"]) == kept
    for name, values in result["scalars"].items():
        assert len(values) == kept, name
    options = result["record"]["options"]
    assert (options["first_frame"], options["last_frame"]) == (start, N_FRAMES - end)

    recorded = parse(recording.parent / "depth_ts.txt")
    np.testing.assert_array_equal(result["timestamps"], recorded[start:N_FRAMES - end])


def test_each_kept_frame_is_the_same_frame_of_the_recording(trimmed):
    """Frame ``i`` of the extraction finds the animal where frame ``start + i`` of the recording drew it."""
    start, end, result = trimmed
    _, drawn = walking_frames(N_FRAMES)
    drawn = drawn[start:N_FRAMES - end]
    left, top = result["corner"]
    x = result["scalars"]["centroid_x_px"] + left
    y = result["scalars"]["centroid_y_px"] + top
    found = ~np.isnan(x)
    assert found.sum() >= len(drawn) - 5
    assert np.median(np.hypot(x - drawn[:, 0], y - drawn[:, 1])[found]) < 2
