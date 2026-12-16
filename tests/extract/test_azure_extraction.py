"""An Azure recording extracts against its own floor, and the animal on it is found where it walked.

An Azure Kinect ``.mkv`` carries its depth camera's calibration and its own
frame times. Extraction reads the lens from the calibration, so heights above
the floor and sizes in millimetres follow from it, and the frame times from the
container, with no ``depth_ts.txt`` beside it.

The recording is ``extract_projects.walking_recording``'s: the synthetic arena of
``tests/depth/depth_scenes.py``, its floor 670 mm from the camera at the centre,
and an animal walking a circle on it, written as an Azure-like ``.mkv``.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli

from extract_projects import walking_frames, walking_recording

N_FRAMES = 60
FLOOR_DEPTH = 670.0


@pytest.fixture(scope="module")
def azure_extraction(tmp_path_factory):
    mkv = walking_recording(tmp_path_factory.mktemp("azure") / "session", "mkv", N_FRAMES)
    result = CliRunner().invoke(cli, ["standalone", "extract", str(mkv), "--output-dir", str(mkv.parent / "proc")])
    assert result.exit_code == 0, result.output + repr(result.exception)
    return mkv.parent / "proc" / "results.h5"


def test_the_floor_is_found_at_the_depth_the_camera_saw(azure_extraction):
    with h5py.File(azure_extraction, "r") as f:
        true_depth = f["metadata/extraction/true_depth"][()]
    assert abs(true_depth - FLOOR_DEPTH) <= 5


def test_the_lens_and_frame_times_come_from_the_mkv(azure_extraction):
    from moseq2_common.records import read_record

    record = read_record(azure_extraction)
    assert record["options"]["intrinsics_source"].startswith("calibration")
    with h5py.File(azure_extraction, "r") as f:
        times = f["timestamps"][()]
        assert f["timestamps"].attrs["unit"] == "milliseconds"
    assert len(times) == N_FRAMES
    assert np.median(np.diff(times)) == pytest.approx(1000 / 30, abs=0.5)


def test_the_animal_is_found_where_it_walked(azure_extraction):
    """The centroid is in the coordinates of the arena's bounding box."""
    with h5py.File(azure_extraction, "r") as f:
        rows, cols = np.nonzero(f["metadata/extraction/roi"][()])
        x = f["scalars/centroid_x_px"][()] + cols.min()
        y = f["scalars/centroid_y_px"][()] + rows.min()
    _, drawn = walking_frames(N_FRAMES)
    found = ~np.isnan(x)
    assert found.sum() >= 55
    assert np.median(np.hypot(x - drawn[:, 0], y - drawn[:, 1])[found]) < 2
