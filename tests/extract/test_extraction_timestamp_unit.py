"""The unit extraction writes a recording's frame times in.

Every extraction stores its frame times as ``/timestamps`` in milliseconds and
says so in the dataset's ``unit`` attribute. A Kinect v2 ``depth_ts.txt`` is
already in milliseconds and is written as read; ``timestamps.csv`` holds
seconds and is converted on reading; an Azure ``.mkv`` carries its own frame
times, which are written in milliseconds. Everything after extraction (PCA's
gap filling, the scalar tables, the validation cell) reads ``/timestamps``, so
one unit there is what keeps an Azure recording from reaching them a thousand
times off.

The recordings are ``extract_projects.walking_recording``'s synthetic ones.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_app.cli import cli
from moseq2_extract.depth.reader import open_recording
from moseq2_extract.depth.timestamps import find, parse

from extract_projects import walking_recording

N_FRAMES = 30


def extract(recording):
    output_dir = recording.parent / "proc"
    result = CliRunner().invoke(cli, ["standalone", "extract", str(recording), "--output-dir", str(output_dir)])
    assert result.exit_code == 0, result.output + repr(result.exception)
    with h5py.File(output_dir / "results.h5", "r") as f:
        return f["timestamps"][()], f["timestamps"].attrs.get("unit")


def test_a_kinect_extraction_writes_depth_ts_as_it_was_read(tmp_path):
    """The values are depth_ts.txt's own, in milliseconds."""
    avi = walking_recording(tmp_path / "session", "avi", N_FRAMES)
    written, unit = extract(avi)
    assert unit == "milliseconds"
    np.testing.assert_array_equal(written, parse(avi.parent / "depth_ts.txt"))


def test_a_timestamps_csv_in_seconds_is_written_in_milliseconds(tmp_path):
    avi = walking_recording(tmp_path / "session", "avi", N_FRAMES, timestamps=False)
    seconds = 1000.0 + np.arange(N_FRAMES) / 30.0
    (avi.parent / "timestamps.csv").write_text("time\n" + "".join(f"{s:.6f},0\n" for s in seconds))
    written, unit = extract(avi)
    assert unit == "milliseconds"
    np.testing.assert_allclose(written, seconds * 1000.0)


def test_an_azure_extraction_writes_milliseconds(tmp_path):
    """The container's frame times are written in milliseconds, 33 or 34 ms apart at 30 fps."""
    mkv = walking_recording(tmp_path / "session", "mkv", N_FRAMES)
    own, source = find(open_recording(mkv))
    assert source == f"the frame timestamps inside {mkv}"
    written, unit = extract(mkv)
    assert unit == "milliseconds"
    np.testing.assert_allclose(written, own)
    assert np.median(np.diff(written)) == pytest.approx(1000 / 30, abs=0.5)
