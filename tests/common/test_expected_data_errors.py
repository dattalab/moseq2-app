"""A problem with a person's data or settings, found below the layers, is an expected error, not a bug.

The checks deep in extraction and PCA that find something wrong with a
recording, its timestamps, the frames asked for or the extractions raise a
``moseq2_common.errors.ExpectedError`` saying what they found, with what to do
as its ``fix``. Each is still a ``ValueError``, so code catching that keeps
catching it. The command line then prints ``Error:`` and ``To fix it:`` and
exits 1, and the notebook shows a problem panel, where a plain ``ValueError``
gets the bug report's traceback and exit 3.
"""

from __future__ import annotations

import os

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_app.cli import BUG_LINE, cli
from moseq2_common.errors import ExpectedError


def timestamp_not_a_number(tmp_path):
    from moseq2_extract.depth.timestamps import parse

    path = tmp_path / "depth_ts.txt"
    path.write_text("674717230.8241 0\nabc 0\n")
    parse(path)


def a_negative_frame_trim():
    from moseq2_extract.depth.run import frame_range

    frame_range(600, (-1, 0), None, "session_1/depth.avi")


def no_frames_asked_for():
    from moseq2_extract.depth.run import frame_range

    frame_range(600, (0, 0), 0, "session_1/depth.avi")


def timestamps_give_no_frame_rate():
    from moseq2_pca.util import frame_rate_from_timestamps

    frame_rate_from_timestamps(np.full(10, 5.0), "uuid-1 (results.h5)")


def timestamps_give_no_frame_period():
    from moseq2_pca.util import insert_nans

    insert_nans(np.zeros(10), np.zeros((10, 2)))


def _extractions(tmp_path, shapes):
    h5s, dicts = [], []
    for uuid, shape in shapes.items():
        h5 = tmp_path / uuid / "results.h5"
        h5.parent.mkdir(parents=True)
        with h5py.File(h5, "w") as f:
            f["frames"] = np.zeros((5, *shape), dtype="uint8")
        h5s.append(str(h5))
        dicts.append({"uuid": uuid})
    return h5s, dicts


def frames_of_different_sizes(tmp_path):
    from moseq2_pca.util import check_frame_shapes

    check_frame_shapes(*_extractions(tmp_path, {"uuid-a": (80, 80), "uuid-b": (100, 100)}))


def frames_not_the_size_the_pca_was_trained_on(tmp_path):
    from moseq2_pca.util import check_frames_match_pca

    h5s, dicts = _extractions(tmp_path, {"uuid-a": (100, 100)})
    check_frames_match_pca(h5s, dicts, np.zeros((3, 80 * 80)), str(tmp_path / "pca.h5"))


#: Each check, and words its fix holds: the setting or file it names and what to do.
CHECKS = [
    (timestamp_not_a_number, ["timestamp file"]),
    (a_negative_frame_trim, ["frame_trim", "again"]),
    (no_frames_asked_for, ["num_frames", "again"]),
    (timestamps_give_no_frame_rate, ["extract", "again"]),
    (timestamps_give_no_frame_period, ["extract", "again"]),
    (frames_of_different_sizes, ["moseq2 extract", "again"]),
    (frames_not_the_size_the_pca_was_trained_on, ["moseq2 extract", "train PCA again"]),
]


@pytest.mark.parametrize("check, fix_words", CHECKS, ids=[c.__name__ for c, _ in CHECKS])
def test_a_data_or_settings_problem_is_an_expected_error_with_its_fix(check, fix_words, request):
    arguments = [request.getfixturevalue(name) for name in check.__code__.co_varnames[:check.__code__.co_argcount]]

    with pytest.raises(ValueError) as raised:
        check(*arguments)

    error = raised.value
    assert isinstance(error, ExpectedError), f"{type(error).__name__}: {error}"
    assert error.fix, str(error)
    for word in fix_words:
        assert word in error.fix, (word, error.fix)
    assert error.fix not in str(error), "the fix is said once, after the message"


def test_a_recording_without_timestamps_is_reported_as_a_problem_not_a_bug(tmp_path):
    """``moseq2 standalone extract`` on a recording with no timestamp file beside it: the recording's line names
    what is missing and what to do, the run's summary lists it as failed, and it exits 1 with no output written."""
    from extract_projects import walking_recording

    recording = walking_recording(tmp_path / "session_1", "avi", 30, timestamps=False)
    before = os.getcwd()
    os.chdir(tmp_path)
    try:
        result = CliRunner().invoke(cli, ["standalone", "extract", "session_1/depth.avi"], prog_name="moseq2")
    finally:
        os.chdir(before)

    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.stderr
    assert BUG_LINE not in result.stderr
    lines = result.stderr.splitlines()
    assert "session_1/depth.avi: No frame timestamps were found for session_1/depth.avi, looking in " in result.stderr
    assert "Put the recording's depth_ts.txt back next to it" in result.stderr
    assert "Extracted 0 of 1 recordings; 1 failed." in lines, lines
    assert not (recording.parent / "proc" / "results.h5").exists()
