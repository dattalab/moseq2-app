"""A problem with a person's data or settings, found below the layers, is an expected error, not a bug.

The checks deep in extraction and PCA that find something wrong with a
recording, its timestamps, the arena settings or the extractions raise a
``moseq2_common.errors.ExpectedError`` saying what they found, with what to do
as its ``fix``. Each is still a ``ValueError``, so code catching that keeps
catching it. The command line then prints ``Error:`` and ``To fix it:`` and
exits 1, and the notebook shows a problem panel, where a plain ``ValueError``
gets the bug report's traceback and exit 3.
"""

from __future__ import annotations

import os
import shutil

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from moseq2_app.cli import BUG_LINE, cli
from moseq2_common.errors import ExpectedError


def _floor():
    y, x = np.mgrid[:30, :40]
    return 700 + 0.3 * x - 0.2 * y


def depth_range_holds_no_floor():
    from moseq2_extract.extract.roi import plane_ransac

    plane_ransac(_floor(), bg_roi_depth_range=(10, 20))


def gradient_filter_keeps_nothing():
    from moseq2_extract.extract.roi import plane_ransac

    plane_ransac(_floor(), mask=np.zeros((30, 40), dtype=bool))


def no_plane_fits():
    from moseq2_extract.extract.roi import plane_ransac

    plane_ransac(np.random.RandomState(0).uniform(655, 745, (30, 40)), noise_tolerance=1)


def no_floor_reading_at_the_centre():
    from moseq2_extract.util import _floor_depth

    background = np.full((40, 40), 700.0)
    background[18:23, 18:23] = 0
    _floor_depth(background, 20, 20)


def timestamp_not_a_number(tmp_path):
    from moseq2_extract.util import load_timestamps

    path = tmp_path / "depth_ts.txt"
    path.write_text("674717230.8241 0\nabc 0\n")
    load_timestamps(str(path))


def flip_classifier_from_before_2026(monkeypatch):
    import moseq2_extract.extract.proc as proc

    def old_pickle(path):
        raise ModuleNotFoundError("No module named 'sklearn.ensemble.forest'")

    monkeypatch.setattr(proc, "load_flip_classifier", old_pickle)
    proc.get_flips(np.zeros((2, 4, 4)), "flip_classifier_2019.pkl")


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
    (depth_range_holds_no_floor, ["bg_roi_depth_range"]),
    (gradient_filter_keeps_nothing, ["bg_roi_gradient_threshold", "bg_roi_gradient_filter"]),
    (no_plane_fits, ["bg_roi_depth_range"]),
    (no_floor_reading_at_the_centre, ["bg_roi_depth_range", "manual_set_depth_range"]),
    (timestamp_not_a_number, ["timestamp file"]),
    (flip_classifier_from_before_2026, ["flip_classifier", "download-flip-classifier"]),
    (timestamps_give_no_frame_rate, ["extract", "again"]),
    (timestamps_give_no_frame_period, ["extract", "again"]),
    (frames_of_different_sizes, ["crop_size", "again"]),
    (frames_not_the_size_the_pca_was_trained_on, ["crop_size"]),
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


def test_a_depth_range_that_holds_no_floor_is_reported_as_a_problem_not_a_bug(tmp_path, raw_sessions):
    """``moseq2 standalone find-roi`` with a depth range far above the floor: ``Error:``, ``To fix it:``, exit 1."""
    shutil.copytree(raw_sessions / "saline_example_0", tmp_path / "saline_example_0")
    before = os.getcwd()
    os.chdir(tmp_path)
    try:
        result = CliRunner().invoke(cli, ["standalone", "find-roi", "saline_example_0/depth.avi",
                                          "--manual-set-depth-range", "--bg-roi-depth-range", "10", "20"],
                                    prog_name="moseq2")
    finally:
        os.chdir(before)

    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.stderr
    assert BUG_LINE not in result.stderr
    lines = result.stderr.splitlines()
    assert lines[-2].startswith("Error: ") and "(10, 20)" in lines[-2], lines
    assert lines[-1].startswith("To fix it: ") and "bg_roi_depth_range" in lines[-1], lines
