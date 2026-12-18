"""The counts behind Extraction diagnostics.

``check_extractions`` turns each of these counts into a percentage of a
recording's frames and names the recording at five percent. The suite walks
that step in ``extract_modeling/test_07_validate.py`` and
``pipeline/test_diagnostics_step.py``; the tests here hold the counts
themselves to what they claim to count.
"""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import pytest

from moseq2_app.validation import (
    COMPARED,
    FAR_FROM_OTHERS,
    count_frames_with_small_areas,
    far_cut,
    get_scalar_anomaly_sessions,
    robust_z,
    count_stationary_frames,
    make_session_status_dicts,
)
from moseq2_pca.util import insert_nans


def test_a_recording_that_never_stops_has_no_stationary_frames():
    """The count discounts the first frame, whose speed is defined as zero.

    When the first frame has no mouse its speed is NaN instead, and there is
    nothing to discount.
    """
    moving = pd.DataFrame({"velocity_2d_mm": [float("nan"), 1.0, 2.0, 3.0]})
    assert count_stationary_frames(moving) == 0


def test_a_recording_that_starts_without_a_mouse_counts_every_still_frame():
    """The first frame is left out whatever its speed: zero, or NaN when it has no mouse.

    The frames after it are counted as they are, so two still frames are two.
    """
    for first in (0.0, float("nan")):
        recording = pd.DataFrame({"velocity_2d_mm": [first, 0.0, 0.0, 1.0]})
        assert count_stationary_frames(recording) == 2, first


def test_a_frame_is_still_under_a_twentieth_of_a_millimetre_a_frame():
    """The extraction smooths the centroid, so a resting animal's speed is small but not zero: 0.04 mm a frame
    counts as still, and 0.06 (under the 0.1 that flagged ordinary recordings of the walkthrough project) does
    not."""
    recording = pd.DataFrame({"velocity_2d_mm": [0.0, 0.04, 0.049, 0.05, 0.06, 0.09]})
    assert count_stationary_frames(recording) == 2


def test_small_areas_are_counted_against_the_recordings_own_median():
    """A frame is very small when an animal is found and its area is under half the recording's median area.

    Measuring the same mouse in units five times larger flags the same frames.
    """
    areas = pd.DataFrame({"area_px": [100.0] * 19 + [40.0]})
    assert count_frames_with_small_areas(areas) == 1
    assert count_frames_with_small_areas(areas * 5) == 1


def test_a_frame_is_very_small_under_half_the_median_and_never_without_an_animal():
    """Median 100 over the frames with an animal: 49 is very small, 50 and 70 are not (70 was, under the old rule
    of two standard deviations under the mean), and a frame with no animal (area 0) is the missing-animal test's,
    not this one's. A recording with no animal anywhere has no small frames."""
    areas = pd.DataFrame({"area_px": [100.0] * 16 + [70.0, 50.0, 49.0, 0.0, 0.0]})
    assert count_frames_with_small_areas(areas) == 1
    assert count_frames_with_small_areas(pd.DataFrame({"area_px": [0.0] * 5})) == 0


def _scalars(means):
    """A scalar table with two frames per session, each frame at the session's means for the compared measures."""
    rows = []
    for uuid, values in means.items():
        rows += [{"uuid": uuid, **dict(zip(COMPARED, values))}] * 2
    return pd.DataFrame(rows)


def test_the_comparison_flags_only_a_session_far_from_the_others():
    """Twenty sessions spread about the same means, as ordinary recordings are, flag none; one whose width is far off
    (further from the median, in robust standard deviations, than ``far_cut``) is the only one flagged, where the
    elliptic envelope it replaces named about one session in ten whatever they held."""
    rng = np.random.default_rng(0)
    ordinary = {f"s{i}": 1 + 0.05 * rng.standard_normal(len(COMPARED)) for i in range(20)}
    status = {key: {"scalar_anomaly": False} for key in ordinary}
    found = get_scalar_anomaly_sessions(_scalars(ordinary), status)
    assert not any(flags["scalar_anomaly"] for flags in found.values())

    odd = {**ordinary, "wide": np.array([1, 1, 2.0, 1, 1, 1])}
    status = {key: {"scalar_anomaly": False} for key in odd}
    found = get_scalar_anomaly_sessions(_scalars(odd), status)
    assert [key for key, flags in found.items() if flags["scalar_anomaly"]] == ["wide"]


def test_the_comparison_needs_three_sessions_and_ignores_a_measure_that_doesnt_vary():
    """Two sessions have nothing to be far from. A measure equal in most sessions has no spread, so it flags no
    one, while the other measures still compare."""
    two = {"a": np.ones(len(COMPARED)), "b": 3 * np.ones(len(COMPARED))}
    found = get_scalar_anomaly_sessions(_scalars(two), {k: {"scalar_anomaly": False} for k in two})
    assert not any(flags["scalar_anomaly"] for flags in found.values())

    rng = np.random.default_rng(1)
    same = {f"s{i}": np.r_[1.0, 1 + 0.05 * rng.standard_normal(len(COMPARED) - 1)] for i in range(10)}
    same["s9"][0] = 5.0
    found = get_scalar_anomaly_sessions(_scalars(same), {k: {"scalar_anomaly": False} for k in same})
    assert not any(flags["scalar_anomaly"] for flags in found.values())


def test_the_cut_leaves_ordinary_projects_unflagged_19_times_in_20_at_every_size():
    """The cut grows as the project shrinks, since a few sessions' spread is itself uncertain; at each size,
    projects of ordinary sessions drawn afresh pass it about one time in twenty (``FAR_FROM_OTHERS``)."""
    assert FAR_FROM_OTHERS == 0.05
    cuts = [far_cut(n) for n in (5, 10, 21, 40)]
    assert cuts == sorted(cuts, reverse=True) and 5.3 < far_cut(21) < 5.6
    rng = np.random.default_rng(7)
    for n in (5, 10, 21, 40):
        most = np.abs(robust_z(rng.standard_normal((1000, n, len(COMPARED))))).max(axis=(1, 2))
        assert 0.03 < (most > far_cut(n)).mean() < 0.07, n


def _extraction(tmp_path, name, timestamps, unit):
    h5 = tmp_path / f"{name}.h5"
    with h5py.File(h5, "w") as f:
        f["timestamps"] = timestamps
        if unit is not None:
            f["timestamps"].attrs["unit"] = unit
        f["metadata/uuid"] = name
    (tmp_path / f"{name}.mp4").touch()
    return str(tmp_path / f"{name}.mp4")


def _pca_count(timestamps):
    """How many empty rows PCA puts in a session's scores for its dropped frames."""
    filled, _, _ = insert_nans(timestamps / 1000, np.zeros(len(timestamps)))
    return int(np.isnan(filled).sum())


@pytest.mark.parametrize(
    "recording, timestamps",
    [
        # a 15 fps camera that dropped nothing: the mean rate is half of 30 fps
        ("slow_camera", np.arange(600) * (1000 / 15)),
        # a Kinect, 33.02 ms a frame, that dropped 40 of 600 frames in two runs
        ("kinect_drops", np.delete(np.arange(600) * 33.02, np.r_[100:120, 400:420])),
    ],
)
def test_qc_and_pca_count_the_same_dropped_frames(tmp_path, recording, timestamps):
    """The QC cell reports the share of a recording's frames that PCA fills as dropped.

    PCA puts an empty row in the scores for each frame a gap between timestamps
    skips, with the frame period taken from the median gap. QC counts the same
    frames, as a share of the frames the recording would have had, and raises
    its flag at five percent. A camera running at another rate drops nothing.
    """
    dropped = _pca_count(timestamps)
    share = dropped / (len(timestamps) + dropped)
    status = make_session_status_dicts(
        {recording: _extraction(tmp_path, recording, timestamps, "milliseconds")}
    )
    expected = share if share >= 0.05 else False
    assert status[recording]["dropped_frames"] == pytest.approx(expected), (dropped, share)


def test_the_qc_cell_names_the_file_whose_timestamps_have_no_frame_period(tmp_path):
    """Timestamps that are all equal give no frame period, so no count; the error names the file."""
    mp4 = _extraction(tmp_path, "stuck", np.zeros(10), "milliseconds")
    with pytest.raises(ValueError, match=r"stuck\.h5: Cannot count dropped frames"):
        make_session_status_dicts({"stuck": mp4})
