"""Cell 7: check the extractions before anything is built on them.

    from moseq2_app.notebook import diagnostics

    diagnostics()

The pipeline notebook's Extraction diagnostics step (``moseq2_app.diagnostics.check_extractions``
under its GUI). It reads every extraction in the project, measures what goes
wrong often enough to be worth catching early, and names each recording with
the most extreme values, a place to start looking, with why, in plain sentences.

Four of the reasons are shares of a recording's frames and are given at five
percent: frames whose scalars could not be measured, frames with no mouse,
frames where it did not move, and frames where it measured too small. Missing
frames are a fifth, taken from the timestamps rather than the scalars. Standing
out from the other recordings is the odd one out: it is relative, and with four
recordings it moves between them as the rest changes. The tests here pin what
is said about the absolute reasons and only the shape of what is said about
that one.
"""

from __future__ import annotations

import shutil

import h5py
import numpy as np
import pytest

from moseq2_app.diagnostics import check_extractions
from moseq2_common.project import Project

from test_06_extract import RECORDINGS
from test_06_extract import proc

#: Frames out of 600 to make unmeasurable: comfortably under and over the
#: five percent at which a recording is named.
UNDER, OVER = 12, 60

#: The reason given for frames whose scalars could not be measured.
UNMEASURED = "of its frames couldn't be measured"


def check(project):
    """Run the step on ``project`` and return what it found."""
    return check_extractions(Project.at(project))


def key(recording):
    return f"{recording}/depth.avi"


def reasons_for(found, recording):
    """The reasons given for one recording; empty when it is not named."""
    return next((f.reasons for f in found.flagged if f.key == key(recording)), [])


def corrupt(project, recording, frames):
    """Make the first ``frames`` frames of one recording unmeasurable.

    Setting the scalars to NaN is what a frame the extraction could not
    measure looks like on disk, which is what that reason counts.
    """
    with h5py.File(proc(project, recording) / "results.h5", "r+") as f:
        for scalar in f["scalars"]:
            values = f[f"scalars/{scalar}"][:]
            values[:frames] = np.nan
            f[f"scalars/{scalar}"][:] = values


@pytest.fixture
def reviewable(tmp_path, extracted):
    """A copy of the extracted project, for tests that damage a recording."""
    root = tmp_path / "project"
    shutil.copytree(extracted, root)
    return root


def test_the_report_counts_every_recording(reviewable):
    """1. Every recording of the project is compared, and at most all of them are named."""
    found = check(reviewable)

    assert sorted(found.values) == sorted(key(r) for r in RECORDINGS)
    assert len(found.flagged) <= len(RECORDINGS)
    assert all(f.reasons for f in found.flagged)


def test_a_recording_whose_frames_cannot_be_measured_is_flagged(reviewable):
    """2. The reason that catches an extraction that silently went wrong.

    A tenth of this recording's frames have no scalars, which is what the
    step exists to notice before a model is fit on them.
    """
    corrupt(reviewable, RECORDINGS[0], OVER)
    found = check(reviewable)

    assert key(RECORDINGS[0]) in [f.key for f in found.flagged]
    assert any(UNMEASURED in reason for reason in reasons_for(found, RECORDINGS[0]))


def test_a_few_unmeasurable_frames_are_not_worth_flagging(reviewable):
    """3. The other side of the five percent threshold.

    Every recording in this fixture already loses its opening frames to the
    background, so a reason given for any missing frame at all would be given
    for all four and say nothing.
    """
    corrupt(reviewable, RECORDINGS[0], UNDER)
    found = check(reviewable)

    assert not any(UNMEASURED in reason for f in found.flagged for reason in f.reasons)


def test_a_flagged_recording_is_named_by_its_session(reviewable):
    """4. What a user needs to find the recording the step is talking about: its session key, the recording's
    path in the project, which the GUI shows as its folder."""
    corrupt(reviewable, RECORDINGS[0], OVER)
    found = check(reviewable)

    assert key(RECORDINGS[0]) in [f.key for f in found.flagged]
    assert (reviewable / key(RECORDINGS[0])).is_file()


def test_an_unflagged_recording_is_not_listed(reviewable):
    """5. The list is of what to look at, not of everything."""
    corrupt(reviewable, RECORDINGS[0], OVER)
    found = check(reviewable)

    listed = {f.key for f in found.flagged}
    assert key(RECORDINGS[0]) in listed
    assert listed <= {key(r) for r in RECORDINGS}


def test_the_percentage_behind_a_flag_is_printed(reviewable):
    """6. How bad it is decides whether a user acts on it: sixty of 600 frames is a tenth."""
    corrupt(reviewable, RECORDINGS[0], OVER)
    found = check(reviewable)

    assert f"10% {UNMEASURED}" in reasons_for(found, RECORDINGS[0])


def test_a_directory_named_for_mp4_does_not_hide_recordings(tmp_path, extracted):
    """7. The step finds every recording wherever the project is kept.

    Each session's extraction is found from the folder the project lists for
    it, and nothing else in the path is read as an extension, not even a
    directory whose name ends in .mp4.
    """
    root = tmp_path / "clips.mp4" / "project"
    shutil.copytree(extracted, root)

    assert sorted(check(root).values) == sorted(key(r) for r in RECORDINGS)
