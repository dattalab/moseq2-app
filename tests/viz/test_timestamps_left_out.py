"""A recording whose timestamps don't match its frames is named when the statistics leave it out.

The syllable statistics (``moseq_df``) line each frame's scalars up with its
time; an extraction with fewer or more timestamps than frames can't be, and the
statistics leave it out (``scalars_to_dataframe``). ``make_df`` says so in a
warning naming the recording, its extraction and both counts, and what to do.
"""

from __future__ import annotations

import shutil

import h5py
import pandas as pd

from analysis_projects import analysis_files
from reporting import CollectingReporter


def _cut_timestamps(path, n: int) -> int:
    """Drop the last ``n`` timestamps of the extraction at ``path``; how many it holds then."""
    from moseq2_common.timestamps import timestamps_path

    with h5py.File(path, "a") as f:
        where = timestamps_path(f)
        times, attrs = f[where][()], dict(f[where].attrs)
        del f[where]
        f.create_dataset(where, data=times[:-n])
        f[where].attrs.update(attrs)
        return len(times) - n


def test_an_extraction_whose_timestamps_match_its_frames_is_kept(analysis_project_1_6):
    from moseq2_viz.scalars.util import unmatched_timestamps

    _, extractions, _, _ = analysis_files(analysis_project_1_6)
    assert unmatched_timestamps(extractions[0]) is None


def test_one_whose_timestamps_dont_is_named_in_a_warning(analysis_project_1_6, tmp_path):
    from moseq2_common.h5 import extraction_labels
    from moseq2_common.report import reporting
    from moseq2_viz.scalars.util import unmatched_timestamps
    from moseq2_viz.steps import TIMESTAMPS_LEFT_OUT, TIMESTAMPS_LEFT_OUT_FIX, make_df

    model, extractions, scores, groups = analysis_files(analysis_project_1_6)
    kept, cut = extractions[0], tmp_path / "cut" / "results.h5"
    cut.parent.mkdir()
    shutil.copyfile(extractions[1], cut)
    times = _cut_timestamps(cut, 5)
    frames = times + 5
    assert unmatched_timestamps(cut) == (times, frames)
    name = str(extraction_labels(cut)[1]["SessionName"])
    reporter = CollectingReporter()

    with reporting(reporter):
        result = make_df(model, [kept, cut], scores, tmp_path / "analysis", groups=groups)

    assert reporter.warnings == [
        f"{TIMESTAMPS_LEFT_OUT.format(name=name, path=cut, times=f'{times:,}', frames=f'{frames:,}')} To fix it: "
        f"{TIMESTAMPS_LEFT_OUT_FIX}"]
    assert reporter.warnings[0].startswith(f"{name} is left out of the syllable statistics: its extraction ({cut}) "
                                           f"has {times:,} timestamps for {frames:,} frames, so its frames can't be "
                                           "lined up with their times. To fix it: extract it again")
    uuids = set(pd.read_parquet(result.dataframe_file, columns=["uuid"])["uuid"])
    assert uuids == {str(extraction_labels(kept)[0])}
