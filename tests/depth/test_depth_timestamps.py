"""A recording's frame times come from its timestamp file, or an mkv's own frame stamps, in milliseconds.

The gaps where the camera dropped frames are every interval longer than 1.75 nominal ones, and a
recording with no timestamps anywhere stops with the error every extraction gives for it. Matched to
the frames, extra timestamps go unused, up to a second of frames past the last timestamp are left
out, and more stops the extraction: no timestamp is made up; an mkv counted no further than the rule
looks, or counted by the extraction's pass, is named so in the error. An mkv's own stamps are read no
further than the frames asked for.
"""

from __future__ import annotations

import numpy as np
import pytest

from depth_scenes import Scene, timestamps_text, write_dat, write_mkv, write_tar
from moseq2_common.records import InputError
from moseq2_extract.depth import timestamps
from moseq2_extract.depth.reader import open_recording
from moseq2_extract.depth.timestamps import TimestampCountError, TimestampsError


def test_a_depth_ts_file_reads_its_first_column_in_milliseconds(tmp_path):
    path = tmp_path / "depth_ts.txt"
    path.write_text(timestamps_text(5))
    found = timestamps.parse(path)
    assert found.shape == (5,) and found[0] == pytest.approx(674717230.0)
    assert np.diff(found) == pytest.approx(np.full(4, 1000 / 30), abs=1e-3)


@pytest.mark.parametrize("text, expected", [
    ("﻿# written by the rig\n0,000 1\n0,033 1\n0,067 1\n", [0.0, 33.0, 67.0]),
    ("time,frame\n10.0,1\n43.3,2\n76.7,3\n", [10.0, 43.3, 76.7]),
    ("1000000 0\n1033333 0\n1066667 0\n", [1000.0, 1033.333, 1066.667]),
    ("12.5 0\n12.5333 0\n12.5667 0\n", [12500.0, 12533.3, 12566.7]),
])
def test_headers_comments_decimal_commas_and_units_read_alike(text, expected, tmp_path):
    name = "timestamps.csv" if "time,frame" in text else "depth_ts.txt"
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    assert timestamps.parse(path) == pytest.approx(expected, abs=0.05)


def test_a_line_that_is_not_a_number_names_its_line(tmp_path):
    path = tmp_path / "depth_ts.txt"
    path.write_text("1.0 0\n2.0 0\nbroken 0\n")
    with pytest.raises(InputError, match=r"line 3 of .*depth_ts.txt.*'broken'"):
        timestamps.parse(path)


def test_bytes_from_a_tarball_parse_like_a_file():
    found = timestamps.parse(timestamps_text(4).encode(), name="depth_ts.txt")
    assert found.size == 4


def _dat(tmp_path, n=4):
    return open_recording(write_dat(tmp_path / "depth.dat", Scene(noise_sd=0).samples(n=n)))


def test_find_prefers_depth_ts_then_the_recording_name_then_csv(tmp_path):
    recording = _dat(tmp_path)
    (tmp_path / "timestamps.csv").write_text("1,0\n2,0\n3,0\n4,0\n")
    found, source = timestamps.find(recording)
    assert source.endswith("timestamps.csv") and found.size == 4
    (tmp_path / "depth_ts.txt").write_text(timestamps_text(4))
    found, source = timestamps.find(recording)
    assert source.endswith("depth_ts.txt") and found[0] == pytest.approx(674717230.0)


def test_find_takes_another_depth_timestamp_file_but_not_an_infrared_one(tmp_path):
    recording = _dat(tmp_path)
    (tmp_path / "ir_depth_ts.txt").write_text("1 0\n2 0\n")
    (tmp_path / "session1_depth_ts.txt").write_text(timestamps_text(4))
    found, source = timestamps.find(recording)
    assert source.endswith("session1_depth_ts.txt")


def test_find_reads_the_timestamps_inside_a_tarball(tmp_path):
    recording = open_recording(write_tar(tmp_path / "session.tar.gz", Scene(noise_sd=0).samples(n=3)))
    found, source = timestamps.find(recording)
    assert found.size == 3 and source == f"depth_ts.txt inside {tmp_path / 'session.tar.gz'}"


def test_an_mkv_without_a_file_uses_its_frame_stamps(tmp_path):
    frames = np.full((6, 576, 640), 600, np.uint16)
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, gap_after=2))
    found, source = timestamps.find(recording)
    assert source.startswith("the frame timestamps inside") and found.size == 6
    assert np.diff(found) == pytest.approx([33.333, 33.333, 66.667, 33.333, 33.333], abs=1)


def test_an_mkv_s_own_frame_stamps_are_read_only_as_far_as_asked(tmp_path):
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", np.full((10, 48, 64), 600, np.uint16)))
    found, source = timestamps.find(recording, 4)
    assert source == timestamps.own_times(recording) and found.size == 4
    assert recording.n_frames_known is None
    found, _ = timestamps.find(recording, 50)
    assert found.size == 10 and recording.n_frames_known == 10


def test_no_timestamps_anywhere_gives_the_extraction_error(tmp_path):
    recording = _dat(tmp_path)
    with pytest.raises(TimestampsError) as raised:
        timestamps.find(recording)
    assert str(tmp_path / "depth.dat") in raised.value.message and "depth_ts.txt" in raised.value.message


def test_an_empty_timestamp_file_says_it_is_empty(tmp_path):
    recording = _dat(tmp_path)
    (tmp_path / "depth_ts.txt").write_text("")
    with pytest.raises(TimestampsError, match="is empty"):
        timestamps.find(recording)


def test_a_tarball_without_timestamps_says_where_it_looked(tmp_path):
    recording = open_recording(write_tar(tmp_path / "s.tar.gz", Scene(noise_sd=0).samples(n=2), timestamps=False))
    with pytest.raises(TimestampsError, match="inside the tarball"):
        timestamps.find(recording)


def test_timestamps_past_the_last_frame_are_left_unused():
    ts = np.arange(10, dtype=float) * 33.0
    cut, frames_left_out, timestamps_left_out = timestamps.match(ts, 6, 30.0, recording="rec.avi",
                                                                 source="depth_ts.txt")
    assert cut.tolist() == ts[:6].tolist() and (frames_left_out, timestamps_left_out) == (0, 4)


def test_frames_up_to_one_second_past_the_last_timestamp_are_left_out():
    ts = np.arange(70, dtype=float) * 33.0
    kept, frames_left_out, timestamps_left_out = timestamps.match(ts, 100, 30.0, recording="rec.avi",
                                                                  source="depth_ts.txt")
    assert kept.tolist() == ts.tolist() and (frames_left_out, timestamps_left_out) == (30, 0)


def test_more_than_one_second_of_frames_past_the_last_timestamp_stops_the_extraction():
    """One frame more than a second's worth: no timestamp is made up for it."""
    ts = np.arange(69, dtype=float) * 33.0
    with pytest.raises(TimestampCountError) as raised:
        timestamps.match(ts, 100, 30.0, recording="rec.avi", source="/data/s/depth_ts.txt")
    assert str(raised.value) == (
        "rec.avi has 100 frames but /data/s/depth_ts.txt holds 69 timestamps, 31 fewer. A recording can end at most "
        "30 frames (one second) after its last timestamp, when the camera stopped while the timestamp file was being "
        "written; this many fewer usually means the timestamp file belongs to another recording, was cut short when "
        "copied, or could not be read in full.")
    assert raised.value.fix == ("put the recording's own full timestamp file beside it, as the acquisition software "
                                "wrote it, and extract the recording again.")
    with pytest.raises(TimestampCountError) as raised:
        timestamps.match(ts, 100, 30.0, recording="s.tar.gz", source="depth_ts.txt inside s.tar.gz", in_tarball=True)
    assert "full timestamp file inside the tarball" in raised.value.fix


def test_an_mkv_counted_only_past_the_rule_and_by_the_extraction_s_pass_says_so():
    """An ``.mkv`` is counted only to one frame more than the rule allows, so its count and the shortfall are lower
    bounds; counted by the streaming pass, the error comes once the pass has read up to the last timestamp."""
    ts = np.arange(69, dtype=float) * 33.0
    with pytest.raises(TimestampCountError) as raised:
        timestamps.match(ts, 100, 30.0, recording="rec.mkv", source="/data/s/depth_ts.txt", at_least=True,
                         after_pass=True)
    assert str(raised.value) == (
        "rec.mkv has at least 100 frames but /data/s/depth_ts.txt holds 69 timestamps, at least 31 fewer. A recording "
        "can end at most 30 frames (one second) after its last timestamp, when the camera stopped while the timestamp "
        "file was being written; this many fewer usually means the timestamp file belongs to another recording, was "
        "cut short when copied, or could not be read in full. An .mkv's frames are counted as the extraction reads "
        "them, so this was found only once it had read the recording up to the last timestamp; nothing it wrote was "
        "kept.")


@pytest.mark.parametrize("fps, allowed", [(30.0, 30), (29.97, 30), (15.0, 15), (90.0, 90)])
def test_one_second_of_frames_is_the_frame_rate_to_the_nearest_frame(fps, allowed):
    assert timestamps.short_frames_allowed(fps) == allowed


def test_the_nominal_interval_is_the_median_unless_it_is_implausible():
    ts = np.array([0.0, 33.0, 66.0, 132.0, 165.0])
    assert timestamps.nominal_interval_ms(ts, fps=25) == 33.0
    assert timestamps.nominal_interval_ms(np.array([0.0, 1.0, 2.0]), fps=25) == 40.0
    assert timestamps.nominal_interval_ms(np.array([0.0, 1.0, 2.0])) == pytest.approx(1000 / 30)


def test_a_gap_is_more_than_one_and_three_quarter_intervals():
    ts = np.array([0.0, 33.0, 66.0, 132.0, 189.0, 222.0])
    assert timestamps.gaps(ts, 33.0).tolist() == [False, False, False, True, False, False]
