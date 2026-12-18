"""The depth extraction's reader returns every frame of every recording kind as it was written.

Each kind is written in the test from a synthetic scene and read back: in order from the start and
from a later frame, and sampled across the recording, and ended early by the stop event a reader
thread is handed. An ``.mkv``, with its depth stored as an Azure Kinect stores it (raw samples) and as
FFV1, is read and counted no further than a read asks, and read by time; reading its frames counts
them and keeps each one's time, and a count goes on from the last frame counted. The same frames sample
the same in every container that counts its frames. A copy that did not finish (a video cut short, at a
frame's end or inside one) and a ``metadata.json`` that is not a JSON object are refused by name. A real
recording of each kind on durable storage is read too, when it is there.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from depth_scenes import (Animal, Scene, azure_calibration, log_depth_reads, write_avi, write_dat, write_mkv,
                          write_tar)
from moseq2_extract.depth import reader
from moseq2_extract.depth.reader import IncompleteRecordingError, MetadataError, RecordingError, open_recording

GROUP = Path("/n/groups/datta/john/projects/user-support/2026-08-02-moseq2-modernization")
REAL = {
    "avi": Path("/n/groups/datta/john/projects/moseq2-tests/test-data/full_test_ds/saline_example_00/depth.avi"),
    "dat": GROUP / ("moseq_test_data/2026-08-25_karma_pr180/fixture_cache/extracted/sha256/"
                    "e0747f3369fbb5316ebffa8eb9a2e1760e6f870457f11db1aedbd48d90e2ba98/1/good-session/depth.dat"),
    "mkv": Path("/n/groups/datta/john/projects/SNR-project/data/recordings/mj-snr-01/mj_snr_01_2021-03-13_10-41-00/"
                "mj_snr_01_031321.mkv"),
    "tar": GROUP / "moseq_test_data/2026-08-02_moseq2_modernization/selected_recordings/good-session.tar.gz",
}


@pytest.fixture(scope="module")
def frames():
    """40 frames of an animal walking, different in every frame."""
    scene = Scene()
    rng = np.random.default_rng(3)
    return np.stack([scene.frame([Animal(200 + 3 * i, 200, angle=0.1 * i)], rng=rng) for i in range(40)])


def _read(recording, start=0, stop=None):
    return np.stack([np.array(f) for _, f in recording.frames(start, stop)])


def _indices(recording, start=0, stop=None):
    return [i for i, _ in recording.frames(start, stop)]


def test_a_dat_reads_back_every_frame_with_its_size_from_metadata(tmp_path, frames):
    recording = open_recording(write_dat(tmp_path / "depth.dat", frames))
    assert (recording.kind, recording.width, recording.height, recording.n_frames) == ("dat", 512, 424, 40)
    np.testing.assert_array_equal(_read(recording), frames)
    np.testing.assert_array_equal(_read(recording, 17, 33), frames[17:33])
    assert _indices(recording, 17, 33) == list(range(17, 33))


def test_a_big_endian_dat_reads_back_in_the_machines_byte_order(tmp_path, frames):
    recording = open_recording(write_dat(tmp_path / "depth.dat", frames, big_endian=True))
    got = _read(recording, 5, 9)
    assert got.dtype == np.uint16 and got.dtype.byteorder in "=|<"
    np.testing.assert_array_equal(got, frames[5:9])


def test_a_dat_without_metadata_takes_the_camera_size_that_divides_it(tmp_path, frames):
    recording = open_recording(write_dat(tmp_path / "depth.dat", frames, metadata=False))
    assert (recording.width, recording.height) == (512, 424)
    np.testing.assert_array_equal(_read(recording, 0, 3), frames[:3])


def test_a_dat_whose_size_fits_two_cameras_takes_the_one_whose_rows_line_up(tmp_path):
    # 25 frames of 640x576 are as many bytes as 30 of 640x480; only the true width keeps rows aligned.
    rows, cols = np.mgrid[0:576, 0:640]
    frame = (600 + 0.3 * cols + 40 * np.sin(cols / 9.0)).astype(np.uint16)
    stack = np.repeat(frame[None], 25, axis=0)
    recording = open_recording(write_dat(tmp_path / "depth.dat", stack, metadata=False))
    assert (recording.width, recording.height, recording.n_frames) == (640, 576, 25)


def test_a_dat_of_no_known_size_says_what_is_missing(tmp_path):
    path = tmp_path / "depth.dat"
    path.write_bytes(b"\0" * 1001)
    with pytest.raises(RecordingError) as raised:
        open_recording(path)
    assert str(path) in raised.value.message and "1,001 bytes" in raised.value.message
    assert "metadata.json" in raised.value.fix


def test_a_dat_cut_short_names_its_size_and_frame_size(tmp_path, frames):
    path = write_dat(tmp_path / "depth.dat", frames)
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(RecordingError) as raised:
        open_recording(path)
    assert "512x424" in raised.value.message and "metadata.json" in raised.value.message


def test_an_avi_reads_back_every_frame_from_any_start(tmp_path, frames):
    recording = open_recording(write_avi(tmp_path / "depth.avi", frames))
    assert (recording.kind, recording.n_frames, recording.fps) == ("avi", 40, 30.0)
    np.testing.assert_array_equal(_read(recording), frames)
    # 13 sits one past a keyframe (every 12th frame), so the decoder starts earlier and drops frame 12.
    np.testing.assert_array_equal(_read(recording, 13, 30), frames[13:30])
    assert _indices(recording, 13, 30) == list(range(13, 30))
    assert _indices(recording, 38) == [38, 39]
    assert _indices(recording, 40) == []


@pytest.mark.parametrize("raw", [True, False], ids=["raw-samples", "ffv1"])
def test_an_mkv_reads_the_depth_track_and_its_calibration(tmp_path, frames, raw):
    calibration = azure_calibration()
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, calibration=calibration, raw=raw))
    assert recording.kind == "mkv" and recording.depth_mode == "NFOV_UNBINNED"
    assert recording.calibration == calibration
    np.testing.assert_array_equal(_read(recording), frames)
    np.testing.assert_array_equal(_read(recording, 21, 25), frames[21:25])
    assert recording.n_frames == 40


def test_an_mkv_frame_after_a_dropped_one_is_still_found_by_its_index(tmp_path, frames):
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, gap_after=10))
    np.testing.assert_array_equal(_read(recording, 11, 14), frames[11:14])
    times = recording.container_timestamps_ms()
    assert len(times) == 40 and np.diff(times)[10] == pytest.approx(66.0, abs=1)


def _pts(i, fps=30):
    """The time ``write_mkv`` stamps on frame ``i`` of a recording that dropped none, ms."""
    return round(i * 1000 / fps)


@pytest.mark.parametrize("raw", [True, False], ids=["raw-samples", "ffv1"])
def test_an_mkv_is_read_and_counted_only_as_far_as_asked(tmp_path, frames, monkeypatch, raw):
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, raw=raw))
    read = log_depth_reads(monkeypatch)
    assert recording.n_frames_known is None

    np.testing.assert_allclose(recording.container_timestamps_ms(0, 12), [_pts(i) for i in range(12)])
    np.testing.assert_array_equal(_read(recording, 0, 12), frames[:12])
    np.testing.assert_array_equal(_read(recording, 20, 25), frames[20:25])
    if raw:  # one packet a frame, so a read that stops at its last frame reads not one packet more
        assert max(read) == _pts(24)
    else:  # the decoder's threads take a packet or two ahead of the frame they hand back
        assert max(read) <= _pts(24 + 2)
    assert recording.n_frames_known is None

    assert recording.n_frames == 40 and recording.n_frames_known == 40
    assert max(read) == _pts(39)


def test_an_mkv_s_frame_count_is_exact_once_a_read_reaches_its_end(tmp_path, frames):
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, raw=True))
    assert len(recording.container_timestamps_ms(0, 100)) == 40
    assert recording.n_frames_known == 40


def _stamped(i, dropped_after=10):
    """The time ``write_mkv`` stamps on frame ``i`` of a recording that dropped one frame after ``dropped_after``."""
    return _pts(i if i <= dropped_after else i + 1)


@pytest.mark.parametrize("raw", [True, False], ids=["raw-samples", "ffv1"])
def test_reading_an_mkv_s_frames_to_its_end_counts_them_and_keeps_each_one_s_time(tmp_path, frames, monkeypatch, raw):
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, gap_after=10, raw=raw))
    np.testing.assert_array_equal(_read(recording), frames)
    read = log_depth_reads(monkeypatch)

    assert recording.n_frames_known == 40 and recording.n_frames == 40
    times = recording.container_timestamps_ms()
    assert read == []
    np.testing.assert_allclose(times, [_stamped(i) for i in range(40)])
    assert [recording.frame_time_ms(i) for i in range(40)] == list(times)


def test_a_read_that_stops_early_counts_what_it_read_and_a_count_goes_on_from_there(tmp_path, frames, monkeypatch):
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, gap_after=10, raw=True))
    _read(recording, 0, 25)
    read = log_depth_reads(monkeypatch)

    assert recording.count(25) == 25 and read == [] and recording.n_frames_known is None
    assert recording.count(30) == 30 and recording.n_frames_known is None
    assert recording.count() == 40 and recording.n_frames_known == 40
    assert _pts(0) not in read and max(read) == _stamped(39)  # on from the last frame counted, not from the start
    np.testing.assert_allclose(recording.container_timestamps_ms(), [_stamped(i) for i in range(40)])


def test_a_count_asked_for_more_frames_than_an_mkv_holds_is_exact(tmp_path, frames):
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, raw=True))
    assert recording.count(10) == 10 and recording.n_frames_known is None
    assert recording.count(100) == 40 and recording.n_frames_known == 40


def test_an_mkv_placed_by_time_reads_the_frame_at_that_time(tmp_path, frames):
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, gap_after=10, raw=True))
    recording.place_interval_ms = 1000 / 30
    # Frame k is the one k intervals after the first: frame k itself up to the dropped frame, frame k - 1 after it.
    np.testing.assert_array_equal(_read(recording, 5, 8), frames[5:8])
    np.testing.assert_allclose(recording.container_timestamps_ms(5, 8), [_pts(i) for i in range(5, 8)])
    np.testing.assert_array_equal(_read(recording, 20, 23), frames[19:22])
    np.testing.assert_allclose(recording.container_timestamps_ms(20, 23), [_pts(i) for i in range(20, 23)])
    assert recording.n_frames_known is None


def test_an_mkv_placed_by_time_counts_on_from_the_last_frame_counted(tmp_path, frames, monkeypatch):
    recording = open_recording(write_mkv(tmp_path / "rec.mkv", frames, gap_after=10, raw=True))
    counted = recording.container_timestamps_ms(0, 12)  # frames 0 to 11, past the dropped frame
    recording.place_interval_ms = 1000 / 30
    read = log_depth_reads(monkeypatch)

    np.testing.assert_array_equal(_read(recording, 20, 23), frames[20:23])
    np.testing.assert_allclose(recording.container_timestamps_ms(20, 23), [_pts(i + 1) for i in range(20, 23)])
    np.testing.assert_allclose(recording.container_timestamps_ms(8, 14),
                               list(counted[8:]) + [_pts(13), _pts(14)])
    assert max(read) == _pts(23) and recording.n_frames_known is None


def test_a_tarball_reads_its_depth_dat_in_one_pass(tmp_path, frames):
    recording = open_recording(write_tar(tmp_path / "session.tar.gz", frames))
    assert (recording.kind, recording.n_frames) == ("tar", 40)
    assert set(recording.text_files) == {"depth_ts.txt", "metadata.json"}
    np.testing.assert_array_equal(_read(recording), frames)
    np.testing.assert_array_equal(_read(recording, 30, 35), frames[30:35])


def test_a_tarball_without_depth_dat_says_so(tmp_path):
    import tarfile

    path = tmp_path / "empty.tar.gz"
    with tarfile.open(path, "w:gz"):
        pass
    with pytest.raises(RecordingError, match="holds no depth.dat"):
        open_recording(path)


@pytest.mark.parametrize("writer", [write_dat, write_avi, write_tar])
def test_samples_spread_across_the_recording_are_the_frames_at_their_indices(tmp_path, frames, writer):
    name = {"write_dat": "depth.dat", "write_avi": "depth.avi", "write_tar": "s.tar.gz"}[writer.__name__]
    long = np.concatenate([frames] * 4)
    recording = open_recording(writer(tmp_path / name, long))
    indices, sampled = recording.sample(20)
    assert sampled.shape == (len(indices), 424, 512) and sampled.dtype == np.uint16
    assert len(indices) >= 10 and indices[0] == 0 and indices[-1] > 120
    for index, frame in zip(indices, sampled):
        np.testing.assert_array_equal(frame, long[index])


@pytest.mark.parametrize("n", [20, 60], ids=["each-sought", "read-in-order"])
def test_the_same_frames_in_any_container_that_counts_them_sample_the_same(tmp_path, frames, n):
    """The background is built from these samples, so a recording copied into another container extracts the
    same."""
    long = np.concatenate([frames] * 4)
    expected = np.unique(np.linspace(0, len(long) - 1, n, dtype=np.int64))
    for writer, name in ((write_dat, "depth.dat"), (write_avi, "depth.avi"), (write_tar, "s.tar.gz")):
        folder = tmp_path / writer.__name__
        folder.mkdir()
        indices, sampled = open_recording(writer(folder / name, long)).sample(n)
        np.testing.assert_array_equal(indices, expected, err_msg=name)
        np.testing.assert_array_equal(sampled, long[expected], err_msg=name)


def test_a_long_avi_samples_the_keyframe_at_or_before_each_evenly_spaced_frame(tmp_path, frames):
    """With keyframes closer together than the samples, each sample is the keyframe at or before its evenly
    spaced index, read on its own; the same whatever the threads reading them, each frame counted once."""
    long = np.concatenate([frames] * 6)
    recording = open_recording(write_avi(tmp_path / "depth.avi", long, keyframe_interval=4))
    targets = np.unique(np.linspace(0, len(long) - 1, 20, dtype=np.int64))
    counted = []

    indices, sampled = recording.sample(20, threads=3, advance=counted.append)

    assert list(indices) == [int(t) // 4 * 4 for t in targets]
    np.testing.assert_array_equal(sampled, long[indices])
    assert sum(counted) == 20
    again = recording.sample(20, threads=1)
    np.testing.assert_array_equal(again[0], indices)
    np.testing.assert_array_equal(again[1], sampled)


def test_a_long_avi_whose_keyframes_are_far_apart_samples_the_frames_themselves(tmp_path, frames):
    """Where two samples would land on the same keyframe, every sample is the frame at its index instead, each
    counted once more after what the keyframes counted is taken back."""
    long = np.concatenate([frames] * 6)
    recording = open_recording(write_avi(tmp_path / "depth.avi", long, keyframe_interval=60))
    targets = np.unique(np.linspace(0, len(long) - 1, 20, dtype=np.int64))
    counted = []

    indices, sampled = recording.sample(20, threads=2, advance=counted.append)

    np.testing.assert_array_equal(indices, targets)
    np.testing.assert_array_equal(sampled, long[targets])
    assert sum(counted) == 20


def test_sampling_a_short_video_reads_it_in_order(tmp_path, frames):
    recording = open_recording(write_avi(tmp_path / "depth.avi", frames[:12]))
    indices, sampled = recording.sample(20)
    assert list(indices) == list(range(12))
    np.testing.assert_array_equal(sampled, frames[:12])


def test_sampling_the_same_video_twice_gives_the_same_frames(tmp_path, frames):
    recording = open_recording(write_avi(tmp_path / "depth.avi", np.concatenate([frames] * 4)))
    first, second = recording.sample(15), recording.sample(15)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_a_video_with_no_16_bit_track_is_refused_by_name(tmp_path):
    import av

    path = tmp_path / "ir.avi"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("ffv1", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "gray"
        for _ in range(3):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.zeros((48, 64), np.uint8), format="gray")))
        out.mux(stream.encode())
    with pytest.raises(RecordingError, match="holds no 16-bit depth video"):
        open_recording(path)


def test_a_missing_file_or_an_unknown_kind_is_refused(tmp_path):
    with pytest.raises(RecordingError, match="does not exist"):
        open_recording(tmp_path / "nothing.avi")
    other = tmp_path / "depth.mp4"
    other.write_bytes(b"x")
    with pytest.raises(RecordingError, match=r"\.avi, \.mkv, \.dat and \.tar\.gz"):
        open_recording(other)


def test_a_damaged_video_is_refused_with_what_to_do(tmp_path):
    path = tmp_path / "depth.avi"
    path.write_bytes(b"RIFF" + b"\0" * 100)
    with pytest.raises(RecordingError) as raised:
        open_recording(path)
    assert "could not be opened as a video" in raised.value.message and "copy it again" in raised.value.fix


# --- a copy that did not finish --------------------------------------------------------------------------


def _cut(path, *, frames_kept, inside_a_frame):
    """Cut the video at ``path`` as an unfinished copy does: just after its depth frame ``frames_kept`` ends, or
    (``inside_a_frame``) halfway into the frame after it."""
    import av

    with av.open(str(path)) as container:
        stream = reader._depth_stream(container, path)
        packets = [(p.pos, p.size) for p in container.demux(stream) if p.size]
    pos, size = packets[frames_kept]
    end = pos + size // 2 if inside_a_frame else packets[frames_kept - 1][0] + packets[frames_kept - 1][1]
    path.write_bytes(path.read_bytes()[:end])
    return path


@pytest.mark.parametrize("inside_a_frame", [False, True], ids=["at-a-frame-end", "inside-a-frame"])
def test_an_avi_copy_cut_short_is_refused_with_both_counts(tmp_path, frames, inside_a_frame):
    path = _cut(write_avi(tmp_path / "depth.avi", frames), frames_kept=22, inside_a_frame=inside_a_frame)
    with pytest.raises(IncompleteRecordingError) as raised:
        open_recording(path)
    error = raised.value
    assert str(path) in error.message and "ends after 22 frames" in error.message
    assert "its header says it holds 40" in error.message and "copy did not finish" in error.message
    assert error.fix.startswith("copy the recording again")


@pytest.mark.parametrize("inside_a_frame", [False, True], ids=["at-a-frame-end", "inside-a-frame"])
def test_an_avi_that_runs_out_while_reading_is_refused(tmp_path, frames, monkeypatch, inside_a_frame):
    path = _cut(write_avi(tmp_path / "depth.avi", frames), frames_kept=22, inside_a_frame=inside_a_frame)
    monkeypatch.setattr(reader, "_riff_cut_short", lambda path: False)  # the check at open misses it
    recording = open_recording(path)
    np.testing.assert_array_equal(_read(recording, 0, 10), frames[:10])  # a read that stops early is fine
    with pytest.raises(IncompleteRecordingError) as raised:
        _read(recording)
    assert str(path) in raised.value.message and "its header says it holds 40" in raised.value.message
    with pytest.raises(IncompleteRecordingError):
        _read(recording, 30)


@pytest.mark.parametrize("raw", [True, False], ids=["raw-samples", "ffv1"])
def test_an_mkv_copy_cut_short_is_refused_with_how_far_it_reaches(tmp_path, frames, raw):
    path = write_mkv(tmp_path / "rec.mkv", frames, calibration=azure_calibration(), raw=raw)
    _cut(path, frames_kept=22, inside_a_frame=True)
    with pytest.raises(IncompleteRecordingError) as raised:
        open_recording(path)
    error = raised.value
    assert str(path) in error.message and "ends after 22 frames, 0.7 s into the recording" in error.message
    assert "its header says the recording lasts 1.3 s" in error.message
    assert error.fix.startswith("copy the recording again")


def test_an_mkv_its_writer_never_closed_reads_the_frames_it_holds(tmp_path, frames):
    """A recorder stopped without closing its file leaves the Segment's size unknown: the file holds the whole
    recording, so it is read as it is."""
    path = write_mkv(tmp_path / "rec.mkv", frames, raw=True)
    data = bytearray(path.read_bytes())
    segment = data.index(bytes.fromhex("18538067"))
    assert data[segment + 4] == 0x01  # an eight-byte size, which all ones makes unknown
    data[segment + 4:segment + 12] = bytes.fromhex("01ffffffffffffff")
    path.write_bytes(bytes(data))
    recording = open_recording(_cut(path, frames_kept=22, inside_a_frame=True))
    assert recording.n_frames == 22
    np.testing.assert_array_equal(_read(recording), frames[:22])


# --- metadata.json ---------------------------------------------------------------------------------------


def test_a_dat_beside_a_metadata_json_that_is_not_json_names_the_file_and_line(tmp_path, frames):
    path = write_dat(tmp_path / "depth.dat", frames)
    (tmp_path / "metadata.json").write_text('{\n  "SubjectName": "mouse",\n  "IsLittleEndian": true,\n}\n')
    with pytest.raises(MetadataError) as raised:
        open_recording(path)
    error = raised.value
    assert error.message.startswith(f"{tmp_path / 'metadata.json'} could not be read as JSON: ")
    assert "at line 4, column 1." in error.message
    assert "move it out of the recording's folder" in error.fix


@pytest.mark.parametrize("text, held", [(b"[512, 424]", "a list"), (b"\xff\xfe\x00", "not text")])
def test_a_metadata_json_that_is_not_an_object_says_what_it_holds(tmp_path, frames, text, held):
    path = write_dat(tmp_path / "depth.dat", frames)
    (tmp_path / "metadata.json").write_bytes(text)
    with pytest.raises(MetadataError, match=held):
        open_recording(path)


def test_a_tarball_whose_metadata_json_is_not_json_says_it_is_inside(tmp_path, frames):
    import io
    import tarfile

    path = tmp_path / "session.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in (("depth.dat", frames.astype("<u2").tobytes()), ("metadata.json", b'{"a": 1,}')):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    with pytest.raises(MetadataError) as raised:
        open_recording(path)
    assert raised.value.message.startswith(f"The metadata.json inside {path} could not be read as JSON: ")
    assert "line 1, column 9" in raised.value.message
    assert raised.value.fix.startswith("unpack the archive, correct its metadata.json")


def _real(kind):
    path = REAL[kind]
    if not path.exists():
        pytest.skip(f"the real {kind} recording {path} is not on this machine")
    return open_recording(path)


def test_a_real_kinect_avi_reads_30_frames_from_the_start_and_from_frame_100():
    recording = _real("avi")
    assert (recording.width, recording.height, recording.n_frames, recording.fps) == (512, 424, 35964, 30.0)
    head = _read(recording, 0, 30)
    later = _read(recording, 100, 103)
    assert head.shape == (30, 424, 512) and 600 < np.median(head[head > 0]) < 700
    np.testing.assert_array_equal(_read(recording, 25, 30), head[25:])
    assert later.shape == (3, 424, 512)


def test_a_real_dat_reads_30_frames_and_samples_20():
    recording = _real("dat")
    assert (recording.width, recording.height, recording.n_frames) == (512, 424, 900)
    head = _read(recording, 0, 30)
    indices, sampled = recording.sample(20)
    np.testing.assert_array_equal(sampled[0], head[0])
    assert len(indices) == 20 and indices[-1] == 899


def test_a_real_azure_mkv_reads_its_raw_depth_track_and_calibration():
    recording = _real("mkv")
    assert (recording.width, recording.height, recording.depth_mode) == (640, 576, "NFOV_UNBINNED")
    assert recording.calibration and b"CALIBRATION_CameraPurposeDepth" in recording.calibration
    head = _read(recording, 0, 30)
    assert head.shape == (30, 576, 640) and 300 < np.median(head[head > 0]) < 2500
    indices, sampled = recording.sample(10)
    assert len(indices) == 10 and sampled.shape == (10, 576, 640)


def test_a_real_tarball_reads_the_same_frames_as_its_unpacked_dat():
    recording = _real("tar")
    unpacked = _real("dat")
    np.testing.assert_array_equal(_read(recording, 0, 30), _read(unpacked, 0, 30))


# -- the stop event ---------------------------------------------------------------------------------------------------

_NAMES = {"write_dat": "depth.dat", "write_avi": "depth.avi", "write_tar": "s.tar.gz", "write_mkv": "rec.mkv"}


@pytest.mark.parametrize("writer", [write_dat, write_avi, write_tar, write_mkv])
@pytest.mark.parametrize("start", [0, 13])
def test_the_frames_end_with_no_error_once_their_stop_event_is_set(tmp_path, frames, writer, start):
    recording = open_recording(writer(tmp_path / _NAMES[writer.__name__], frames))
    stop = threading.Event()
    got = []
    for index, frame in recording.frames(start, stop_event=stop):
        got.append(index)
        np.testing.assert_array_equal(frame, frames[index])
        if len(got) == 5:
            stop.set()
    assert got == list(range(start, start + 5))


@pytest.mark.parametrize("writer", [write_dat, write_avi, write_tar, write_mkv])
def test_a_stop_event_set_before_the_first_frame_reads_none(tmp_path, frames, writer):
    """A ``.tar.gz`` stops while it is still reading its way to the start frame, a video while decoding forward
    from the keyframe before it."""
    recording = open_recording(writer(tmp_path / _NAMES[writer.__name__], frames))
    stop = threading.Event()
    stop.set()
    assert list(recording.frames(30, stop_event=stop)) == []


def test_a_real_azure_mkv_raw_track_ends_once_its_stop_event_is_set():
    """From the first frame: a later start would list the timestamps of all 159 GB first."""
    recording = _real("mkv")
    stop = threading.Event()
    got = []
    for index, _ in recording.frames(0, 40, stop_event=stop):
        got.append(index)
        if len(got) == 3:
            stop.set()
    assert got == [0, 1, 2]
