"""One recording extracted end to end (``moseq2_extract.depth.run``), on both tracks.

The recording is ``extract_projects.walking_recording``: an animal walking a circle in a synthetic
arena, written as an ``.avi`` with its timestamps. The segmenter and the head and tail network run for
real; the cable model stands in as ``cable_scenes.StubSession`` and the network is never reached.

Checked here: the three files an extraction writes and the layout of ``results.h5`` (frames, masks,
17 scalars, timestamps with their unit, flips False on every frame, even on the cabled track's frames
whose heading points against the body axis, metadata, the record), that every per-frame dataset holds
one row per frame extracted, that ``results.mp4`` plays in a browser (H.264, yuv420p), that two runs
write the same frames and scalars to the bit and that a Stop or a failure leaves the folder's previous
outputs as they were and no temporary file (each on both tracks), that a Stop ends the run with no
reader or writer thread left running, even while the reader is still on its way to the first frame,
and that the writer drops what is still queued after one, which frames ``frame_range`` picks,
what happens when the timestamps and the frames differ in number (a second of frames past the last
timestamp left out, one frame more stopping the extraction before a frame is read, extra timestamps
unused), that an Azure Kinect ``.mkv`` extracted for its first frames reads none past them and records the
frames it holds at least, while one extracted whole records its frame count, reads each frame past those
timed before the pass once and writes the same outputs as one counted first, and writes every frame it
holds and no more when its file states a wrong length, from a start trim, or asked for more frames than
it holds; the timestamp rule's three cases on an ``.mkv`` with a timestamp file, the error coming once the
pass has read up to the last timestamp and leaving nothing behind; and the preview's clip.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from cable_scenes import StubSession
from extract_projects import walking_recording
from moseq2_common.errors import StepStopped
from moseq2_extract.depth import loop, models
from moseq2_extract.depth import run as depth_run
from moseq2_extract.depth.output import FLIPS_DESCRIPTION

N_FRAMES = 40
SCALARS = ("centroid_x_px", "centroid_y_px", "velocity_2d_px", "velocity_3d_px", "width_px", "length_px",
           "area_px", "centroid_x_mm", "centroid_y_mm", "velocity_2d_mm", "velocity_3d_mm", "width_mm",
           "length_mm", "area_mm", "height_ave_mm", "angle", "velocity_theta")
OUTPUTS = ("results.h5", "results.mp4", "results_qc.png")


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    return walking_recording(tmp_path_factory.mktemp("walking") / "session", "avi", N_FRAMES)


@pytest.fixture
def cable_model(monkeypatch):
    """The cable model's session stood in for; the network is never reached."""
    real = models.session

    def session(key, threads, **kwargs):
        return StubSession() if key == "cable_refiner" else real(key, threads, **kwargs)

    monkeypatch.setattr(models, "session", session)
    monkeypatch.setattr(models, "_download", lambda *a: pytest.fail("reached the network"))


def options(tethered=False, frame_trim=(0, 0), num_frames=None, threads=2):
    from moseq2_extract.options import ExtractOptions

    return ExtractOptions(tethered=tethered, frame_trim=frame_trim, num_frames=num_frames, threads=threads)


def extract(recording, folder, **kwargs):
    return depth_run.extract(recording, folder, options(**kwargs), uuid="uuid-walking")


def contents(h5):
    with h5py.File(h5, "r") as f:
        return (f["frames"][()], f["frames_mask"][()], {name: f[f"scalars/{name}"][()] for name in SCALARS},
                f["metadata/extraction/flips"][()])


@pytest.fixture(scope="module")
def untethered(recording, tmp_path_factory):
    folder = tmp_path_factory.mktemp("untethered")
    return extract(recording, folder)


@pytest.mark.parametrize("tethered", [False, True], ids=["untethered", "cabled"])
def test_an_extraction_writes_its_three_files_with_one_row_per_frame(recording, tmp_path, tethered, request):
    from moseq2_common.records import read_record

    if tethered:
        request.getfixturevalue("cable_model")
    h5 = extract(recording, tmp_path, tethered=tethered)

    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(OUTPUTS)
    with h5py.File(h5, "r") as f:
        assert f["frames"].dtype == np.uint8 and f["frames"].shape == (N_FRAMES, 80, 80)
        assert f["frames_mask"].dtype == bool and f["frames_mask"].shape == (N_FRAMES, 80, 80)
        assert sorted(f["scalars"]) == sorted(SCALARS)
        for name in SCALARS:
            assert f[f"scalars/{name}"].shape == (N_FRAMES,), name
            assert f[f"scalars/{name}"].attrs["description"], name
        assert f["timestamps"].shape == (N_FRAMES,)
        assert f["timestamps"].attrs["unit"] == "milliseconds"
        flips = f["metadata/extraction/flips"]
        assert flips.dtype == bool and flips.shape == (N_FRAMES,) and not flips[()].any()
        assert flips.attrs["description"] == FLIPS_DESCRIPTION
        if tethered:  # here the walking animal's heading points against its body axis on some frames
            assert json.loads(f["metadata/extraction/qc"].attrs["summary"])["heading_flips"] > 0
        assert f["metadata/uuid"][()].decode() == "uuid-walking"
        assert f["metadata/fps"][()] == pytest.approx(30.0, rel=1e-3)
        assert f["metadata/extraction/roi"].ndim == 2 and f["metadata/extraction/roi"][()].any()
        assert list(f["metadata/extraction/first_frame_idx"][()]) == [0]
        assert list(f["metadata/extraction/last_frame_idx"][()]) == [N_FRAMES]
        probe = dict(f["metadata/extraction/probe"].attrs)
        assert probe["crop_size_px"] == 80 and probe["pixel_size_mm"] > 0
        assert "acquisition" in f["metadata"]
        for name in f["metadata/extraction/qc"]:
            assert len(f[f"metadata/extraction/qc/{name}"]) == N_FRAMES, name
        found = f["frames"][()].reshape(N_FRAMES, -1).max(axis=1) > 0
    assert found.mean() > 0.9, "the animal is in nearly every frame"
    record = read_record(h5)
    options_recorded = record["options"]
    assert options_recorded["tethered"] is tethered
    assert options_recorded["models"] == depth_run.model_fingerprints(tethered)
    assert (options_recorded["first_frame"], options_recorded["last_frame"]) == (0, N_FRAMES)


def test_the_movie_plays_in_a_browser(untethered):
    import av

    with av.open(str(Path(untethered).with_suffix(".mp4"))) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == "h264"
        assert stream.codec_context.pix_fmt == "yuv420p"
        assert stream.codec_context.width % 2 == 0 and stream.codec_context.height % 2 == 0
        assert sum(1 for _ in container.decode(stream)) == N_FRAMES


@pytest.mark.parametrize("tethered", [False, True], ids=["untethered", "cabled"])
def test_two_runs_write_the_same_frames_and_scalars_to_the_bit(recording, tmp_path, tethered, request):
    if tethered:
        request.getfixturevalue("cable_model")
    first = extract(recording, tmp_path / "first", tethered=tethered)
    again = extract(recording, tmp_path / "again", tethered=tethered)

    (frames_a, masks_a, scalars_a, flips_a), (frames_b, masks_b, scalars_b, flips_b) = (contents(first),
                                                                                        contents(again))
    np.testing.assert_array_equal(frames_a, frames_b)
    np.testing.assert_array_equal(masks_a, masks_b)
    np.testing.assert_array_equal(flips_a, flips_b)
    for name in SCALARS:
        np.testing.assert_array_equal(scalars_a[name], scalars_b[name], err_msg=name)


def _listing(folder):
    return {p.name: p.read_bytes() for p in Path(folder).iterdir()}


@pytest.mark.parametrize("tethered", [False, True], ids=["untethered", "cabled"])
def test_a_stop_leaves_the_previous_outputs_as_they_were(recording, tmp_path, monkeypatch, tethered, request):
    if tethered:
        request.getfixturevalue("cable_model")
    extract(recording, tmp_path, num_frames=20, tethered=tethered)
    before = _listing(tmp_path)
    calls = []

    def stop_at_the_tenth_frame():
        calls.append(1)
        if len(calls) == 10:
            raise StepStopped("asked to stop")

    monkeypatch.setattr("moseq2_extract.depth.loop.checkpoint", stop_at_the_tenth_frame)
    with pytest.raises(StepStopped):
        extract(recording, tmp_path, tethered=tethered)

    assert _listing(tmp_path) == before
    assert sorted(before) == sorted(OUTPUTS)


def _extraction_threads():
    return sorted(t.name for t in threading.enumerate() if t.name.startswith("moseq2-extract-") and t.is_alive())


@pytest.mark.parametrize("tethered", [False, True], ids=["untethered", "cabled"])
def test_a_stop_mid_recording_leaves_no_reader_or_writer_thread(recording, tmp_path, monkeypatch, tethered, request):
    if tethered:
        request.getfixturevalue("cable_model")
    calls = []

    def stop_at_the_twentieth_frame():
        calls.append(1)
        if len(calls) == 20:
            raise StepStopped("asked to stop")

    monkeypatch.setattr("moseq2_extract.depth.loop.checkpoint", stop_at_the_twentieth_frame)
    with pytest.raises(StepStopped):
        extract(recording, tmp_path, tethered=tethered)
    assert _extraction_threads() == []


class _SlowRecording:
    """A recording whose reader spends ``delay`` seconds on its way to the first frame (a ``.tar.gz`` read from
    its start, say), checking the stop event it is handed as a reader does."""

    def __init__(self, delay):
        self.delay = delay
        self.handed_event = None
        self.stopped_on_the_way = False

    def frames(self, start, stop, threads=2, *, stop_event=None):
        self.handed_event = stop_event

        def read():
            t0 = time.monotonic()
            while time.monotonic() - t0 < self.delay:
                if stop_event is not None and stop_event.wait(0.01):
                    self.stopped_on_the_way = True
                    return
            for k in range(start, stop):
                yield k, np.zeros((4, 4), dtype=np.uint16)
        return read()


class _CommitEach:
    def __init__(self, out):
        self.out = out

    def run(self, frames):
        for k, raw in frames:
            self.out.commit(k, raw, 0.0, None, None)


def _pass_one():
    return loop.Pass1(None, SimpleNamespace(append=lambda *args: None), loop.Writer())


def test_a_stop_lands_while_the_reader_is_still_on_its_way_to_the_first_frame(monkeypatch):
    def stop():
        raise StepStopped("asked to stop")

    monkeypatch.setattr(loop, "checkpoint", stop)
    recording = _SlowRecording(delay=60.0)
    out = _pass_one()
    t0 = time.monotonic()
    with pytest.raises(StepStopped):
        loop.stream(recording, 0, 10, _CommitEach(out), out, threads=1)
    assert time.monotonic() - t0 < 5.0
    assert recording.stopped_on_the_way
    assert _extraction_threads() == []


def test_the_loop_asks_whether_to_stop_while_it_waits_for_the_reader():
    asked = []
    recording = _SlowRecording(delay=1.2)
    reader = loop.Prefetch(recording, 0, 3, threads=1, waiting=lambda: asked.append(1))
    try:
        got = [k for k, _ in reader]
    finally:
        reader.close()
    assert got == [0, 1, 2] and len(asked) >= 2
    assert isinstance(recording.handed_event, threading.Event) and recording.handed_event.is_set()


def test_after_a_stop_the_writer_drops_the_calls_still_queued():
    release = threading.Event()
    done = []
    writer = loop.Writer(depth=16)
    writer.submit(release.wait)
    for k in range(10):
        writer.submit(done.append, k)
    threading.Timer(0.2, release.set).start()
    writer.close(raise_error=False)
    assert done == [] and not writer._thread.is_alive()

    finished = loop.Writer(depth=16)
    for k in range(10):
        finished.submit(done.append, k)
    finished.close()
    assert done == list(range(10))


@pytest.mark.parametrize("tethered", [False, True], ids=["untethered", "cabled"])
def test_a_failure_leaves_no_output(recording, tmp_path, monkeypatch, tethered, request):
    if tethered:
        request.getfixturevalue("cable_model")

    def broken(*args, **kwargs):
        raise RuntimeError("the second pass failed")

    monkeypatch.setattr(depth_run, "second_pass", broken)
    with pytest.raises(RuntimeError, match="the second pass failed"):
        extract(recording, tmp_path, tethered=tethered)

    assert list(tmp_path.iterdir()) == []


def test_trimmed_frames_are_left_out_of_every_per_frame_dataset(recording, untethered, tmp_path):
    h5 = extract(recording, tmp_path, frame_trim=(5, 3))

    with h5py.File(h5, "r") as f, h5py.File(untethered, "r") as whole:
        assert f["frames"].shape[0] == N_FRAMES - 8
        np.testing.assert_array_equal(f["timestamps"][()], whole["timestamps"][5:N_FRAMES - 3])
        for name in SCALARS:
            assert f[f"scalars/{name}"].shape == (N_FRAMES - 8,), name
        assert (list(f["metadata/extraction/first_frame_idx"][()]),
                list(f["metadata/extraction/last_frame_idx"][()])) == ([5], [N_FRAMES - 3])


@pytest.mark.parametrize("n_total, trim, num_frames, expected", [
    (100, (0, 0), None, (0, 100)),
    (100, (10, 5), None, (10, 95)),
    (100, (10, 5), 30, (10, 25)),
    (100, (0, 0), 30, (0, 30)),
    (100, (60, 60), None, (60, 100)),  # an end trim that would leave nothing is ignored
    (100, (100, 0), None, (0, 100)),  # and so is a start trim of every frame
])
def test_frame_range_takes_the_first_frames_then_trims(n_total, trim, num_frames, expected):
    assert depth_run.frame_range(n_total, trim, num_frames) == expected


def test_frame_range_takes_every_frame_when_asked_for_more_and_says_so():
    from moseq2_common.report import reporting
    from reporting import CollectingReporter

    reporter = CollectingReporter()
    with reporting(reporter):
        assert depth_run.frame_range(50, (0, 0), 80, "rec.avi") == (0, 50)
    assert reporter.warnings == ["rec.avi has 50 frames, fewer than the 80 `extract.num_frames` asks for, so all "
                                 "50 are extracted."]


def _with_timestamps(recording, folder, n):
    """A copy of ``recording``'s folder at ``folder`` whose ``depth_ts.txt`` holds ``n`` timestamps; the copy's
    recording."""
    import shutil

    from depth_scenes import timestamps_text

    shutil.copytree(Path(recording).parent, folder)
    (folder / "depth_ts.txt").write_text(timestamps_text(n))
    return folder / Path(recording).name


def test_frames_up_to_one_second_past_the_last_timestamp_are_left_out(recording, tmp_path):
    """30 frames past the last timestamp, one second at 30 frames a second: the extraction takes the frames up to
    the last timestamp, and ``frame_trim``'s end trim counts back from there."""
    from moseq2_common.records import read_record
    from moseq2_common.report import reporting
    from reporting import CollectingReporter

    short = _with_timestamps(recording, tmp_path / "short", N_FRAMES - 30)
    reporter = CollectingReporter()
    with reporting(reporter):
        h5 = extract(short, tmp_path / "out", frame_trim=(0, 2))

    assert reporter.warnings == [
        f"{short} has {N_FRAMES} frames but {short.parent / 'depth_ts.txt'} holds {N_FRAMES - 30} timestamps, so the "
        "last 30 frames after the last timestamp are left out of the extraction. A recording usually ends this way "
        "when the camera stopped while the timestamp file was being written; the frames before it are extracted as "
        "usual."]
    with h5py.File(h5, "r") as f:
        assert f["frames"].shape[0] == f["timestamps"].shape[0] == N_FRAMES - 30 - 2
    options_recorded = read_record(h5)["options"]
    assert (options_recorded["first_frame"], options_recorded["last_frame"]) == (0, N_FRAMES - 30 - 2)
    assert (options_recorded["frames_left_out"], options_recorded["timestamps_left_out"]) == (30, 0)


def test_more_than_one_second_past_the_last_timestamp_stops_before_any_frame_is_read(recording, tmp_path,
                                                                                     monkeypatch):
    from moseq2_extract.depth.timestamps import TimestampCountError

    short = _with_timestamps(recording, tmp_path / "short", N_FRAMES - 31)
    monkeypatch.setattr(depth_run, "_scene", lambda *a, **k: pytest.fail("read the recording's frames"))

    with pytest.raises(TimestampCountError, match=f"holds {N_FRAMES - 31} timestamps, 31 fewer"):
        extract(short, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_timestamps_past_the_last_frame_are_left_unused(recording, tmp_path):
    from moseq2_common.records import read_record
    from moseq2_common.report import reporting
    from reporting import CollectingReporter

    long = _with_timestamps(recording, tmp_path / "long", N_FRAMES + 5)
    reporter = CollectingReporter()
    with reporting(reporter):
        h5 = extract(long, tmp_path / "out")

    depth_ts = long.parent / "depth_ts.txt"
    assert reporter.warnings == [
        f"{depth_ts} holds {N_FRAMES + 5} timestamps for the {N_FRAMES} frames of {long}, so the last 5 are not used. "
        f"If {depth_ts} belongs to another recording, put the recording's own timestamp file beside it and extract "
        "it again."]
    with h5py.File(h5, "r") as f:
        assert f["frames"].shape[0] == f["timestamps"].shape[0] == N_FRAMES
    assert read_record(h5)["options"]["timestamps_left_out"] == 5


MKV_FRAMES = 60


@pytest.fixture(scope="module")
def azure_recording(tmp_path_factory):
    """The walking recording as an Azure Kinect ``.mkv``: raw depth samples, one frame a packet, so how far a read
    went is exact, and its own frame times with no timestamp file."""
    return walking_recording(tmp_path_factory.mktemp("azure") / "session", "mkv", MKV_FRAMES, raw=True)


def _pts(i, fps=30):
    """The time ``depth_scenes.write_mkv`` stamps on frame ``i``, ms."""
    return round(i * 1000 / fps)


@pytest.fixture
def sampled_by_seeking(monkeypatch):
    """Stage 1's samples counting nothing, as a long recording's (``depth_scenes.sample_without_counting``)."""
    from depth_scenes import sample_without_counting

    sample_without_counting(monkeypatch)


def _recording_facts(h5):
    from moseq2_common.records import read_record

    return next(i for i in read_record(h5)["inputs"] if isinstance(i, dict) and i["path"].endswith("depth.mkv"))


@pytest.mark.usefixtures("sampled_by_seeking")
def test_an_mkv_extraction_of_its_first_frames_reads_no_frame_past_them(azure_recording, tmp_path, monkeypatch):
    """Sampling reads across the whole recording, as it does for every kind; nothing else reads past frame 24, so
    the frames are not counted to the end and the record says how many there are at least."""
    from depth_scenes import log_depth_reads

    read = log_depth_reads(monkeypatch, sampling=False)
    h5 = extract(azure_recording, tmp_path, num_frames=25)

    assert max(read) == _pts(24)
    with h5py.File(h5, "r") as f:
        assert f["frames"].shape[0] == 25
        np.testing.assert_allclose(f["timestamps"][()], [_pts(i) for i in range(25)])
        assert f["metadata/fps"][()] == pytest.approx(30.0, rel=1e-3)
    facts = _recording_facts(h5)
    assert facts["frame_count_at_least"] == 25 and "frame_count" not in facts


def test_an_mkv_extraction_of_every_frame_records_its_frame_count(azure_recording, tmp_path):
    h5 = extract(azure_recording, tmp_path)

    with h5py.File(h5, "r") as f:
        assert f["frames"].shape[0] == MKV_FRAMES
        np.testing.assert_allclose(f["timestamps"][()], [_pts(i) for i in range(MKV_FRAMES)])
    facts = _recording_facts(h5)
    assert facts["frame_count"] == MKV_FRAMES and "frame_count_at_least" not in facts


TIMED = 10  # frames timed before the pass, fewer than the recording holds so the pass counts the rest


def _counted_first(monkeypatch):
    """Every ``.mkv`` counted to its end before the streaming pass, as when its count is needed first."""
    real = depth_run.prepare
    monkeypatch.setattr(depth_run, "prepare", lambda *a, **k: real(*a, **{**k, "count_in_pass": False}))


@pytest.mark.usefixtures("sampled_by_seeking")
@pytest.mark.parametrize("tethered", [False, True], ids=["untethered", "cabled"])
def test_a_whole_mkv_extraction_reads_each_frame_past_the_timed_ones_once(azure_recording, tmp_path, monkeypatch,
                                                                          tethered, request):
    """Its frames are counted, and their times kept, as the streaming pass reads them, and the outputs are the same
    to the bit as an extraction that counts the recording first."""
    from collections import Counter

    from depth_scenes import log_depth_reads

    if tethered:
        request.getfixturevalue("cable_model")
    monkeypatch.setattr(depth_run, "TIMED_FRAMES", TIMED)
    with monkeypatch.context() as logging:
        read = log_depth_reads(logging, sampling=False)
        h5 = extract(azure_recording, tmp_path / "in-pass", tethered=tethered)
    _counted_first(monkeypatch)
    reference = extract(azure_recording, tmp_path / "counted-first", tethered=tethered)

    assert Counter(read) == {_pts(i): 2 if i < TIMED else 1 for i in range(MKV_FRAMES)}
    got, want = contents(h5), contents(reference)
    for a, b in zip(got[:2], want[:2]):
        np.testing.assert_array_equal(a, b)
    for name in SCALARS:
        np.testing.assert_array_equal(got[2][name], want[2][name], err_msg=name)
    with h5py.File(h5, "r") as f, h5py.File(reference, "r") as g:
        np.testing.assert_array_equal(f["timestamps"][()], g["timestamps"][()])
        assert f["metadata/fps"][()] == g["metadata/fps"][()]
    assert _recording_facts(h5)["frame_count"] == MKV_FRAMES


@pytest.mark.usefixtures("sampled_by_seeking")
@pytest.mark.parametrize("stated", [20, 200], ids=["states-too-few", "states-too-many"])
@pytest.mark.parametrize("tethered", [False, True], ids=["untethered", "cabled"])
def test_an_mkv_that_states_a_wrong_length_writes_every_frame_it_holds_and_no_more(azure_recording, tmp_path,
                                                                                   monkeypatch, stated, tethered,
                                                                                   request):
    """The pass sizes its bar and its columns from the length the file states, and the outputs hold the frames
    read."""
    import dataclasses

    from moseq2_extract.depth import reader

    if tethered:
        request.getfixturevalue("cable_model")
    real = reader.open_recording
    monkeypatch.setattr(depth_run, "open_recording",
                        lambda *a, **k: dataclasses.replace(real(*a, **k), n_frames_hint=stated))
    monkeypatch.setattr(depth_run, "TIMED_FRAMES", TIMED)
    h5 = extract(azure_recording, tmp_path, tethered=tethered)

    with h5py.File(h5, "r") as f:
        assert f["frames"].shape[0] == f["frames_mask"].shape[0] == MKV_FRAMES
        for name in SCALARS:
            assert f[f"scalars/{name}"].shape == (MKV_FRAMES,), name
        np.testing.assert_allclose(f["timestamps"][()], [_pts(i) for i in range(MKV_FRAMES)])
        assert (f["frames"][()].reshape(MKV_FRAMES, -1).max(axis=1) > 0).all()
    assert _recording_facts(h5)["frame_count"] == MKV_FRAMES


@pytest.mark.usefixtures("sampled_by_seeking")
def test_an_mkv_extraction_from_a_start_trim_past_the_timed_frames_counts_on_from_there(azure_recording, tmp_path,
                                                                                        monkeypatch):
    monkeypatch.setattr(depth_run, "TIMED_FRAMES", TIMED)
    h5 = extract(azure_recording, tmp_path, frame_trim=(15, 0))

    with h5py.File(h5, "r") as f:
        assert f["frames"].shape[0] == MKV_FRAMES - 15
        np.testing.assert_allclose(f["timestamps"][()], [_pts(i) for i in range(15, MKV_FRAMES)])
        assert (list(f["metadata/extraction/first_frame_idx"][()]),
                list(f["metadata/extraction/last_frame_idx"][()])) == ([15], [MKV_FRAMES])
    assert _recording_facts(h5)["frame_count"] == MKV_FRAMES


@pytest.mark.usefixtures("sampled_by_seeking")
def test_an_mkv_extraction_asked_for_more_frames_than_it_holds_says_so_once_it_has_read_them(azure_recording,
                                                                                             tmp_path, monkeypatch):
    from moseq2_common.report import reporting
    from reporting import CollectingReporter

    monkeypatch.setattr(depth_run, "TIMED_FRAMES", TIMED)
    reporter = CollectingReporter()
    with reporting(reporter):
        h5 = extract(azure_recording, tmp_path, num_frames=80)

    assert reporter.warnings == [f"{azure_recording} has {MKV_FRAMES} frames, fewer than the 80 `extract.num_frames` "
                                 f"asks for, so all {MKV_FRAMES} are extracted."]
    with h5py.File(h5, "r") as f:
        assert f["frames"].shape[0] == MKV_FRAMES
    assert _recording_facts(h5)["frame_count"] == MKV_FRAMES


@pytest.mark.usefixtures("sampled_by_seeking")
def test_an_mkv_with_more_timestamps_than_frames_leaves_the_rest_unused(azure_recording, tmp_path, monkeypatch):
    from moseq2_common.records import read_record
    from moseq2_common.report import reporting
    from reporting import CollectingReporter

    monkeypatch.setattr(depth_run, "TIMED_FRAMES", TIMED)
    long = _with_timestamps(azure_recording, tmp_path / "long", MKV_FRAMES + 5)
    reporter = CollectingReporter()
    with reporting(reporter):
        h5 = extract(long, tmp_path / "out")

    depth_ts = long.parent / "depth_ts.txt"
    assert reporter.warnings == [
        f"{depth_ts} holds {MKV_FRAMES + 5} timestamps for the {MKV_FRAMES} frames of {long}, so the last 5 are not "
        f"used. If {depth_ts} belongs to another recording, put the recording's own timestamp file beside it and "
        "extract it again."]
    with h5py.File(h5, "r") as f:
        assert f["frames"].shape[0] == f["timestamps"].shape[0] == MKV_FRAMES
    assert read_record(h5)["options"]["timestamps_left_out"] == 5
    assert _recording_facts(h5)["frame_count"] == MKV_FRAMES


@pytest.mark.usefixtures("sampled_by_seeking")
def test_an_mkv_ending_up_to_one_second_past_its_last_timestamp_leaves_those_frames_out(azure_recording, tmp_path,
                                                                                        monkeypatch):
    """The pass reads up to the last timestamp, and the frames after it are counted, not read, once it ends."""
    from depth_scenes import log_depth_reads
    from moseq2_common.records import read_record
    from moseq2_common.report import reporting
    from reporting import CollectingReporter

    monkeypatch.setattr(depth_run, "TIMED_FRAMES", TIMED)
    short = _with_timestamps(azure_recording, tmp_path / "short", MKV_FRAMES - 30)
    read = log_depth_reads(monkeypatch, sampling=False)
    reporter = CollectingReporter()
    with reporting(reporter):
        h5 = extract(short, tmp_path / "out")

    assert reporter.warnings == [
        f"{short} has {MKV_FRAMES} frames but {short.parent / 'depth_ts.txt'} holds {MKV_FRAMES - 30} timestamps, so "
        "the last 30 frames after the last timestamp are left out of the extraction. A recording usually ends this "
        "way when the camera stopped while the timestamp file was being written; the frames before it are extracted "
        "as usual."]
    assert _pts(0) in read and max(read) == _pts(MKV_FRAMES - 1)
    with h5py.File(h5, "r") as f:
        assert f["frames"].shape[0] == f["timestamps"].shape[0] == MKV_FRAMES - 30
    options_recorded = read_record(h5)["options"]
    assert (options_recorded["first_frame"], options_recorded["last_frame"]) == (0, MKV_FRAMES - 30)
    assert (options_recorded["frames_left_out"], options_recorded["timestamps_left_out"]) == (30, 0)
    assert _recording_facts(h5)["frame_count"] == MKV_FRAMES


@pytest.mark.usefixtures("sampled_by_seeking")
def test_an_mkv_ending_more_than_one_second_past_its_last_timestamp_stops_at_the_end_of_the_pass(
        azure_recording, tmp_path, monkeypatch):
    """No timestamp is made up: the error comes once the pass has read up to the last timestamp, says the count is
    a lower bound found then, and nothing the extraction wrote is left behind."""
    from moseq2_extract.depth.timestamps import TimestampCountError

    monkeypatch.setattr(depth_run, "TIMED_FRAMES", TIMED)
    short = _with_timestamps(azure_recording, tmp_path / "short", MKV_FRAMES - 31)
    with pytest.raises(TimestampCountError) as raised:
        extract(short, tmp_path / "out")

    assert str(raised.value).startswith(
        f"{short} has at least {MKV_FRAMES} frames but {short.parent / 'depth_ts.txt'} holds {MKV_FRAMES - 31} "
        "timestamps, at least 31 fewer.")
    assert str(raised.value).endswith("found only once it had read the recording up to the last timestamp; nothing "
                                      "it wrote was kept.")
    # On NFS a file deleted a moment after it was closed can linger as an .nfs file until the close completes.
    assert [p.name for p in (tmp_path / "out").iterdir() if not p.name.startswith(".nfs")] == []


def test_columns_resized_keep_the_frames_they_hold_and_start_the_rest_empty():
    columns = loop.Columns(3)
    columns.x_mm[:] = [1.0, 2.0, 3.0]
    columns.found[:] = True

    columns.resize(5)
    assert columns.n == 5 and all(len(values) == 5 for values in columns.as_dict().values())
    np.testing.assert_array_equal(columns.x_mm[:3], [1.0, 2.0, 3.0])
    for name, values in columns.as_dict().items():
        np.testing.assert_array_equal(values[3:], loop.Columns(2).as_dict()[name], err_msg=name)

    columns.resize(2)
    assert columns.n == 2 and columns.found.tolist() == [True, True]
    np.testing.assert_array_equal(columns.x_mm, [1.0, 2.0])


@pytest.mark.parametrize("trim, num_frames, setting", [((-1, 0), None, "extract.frame_trim"),
                                                        ((0, 0), 0, "extract.num_frames")])
def test_frame_range_refuses_a_negative_trim_or_no_frames(trim, num_frames, setting):
    with pytest.raises(depth_run.FrameRangeError) as raised:
        depth_run.frame_range(100, trim, num_frames, "rec.avi")
    assert "rec.avi" in str(raised.value)
    assert f"`{setting}`" in raised.value.fix


def test_the_preview_clip_extracts_the_seconds_asked_for_and_writes_nothing(recording, untethered):
    before = sorted(p.name for p in Path(recording).parent.iterdir())

    clip = depth_run.preview_clip(recording, 10, seconds=0.5, margin=0.2)

    assert list(clip.frames) == list(range(10, 25))
    assert clip.fps == pytest.approx(30.0, rel=1e-3)
    assert clip.final.shape == (15, 80, 80) and clip.final.dtype == np.uint8
    assert clip.unrotated.shape == (15, 80, 80)
    assert clip.overlay.shape[0] == 15 and clip.overlay.shape[-1] == 3
    for name, values in clip.traces.items():
        assert len(values) == 15, name
    assert sorted(p.name for p in Path(recording).parent.iterdir()) == before
    with h5py.File(untethered, "r") as f:
        whole = f["frames"][10:25]
    shown = clip.final.reshape(15, -1).max(axis=1) > 0
    assert shown.all() and (whole.reshape(15, -1).max(axis=1) > 0).all()


def test_each_track_runs_on_its_own_model_files():
    assert set(depth_run.model_fingerprints(False)) == {"segmenter", "flip", "flip_calibration"}
    assert set(depth_run.model_fingerprints(True)) == {"segmenter", "flip", "flip_calibration", "cable_refiner"}
    assert depth_run.model_fingerprints(True)["cable_refiner"] == models.MODELS["cable_refiner"].sha256
