"""One recording extracted end to end (``moseq2_extract.depth.run``), on both tracks.

The recording is ``extract_projects.walking_recording``: an animal walking a circle in a synthetic
arena, written as an ``.avi`` with its timestamps. The segmenter and the head and tail network run for
real; the cable model stands in as ``cable_scenes.StubSession`` and the network is never reached.

Checked here: the three files an extraction writes and the layout of ``results.h5`` (frames, masks,
17 scalars, timestamps with their unit, flips False on every frame, even on the cabled track's frames
whose heading points against the body axis, metadata, the record), that every per-frame dataset holds
one row per frame extracted, that ``results.mp4`` plays in a browser (H.264, yuv420p), that two runs
write the same frames and scalars to the bit, that the recording's bar counts both passes and ends only
when the outputs are written, and that a Stop (in either pass) or a failure leaves the folder's previous
outputs as they were and no temporary file (each on both tracks), that an incomplete copy, a
``metadata.json`` that is not JSON and a rat on the cabled track each stop with what to do before an
output is written, that the same frames as an ``.avi`` and a ``.dat`` give the same background and probe,
that the contact sheet leaves the plotting backend alone, which frames ``frame_range`` picks,
what happens when the timestamps and the frames differ in number (a second of frames past the last
timestamp left out, one frame more stopping the extraction before a frame is read, extra timestamps
unused), that an Azure Kinect ``.mkv`` extracted for its first frames reads none past them and records the
frames it holds at least, while one extracted whole records its frame count, and the preview's clip.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from cable_scenes import StubSession
from extract_projects import walking_recording
from moseq2_common.errors import StepStopped
from moseq2_common.report import reporting
from moseq2_extract.depth import models
from moseq2_extract.depth import run as depth_run
from moseq2_extract.depth.loop import FIRST_PASS, PASSES, SECOND_PASS
from moseq2_extract.depth.output import FLIPS_DESCRIPTION
from reporting import Bar, CollectingReporter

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
    assert options_recorded["models"] == models.model_fingerprints(tethered)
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


SMALL_SLAB = 10  # the second pass's slab in the tests below, so the 40 frames take four slabs


def _small_slabs(monkeypatch, tethered):
    from moseq2_extract.depth.cable import repair

    monkeypatch.setattr(repair if tethered else depth_run, "SLAB_FRAMES", SMALL_SLAB)
    return N_FRAMES // SMALL_SLAB


class _ListingBar(Bar):
    """A bar that keeps each step it advances by, and lists its folder when it ends."""

    folder: Path = None
    listed: list = None
    steps: list = None

    def advance(self, n: int = 1) -> None:
        self.steps = [*(self.steps or []), n]
        super().advance(n)

    def __exit__(self, *exc):
        self.listed = sorted(p.name for p in self.folder.iterdir())
        super().__exit__(*exc)


@pytest.mark.parametrize("tethered", [False, True], ids=["untethered", "cabled"])
def test_each_pass_counts_the_frames_and_the_second_ends_once_the_outputs_are_written(recording, tmp_path,
                                                                                      monkeypatch, tethered, request):
    """Two bars, one after the other: the first pass a frame a step, the second a slab of frames a step."""
    if tethered:
        request.getfixturevalue("cable_model")
    slabs = _small_slabs(monkeypatch, tethered)
    bars = []

    class Watching(CollectingReporter):
        def progress(self, label, total=None, *, unit=""):
            bar = _ListingBar(label, total, unit)
            bar.folder = tmp_path
            bars.append(bar)
            return bar

    with reporting(Watching()):
        extract(recording, tmp_path, tethered=tethered)

    first, second = [b for b in bars if b.label in PASSES]
    assert (first.label, second.label) == (FIRST_PASS, SECOND_PASS)
    assert (first.unit, second.unit) == ("frames", "frames")
    assert (first.total, first.done, first.steps) == (N_FRAMES, N_FRAMES, [1] * N_FRAMES) and first.closed
    assert (second.total, second.done, second.steps) == (N_FRAMES, N_FRAMES, [SMALL_SLAB] * slabs) and second.closed
    assert {".results.partial.h5", ".results.partial.mp4", ".results.partial_qc.png"} <= set(second.listed)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(OUTPUTS)


@pytest.mark.parametrize("tethered", [False, True], ids=["untethered", "cabled"])
def test_a_stop_during_the_second_pass_stops_between_slabs(recording, tmp_path, monkeypatch, tethered, request):
    if tethered:
        request.getfixturevalue("cable_model")
    extract(recording, tmp_path, num_frames=20, tethered=tethered)
    before = _listing(tmp_path)
    _small_slabs(monkeypatch, tethered)

    class StopAfterTwoSlabs(CollectingReporter):
        def stop_requested(self):
            return any(bar.label == SECOND_PASS and bar.done >= 2 * SMALL_SLAB for bar in self.bars)

    reporter = StopAfterTwoSlabs()
    with reporting(reporter), pytest.raises(StepStopped):
        extract(recording, tmp_path, tethered=tethered)

    (bar,) = [b for b in reporter.bars if b.label == SECOND_PASS]
    assert bar.done == 2 * SMALL_SLAB and bar.closed
    assert _listing(tmp_path) == before


def _cut_after(path, frames_kept):
    """Cut the ``.avi`` at ``path`` just after its frame ``frames_kept`` ends, as a copy that did not finish."""
    import av

    with av.open(str(path)) as container:
        ends = [p.pos + p.size for p in container.demux(container.streams.video[0]) if p.size]
    path.write_bytes(path.read_bytes()[:ends[frames_kept - 1]])


@pytest.mark.parametrize("found", ["at-open", "while-reading"])
@pytest.mark.parametrize("tethered", [False, True], ids=["untethered", "cabled"])
def test_an_incomplete_copy_stops_with_both_counts_and_writes_nothing(tmp_path, monkeypatch, tethered, found,
                                                                      request):
    from moseq2_extract.depth import reader
    from moseq2_extract.depth.reader import IncompleteRecordingError

    if tethered:
        request.getfixturevalue("cable_model")
    path = walking_recording(tmp_path / "session", "avi", N_FRAMES)
    _cut_after(path, 22)
    if found == "while-reading":  # the check at open misses it
        monkeypatch.setattr(reader, "_riff_cut_short", lambda path: False)
    with pytest.raises(IncompleteRecordingError) as raised:
        extract(path, tmp_path / "out", tethered=tethered)

    assert raised.value.message.startswith(f"{path} ends after 22 frames, and its header says it holds 40.")
    assert raised.value.fix.startswith("copy the recording again")
    assert not (tmp_path / "out").exists() or list((tmp_path / "out").iterdir()) == []


def test_a_metadata_json_that_is_not_json_stops_before_a_frame_is_read(tmp_path, monkeypatch):
    from moseq2_extract.depth.reader import MetadataError

    path = walking_recording(tmp_path / "session", "avi", N_FRAMES)
    (path.parent / "metadata.json").write_text('{"SubjectName": "mouse", "SessionName": "s1",}')
    monkeypatch.setattr(depth_run, "_scene", lambda *a, **k: pytest.fail("read the recording's frames"))
    with pytest.raises(MetadataError) as raised:
        extract(path, tmp_path / "out")

    assert raised.value.message.startswith(f"{path.parent / 'metadata.json'} could not be read as JSON: ")
    assert "line 1, column 46" in raised.value.message
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("in_project", [False, True], ids=["standalone", "project"])
def test_a_rat_on_the_cabled_track_is_refused_in_the_words_of_how_it_was_run(recording, tmp_path, monkeypatch,
                                                                            in_project, cable_model):
    from dataclasses import replace

    from moseq2_common.project import Project
    from moseq2_common.records import start_record
    from moseq2_extract.depth import model_contract as mc
    from moseq2_extract.depth.cable.refiner import CableTrackScaleError
    from moseq2_extract.project import generate_config

    real = depth_run.prepare

    def a_rat(*args, **kwargs):
        prepared = real(*args, **kwargs)
        prepared.probe = replace(prepared.probe, grid_scale=mc.GRID_SCALE_RAT)
        return prepared

    monkeypatch.setattr(depth_run, "prepare", a_rat)
    record = None
    if in_project:
        generate_config(str(tmp_path / "config.yaml"), overwrite=True)
        record = start_record("extract", options(tethered=True), [], project=Project.at(tmp_path))
    with pytest.raises(CableTrackScaleError) as raised:
        depth_run.extract(recording, tmp_path / "out", options(tethered=True), record=record, uuid="uuid-walking")

    error = raised.value
    if in_project:
        assert "the project's Animals setting" in error.message
        assert error.fix.startswith("in Setup, set Animals to No cable")
    else:
        assert "`--cable` (or `tethered: true` in the `--config-file`)" in error.message
        assert error.command_line_fix.startswith("extract it again with `moseq2 standalone extract --no-cable`")
    assert not (tmp_path / "out").exists()


def test_the_same_frames_in_an_avi_and_a_dat_give_the_same_background_and_probe(tmp_path, monkeypatch):
    """With 40 background samples the 200-frame ``.avi`` is sampled by seeking to each frame, as a long
    recording is with 200."""
    monkeypatch.setattr(depth_run, "SAMPLE_FRAMES", 40)
    segmenter = models.session("segmenter", 2)
    avi = depth_run.prepare(walking_recording(tmp_path / "avi", "avi", 200), segmenter)
    dat = depth_run.prepare(walking_recording(tmp_path / "dat", "dat", 200), segmenter)

    np.testing.assert_array_equal(avi.sample_indices, np.unique(np.linspace(0, 199, 40, dtype=np.int64)))
    np.testing.assert_array_equal(avi.sample_indices, dat.sample_indices)
    np.testing.assert_array_equal(avi.samples, dat.samples)
    np.testing.assert_array_equal(avi.stage1.background.depth_mm, dat.stage1.background.depth_mm)
    np.testing.assert_array_equal(avi.stage1.arena.mask, dat.stage1.arena.mask)
    assert avi.probe == dat.probe


def test_the_contact_sheet_leaves_the_plotting_backend_alone(tmp_path):
    import matplotlib

    from moseq2_extract.depth.qc import contact_sheet

    before = matplotlib.get_backend()
    matplotlib.use("svg")
    try:
        qc = {"found": np.ones(4, bool), "segmentation_probability": np.full(4, 0.9),
              "heading_confidence": np.full(4, 0.8)}
        contact_sheet(tmp_path / "sheet.png", np.zeros((2, 80, 80), np.uint8), np.array([0, 2]), qc, fps=30.0,
                      title="rec")
        assert matplotlib.get_backend() == "svg"
        assert (tmp_path / "sheet.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        matplotlib.use(before)


def test_the_contact_sheets_legend_sits_above_the_traces(tmp_path, monkeypatch):
    """Inside the traces the legend hid their dips; above them it hides nothing."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from moseq2_extract.depth.qc import contact_sheet

    drawn = []
    monkeypatch.setattr(Figure, "savefig", lambda figure, *args, **kwargs: drawn.append(figure))
    qc = {"found": np.array([True, False, True, True]), "segmentation_probability": np.full(4, 0.9),
          "heading_confidence": np.full(4, 0.8), "cable_cleaned_fraction": np.full(4, 0.1)}
    contact_sheet(tmp_path / "sheet.png", np.zeros((2, 80, 80), np.uint8), np.array([0, 2]), qc, fps=30.0,
                  title="rec")

    (figure,) = drawn
    traces = figure.axes[-1]
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    box = traces.get_legend().get_window_extent(canvas.get_renderer())
    axes = traces.get_window_extent(canvas.get_renderer())
    assert box.y0 >= axes.y1 - 1
    assert [text.get_text() for text in traces.get_legend().get_texts()] == [
        "segmentation probability", "heading confidence", "share rebuilt under the cable", "no animal"]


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


def _recording_facts(h5):
    from moseq2_common.records import read_record

    return next(i for i in read_record(h5)["inputs"] if isinstance(i, dict) and i["path"].endswith("depth.mkv"))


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
    assert set(models.model_fingerprints(False)) == {"segmenter", "flip", "flip_calibration"}
    assert set(models.model_fingerprints(True)) == {"segmenter", "flip", "flip_calibration", "cable_refiner"}
    assert models.model_fingerprints(True)["cable_refiner"] == models.MODELS["cable_refiner"].sha256
