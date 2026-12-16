"""One recording extracted end to end (``moseq2_extract.depth.run``), on both tracks.

The recording is ``extract_projects.walking_recording``: an animal walking a circle in a synthetic
arena, written as an ``.avi`` with its timestamps. The segmenter and the head and tail network run for
real; the cable model stands in as ``cable_scenes.StubSession`` and the network is never reached.

Checked here: the three files an extraction writes and the layout of ``results.h5`` (frames, masks,
17 scalars, timestamps with their unit, flips, metadata, the record), that every per-frame dataset
holds one row per frame extracted, that ``results.mp4`` plays in a browser (H.264, yuv420p), that two
runs write the same frames and scalars to the bit and that a Stop or a failure leaves the folder's
previous outputs as they were and no temporary file (each on both tracks), which frames
``frame_range`` picks, and the preview's clip.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from cable_scenes import StubSession
from extract_projects import walking_recording
from moseq2_common.errors import StepStopped
from moseq2_extract.depth import models
from moseq2_extract.depth import run as depth_run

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
        assert f["metadata/extraction/flips"].shape == (N_FRAMES,)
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
