"""The extraction preview's depth layer (``moseq2_extract.depth.run.Previewer``), on both tracks.

The recording is ``extract_projects.walking_recording``: an animal walking a circle in a synthetic arena. The
segmenter and the head and tail network run for real; the cable model stands in as
``cable_scenes.StubSession``.

Checked here: the order the timeline's points are worked through, the points spread across a recording, what
a point says, the local window the untethered tracker searched (``loop.Columns``' window columns), the
full-frame view's marks (the arena's outline, marked on a frame that searched the whole arena, the tracking
window, the animal's outline and centroid, pixels without depth), the cabled track's crops turned back to the
image's axes, the rat-sized refusal on the cabled track and the timestamps' refusal, each before any clip, and
that the preview of an Azure Kinect ``.mkv`` reads only the frames it shows, and says so when a file holds fewer
frames than the length it states.
"""

from __future__ import annotations

import dataclasses
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from cable_scenes import StubSession
from extract_projects import walking_recording
from moseq2_extract.depth import models
from moseq2_extract.depth import run as depth_run

N_FRAMES = 60


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    return walking_recording(tmp_path_factory.mktemp("walking") / "session", "avi", N_FRAMES)


@pytest.fixture(scope="module")
def previewer(recording):
    return depth_run.Previewer(recording)


@pytest.fixture
def cable_model(monkeypatch):
    """The cable model's session stood in for; the network is never reached."""
    real = models.session

    def session(key, threads, **kwargs):
        return StubSession() if key == "cable_refiner" else real(key, threads, **kwargs)

    monkeypatch.setattr(models, "session", session)
    monkeypatch.setattr(models, "_download", lambda *a: pytest.fail("reached the network"))


# ------------------------------------------------------------------------------- the timeline


@pytest.mark.parametrize("n", [1, 2, 5, 12, 120])
def test_the_timeline_is_worked_through_coarse_to_fine(n):
    order = depth_run.timeline_order(n)

    assert sorted(order) == list(range(n))
    assert order[0] == 0
    if n >= 5:
        # the first few points reach across the timeline before any gap is filled finely
        assert max(order[:3]) >= n // 2


def test_the_timeline_spreads_its_points_across_the_recording(previewer, monkeypatch):
    """One point every ``TIMELINE_EVERY_S`` seconds, within the fewest and most, each a whole stretch inside the
    recording."""
    monkeypatch.setattr(depth_run, "TIMELINE_FRAMES", {False: 10, True: 10})
    monkeypatch.setattr(depth_run, "TIMELINE_POINTS", {False: (3, 4), True: (3, 4)})

    # two seconds at one point every ten: the fewest
    assert list(previewer.timeline_starts()) == [0, 25, 50]
    # one point every tenth of a second: the most
    monkeypatch.setattr(depth_run, "TIMELINE_EVERY_S", {False: 0.1, True: 0.1})
    starts = previewer.timeline_starts()
    assert list(starts) == [0, 17, 33, 50]
    assert starts[-1] + 10 <= previewer.n_frames


def test_a_recording_shorter_than_a_point_has_one_point(previewer, monkeypatch):
    monkeypatch.setattr(depth_run, "TIMELINE_FRAMES", {False: 200, True: 200})

    assert list(previewer.timeline_starts()) == [0]


def test_a_zoomed_stretch_is_read_at_more_points_inside_it(previewer, monkeypatch):
    """At most ``TIMELINE_ZOOM_POINTS``, no two closer than a point's length, each a whole point inside the
    recording, from the stretch's start to its end; the stretch's ends in either order."""
    monkeypatch.setattr(depth_run, "TIMELINE_FRAMES", {False: 10, True: 10})
    monkeypatch.setattr(depth_run, "TIMELINE_ZOOM_POINTS", {False: 3, True: 3})

    starts = previewer.zoom_starts(0.4, 2.0)
    assert len(starts) == 3
    assert starts[0] == previewer.frame_at(0.4) and starts[-1] == previewer.frame_at(2.0) - 10
    assert np.all(np.diff(starts) >= 10) and starts[-1] + 10 <= previewer.n_frames
    assert list(previewer.zoom_starts(2.0, 0.4)) == list(starts)
    # a stretch shorter than two points is one point
    assert len(previewer.zoom_starts(0.4, 0.5)) == 1
    # the whole recording, with room for more points than its length allows: one every point's length
    monkeypatch.setattr(depth_run, "TIMELINE_ZOOM_POINTS", {False: 30, True: 30})
    assert len(previewer.zoom_starts(0.0, previewer.duration_s)) == previewer.n_frames // 10


def test_a_point_says_how_sure_the_passes_were(previewer):
    point = previewer.point(0)

    assert point["frame"] == 0 and point["frames"] == N_FRAMES and point["time_s"] == 0.0
    assert point["found"] == 1.0
    assert 0.5 < point["segmentation"] <= 1.0
    assert 0.0 <= point["heading"] <= 1.0
    assert 0.0 < point["jump_mm"] < 45.0
    # after the tracker's start, the walking animal is followed in its local window
    assert point["whole_arena"] < 0.5
    assert "cable" not in point


def test_a_point_past_the_end_is_moved_back_inside(previewer, monkeypatch):
    monkeypatch.setattr(depth_run, "TIMELINE_FRAMES", {False: 20, True: 20})

    point = previewer.point(10_000)

    assert point["frame"] == N_FRAMES - 20 and point["frames"] == 20


def test_a_cabled_point_says_how_much_cable_covers_the_body(recording, cable_model):
    previewer = depth_run.Previewer(recording, tethered=True)

    point = previewer.point(0)

    assert point["frames"] == depth_run.TIMELINE_FRAMES[True]
    assert point["cable"] is not None and 0.0 <= point["cable"] <= 1.0
    assert "whole_arena" not in point


# ------------------------------------------------------------------------------- the local window


def test_the_local_window_is_kept_for_every_frame_the_tracker_followed(previewer):
    prepared = previewer.prepared
    columns = depth_run._first_pass(prepared, 0, N_FRAMES, depth_run._NoCache(), None, tethered=False, threads=2,
                                    segmenter=previewer.segmenter)

    local = columns.found & ~columns.full_arena
    assert local.any()
    assert (np.isfinite(columns.window_x0) == local).all()
    inside = ((columns.window_x0[local] <= columns.x_px[local]) & (columns.x_px[local] <= columns.window_x1[local])
              & (columns.window_y0[local] <= columns.y_px[local]) & (columns.y_px[local] <= columns.window_y1[local]))
    assert inside.all()


# ------------------------------------------------------------------------------- the clip


@pytest.fixture(scope="module")
def clip(previewer):
    return previewer.clip(20, seconds=0.5, margin=0.2)


def test_the_clip_holds_the_seconds_asked_for(clip, previewer):
    assert list(clip.frames) == list(range(20, 35))
    assert clip.overlay.shape[0] == 15 and clip.overlay.dtype == np.uint8
    y0, x0, y1, x1 = clip.overlay_box
    assert clip.overlay.shape[1:] == ((y1 - y0) * clip.overlay_scale, (x1 - x0) * clip.overlay_scale, 3)
    assert clip.unrotated.shape == clip.final.shape == (15, 80, 80)
    assert set(previewer.still) == {"background_mm", "arena_mask", "floor_flatness_mm", "dist_to_wall_mm",
                                    "burnt_in_patch"}
    assert len(clip.traces["jump_mm"]) == 15


def test_the_full_frame_view_takes_in_the_band_outside_the_arena(clip, previewer):
    """A rearing animal's head over the wall sits in the 3D test's band outside the arena: the view shows all of
    it, not only the arena's own box."""
    stage1 = previewer.prepared.stage1
    band = stage1.roi3d.outer_band
    assert band.any()
    y0, x0, y1, x1 = clip.overlay_box
    ys, xs = np.nonzero(band | stage1.arena.mask)
    assert (y0, x0, y1, x1) == (ys.min(), xs.min(), ys.max() + 1, xs.max() + 1)
    ay0, ax0, ay1, ax1 = depth_run._arena_box(stage1.arena.mask)
    assert y0 <= ay0 and x0 <= ax0 and y1 >= ay1 and x1 >= ax1
    assert (y1 - y0) * (x1 - x0) > (ay1 - ay0) * (ax1 - ax0)


def _has(image, colour):
    return bool(np.all(image == np.asarray(colour, np.uint8), axis=-1).any())


def test_the_full_frame_view_marks_the_arena_the_window_and_the_animal(clip):
    full = clip.traces["full_arena_pass"]
    for i, image in enumerate(clip.overlay):
        assert _has(image, depth_run.OVERLAY_WHOLE_ARENA) == bool(full[i]), i
        assert _has(image, (255, 255, 255))
        assert _has(image, (0, 0, 0)), "the animal's outline has a dark edge"


def test_the_full_frame_view_tints_pixels_without_depth(previewer, recording, tmp_path):
    raw = np.asarray(depth_run.open_recording(recording).frames(25, 26).__next__()[1])
    y0, x0, y1, x1 = depth_run._arena_box(previewer.prepared.stage1.arena.mask)
    box = raw[y0:y1, x0:x1].copy()
    box[:5, :5] = 0
    shown = {"drift_mm": [0.0], "full_arena": [False], "window_x0": [np.nan], "window_y0": [np.nan],
             "window_x1": [np.nan], "window_y1": [np.nan], "found": [False]}

    image = depth_run._overlay(previewer.prepared, [box], (y0, x0, y1, x1), 2, shown,
                               np.zeros((1, 80, 80), np.uint8), tethered=False)[0]

    assert (image[:10, :10] == np.asarray(depth_run.OVERLAY_NO_DEPTH, np.uint8)).all(axis=-1).any()


def test_the_cabled_crops_are_turned_back_to_the_images_axes():
    """A bar along the crop's ``x``, cut at a body axis of a quarter turn, runs down the image."""
    crop = np.zeros((1, 81, 81), np.float32)
    crop[0, 38:43, 10:71] = 50.0

    upright = depth_run._upright(crop, np.array([math.pi / 2]))[0]

    rows, cols = np.nonzero(upright > 25)
    assert np.ptp(rows) > 3 * np.ptp(cols)


def test_the_cabled_clip_shows_no_whole_arena_mark(recording, cable_model):
    clip = depth_run.Previewer(recording, tethered=True).clip(20, seconds=0.3, margin=0.1)

    assert clip.traces["full_arena_pass"].any()
    assert not any(_has(image, depth_run.OVERLAY_WHOLE_ARENA) for image in clip.overlay)


# ------------------------------------------------------------------------------- refusals


def test_a_rat_sized_animal_is_refused_on_the_cabled_track(recording, previewer, cable_model):
    from moseq2_extract.depth.cable.refiner import CableTrackScaleError

    rat = dataclasses.replace(previewer.probe, grid_scale=0.5)

    with pytest.raises(CableTrackScaleError, match="rat-sized animal"):
        depth_run.Previewer(recording, tethered=True, probe=rat)


def test_timestamps_that_stop_too_early_are_refused_before_the_preview_opens(recording, tmp_path):
    from depth_scenes import timestamps_text
    from moseq2_extract.depth.timestamps import TimestampCountError

    folder = tmp_path / "short"
    shutil.copytree(Path(recording).parent, folder)
    (folder / "depth_ts.txt").write_text(timestamps_text(N_FRAMES - 31))

    with pytest.raises(TimestampCountError):
        depth_run.Previewer(folder / Path(recording).name)


# ------------------------------------------------------------------------------- an .mkv without a timestamp file


@pytest.fixture(scope="module")
def azure_recording(tmp_path_factory):
    """The walking recording as an Azure Kinect ``.mkv``: raw depth samples, one frame a packet, so how far a read
    went is exact, and its own frame times with no timestamp file."""
    return walking_recording(tmp_path_factory.mktemp("azure") / "session", "mkv", N_FRAMES, raw=True)


def _pts(i, fps=30):
    """The time ``depth_scenes.write_mkv`` stamps on frame ``i``, ms."""
    return round(i * 1000 / fps)


def test_the_preview_of_an_mkv_reads_only_the_frames_it_shows(azure_recording, monkeypatch):
    """Its first 20 frames' times are read, for its frame rate; a point and a clip past them read their own frames,
    found by their times, and nothing past them, and show what a preview that read every frame's time shows."""
    from depth_scenes import log_depth_reads, sample_without_counting

    sample_without_counting(monkeypatch)
    monkeypatch.setattr(depth_run, "TIMELINE_FRAMES", {False: 10, True: 10})
    monkeypatch.setattr(depth_run, "TIMED_FRAMES", 1000)
    whole = depth_run.Previewer(azure_recording)
    monkeypatch.setattr(depth_run, "TIMED_FRAMES", 20)
    read = log_depth_reads(monkeypatch, sampling=False)

    previewer = depth_run.Previewer(azure_recording)

    assert max(read) == _pts(19)
    assert whole.n_frames == N_FRAMES and N_FRAMES - 1 <= previewer.n_frames <= N_FRAMES
    assert previewer.time_s(40) == pytest.approx(whole.time_s(40), abs=1e-3)
    assert previewer.frame_at(1.51) == whole.frame_at(1.51) == 46

    read.clear()
    point, expected = previewer.point(40), whole.point(40)
    assert max(read) == _pts(49)
    assert point.pop("time_s") == pytest.approx(expected.pop("time_s"), abs=1e-3)
    assert point == expected

    read.clear()
    clip = previewer.clip(30, seconds=0.5, margin=0.2)
    assert max(read) == _pts(50)
    assert list(clip.frames) == list(range(30, 45))
    np.testing.assert_array_equal(clip.final, whole.clip(30, seconds=0.5, margin=0.2).final)


def test_a_preview_past_the_frames_an_mkv_holds_says_it_was_cut_short(azure_recording, monkeypatch):
    """A file that states a longer length than the frames it holds, as one cut short in copying can."""
    import dataclasses as dc

    from depth_scenes import sample_without_counting
    from moseq2_extract.depth.reader import RecordingError

    sample_without_counting(monkeypatch)
    real = depth_run.open_recording
    monkeypatch.setattr(depth_run, "open_recording", lambda path: dc.replace(real(path), duration_s=10.0))
    monkeypatch.setattr(depth_run, "TIMED_FRAMES", 20)
    monkeypatch.setattr(depth_run, "TIMELINE_FRAMES", {False: 10, True: 10})
    previewer = depth_run.Previewer(azure_recording)
    assert previewer.n_frames > 250

    with pytest.raises(RecordingError) as raised:
        previewer.point(200)
    assert str(azure_recording) in raised.value.message and "6.7 s" in raised.value.message
    assert "copy it again" in raised.value.fix
