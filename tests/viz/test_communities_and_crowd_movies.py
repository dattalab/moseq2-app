"""The order of the transitions (``moseq2_viz.communities``) and the crowd movies (``moseq2_viz.crowd_in_place``),
on small arrays made up for each test.

The transitions' order is networkx's Louvain with a fixed seed, so the same
counts give the same order. Crowd movies turn each animal to face right at bout
onset where it stands, all one length and size, written as browsers play them.
"""

from __future__ import annotations

import numpy as np
import pytest

from moseq2_viz import communities, crowd_in_place


def test_transition_communities_are_the_same_every_time_and_ordered_by_how_much_they_hold():
    counts = np.array([[0, 9, 9, 0, 0], [9, 0, 9, 0, 1], [9, 9, 0, 0, 0], [0, 0, 0, 0, 3], [0, 1, 0, 3, 0]])

    community, order = communities.transition_communities(counts)

    assert community.tolist() == [0, 0, 0, 1, 1]
    assert order.tolist() == [0, 1, 2, 3, 4]
    again = communities.transition_communities(counts)
    assert again[0].tolist() == community.tolist() and again[1].tolist() == order.tolist()
    assert [len(part) for part in communities.transition_communities(np.zeros((0, 0)))] == [0, 0]


# ------------------------------------------------------------------------------- crowd movies


def _sessions(frames: int = 120):
    """One recording: a bright bar centred in an 80-pixel crop, the animal wandering and turning in a 160-pixel
    arena."""
    crop = np.zeros((frames, 80, 80), dtype=np.uint8)
    crop[:, 36:44, 20:60] = 60
    t = np.arange(frames)
    return {"a": crowd_in_place.SessionFrames(frames=crop, centroid_x=80 + 10 * np.sin(t / 20),
                                              centroid_y=80 + 10 * np.cos(t / 20), heading=t / 30)}


SETTINGS = {**crowd_in_place.CROWD_MOVIE_SETTINGS, "fps": 30, "crop_size": [80, 80], "raw_size": [160, 160],
            "min_height": 10, "max_height": 120}


def test_the_bouts_shown_are_those_nearest_the_median_and_the_same_every_time():
    bouts = [(s, s + n, k) for k, starts in (("a", range(10, 100, 15)), ("b", range(12, 100, 15)))
             for s, n in zip(starts, [4, 5, 6, 7, 8, 9])]
    settings = {**SETTINGS, "max_examples": 4}

    picked = crowd_in_place.select_crowd_bouts(bouts, settings)

    assert [b[1] - b[0] for b in picked] == [6, 6, 7, 7]
    assert picked == crowd_in_place.select_crowd_bouts(bouts, settings)


def test_a_crowd_movie_is_one_size_and_length_and_plays_in_a_browser(tmp_path):
    import av

    frames = crowd_in_place.crowd_matrix_rotated_in_place([(15, 25, "a"), (40, 52, "a")], _sessions(), SETTINGS)
    path = crowd_in_place.write_crowd_movie(frames, tmp_path / "syllable_00.mp4", SETTINGS)

    side = crowd_in_place.ORIENT_SIDE_PX
    assert frames.shape == (SETTINGS["max_dur"] + 2 * SETTINGS["pad"], side, side) and frames.any()
    crowd_in_place.check_browser_mp4(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height, stream.frames) == (side, side, frames.shape[0])
    assert not list(tmp_path.glob(".*partial*"))
    assert crowd_in_place.crowd_matrix_rotated_in_place([(1, 5, "a")], _sessions(), SETTINGS) is None


def test_a_movie_browsers_cannot_play_is_refused(tmp_path):
    import av

    path = tmp_path / "mpeg4.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for _ in range(3):
            frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    with pytest.raises(ValueError, match="expected h264,yuv420p"):
        crowd_in_place.check_browser_mp4(path)
