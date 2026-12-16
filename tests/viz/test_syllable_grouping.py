"""The method that groups similar syllables and orders transitions (``moseq2_viz.grouping``), and the crowd movies
it is shown with (``moseq2_viz.crowd_in_place``), on small arrays made up for each test.

The grouping method is the ``moseq-syllable-grouping`` skill's, with its
defaults: rollouts from each syllable's real bout onsets compared by the
direction of the movement they predict, Louvain communities on
k-nearest-neighbour graphs pooled over k from 2 to 20 and 50 seeds, and groups
whose every pair shares a community in at least 0.9 of the runs. Its label
alignment check refuses labels shifted from the frames they describe. The
transitions' order is networkx's Louvain with a fixed seed, so the same counts
give the same order. Crowd movies turn each animal to face right at bout onset
where it stands, all one length and size, written as browsers play them, and
tile into one movie whose tiles play in step.
"""

from __future__ import annotations

import numpy as np
import pytest

from moseq2_viz import crowd_in_place, grouping


def _model(seed: int = 0, frames: int = 600, sessions: int = 2):
    """Three syllables with distinct AR(1) dynamics in two PCs, each held for 8 to 15 frames, and the scores they
    produce, as grouping inputs."""
    rng = np.random.default_rng(seed)
    d = 2
    ar = np.stack([np.hstack([0.95 * np.eye(d), [[0.5], [0.0]]]),
                   np.hstack([0.95 * np.eye(d), [[-0.5], [0.0]]]),
                   np.hstack([0.95 * np.eye(d), [[0.0], [0.6]]])])
    noise = np.stack([0.01 * np.eye(d)] * 3)
    scores, labels = [], []
    for _ in range(sessions):
        lab = []
        while len(lab) < frames:
            lab += [int(rng.integers(3))] * int(rng.integers(8, 16))
        lab = np.asarray(lab[:frames])
        x = np.zeros((frames, d))
        for t in range(1, frames):
            x[t] = ar[lab[t]] @ np.append(x[t - 1], 1) + rng.normal(scale=0.1, size=d)
        lab[0] = -5
        scores.append(x)
        labels.append(lab)
    return grouping.GroupingInputs(ar_mats=ar, noise_covs=noise, nu=None, components=np.eye(d, 16),
                                   whiten_mean=np.zeros(d), whiten_chol=np.eye(d), whiten_offset=np.zeros(d),
                                   scores=scores, labels=labels)


def test_the_method_keeps_its_defaults():
    settings = grouping.GroupingSettings()

    assert (settings.horizon, settings.max_starts, settings.k_values, settings.seeds, settings.tau) == (
        None, 1000, list(range(2, 21)), 50, 0.9)


def test_labels_on_their_frames_pass_the_alignment_check_and_shifted_ones_are_refused():
    inputs = _model()

    table = grouping.check_label_alignment(inputs)
    top = table.loc[table["agreement"].idxmax()]
    assert (top["offset"], top["lag_order"]) == (0, "oldest_first")

    inputs.labels = [np.roll(labels, 2) for labels in inputs.labels]
    with pytest.raises(grouping.LabelAlignmentError) as found:
        grouping.check_label_alignment(inputs)
    assert (found.value.offset, found.value.lag_order) == (2, "oldest_first")


def test_the_whole_method_on_three_syllables_sweeps_only_the_k_a_graph_can_have():
    inputs = _model()
    steps = []

    result = grouping.find_syllable_groups(inputs, [0, 1, 2], advance=lambda: steps.append(1))

    assert result.k_values == [2]
    assert result.sweep.labels.shape == (1, 50, 3)
    assert len(steps) == 3 + 1
    assert np.allclose(result.similarity.S, result.similarity.S.T)
    assert np.allclose(np.diag(result.sweep.P), 1)
    assert sorted(result.members["state"]) == [0, 1, 2]


def test_two_syllables_have_no_graph_to_sweep_and_each_is_its_own():
    inputs = _model()

    result = grouping.find_syllable_groups(inputs, [0, 1])

    assert result.k_values == [] and result.groups.empty
    assert result.members["group"].tolist() == ["ungrouped", "ungrouped"]


def test_groups_are_pairs_that_share_a_community_in_at_least_tau_of_the_runs():
    P = np.array([[1, .95, .2, .1], [.95, 1, .1, .2], [.2, .1, 1, .85], [.1, .2, .85, 1]])
    labels = np.array([[[0, 0, 1, 1], [0, 0, 1, 2]]])

    groups, members = grouping.find_consensus_groups(np.array([4, 5, 6, 7]), P, labels, [2], np.eye(4),
                                                     np.array([10, 10, 10, 10]), 0.9)

    assert groups["states"].tolist() == ["4 5"]
    assert dict(zip(members["state"], members["group"])) == {4: "G1", 5: "G1", 6: "ungrouped", 7: "ungrouped"}
    looser, _ = grouping.find_consensus_groups(np.array([4, 5, 6, 7]), P, labels, [2], np.eye(4),
                                               np.array([10, 10, 10, 10]), 0.8)
    assert sorted(looser["states"].tolist()) == ["4 5", "6 7"]


def test_transition_communities_are_the_same_every_time_and_ordered_by_how_much_they_hold():
    counts = np.array([[0, 9, 9, 0, 0], [9, 0, 9, 0, 1], [9, 9, 0, 0, 0], [0, 0, 0, 0, 3], [0, 1, 0, 3, 0]])

    community, order = grouping.transition_communities(counts)

    assert community.tolist() == [0, 0, 0, 1, 1]
    assert order.tolist() == [0, 1, 2, 3, 4]
    again = grouping.transition_communities(counts)
    assert again[0].tolist() == community.tolist() and again[1].tolist() == order.tolist()
    assert [len(part) for part in grouping.transition_communities(np.zeros((0, 0)))] == [0, 0]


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


def test_movies_tile_into_one_that_plays_in_step(tmp_path):
    import av

    frames = crowd_in_place.crowd_matrix_rotated_in_place([(15, 25, "a")], _sessions(), SETTINGS)
    movies = [crowd_in_place.write_crowd_movie(frames, tmp_path / f"m{i}.mp4", SETTINGS) for i in range(3)]

    tiled = crowd_in_place.tile_movies(movies, ["0", "1", "2"], tmp_path / "G1.mp4")

    crowd_in_place.check_browser_mp4(tiled)
    assert crowd_in_place.grid_shape(3) == (2, 2) and crowd_in_place.grid_shape(40) == (6, 7)
    with av.open(str(tiled)) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height, stream.frames) == (2 * 266, 2 * 266, frames.shape[0])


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
