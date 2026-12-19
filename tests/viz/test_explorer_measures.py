"""What the Syllable explorer measures (``moseq2_viz.explorer_measures``), on small synthetic frames.

Each frame's measures come from the extraction's scalars and timestamps: speed is
the per-frame displacement over the time since the frame before, the heading is
the extraction's angle with its sign turned (the camera image's y points down),
and turning is the heading's change, the short way round, in degrees per second.
Instances are runs of one syllable at least ``MIN_FRAMES`` long; each has the mean
of each measure, the least-squares slope per second of the shape and speed
measures, the mean turning after its first frame and its duration. Per syllable,
each instance counts once. The tags are drawn from the syllables' measures, and
the map is a t-SNE at each perplexity, lined up with the starting one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from moseq2_viz import explorer_measures as em


def _frames(n: int, fps: float = 30.0, **scalars) -> pd.DataFrame:
    times = np.arange(n) / fps
    base = {"velocity_2d_mm": np.ones(n), "angle": np.zeros(n), "height_ave_mm": np.full(n, 30.0),
            "length_mm": np.full(n, 60.0), "width_mm": np.full(n, 30.0), "area_mm": np.full(n, 1500.0)}
    base.update(scalars)
    return em.frame_measures(base, times, np.full(n, 100.0))


def test_frame_measures_speed_heading_and_turning():
    n = 10
    angle = -np.linspace(0, np.radians(90), n)   # the extraction's angle falling: clockwise in the image
    frames = _frames(n, velocity_2d_mm=np.full(n, 2.0), angle=angle)

    assert np.isnan(frames["speed"][0]) and frames["speed"][1:].to_numpy() == pytest.approx(60.0)
    turn = 90.0 / (n - 1) * 30.0
    assert np.isnan(frames["angular_velocity"][0])
    assert frames["angular_velocity"][1:].to_numpy() == pytest.approx(turn), "clockwise in the image is positive"
    assert frames["heading_sin"].iloc[-1] == pytest.approx(1.0), "90° is down in the image"
    assert frames["elongation"].to_numpy() == pytest.approx(2.0)
    assert frames["distance_to_center"].to_numpy() == pytest.approx(100.0)


def test_turning_across_the_half_turn_is_taken_the_short_way_round():
    angle = np.array([np.pi - 0.05, -np.pi + 0.05])
    frames = _frames(2, angle=angle)
    assert frames["angular_velocity"][1] == pytest.approx(-np.degrees(0.1) * 30.0)


def test_a_missing_scalar_is_nan_throughout():
    frames = em.frame_measures({"angle": np.zeros(5)}, np.arange(5) / 30.0)
    assert frames["height"].isna().all() and frames["distance_to_center"].isna().all()


def test_instances_are_runs_of_at_least_min_frames_with_means_slopes_and_duration():
    n = 20
    height = np.arange(n, dtype=float)   # rising one mm a frame: 30 mm/s
    frames = _frames(n, height_ave_mm=height)
    labels = np.array([0] * 6 + [1] * 3 + [0] * 5 + [-5] * 2 + [2] * 4)
    found = em.instances([("rec", labels, frames)])

    assert found["syllable"].tolist() == [0, 0, 2], "the 3-frame run and the frames labelled below 0 are left out"
    assert found["first_frame"].tolist() == [0, 9, 16]
    assert found["frames"].tolist() == [6, 5, 4]
    assert found["duration"].to_numpy() == pytest.approx(np.array([6, 5, 4]) / 30.0)
    assert found["height"].to_numpy() == pytest.approx([2.5, 11.0, 17.5])
    assert found["height_slope"].to_numpy() == pytest.approx(30.0)
    assert found["length_slope"].to_numpy() == pytest.approx(0.0)


def test_runs_do_not_join_across_recordings():
    frames = _frames(8)
    found = em.instances([("a", np.zeros(4, dtype=int), frames.iloc[:4]), ("b", np.zeros(4, dtype=int), frames.iloc[4:])])
    assert found["recording"].tolist() == ["a", "b"]


def test_the_first_frames_turning_is_left_out_of_an_instance():
    n = 8
    angle = np.zeros(n)
    angle[4] = -0.5   # a turn into the second instance's first frame, then steady
    angle[5:] = -0.5
    frames = _frames(n, angle=angle)
    found = em.instances([("rec", np.array([0] * 4 + [1] * 4), frames)])
    assert found["angular_velocity"].to_numpy() == pytest.approx([0.0, 0.0])


def test_slopes_skip_missing_values():
    n = 6
    length = np.array([10.0, 12.0, np.nan, 16.0, 18.0, 20.0])   # 2 mm a frame where measured
    found = em.instances([("rec", np.zeros(n, dtype=int), _frames(n, length_mm=length))])
    assert found["length_slope"].iloc[0] == pytest.approx(60.0)


def _syllables(k: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(k):
        for _ in range(5):
            rows.append({"syllable": s, "duration": 0.2 + 0.05 * s, "heading_cos": 1.0, "heading_sin": 0.0,
                         "angular_velocity": (60.0 if s == 0 else -60.0 if s == 1 else 0.0) + rng.normal(0, 1),
                         **{key: s + rng.normal(0, 0.1) for key in em.FRAME_COLUMNS},
                         **{f"{key}_slope": s - k / 2 + rng.normal(0, 0.1) for key in em.SLOPED}})
    return pd.DataFrame(rows)


def test_each_instance_counts_once_in_its_syllables_measures():
    found = _syllables()
    table = em.syllable_table(found, range(14))
    assert list(table.index) == list(range(14))
    assert table.loc[3, "instances"] == 5 and table.loc[13, "instances"] == 0
    assert table.loc[3, "speed"] == pytest.approx(found.loc[found.syllable == 3, "speed"].mean())
    assert table.loc[3, "duration"] == pytest.approx(0.35)
    assert np.isnan(table.loc[13, "speed"])


def test_tags_mark_each_end_of_the_measures_and_the_turning():
    found = _syllables()
    table = em.syllable_table(found, range(12))
    tags = em.found_tags(table, found)

    assert tags[0][0] == "clockwise" and tags[1][0] == "counter-clockwise"
    assert all("clockwise" not in t and "counter-clockwise" not in t for s, t in tags.items() if s > 1)
    assert {"slow", "low", "compact"} <= set(tags[0]) and {"fast", "high", "elongated", "rising"} <= set(tags[11])
    assert "lowering" in tags[0] and not any(t in tags[6] for t in ("fast", "slow", "rising", "lowering"))
    assert sum("fast" in t for t in tags.values()) == 3, "a quarter of the syllables at each end"


def test_the_map_has_a_layout_per_perplexity_below_the_syllables_lined_up_with_the_first():
    table = em.syllable_table(_syllables(k=8), range(8))
    drawn = em.maps(table)
    assert [item["perplexity"] for item in drawn] == [2, 3, 4, 5, 6]
    for item in drawn:
        xy = np.asarray(item["xy"])
        assert xy.shape == (8, 2) and np.abs(xy.mean(axis=0)).max() < 1e-6 * np.abs(xy).max(), "centered"
    assert em.maps(table.iloc[:2]) == []
