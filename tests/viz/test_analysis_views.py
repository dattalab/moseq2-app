"""The group comparisons: what ``moseq2_viz.project.views`` draws and ``view_tables`` exports.

Every comparison is per recording: each group's point and spread estimates are
over its recordings' values (``syllable_measures.csv`` for each syllable,
``recording_measures.csv`` for the behavioral summary), and every test compares
those values, with the correction across the syllables for each comparison. The
behavioral summary is corrected across pairs only, never across its measures.
With one group the views summarize every recording and test nothing. Every view
and export tags the syllables as the Syllable explorer saved them.

The project is the analysis bundle's, analyzed once (``conftest.analyzed``): 20
recordings in two groups, 47 syllables. Its model was fitted before Fit model
found communities among the transitions, so the transitions are in number
order (``test_analysis_measures`` reads a model that has them).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from analysis_projects import light_copy, tag_syllables
from moseq2_common.yaml import read_yaml, write_config


def _settings(project, **chosen):
    from moseq2_viz.project import view_settings

    return dataclasses.replace(view_settings(project), **chosen)


def _values(analyzed, measure: str) -> pd.DataFrame:
    """Each recording's ``measure`` of each syllable, with its group, read from the files themselves."""
    from moseq2_viz.project import MEASURES_FILE

    table = pd.read_csv(analyzed.folder / MEASURES_FILE)
    groups = read_yaml(str(analyzed.project.config_file))["groups"]
    table["group"] = table["recording"].map(groups)
    return table[["recording", "group", "syllable", measure]]


@pytest.fixture(scope="module")
def inputs(analyzed):
    from moseq2_viz.project import view_inputs

    return view_inputs(analyzed.project)


def test_each_group_is_estimated_over_its_recordings_and_tested_per_syllable(analyzed, inputs):
    from moseq2_viz.project import views

    settings = _settings(analyzed.project, measure="share_of_frames", test="parametric", correction="bh")
    drawn = views(inputs, settings)
    values = _values(analyzed, "share_of_frames")

    assert [g["name"] for g in drawn["groups"]] == ["amph", "saline"]
    assert sum(g["n"] for g in drawn["groups"]) == 20
    assert drawn["test_name"] == "Welch's t-test"
    rows = drawn["comparison"]["rows"]
    assert [row["item"] for row in rows] == list(range(47))
    p = []
    for row in rows:
        mine = values[values["syllable"] == row["item"]]
        samples = {g: mine.loc[mine["group"] == g, "share_of_frames"].to_numpy() * 100 for g in ("amph", "saline")}
        for entry in row["groups"]:
            sample = samples[entry["group"]]
            assert entry["n"] == len(sample)
            assert entry["point"] == pytest.approx(sample.mean())
            # the standard error of the mean, on either side of it
            sem = sample.std(ddof=1) / np.sqrt(len(sample))
            assert (entry["low"], entry["high"]) == pytest.approx((sample.mean() - sem, sample.mean() + sem))
            assert sorted(v for _, v in entry["values"]) == pytest.approx(sorted(sample))
        (test,) = row["tests"]
        assert (test["comparison"], test["test"]) == ("amph vs saline", "Welch's t-test")
        expected = stats.ttest_ind(samples["amph"], samples["saline"], equal_var=False)
        assert test["statistic"] == pytest.approx(expected.statistic)
        assert test["p"] == pytest.approx(expected.pvalue)
        p.append(test["p"])
    # Benjamini-Hochberg across the 47 syllables
    corrected = multipletests(p, method="fdr_bh")[1]
    assert [row["tests"][0]["p_corrected"] for row in rows] == pytest.approx(list(corrected))
    for row, value in zip(rows, corrected):
        stars = "***" if value < 0.001 else "**" if value < 0.01 else "*" if value < 0.05 else ""
        assert row["tests"][0]["stars"] == stars, row["item"]


def test_the_median_goes_with_the_interquartile_range_and_a_nonparametric_test(analyzed, inputs):
    from moseq2_viz.project import views

    settings = _settings(analyzed.project, measure="bouts", point_estimate="median", spread="iqr",
                         test="nonparametric", correction="holm")
    drawn = views(inputs, settings)
    values = _values(analyzed, "bouts")

    row = drawn["comparison"]["rows"][3]
    mine = values[values["syllable"] == 3]
    samples = {g: mine.loc[mine["group"] == g, "bouts"].to_numpy(float) for g in ("amph", "saline")}
    for entry in row["groups"]:
        sample = samples[entry["group"]]
        assert entry["point"] == pytest.approx(np.median(sample))
        assert (entry["low"], entry["high"]) == pytest.approx(tuple(np.percentile(sample, [25, 75])))
    (test,) = row["tests"]
    expected = stats.mannwhitneyu(samples["amph"], samples["saline"], alternative="two-sided")
    assert test["test"] == "Mann-Whitney U test"
    assert test["p"] == pytest.approx(expected.pvalue)
    assert test["correction"] == "holm"
    assert test["difference"] == pytest.approx(np.median(samples["amph"]) - np.median(samples["saline"]))


def test_with_no_test_nothing_is_tested(analyzed, inputs):
    from moseq2_viz.project import view_tables, views

    settings = _settings(analyzed.project, test="none")
    drawn = views(inputs, settings)
    tables = view_tables(inputs, settings)

    assert drawn["test_name"] == ""
    assert all(row["tests"] == [] for row in drawn["comparison"]["rows"])
    assert all(entry["tests"] == [] for entry in drawn["summary"])
    assert tables["group_tests"].empty and "p_corrected" in tables["group_tests"].columns
    assert tables["behavioral_tests"].empty
    # the estimates are exported all the same, every measure for every syllable and group
    assert len(tables["group_summary"]) == 47 * 2 * tables["group_summary"]["measure"].nunique()


def test_the_behavioral_summary_is_each_recordings_mean_and_not_corrected_across_measures(analyzed, inputs):
    from moseq2_viz.project import RECORDINGS_FILE, views

    settings = _settings(analyzed.project, test="parametric", correction="holm")
    drawn = views(inputs, settings)
    whole = pd.read_csv(analyzed.folder / RECORDINGS_FILE)
    whole["group"] = whole["recording"].map(read_yaml(str(analyzed.project.config_file))["groups"])

    assert len(drawn["summary"]) >= 3
    for entry in drawn["summary"]:
        samples = {g: whole.loc[whole["group"] == g, entry["key"]].dropna().to_numpy() for g in ("amph", "saline")}
        assert [g["point"] for g in entry["groups"]] == pytest.approx([samples["amph"].mean(),
                                                                       samples["saline"].mean()])
        (test,) = entry["tests"]
        assert test["p"] == pytest.approx(stats.ttest_ind(samples["amph"], samples["saline"], equal_var=False).pvalue)
        # one pair, and no correction across the measures: the p-value stands as it is
        assert test["p_corrected"] == pytest.approx(test["p"])


def test_the_transitions_are_counted_per_group_in_number_order_without_communities(analyzed, inputs):
    from moseq2_viz.project import NO_COMMUNITIES, TRANSITIONS_FILE, views

    transitions = pd.read_csv(analyzed.folder / TRANSITIONS_FILE)
    transitions["group"] = transitions["recording"].map(read_yaml(str(analyzed.project.config_file))["groups"])

    for how in ("row", "all"):
        view = views(inputs, _settings(analyzed.project, transitions=how))["transitions"]
        assert view["order"] == list(range(47))
        assert view["how"] == how
        for group, matrices in view["groups"].items():
            counts, shares = np.asarray(matrices["counts"]), np.asarray(matrices["shares"])
            mine = transitions[(transitions["group"] == group) & (transitions["from"] < 47) & (transitions["to"] < 47)]
            assert counts.sum() == mine["count"].sum()
            assert counts[0, 1] == mine.loc[(mine["from"] == 0) & (mine["to"] == 1), "count"].sum()
            if how == "row":
                has = counts.sum(axis=1) > 0
                np.testing.assert_allclose(shares.sum(axis=1)[has], 1)
            else:
                assert shares.sum() == pytest.approx(1)
    drawn = views(inputs, _settings(analyzed.project))
    assert drawn["notes"]["transitions"] == NO_COMMUNITIES


def test_with_one_group_every_recording_is_summarized_and_nothing_tested(analyzed, tmp_path):
    from moseq2_viz.project import view_inputs, view_tables, views

    project = light_copy(analyzed.project.folder, tmp_path / "project")
    data = read_yaml(str(project.config_file))
    data["groups"] = {key: "saline" for key in data["groups"]}
    write_config(data, str(project.config_file))

    inputs = view_inputs(project)
    settings = _settings(project, test="parametric", correction="holm")
    drawn = views(inputs, settings)

    assert drawn["groups"] == [{"name": "saline", "n": 20}]
    assert drawn["test_name"] == ""
    assert all(row["tests"] == [] and len(row["groups"]) == 1 for row in drawn["comparison"]["rows"])
    assert view_tables(inputs, settings)["group_tests"].empty


def test_every_view_and_export_tags_the_syllables(analyzed, tmp_path):
    from moseq2_viz.project import view_inputs, view_tables, views

    project = light_copy(analyzed.project.folder, tmp_path / "project")
    tag_syllables(project, {0: ["rear", "up"], 2: ["groom"]})

    inputs = view_inputs(project)
    settings = _settings(project, test="parametric")
    drawn = views(inputs, settings)
    tables = view_tables(inputs, settings)

    assert drawn["tags"] == {"0": "rear, up", "2": "groom"}
    measures = tables["syllable_measures"]
    assert set(measures.loc[measures["syllable"] == 0, "tags"]) == {"rear, up"}
    assert set(measures.loc[measures["syllable"] == 1, "tags"]) == {""}
    tests = tables["group_tests"]
    assert set(tests.loc[tests["syllable"] == 2, "tags"]) == {"groom"}
    order = tables["transition_order"].set_index("syllable")
    assert order.loc[0, "tags"] == "rear, up"


def test_tags_are_compared_from_the_labels_with_each_tags_syllables_as_one(analyzed, tmp_path):
    """Each tag is measured from the labels with its syllables relabelled as it: a tag of one syllable is that
    syllable's row exactly, a tag of two holds both syllables' frames, and every syllable counts toward each of its
    tags. Until Analysis runs again the tags read as out of date and can't be compared."""
    from reporting import CollectingReporter

    from moseq2_common.up_to_date import Walk
    from moseq2_viz.project import (NO_TAGS, PLOTS, TAG_MEASURES_FILE, TAGS_NOT_MEASURED, analysis_folder, analyze,
                                    view_inputs, view_tables, views, write_views)

    assert views(view_inputs(analyzed.project), _settings(analyzed.project, compare_by="tags"))["notes"]["tags"] \
        == NO_TAGS
    project = light_copy(analyzed.project.folder, tmp_path / "project")
    tag_syllables(project, {0: ["rear", "up"], 1: ["Rear"], 3: ["rear"], 2: ["groom"]})
    assert views(view_inputs(project), _settings(project, compare_by="tags"))["notes"]["tags"] == TAGS_NOT_MEASURED
    assert Walk(project).step("analyze").outputs["tag_measures"].state == "stale"

    run = analyze(project, even_if_out_of_date=True, reporter=CollectingReporter())

    assert run.written == ["tag_measures", "views"]
    inputs = view_inputs(project)
    settings = _settings(project, compare_by="tags", measure="frames", test="parametric")
    drawn = views(inputs, settings)
    rows = drawn["comparison"]["rows"]
    assert drawn["comparison"]["by"] == "tags"
    assert [(row["item"], row["syllables"]) for row in rows] == [("groom", [2]), ("Rear", [1]), ("rear", [0, 3]),
                                                                 ("up", [0])]
    syllables = pd.read_csv(analyzed.folder / "syllable_measures.csv").set_index(["recording", "syllable"])
    tags = pd.read_csv(analysis_folder(project) / TAG_MEASURES_FILE).set_index(["recording", "tag"])
    columns = ["bouts", "frames", "share_of_bouts", "share_of_frames", "mean_bout_s", "speed_mm_s"]
    for recording in syllables.index.get_level_values(0).unique():
        one = syllables.loc[(recording, 2), columns].to_numpy(float)
        np.testing.assert_allclose(tags.loc[(recording, "groom"), columns].to_numpy(float), one, equal_nan=True)
        np.testing.assert_allclose(tags.loc[(recording, "up"), columns].to_numpy(float),
                                   syllables.loc[(recording, 0), columns].to_numpy(float), equal_nan=True)
        # two syllables: every frame of either, and no more bouts than the two have between them
        both = syllables.loc[[(recording, 0), (recording, 3)]]
        assert tags.loc[(recording, "rear"), "frames"] == both["frames"].sum()
        assert tags.loc[(recording, "rear"), "share_of_frames"] == pytest.approx(both["share_of_frames"].sum())
        assert tags.loc[(recording, "rear"), "bouts"] <= both["bouts"].sum()
    # the tags' figure replaces the syllables', and the exports hold both
    plots = analysis_folder(project) / PLOTS
    assert (plots / "group_comparison.png").is_file() and not (plots / "group_comparison_by_tag.png").is_file()
    write_views(project, settings, inputs=inputs)
    assert (plots / "group_comparison_by_tag.png").is_file() and not (plots / "group_comparison.png").is_file()
    tables = view_tables(inputs, settings)
    assert sorted(set(tables["tag_measures"]["tag"])) == ["Rear", "groom", "rear", "up"]
    assert set(tables["tag_measures"].loc[tables["tag_measures"]["tag"] == "rear", "syllables"]) == {"0 3"}
    assert set(tables["tag_group_tests"]["tag"]) == {"groom", "rear", "Rear", "up"}
    assert set(tables["tag_group_summary"].loc[tables["tag_group_summary"]["tag"] == "rear", "syllables"]) == {"0 3"}
    assert not tables["group_summary"].empty
