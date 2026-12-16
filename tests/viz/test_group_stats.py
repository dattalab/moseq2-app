"""The statistics Analysis compares groups with (``moseq2_viz.group_stats``), each checked on small fixed inputs.

Every test and correction is checked against numbers worked by hand from its formula (written out below, so a
reader can follow the arithmetic), and against statsmodels where statsmodels has the same procedure (Tukey's HSD,
Holm, Benjamini-Hochberg). The three groups used throughout:

    a = 1, 2, 3, 4, 5            mean 3,     sum of squares about the mean 10
    b = 2, 4, 6, 8, 10, 12       mean 7,     sum of squares 70
    c = 3, 3.5, 7, 9             mean 5.625, sum of squares 24.6875

Ranked together (N = 15, ties given their average rank): a's ranks 1, 2.5, 4.5, 7.5, 9 (sum 24.5); b's 2.5, 7.5,
10, 12, 14, 15 (sum 61); c's 4.5, 6, 11, 13 (sum 34.5). Three pairs of tied values (2, 3 and 4), so the sum of
t^3 - t over the ties is 3 x 6 = 18.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from moseq2_viz import group_stats as gs

A = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
B = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
C = np.array([3.0, 3.5, 7.0, 9.0])


# ---------------------------------------------------------------------------- point and spread


def test_describe_gives_every_point_and_spread_by_hand():
    found = gs.describe(B)
    # sd = sqrt(70 / 5); quartiles at positions 1.25 and 3.75 of the sorted values (numpy's linear rule); the
    # whiskers reach the farthest values within 1.5 x IQR = 7.5 of the quartiles, -3 and 17, so the extremes
    assert found["n"] == 6
    assert found["mean"] == pytest.approx(7.0)
    assert found["median"] == pytest.approx(7.0)
    assert found["sem"] == pytest.approx(math.sqrt(14) / math.sqrt(6))
    assert (found["q25"], found["q75"]) == pytest.approx((4.5, 9.5))
    assert (found["tukey_low"], found["tukey_high"]) == pytest.approx((2.0, 12.0))
    assert (found["p2_5"], found["p97_5"]) == pytest.approx((2.25, 11.75))


def test_tukeys_whiskers_stop_short_of_an_outlier():
    found = gs.describe([1.0, 2.0, 3.0, 4.0, 100.0])
    # quartiles 2 and 4, so the whiskers reach from 2 - 3 = -1 to 4 + 3 = 7: 100 is outside
    assert (found["tukey_low"], found["tukey_high"]) == (1.0, 4.0)


def test_describe_leaves_out_nans_and_says_nan_where_there_are_too_few():
    assert gs.describe([np.nan, 2.0, 4.0])["mean"] == pytest.approx(3.0)
    one = gs.describe([5.0])
    assert one["n"] == 1 and one["mean"] == 5.0 and math.isnan(one["sem"])
    none = gs.describe([])
    assert none["n"] == 0 and math.isnan(none["median"])


@pytest.mark.parametrize("point, spread, expected", [
    ("mean", "sem", (7.0, 7.0 - math.sqrt(14 / 6), 7.0 + math.sqrt(14 / 6))),
    ("mean", "iqr", (7.0, 4.5, 9.5)),
    ("median", "tukey", (7.0, 2.0, 12.0)),
    ("median", "middle_95", (7.0, 2.25, 11.75)),
])
def test_estimate_picks_the_point_and_the_ends_of_the_spread(point, spread, expected):
    assert gs.estimate(gs.describe(B), point, spread) == pytest.approx(expected)


# ---------------------------------------------------------------------------- which choices go together


def test_post_hoc_tests_follow_their_own_test_and_only_with_more_than_two_groups():
    assert gs.post_hocs("parametric", 3) == ("none", "welch", "tukey")
    assert gs.post_hocs("nonparametric", 4) == ("none", "dunn")
    assert gs.post_hocs("parametric", 2) == ("none",)
    assert gs.post_hocs("none", 5) == ("none",)


def test_check_choices_names_what_does_not_go_together():
    assert gs.check_choices("mean", "sem", "parametric", "tukey", "holm", 3) is None
    assert gs.check_choices("median", "iqr", "nonparametric", "dunn", "bh", 3) is None
    assert "goes with the mean" in gs.check_choices("median", "sem", "none", "none", "none", 2)
    assert "Dunn's test follows Kruskal-Wallis" in gs.check_choices("mean", "sem", "parametric", "dunn", "bh", 3)
    assert "Tukey's HSD follows one-way ANOVA" in gs.check_choices("mean", "sem", "nonparametric", "tukey", "bh", 3)
    # with two groups a post-hoc test is unused, not wrong
    assert gs.check_choices("mean", "sem", "nonparametric", "tukey", "bh", 2) is None
    assert "no correction 'bonferroni'" in gs.check_choices("mean", "sem", "none", "none", "bonferroni", 2)


def test_test_names_follow_the_number_of_groups():
    assert gs.test_name("parametric", 2) == "Welch's t-test"
    assert gs.test_name("nonparametric", 2) == "Mann-Whitney U test"
    assert gs.test_name("parametric", 3) == "one-way ANOVA"
    assert gs.test_name("nonparametric", 3) == "Kruskal-Wallis test"
    assert gs.test_name("none", 3) == ""


# ---------------------------------------------------------------------------- the tests


def test_welchs_t_test_by_hand():
    found = gs.omnibus([A, B], "parametric")
    # variances 2.5 and 14: se^2 = 2.5 / 5 + 14 / 6; df by Welch-Satterthwaite
    se2 = 2.5 / 5 + 14 / 6
    t = (3 - 7) / math.sqrt(se2)
    df = se2 ** 2 / ((2.5 / 5) ** 2 / 4 + (14 / 6) ** 2 / 5)
    assert found.test == "Welch's t-test"
    assert found.statistic == pytest.approx(t)  # -2.3764
    assert float(found.df) == pytest.approx(df, abs=5e-4)  # 6.972
    assert found.p == pytest.approx(2 * stats.t.sf(abs(t), df))  # 0.0493


def test_mann_whitney_u_by_hand_and_against_scipy():
    found = gs.omnibus([A, B], "nonparametric")
    # U counts the pairs (a, b) with a above b, a tie counting a half: 0 + 0.5 + 1 + 1.5 + 2
    assert found.statistic == 5.0
    assert found.p == pytest.approx(stats.mannwhitneyu(A, B, alternative="two-sided").pvalue)  # 0.0814


def test_one_way_anova_by_hand():
    found = gs.omnibus([A, B, C], "parametric")
    # grand mean 79.5 / 15 = 5.3; between 5(2.3^2) + 6(1.7^2) + 4(0.325^2) = 44.2125; within 10 + 70 + 24.6875
    between, within = 44.2125, 104.6875
    f = (between / 2) / (within / 12)
    assert found.test == "one-way ANOVA"
    assert found.statistic == pytest.approx(f)  # 2.534
    assert found.df == "2, 12"
    assert found.p == pytest.approx(stats.f.sf(f, 2, 12))  # 0.121


def test_kruskal_wallis_by_hand():
    found = gs.omnibus([A, B, C], "nonparametric")
    h = 12 / (15 * 16) * (24.5 ** 2 / 5 + 61 ** 2 / 6 + 34.5 ** 2 / 4) - 3 * 16
    h /= 1 - 18 / (15 ** 3 - 15)  # the ties' correction
    assert found.statistic == pytest.approx(h)  # 3.910
    assert found.df == "2"
    assert found.p == pytest.approx(stats.chi2.sf(h, 2))  # 0.142


def test_dunns_test_by_hand():
    z, p = gs.dunn([A, B, C])
    variance = 15 * 16 / 12 - 18 / (12 * 14)  # N(N+1)/12 less the ties' share
    mean_ranks = {"a": 24.5 / 5, "b": 61 / 6, "c": 34.5 / 4}
    sizes = {"a": 5, "b": 6, "c": 4}
    for (i, x), (j, y) in [((0, "a"), (1, "b")), ((0, "a"), (2, "c")), ((1, "b"), (2, "c"))]:
        expected = (mean_ranks[x] - mean_ranks[y]) / math.sqrt(variance * (1 / sizes[x] + 1 / sizes[y]))
        assert z[i, j] == pytest.approx(expected)
        assert z[j, i] == pytest.approx(-expected)
        assert p[i, j] == pytest.approx(2 * stats.norm.sf(abs(expected)))
    # a with b: z = -1.9501, p = 0.0512
    assert z[0, 1] == pytest.approx(-1.9501, abs=1e-4)
    assert p[0, 1] == pytest.approx(0.0512, abs=1e-4)


def test_pairwise_welch_tests_each_pair_alone():
    found = gs.pairwise([A, B, C], "welch", ["a", "b", "c"])
    assert [(i, j) for i, j, _ in found] == [(0, 1), (0, 2), (1, 2)]
    for (i, j, result), (x, y) in zip(found, [(A, B), (A, C), (B, C)]):
        expected = stats.ttest_ind(x, y, equal_var=False)
        assert result.statistic == pytest.approx(expected.statistic)
        assert result.p == pytest.approx(expected.pvalue)


def test_tukeys_hsd_against_statsmodels_and_its_q_by_hand():
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    found = gs.pairwise([A, B, C], "tukey", ["a", "b", "c"])
    reference = pairwise_tukeyhsd(np.concatenate([A, B, C]), ["a"] * 5 + ["b"] * 6 + ["c"] * 4)
    mse = 104.6875 / 12
    for (i, j, result), p, (x, y) in zip(found, reference.pvalues, [(A, B), (A, C), (B, C)]):
        assert result.p == pytest.approx(p, abs=1e-3)  # statsmodels' studentized range is a close approximation
        q = abs(x.mean() - y.mean()) / math.sqrt(mse / 2 * (1 / x.size + 1 / y.size))
        assert result.statistic == pytest.approx(q)
        assert result.df == "12"
    assert found[0][2].statistic == pytest.approx(3.1629, abs=1e-4)


def test_a_test_with_too_few_values_or_none_varying_has_no_p_value():
    few = gs.omnibus([A, np.array([4.0])], "parametric", ["saline", "drug"])
    assert math.isnan(few.p) and few.note == gs.TOO_FEW.format(groups="drug")
    flat = gs.omnibus([np.ones(3), np.ones(4)], "nonparametric")
    assert math.isnan(flat.p) and flat.note == gs.NO_VARIATION
    pairs = gs.pairwise([A, B, np.array([1.0])], "dunn", ["a", "b", "c"])
    assert all(math.isnan(result.p) for _, _, result in pairs)


# ---------------------------------------------------------------------------- the corrections


P = np.array([0.01, 0.04, 0.03, 0.2, 0.005])


def test_holm_by_hand_and_against_statsmodels():
    from statsmodels.stats.multitest import multipletests

    # sorted 0.005, 0.01, 0.03, 0.04, 0.2 times 5, 4, 3, 2, 1: 0.025, 0.04, 0.09, 0.08 -> 0.09, 0.2
    expected = np.array([0.04, 0.09, 0.09, 0.2, 0.025])
    assert gs.holm(P) == pytest.approx(expected)
    assert gs.holm(P) == pytest.approx(multipletests(P, method="holm")[1])


def test_benjamini_hochberg_by_hand_and_against_statsmodels():
    from statsmodels.stats.multitest import multipletests

    # sorted p times 5 / rank: 0.025, 0.025, 0.05, 0.05, 0.2, each the smallest from itself up
    expected = np.array([0.025, 0.05, 0.05, 0.2, 0.025])
    assert gs.benjamini_hochberg(P) == pytest.approx(expected)
    assert gs.benjamini_hochberg(P) == pytest.approx(multipletests(P, method="fdr_bh")[1])


def test_corrections_never_pass_one_and_leave_nans_out_of_the_family():
    assert gs.holm([0.6, 0.7]).max() == 1.0
    found = gs.correct([0.01, np.nan, 0.04], "holm")
    assert math.isnan(found[1])
    assert found[[0, 2]] == pytest.approx([0.02, 0.04])  # a family of two
    assert gs.correct([0.01, 0.04], "none") == pytest.approx([0.01, 0.04])


@pytest.mark.parametrize("p, marks", [(0.0005, "***"), (0.001, "**"), (0.009, "**"), (0.04, "*"), (0.05, ""),
                                      (math.nan, "")])
def test_asterisks_mark_each_threshold_the_p_value_is_below(p, marks):
    assert gs.stars(p) == marks


# ---------------------------------------------------------------------------- comparing many syllables at once


def _values(items: dict) -> pd.DataFrame:
    """``compare``'s input from ``{item: {group: values}}``."""
    rows = [{"item": item, "group": group, "value": value}
            for item, groups in items.items() for group, values in groups.items() for value in values]
    return pd.DataFrame(rows)


def test_two_groups_one_row_per_syllable_corrected_across_the_syllables():
    values = _values({0: {"x": A, "y": B}, 1: {"x": A, "y": C}, 2: {"x": B, "y": C}})
    found = gs.compare(values, ["x", "y"], test="parametric", correction="bh")
    assert list(found.columns) == list(gs.COLUMNS)
    assert list(found["comparison"]) == ["x vs y"] * 3
    raw = [stats.ttest_ind(x, y, equal_var=False).pvalue for x, y in [(A, B), (A, C), (B, C)]]
    assert list(found["p"]) == pytest.approx(raw)
    assert list(found["p_corrected"]) == pytest.approx(gs.benjamini_hochberg(raw))
    assert list(found["stars"]) == [gs.stars(p) for p in gs.benjamini_hochberg(raw)]
    assert found["difference"].iloc[0] == pytest.approx(3 - 7)
    assert found["n"].iloc[0] == "x: 5; y: 6"


def test_more_groups_correct_the_pairs_within_each_syllable_then_each_pair_across_the_syllables():
    values = _values({0: {"x": A, "y": B, "z": C}, 1: {"x": B, "y": C, "z": A}})
    found = gs.compare(values, ["x", "y", "z"], test="parametric", post_hoc="welch", correction="holm")
    assert list(found["comparison"]) == ["all groups", "x vs y", "x vs z", "y vs z"] * 2
    first = found[found["item"] == 0]
    pairs = first[first["comparison"] != "all groups"]
    assert list(pairs["p_within"]) == pytest.approx(gs.holm(pairs["p"].to_numpy()))
    # each comparison's own family across the two syllables
    for comparison, part in found.groupby("comparison"):
        level = part["p_within"].where(part["p_within"].notna(), part["p"]).to_numpy()
        assert list(part["p_corrected"]) == pytest.approx(gs.holm(level)), comparison
    omnibus = found[found["comparison"] == "all groups"]
    assert omnibus["p_within"].isna().all()
    assert omnibus["p"].iloc[0] == pytest.approx(stats.f_oneway(A, B, C).pvalue)


def test_tukeys_p_values_are_not_corrected_again_within_a_syllable():
    values = _values({0: {"x": A, "y": B, "z": C}})
    found = gs.compare(values, ["x", "y", "z"], test="parametric", post_hoc="tukey", correction="holm")
    pairs = found[found["comparison"] != "all groups"]
    assert list(pairs["p_within"]) == pytest.approx(list(pairs["p"]))


def test_without_correction_across_the_asterisks_follow_the_pairs_correction_only():
    values = _values({0: {"x": A, "y": B, "z": C}, 1: {"x": B, "y": C, "z": A}})
    found = gs.compare(values, ["x", "y", "z"], test="nonparametric", post_hoc="dunn", correction="bh",
                       across=False)
    level = found["p_within"].where(found["p_within"].notna(), found["p"])
    assert list(found["p_corrected"]) == pytest.approx(list(level))


def test_a_syllable_that_cannot_be_tested_is_left_out_of_the_family():
    values = _values({0: {"x": A, "y": B}, 1: {"x": A, "y": np.array([3.0])}, 2: {"x": B, "y": C}})
    found = gs.compare(values, ["x", "y"], test="parametric", correction="holm")
    untested = found[found["item"] == 1].iloc[0]
    assert math.isnan(untested["p"]) and math.isnan(untested["p_corrected"]) and untested["stars"] == ""
    assert untested["note"] == gs.TOO_FEW.format(groups="y")
    raw = [stats.ttest_ind(x, y, equal_var=False).pvalue for x, y in [(A, B), (B, C)]]
    assert list(found[found["item"] != 1]["p_corrected"]) == pytest.approx(gs.holm(raw))


def test_the_median_gives_the_difference_with_the_median_point():
    values = _values({0: {"x": np.array([1.0, 2.0, 30.0]), "y": np.array([4.0, 5.0, 6.0])}})
    found = gs.compare(values, ["x", "y"], test="nonparametric", point="median")
    assert found["difference"].iloc[0] == pytest.approx(2.0 - 5.0)


def test_no_test_or_one_group_compares_nothing():
    values = _values({0: {"x": A, "y": B}})
    assert gs.compare(values, ["x", "y"], test="none").empty
    assert gs.compare(values, ["x"], test="parametric").empty
