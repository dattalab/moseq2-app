"""Comparing groups of recordings, each recording counted once: the file layer.

Every function here takes numbers and returns numbers; nothing reads a project.
Analysis (``moseq2_viz.project``) calls them with one value per recording for
each syllable or measure, the recordings in their groups.

- ``describe`` gives a group's values every point and spread estimate: how
  many, the mean and median, the standard error of the mean (n - 1 in the
  standard deviation), the quartiles (numpy's linear percentiles), Tukey's
  whiskers (from the quartiles out to the farthest value within 1.5 times the
  interquartile range of them) and the middle 95% (the 2.5th to 97.5th
  percentile). ``estimate`` picks one point and one spread from it.
- ``omnibus`` tests whether the groups differ: for two groups Welch's t-test
  (``parametric``, scipy's ``ttest_ind`` with ``equal_var=False``) or the
  Mann-Whitney U test (``nonparametric``, two-sided, scipy's ``mannwhitneyu``);
  for more, one-way ANOVA (``f_oneway``) or Kruskal-Wallis (``kruskal``).
- ``pairwise`` compares every pair of groups after the omnibus test: pairwise
  Welch t-tests or Tukey's HSD (scipy's ``tukey_hsd``, whose p-values are
  already corrected for the pairs) after ANOVA, Dunn's test (``dunn``) after
  Kruskal-Wallis. ``post_hocs`` says which go with which test.
- ``holm`` and ``benjamini_hochberg`` correct a family of p-values for
  multiple comparisons (``correct``); ``stars`` marks a p-value with asterisks
  (``STARS``).
- ``compare`` runs all of it over many syllables or measures at once and
  returns one row per test, with every number behind each asterisk.

No test resamples. A test needs at least two values in every group and some
variation among them; otherwise its p-value is NaN, its row says why, and it
is left out of every correction's family.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from moseq2_common.errors import in_sentence, with_list

__all__ = ["CORRECTIONS", "POINTS", "POST_HOCS", "SPREADS", "STARS", "TESTS", "TestResult", "benjamini_hochberg",
           "check_choices", "compare", "correct", "describe", "dunn", "estimate", "holm", "omnibus", "pairwise",
           "post_hocs", "stars", "test_name"]

#: The point estimates, the spread estimates, the tests, the post-hoc tests and the corrections, by the value a
#: setting holds.
POINTS = ("mean", "median")
SPREADS = ("sem", "iqr", "tukey", "middle_95")
TESTS = ("none", "parametric", "nonparametric")
POST_HOCS = ("none", "welch", "tukey", "dunn")
CORRECTIONS = ("none", "holm", "bh")

#: The asterisks: a p-value below each threshold gets that many, the smallest threshold it is below winning.
STARS = ((0.001, "***"), (0.01, "**"), (0.05, "*"))

#: Each test's name in the results, by the setting's value and whether there are two groups or more.
_TEST_NAMES = {("parametric", True): "Welch's t-test", ("nonparametric", True): "Mann-Whitney U test",
               ("parametric", False): "one-way ANOVA", ("nonparametric", False): "Kruskal-Wallis test"}
_POST_HOC_NAMES = {"welch": "Welch's t-test", "tukey": "Tukey's HSD", "dunn": "Dunn's test"}

#: Why a test has no p-value (Claude's drafts, for John).
TOO_FEW = "fewer than 2 recordings with a value in {groups}"
NO_VARIATION = "no variation among the recordings' values"


@dataclass(frozen=True)
class TestResult:
    """One test: its name, its statistic (t, U, F, H, z or the studentized range q), its degrees of freedom as
    the test states them (``"8.53"``, ``"2, 12"``; empty where the test has none) and its p-value (NaN when it
    can't be computed, ``note`` saying why)."""

    test: str
    statistic: float = math.nan
    df: str = ""
    p: float = math.nan
    note: str = ""


# ------------------------------------------------------------------------------- point and spread


def _finite(values) -> np.ndarray:
    values = np.asarray(values, dtype=float).ravel()
    return values[np.isfinite(values)]


def describe(values) -> dict:
    """Every point and spread estimate of ``values`` (NaNs left out): ``n``, ``mean``, ``median``, ``sem``,
    ``q25``, ``q75``, ``tukey_low``, ``tukey_high``, ``p2_5`` and ``p97_5``. NaN where there are too few values:
    every one with none, the standard error with one."""
    values = _finite(values)
    n = int(values.size)
    out = {"n": n}
    if n == 0:
        return {**out, **dict.fromkeys(("mean", "median", "sem", "q25", "q75", "tukey_low", "tukey_high", "p2_5",
                                        "p97_5"), math.nan)}
    q25, q75, p2_5, p97_5 = np.percentile(values, [25, 75, 2.5, 97.5])
    reach = 1.5 * (q75 - q25)
    inside = values[(values >= q25 - reach) & (values <= q75 + reach)]
    return {**out, "mean": float(values.mean()), "median": float(np.median(values)),
            "sem": float(values.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan,
            "q25": float(q25), "q75": float(q75), "tukey_low": float(inside.min()), "tukey_high": float(inside.max()),
            "p2_5": float(p2_5), "p97_5": float(p97_5)}


def estimate(described: Mapping, point: str, spread: str) -> tuple[float, float, float]:
    """The point estimate ``point`` and the low and high ends of the spread ``spread`` from ``describe``'s
    numbers: the standard error either side of the mean, or the interquartile range, Tukey's whiskers or the
    middle 95%."""
    if point not in POINTS or spread not in SPREADS:
        raise ValueError(f"No point estimate {point!r} or spread {spread!r}: the points are {POINTS} and the "
                         f"spreads {SPREADS}.")
    middle = described[point]
    if spread == "sem":
        return middle, middle - described["sem"], middle + described["sem"]
    low, high = {"iqr": ("q25", "q75"), "tukey": ("tukey_low", "tukey_high"), "middle_95": ("p2_5", "p97_5")}[spread]
    return middle, described[low], described[high]


# ------------------------------------------------------------------------------- which tests go together


def test_name(test: str, k: int) -> str:
    """The name of ``test`` (``parametric`` or ``nonparametric``) for ``k`` groups; empty for ``none``."""
    return "" if test == "none" else _TEST_NAMES[(test, k == 2)]


def post_hocs(test: str, k: int) -> tuple[str, ...]:
    """The post-hoc tests that may follow ``test`` with ``k`` groups: none with two groups or without a test,
    pairwise Welch t-tests or Tukey's HSD after ANOVA, Dunn's test after Kruskal-Wallis; ``none`` always."""
    if k <= 2 or test == "none":
        return ("none",)
    return ("none", "welch", "tukey") if test == "parametric" else ("none", "dunn")


def check_choices(point: str, spread: str, test: str, post_hoc: str, correction: str, k: int) -> str | None:
    """What is wrong with these choices for ``k`` groups, said as a sentence; None when they go together. The
    standard error is of the mean, so it goes with the mean only; a post-hoc test must follow its own omnibus test
    (``post_hocs``). A post-hoc test chosen with two groups or fewer is not wrong, only unused."""
    for value, allowed, what in ((point, POINTS, "point estimate"), (spread, SPREADS, "spread estimate"),
                                 (test, TESTS, "significance test"), (post_hoc, POST_HOCS, "post-hoc test"),
                                 (correction, CORRECTIONS, "correction")):
        if value not in allowed:
            return with_list(f"There is no {what} {value!r}; the {what}s are {in_sentence(allowed)}.", list(allowed))
    if spread == "sem" and point != "mean":
        return "The standard error is the standard error of the mean, so it goes with the mean, not the median."
    if k > 2 and post_hoc not in post_hocs(test, k):
        after = {"tukey": "one-way ANOVA (the parametric test)", "welch": "one-way ANOVA (the parametric test)",
                 "dunn": "Kruskal-Wallis (the nonparametric test)"}[post_hoc]
        return f"{_POST_HOC_NAMES[post_hoc]} follows {after}, and the significance test is {test}."
    return None


# ------------------------------------------------------------------------------- tests


def _ready(samples: Sequence[np.ndarray], names: Sequence[str]) -> str:
    """Why ``samples`` can't be tested (``TOO_FEW``, ``NO_VARIATION``); empty when they can."""
    few = [name for name, sample in zip(names, samples) if sample.size < 2]
    if few:
        return TOO_FEW.format(groups=", ".join(few))
    pooled = np.concatenate(samples)
    if np.all(pooled == pooled[0]):
        return NO_VARIATION
    return ""


def _number(value) -> float:
    value = float(value)
    return value if math.isfinite(value) else math.nan


def _df(*values: float) -> str:
    return ", ".join(f"{v:.4g}" for v in values)


def omnibus(samples: Sequence, test: str, names: Sequence[str] | None = None) -> TestResult:
    """Whether the groups whose values are ``samples`` differ, by ``test`` (``parametric`` or ``nonparametric``):
    Welch's t-test or Mann-Whitney U (two-sided) for two groups, one-way ANOVA or Kruskal-Wallis for more."""
    from scipy import stats

    samples = [_finite(sample) for sample in samples]
    names = list(names or [str(i) for i in range(len(samples))])
    name = test_name(test, len(samples))
    why = _ready(samples, names)
    if why:
        return TestResult(name, note=why)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(samples) == 2 and test == "parametric":
            found = stats.ttest_ind(samples[0], samples[1], equal_var=False)
            result = TestResult(name, _number(found.statistic), _df(found.df), _number(found.pvalue))
        elif len(samples) == 2:
            found = stats.mannwhitneyu(samples[0], samples[1], alternative="two-sided")
            result = TestResult(name, _number(found.statistic), "", _number(found.pvalue))
        elif test == "parametric":
            found = stats.f_oneway(*samples)
            n = sum(sample.size for sample in samples)
            result = TestResult(name, _number(found.statistic), _df(len(samples) - 1, n - len(samples)),
                                _number(found.pvalue))
        else:
            found = stats.kruskal(*samples)
            result = TestResult(name, _number(found.statistic), _df(len(samples) - 1), _number(found.pvalue))
    if math.isnan(result.p):
        return TestResult(name, note=NO_VARIATION)
    return result


def dunn(samples: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Dunn's test (Dunn 1964) for every pair of the groups whose values are ``samples``, with ties corrected: each
    pair's z, ``(mean rank i - mean rank j) / sqrt((N (N + 1) / 12 - T / (12 (N - 1))) (1 / n_i + 1 / n_j))``,
    the ranks taken over every value together (ties given their average rank) and ``T`` the sum of ``t^3 - t`` over
    each run of ``t`` tied values; and its two-sided p-value from the normal distribution. Two k x k arrays, z and
    p, uncorrected (``correct`` corrects them)."""
    from scipy import stats

    samples = [_finite(sample) for sample in samples]
    sizes = np.array([sample.size for sample in samples], dtype=float)
    pooled = np.concatenate(samples)
    n = pooled.size
    ranks = stats.rankdata(pooled)
    edges = np.concatenate(([0], np.cumsum(sizes).astype(int)))
    mean_ranks = np.array([ranks[edges[i]:edges[i + 1]].mean() for i in range(len(samples))])
    _, tied = np.unique(pooled, return_counts=True)
    ties = float(np.sum(tied.astype(float) ** 3 - tied))
    variance = n * (n + 1) / 12.0 - ties / (12.0 * (n - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mean_ranks[:, None] - mean_ranks[None, :]) / np.sqrt(variance * (1 / sizes[:, None] + 1 / sizes[None, :]))
    p = 2 * stats.norm.sf(np.abs(z))
    return z, p


def _tukey(samples: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, int]:
    """Tukey's HSD (Tukey-Kramer for unequal groups): each pair's studentized range q, ``|mean i - mean j| /
    sqrt(MSE / 2 (1 / n_i + 1 / n_j))`` with MSE the pooled within-group variance, its p-value (scipy's
    ``tukey_hsd``) and the degrees of freedom, N - k."""
    from scipy import stats

    sizes = np.array([sample.size for sample in samples], dtype=float)
    k, n = len(samples), int(sizes.sum())
    means = np.array([sample.mean() for sample in samples])
    mse = sum(((sample - sample.mean()) ** 2).sum() for sample in samples) / (n - k)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.abs(means[:, None] - means[None, :]) / np.sqrt(mse / 2 * (1 / sizes[:, None] + 1 / sizes[None, :]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = np.asarray(stats.tukey_hsd(*samples).pvalue, dtype=float)
    return q, p, n - k


def pairwise(samples: Sequence, post_hoc: str, names: Sequence[str] | None = None) -> list[tuple[int, int, TestResult]]:
    """Every pair of the groups whose values are ``samples`` compared by ``post_hoc`` (``welch``, ``tukey`` or
    ``dunn``), in order (0 with 1, 0 with 2, ..., 1 with 2, ...), as (i, j, result). Tukey's p-values are already
    corrected for the pairs; the others are not."""
    from scipy import stats

    samples = [_finite(sample) for sample in samples]
    names = list(names or [str(i) for i in range(len(samples))])
    name = _POST_HOC_NAMES[post_hoc]
    pairs = [(i, j) for i in range(len(samples)) for j in range(i + 1, len(samples))]
    why = _ready(samples, names)
    if why:
        return [(i, j, TestResult(name, note=why)) for i, j in pairs]
    out = []
    if post_hoc == "tukey":
        q, p, dof = _tukey(samples)
        for i, j in pairs:
            found = TestResult(name, _number(q[i, j]), _df(dof), _number(p[i, j]))
            out.append((i, j, found if not math.isnan(found.p) else TestResult(name, note=NO_VARIATION)))
        return out
    if post_hoc == "dunn":
        z, p = dunn(samples)
        for i, j in pairs:
            found = TestResult(name, _number(z[i, j]), "", _number(p[i, j]))
            out.append((i, j, found if not math.isnan(found.p) else TestResult(name, note=NO_VARIATION)))
        return out
    for i, j in pairs:
        pair = [samples[i], samples[j]]
        if _ready(pair, [names[i], names[j]]):
            out.append((i, j, TestResult(name, note=_ready(pair, [names[i], names[j]]))))
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = stats.ttest_ind(pair[0], pair[1], equal_var=False)
        result = TestResult(name, _number(found.statistic), _df(found.df), _number(found.pvalue))
        out.append((i, j, result if not math.isnan(result.p) else TestResult(name, note=NO_VARIATION)))
    return out


# ------------------------------------------------------------------------------- corrections


def holm(p) -> np.ndarray:
    """Holm's step-down correction of the p-values ``p`` (Holm 1979), which holds the chance of any false positive
    among them at the level: the i-th smallest becomes the largest of ``(m - j + 1) p_(j)`` for j up to i, at most
    1."""
    p = np.asarray(p, dtype=float)
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    scaled = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.maximum.accumulate(scaled)
    return out


def benjamini_hochberg(p) -> np.ndarray:
    """The Benjamini-Hochberg correction of the p-values ``p`` (Benjamini and Hochberg 1995), which holds the
    expected share of false positives among those called significant at the level: the i-th smallest becomes the
    smallest of ``m p_(j) / j`` for j from i up, at most 1."""
    p = np.asarray(p, dtype=float)
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    scaled = p[order] * m / np.arange(1, m + 1)
    out = np.empty(m)
    out[order] = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    return out


def correct(p, method: str) -> np.ndarray:
    """The p-values ``p`` corrected by ``method`` (``holm``, ``bh`` or ``none``), NaNs kept as they are and left
    out of the family."""
    p = np.asarray(p, dtype=float)
    out = p.copy()
    if method == "none":
        return out
    if method not in ("holm", "bh"):
        raise ValueError(f"No correction {method!r}; the corrections are {CORRECTIONS}.")
    tested = np.isfinite(p)
    out[tested] = (holm if method == "holm" else benjamini_hochberg)(p[tested])
    return out


def stars(p: float) -> str:
    """The asterisks a p-value gets (``STARS``): ``***`` below 0.001, ``**`` below 0.01, ``*`` below 0.05, none
    otherwise or for NaN."""
    if p is None or not math.isfinite(p):
        return ""
    return next((mark for threshold, mark in STARS if p < threshold), "")


# ------------------------------------------------------------------------------- many at once

#: The columns ``compare`` returns, in order.
COLUMNS = ("item", "comparison", "group_a", "group_b", "test", "statistic", "df", "n", "difference", "p",
           "p_within", "p_corrected", "correction", "stars", "note")


def compare(values: pd.DataFrame, groups: Sequence[str], *, test: str, post_hoc: str = "none",
            correction: str = "none", point: str = "mean", across: bool = True) -> pd.DataFrame:
    """Every test of ``values`` (columns ``item``, ``group`` and ``value``: one row per recording and item, each
    item a syllable or a measure), the groups in the order ``groups`` gives, one row per test (``COLUMNS``).

    For each item: the omnibus test (``omnibus``; with two groups it is the comparison of the pair, named ``A vs
    B``, otherwise ``all groups``) and, with more than two groups, every pair by ``post_hoc``. ``p`` is each test's
    own p-value. With more than two groups, ``p_within`` is a pair's p-value corrected by ``correction`` over the
    item's pairs (Tukey's already is, so it is not corrected again). ``p_corrected`` is the p-value the asterisks
    mark: corrected over the items, the omnibus tests as one family and each pair's tests as another, when
    ``across``; ``p_within`` (or ``p``) otherwise. ``difference`` is a pair's ``point`` estimate in its first group
    minus its second. ``n`` gives each group's count. Empty with no ``test``, or fewer than two groups."""
    groups = list(groups)
    if test == "none" or len(groups) < 2:
        return pd.DataFrame(columns=list(COLUMNS))
    k = len(groups)
    pick = np.mean if point == "mean" else np.median
    rows: list[dict] = []
    for item, part in values.groupby("item", sort=False):
        samples = [_finite(part.loc[part["group"] == group, "value"]) for group in groups]
        counts = "; ".join(f"{group}: {sample.size}" for group, sample in zip(groups, samples))
        result = omnibus(samples, test, groups)
        base = {"item": item, "n": counts, "correction": correction}
        if k == 2:
            difference = (float(pick(samples[0]) - pick(samples[1]))
                          if samples[0].size and samples[1].size else math.nan)
            rows.append({**base, "comparison": f"{groups[0]} vs {groups[1]}", "group_a": groups[0],
                         "group_b": groups[1], "test": result.test, "statistic": result.statistic, "df": result.df,
                         "difference": difference, "p": result.p, "p_within": math.nan, "note": result.note})
            continue
        rows.append({**base, "comparison": "all groups", "group_a": "", "group_b": "", "test": result.test,
                     "statistic": result.statistic, "df": result.df, "difference": math.nan, "p": result.p,
                     "p_within": math.nan, "note": result.note})
        if post_hoc == "none":
            continue
        found = pairwise(samples, post_hoc, groups)
        raw = np.array([pair.p for _, _, pair in found])
        within = raw.copy() if post_hoc == "tukey" else correct(raw, correction)
        for (i, j, pair), adjusted in zip(found, within):
            difference = (float(pick(samples[i]) - pick(samples[j]))
                          if samples[i].size and samples[j].size else math.nan)
            rows.append({**base, "comparison": f"{groups[i]} vs {groups[j]}", "group_a": groups[i],
                         "group_b": groups[j], "test": pair.test, "statistic": pair.statistic, "df": pair.df,
                         "difference": difference, "p": pair.p, "p_within": float(adjusted), "note": pair.note})
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    if table.empty:
        return table
    level = table["p_within"].where(table["p_within"].notna(), table["p"]).to_numpy(dtype=float)
    final = level.copy()
    if across:
        for _, index in table.groupby("comparison", sort=False).groups.items():
            at = table.index.get_indexer(index)
            final[at] = correct(level[at], correction)
    table["p_corrected"] = final
    table["stars"] = [stars(p) for p in final]
    return table
