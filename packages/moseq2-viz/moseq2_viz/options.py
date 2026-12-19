"""The settings of each analysis step, declared once.

One class per step of the file layer (``moseq2_viz.steps``). Each field carries
its default, its command-line flags, its click type and its help text.

``AnalysisOptions`` reads ``config.yaml``'s ``analysis`` section
(``ANALYSIS_STAGE``): how Analysis compares the groups (the measure, whether
syllable by syllable or tag by tag, the point and spread estimates, the test,
the post-hoc test and the correction) and how it shows the transitions. ``moseq2 analyze`` takes them as options and the notebook's Analysis
step as controls, and both save them there. The other classes have no section:
``CrowdMovieOptions`` is the file layer's crowd movies
(``moseq2_viz.steps.make_crowd_movies``), and ``moseq2 analyze`` draws the
figures of the rest at their defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import click

from moseq2_common.options import Control, Options, option


@dataclass(frozen=True, kw_only=True)
class SyllableCoverageOptions(Options):
    """How many syllables a step includes."""

    max_syllable: int | None = option(
        None, "--max-syllable", type=int,
        help="Max syllable to include (default: auto, enough to cover --n-explained % of usage)")
    n_explained: int = option(99, "--n-explained", type=int,
                              help="Percent of usage to cover when --max-syllable is not set (default: 99)")


def available_cpus() -> int:
    """The CPUs this process may run on.

    Its CPU affinity where the operating system reports one (Linux, which is how a
    SLURM allocation smaller than the node shows), else the machine's count (macOS,
    Windows).
    """
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


@dataclass(frozen=True, kw_only=True)
class CrowdMovieOptions(SyllableCoverageOptions):
    """The crowd movies of the file layer: ``moseq2_viz.steps.make_crowd_movies``.

    ``processes`` left as None becomes the number of CPUs available to the process
    (``available_cpus``).
    """

    max_examples: int = option(20, "--max-examples", "-m", type=int, help="number of examples to show")
    processes: int | None = option(
        None, "--processes", type=int,
        help="number of processes to use for rendering crowd movies (default: every CPU "
             "available to this process)")
    separate_by: str = option("default", "--separate-by",
                              type=click.Choice(["default", "groups", "sessions", "subjects"]),
                              help="generate crowd movies by specified grouping")
    specific_syllable: int | None = option(None, "--specific-syllable", type=int,
                                           help="index of the specific syllable to render")
    session_names: tuple = option((), "--session-names", "-s", type=str, multiple=True,
                                  help="specific sessions to create crowd movies from")
    sort: bool = option(True, "--sort", type=bool, help="sort syllables by usage")
    count: str = option("usage", "--count", type=click.Choice(["usage", "frames"]),
                        help="How to quantify syllable usage")
    gaussfilter_space: tuple = option((0, 0), "--gaussfilter-space", type=(float, float),
                                      help="x sigma and y sigma for Gaussian spatial filter to apply to data")
    medfilter_space: tuple = option((0,), "--medfilter-space", type=int, multiple=True,
                                    help="kernel size for median spatial filter")
    min_height: int = option(10, "--min-height", type=int, help="Minimum height for scaling videos")
    max_height: int = option(120, "--max-height", type=int, help="Maximum height for scaling videos")
    raw_size: tuple = option((512, 424), "--raw-size", type=(int, int), help="frame dimension of original videos")
    scale: float = option(1, "--scale", type=float, help="Scaling from pixel units to mm")
    cmap: str = option("jet", "--cmap", type=str,
                       help="Name of valid Matplotlib colormap for false-coloring images")
    max_dur: int = option(60, "--max-dur",
                          help="Exclude syllables longer than this number of frames (None for no limit)")
    min_dur: int = option(4, "--min-dur", help="Exclude syllables shorter than this number of frames")
    legacy_jitter_fix: bool = option(False, "--legacy-jitter-fix", type=bool,
                                     help="Set to true if you notice jitter in your crowd movies")
    frame_path: str = option("frames", "--frame-path", type=str, help="Path to depth frames in h5 file")
    progress_bar: bool = option(False, "--progress-bar", "-p", is_flag=True, setting=False,
                                help="Show verbose progress bars.")
    pad: int = option(10, "--pad", help="Pad crowd movie videos with this many frames.")
    seed: int = option(0, "--seed", type=int,
                       help="Defines random seed for selecting syllable instances to plot")
    select_median_duration_instances: bool = option(
        False, "--select-median-duration-instances", is_flag=True,
        help="Show the examples whose duration is closest to the syllable's median duration")

    def __post_init__(self):
        if self.processes is None:
            object.__setattr__(self, "processes", available_cpus())


@dataclass(frozen=True, kw_only=True)
class ScalarSummaryOptions(Options):
    """``moseq2_viz.steps.plot_scalar_summary``."""

    colors: tuple | None = option(None, "-c", "--colors", type=str, multiple=True,
                                  help="Colors to plot groups with.")


@dataclass(frozen=True, kw_only=True)
class HeatmapOptions(Options):
    """``moseq2_viz.steps.plot_group_position_heatmaps`` and ``plot_verbose_position_heatmaps``."""

    normalize: bool = option(False, "--normalize", type=bool, is_flag=True,
                             help="normalize the PDF so that min and max values range from 0-1")


@dataclass(frozen=True, kw_only=True)
class TransitionGraphOptions(SyllableCoverageOptions):
    """``moseq2_viz.steps.plot_transition_graph``."""

    group: tuple | None = option(None, "-g", "--group", type=str, multiple=True,
                                 help="the groups to include in the transition graph")
    normalize: str = option("bigram", "--normalize", type=click.Choice(["bigram", "rows", "columns"]),
                            help="How to normalize transition probabilities")
    edge_threshold: float = option(0.001, "--edge-threshold", type=float, help="Threshold for edges to show")
    usage_threshold: float = option(0, "--usage-threshold", type=float, help="Threshold for nodes to show")
    layout: str = option("spring", "--layout", type=str, help="networkx layout algorithm")
    keep_orphans: bool = option(False, "--keep-orphans", "-k", type=bool, is_flag=True,
                                help="Show orphaned nodes")
    orphan_weight: float = option(0, "--orphan-weight", type=float, help="Weight for non-existent connections")
    arrows: bool = option(False, "--arrows", type=bool, is_flag=True, help="Show arrows")
    sort: bool = option(True, "--sort", type=bool, help="Sort syllables by usage")
    count: str = option("usage", "--count", type=click.Choice(["usage", "frames"]),
                        help="How to quantify syllable usage")
    scale_node_by_usage: bool = option(True, "--scale-node-by-usage", type=bool,
                                       help="Scale node sizes by usages probabilities")
    width_per_group: float = option(8, "--width-per-group", type=float, help="Width for figure canvas per group")


@dataclass(frozen=True, kw_only=True)
class StatsPlotOptions(SyllableCoverageOptions):
    """``moseq2_viz.steps.plot_stats``."""

    stat: str = option("usage", "--stat", type=str, help="Statistic to plot")
    sort: bool = option(True, "--sort", type=bool, help="Sort syllables by usage")
    figsize: tuple = option((10, 5), "--figsize", type=tuple, help="Figure size of the plotted figure.")
    count: str = option("usage", "--count", type=click.Choice(["usage", "frames"]),
                        help="How to relabel syllables")
    group: tuple | None = option(None, "-g", "--group", type=str, multiple=True, help="Name of group(s) to show")
    ordering: str = option("stat", "-o", "--ordering", type=str, help="How to order syllables in plot")
    ctrl_group: str | None = option(None, "--ctrl-group", type=str, help="Name of control group")
    exp_group: str | None = option(None, "--exp-group", type=str, help="Name of experimental group")
    colors: tuple | None = option(None, "-c", "--colors", type=str, multiple=True,
                                  help="Colors to plot groups with")


#: The per-syllable measures Analysis compares the groups by, as (column, name, unit): the columns of each
#: recording's measures of each syllable (``moseq2_viz.project``), the bouts' first and then the measures the
#: syllables' statistics hold (``moseq2_viz.syllable_results.MEASURES``). Shares are shown as percentages.
SYLLABLE_MEASURES = (
    ("share_of_frames", "Time spent", "% of frames"),
    ("share_of_bouts", "Usage", "% of bouts"),
    ("bouts", "Number of bouts", "bouts"),
    ("bouts_per_minute", "Bouts per minute", "bouts/min"),
    ("mean_bout_s", "Mean bout duration", "s"),
    ("median_bout_s", "Median bout duration", "s"),
    ("speed_mm_s", "Speed", "mm/s"),
    ("speed_3d_mm_s", "Speed in 3D", "mm/s"),
    ("angular_velocity_deg_s", "Angular velocity", "°/s"),
    ("turning_speed_deg_s", "Turning speed", "°/s"),
    ("height_mm", "Height", "mm"),
    ("area_mm2", "Area", "mm²"),
    ("length_mm", "Length", "mm"),
    ("width_mm", "Width", "mm"),
    ("distance_to_center_mm", "Distance from the arena's center", "mm"),
)


@dataclass(frozen=True, kw_only=True)
class AnalysisOptions(Options):
    """How Analysis compares the groups and shows its views (``moseq2_viz.project``). None of them changes what
    the analysis computes: they choose what its charts and exports show, so changing one puts only the views (the
    group comparisons' figures and exports) out of date."""

    SECTION = "analysis"

    measure: str = option(
        "share_of_frames", "--measure", type=click.Choice([key for key, _, _ in SYLLABLE_MEASURES]),
        help="The measure the groups are compared by, for each syllable or tag: time spent (share_of_frames, the "
             "share of a recording's frames in the syllable or tag), usage (share_of_bouts), the number of bouts, "
             "bouts per minute, the mean or median bout duration, or the mean over the syllable's or tag's frames of "
             "speed, speed in 3D, angular velocity, turning speed, height, area, length, width or distance from the "
             "arena's center.",
        control=Control("choice", "Measure", choices=tuple((key, f"{name} ({unit})")
                                                           for key, name, unit in SYLLABLE_MEASURES),
                        help="The measure the chart compares the groups by."))
    compare_by: str = option(
        "syllables", "--compare-by", type=click.Choice(["syllables", "tags"]),
        help="Whether the groups are compared syllable by syllable or tag by tag (the tags of the Syllable "
             "explorer). A tag is measured from each recording's labels with every syllable under it relabelled as "
             "the tag, so syllables of the tag back to back make one bout of it, and a syllable with two tags "
             "counts in both.",
        control=Control("segmented", "Compare", choices=(("syllables", "Each syllable"), ("tags", "Each tag")),
                        help="Each tag counts every syllable under it as one."))
    point_estimate: str = option(
        "mean", "--point-estimate", type=click.Choice(["mean", "median"]),
        help="Each group's value for a syllable or measure: the mean or the median of its recordings' values, "
             "each recording counted once.",
        control=Control("segmented", "Point estimate", choices=(("mean", "Mean"), ("median", "Median"))))
    spread: str = option(
        "sem", "--spread", type=click.Choice(["sem", "iqr", "tukey", "middle_95"]),
        help="The line through each group's point: sem, the standard error of the mean, says how sure the mean is "
             "(with the mean only); iqr, the 25th to 75th percentile of the recordings; tukey, from the quartiles "
             "out to the farthest recording within 1.5 times the interquartile range of them; middle_95, the "
             "2.5th to 97.5th percentile, close to the lowest and highest recording when there are few. The last "
             "three say how spread out the recordings are.",
        control=Control("choice", "Spread estimate", choices=(
            ("sem", "Standard error of the mean: how sure the mean is"),
            ("iqr", "Interquartile range: how spread out the recordings are"),
            ("tukey", "1.5 times the IQR (Tukey's whiskers): how spread out"),
            ("middle_95", "Middle 95% of the recordings: how spread out")),
            help="The line through each group's point. The standard error goes with the mean."))
    show_recordings: bool = option(
        False, "--show-recordings/--no-show-recordings", is_flag=True,
        help="Draw every recording's value as a dot beside its group's point.",
        control=Control("toggle", "Show each recording"))
    test: str = option(
        "none", "--test", type=click.Choice(["none", "parametric", "nonparametric"]),
        help="The significance test of each syllable, tag or measure, whose result the asterisks mark: parametric is "
             "Welch's t-test for two groups and one-way ANOVA for more; nonparametric is the Mann-Whitney U test "
             "for two groups and Kruskal-Wallis for more; none draws no asterisks. No test resamples.",
        control=Control("choice", "Significance test", choices=(
            ("none", "None"), ("parametric", "Parametric"), ("nonparametric", "Nonparametric")),
            help="Asterisks mark the syllables or tags whose groups differ."))
    post_hoc: str = option(
        "none", "--post-hoc", type=click.Choice(["none", "welch", "tukey", "dunn"]),
        help="With more than two groups, which pairs of groups differ, for each syllable, tag or measure: welch "
             "(pairwise Welch's t-tests) or tukey (Tukey's HSD) after the parametric test, dunn (Dunn's test) "
             "after the nonparametric one, or none.",
        control=Control("choice", "Post-hoc pairwise test", choices=(
            ("none", "None"), ("welch", "Pairwise Welch's t-tests"), ("tukey", "Tukey's HSD"),
            ("dunn", "Dunn's test")),
            help="Which pairs of groups differ, after the test across all groups."))
    correction: str = option(
        "bh", "--correction", type=click.Choice(["bh", "holm", "none"]),
        help="How the p-values are corrected for making many comparisons: across the syllables (or tags), and, with "
             "more than two groups, across each one's pairs (Tukey's HSD needs no second correction). bh is "
             "Benjamini-Hochberg, which holds the share of false positives among the differences found; holm "
             "holds the chance of any false positive; none corrects nothing. The behavioral summary corrects "
             "only across pairs, not across its measures.",
        control=Control("choice", "Multiple comparisons correction", choices=(
            ("bh", "Benjamini-Hochberg (false discovery rate)"), ("holm", "Holm (family-wise error)"),
            ("none", "None"))))
    transitions: str = option(
        "row", "--transitions", type=click.Choice(["row", "all"]),
        help="What each cell of a group's transitions shows: row, the share of the row syllable's next syllables "
             "that are the column syllable; all, the share of all the group's transitions.",
        control=Control("segmented", "Each cell shows", choices=(
            ("row", "Share of the syllable's next syllables"), ("all", "Share of all transitions"))))



#: The classes whose fields config.yaml's ``analysis`` section may set.
ANALYSIS_STAGE = (AnalysisOptions,)
