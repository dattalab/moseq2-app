"""
The work functions the analysis steps (``moseq2_viz.steps``) call, on recordings given as a session index in memory.
"""

import os
import matplotlib as mpl
from cytoolz import keyfilter, groupby
from os.path import exists, dirname
from moseq2_viz.scalars.util import scalars_to_dataframe, compute_all_pdf_data
from moseq2_viz.io.video import write_crowd_movies
from moseq2_viz.util import parse_index
from moseq2_viz.model.trans_graph import (
    get_trans_graph_groups,
    compute_and_graph_grouped_TMs,
)
from moseq2_viz.viz import (
    plot_syll_stats_with_sem,
    scalar_plot,
    plot_mean_group_heatmap,
    plot_verbose_heatmap,
    save_fig,
)
from moseq2_viz.model.util import (
    report_group_changes,
    model_numbering,
    parse_model_results,
    get_num_syllables_for_coverage,
    compute_behavioral_statistics,
    make_separate_crowd_movies,
)


def _make_directories(crowd_movie_path, plot_path):
    """
    create directory to save output crowd movies or figures.

    Args:
    crowd_movie_path (str): path to crowd movie directory.
    plot_path (str): path to figure plots directory.
    """

    # Set up output directory to save crowd movies in
    if crowd_movie_path is not None:
        os.makedirs(crowd_movie_path, exist_ok=True)
    # Set up output directory to save plots in
    if plot_path is not None:
        os.makedirs(dirname(plot_path), exist_ok=True)


def init_wrapper_function(index_file=None, output_dir=None, output_file=None):
    """
    parse the index file for index data and sorted uuid.

    Args:
    index_file (str): path to index file to load.
    output_dir (str): path to directory to save crowd movies in.
    output_file (str): path to saved figures.

    Returns:
    index (dict): loaded index file dictionary
    sorted_index (dict): OrderedDict object representing a sorted version of index
    """

    _make_directories(output_dir, output_file)

    # Get sorted index dict
    if index_file is not None:
        index, sorted_index = parse_index(index_file)
    else:
        index, sorted_index = None, None

    return index, sorted_index


def plot_scalar_summary_wrapper(
    index_file,
    output_file,
    groupby="group",
    colors=None,
    show_scalars=[
        "velocity_2d_mm",
        "velocity_3d_mm",
        "height_ave_mm",
        "width_mm",
        "length_mm",
    ],
):
    """
    Create a scalar summary graph.

    Args:
    index_file (str): path to index file.
    output_file (str): path to save graphs
    groupby (str): scalar_df column to group sessions by when graphing scalar and position summaries
    colors (list): list of colors to serve as the palette in the scalar summary
    show_scalars (list): list of scalar variables to plot; variable names must equal columns in the scalar_df DataFrame.

    Returns:
    scalar_df (pandas DataFrame): df containing scalar data per session uuid.
    """

    # Get loaded index dict
    _, sorted_index = init_wrapper_function(index_file, output_file=output_file)

    # Parse index dict files to return pandas DataFrame of all computed scalars from extraction step
    scalar_df = scalars_to_dataframe(sorted_index)

    # Plot Scalar Summary with specified groupings and colors
    plt_scalars, _ = scalar_plot(
        scalar_df,
        group_var=groupby,
        show_scalars=show_scalars,
        colors=colors,
        headless=True,
    )

    # Save figures
    save_fig(plt_scalars, output_file, suffix="_summary")

    return scalar_df


def plot_syllable_stat_wrapper(
    model_fit,
    index_file,
    output_file,
    stat="usage",
    sort=True,
    count="usage",
    group=None,
    max_syllable=None,
    n_explained=99,
    ordering=None,
    ctrl_group=None,
    exp_group=None,
    colors=None,
    figsize=(10, 5),
):
    """
    Plot syllable statistic from a trained AR-HMM model.

    Args:
    model_fit (str): path to trained model.
    index_file (str): path to index file.
    output_file (str): filename for syllable usage graph.
    stat (str): syllable statistic to plot.
    sort (bool): sort syllables by parameter specified in count paramter.
    count (str): method to compute syllable mean usage, either 'usage' or 'frames'.
    group (tuple, list, None): tuple or list of groups to include in usage plot. (None to graph all groups)
    max_syllable (int): the index of the maximum number of syllables to include
    ordering (list, range, str, None): order to list syllables.
    ctrl_group (str): Control group to graph.
    exp_group (str): Experimental group to compare with control group.
    colors (list): list of colors to serve as the sns palette in the scalar summary. If None, default colors are used.
    figsize (tuple): tuple value of length 2, representing (columns x rows) of the plotted figure dimensions

    Returns:
    fig (pyplot.figure): figure to show in Jupyter Notebook.
    """
    if ordering == "diff" and any(x is None for x in (ctrl_group, exp_group)):
        raise ValueError(
            "ctrl_group and exp_group must be specified to order by group differences"
        )

    # Resolve max_syllable from model if not set
    if max_syllable is None:
        model_data = parse_model_results(model_fit)
        max_syllable = get_num_syllables_for_coverage(
            model_data["labels"], n_explained=n_explained
        )
        print(f'Using {max_syllable} syllables ({n_explained}% usage coverage)')

    # Load index file and model data
    _, sorted_index = init_wrapper_function(index_file, output_file=output_file)

    scalar_df = scalars_to_dataframe(sorted_index, model_path=model_fit)

    syll_key = f"labels ({count} sort)"
    features = compute_behavioral_statistics(
        scalar_df, count=count, syllable_key=syll_key
    )
    features = features.query("syllable < @max_syllable").copy()

    # Plot and save syllable stat plot
    fig, lgd = plot_syll_stats_with_sem(
        features,
        ctrl_group=ctrl_group,
        exp_group=exp_group,
        colors=colors,
        groups=group,
        ordering=ordering,
        stat=stat,
        max_sylls=max_syllable,
        figsize=figsize,
    )

    # Save
    save_fig(fig, output_file, bbox_extra_artists=(lgd,), bbox_inches="tight")

    return fig


def _position_pdf_data(index_file, output_file, normalize):
    """
    Load the index's scalars and compute the position PDF of every session.

    Args:
    index_file (str): path to index file.
    output_file (str): filename of the heatmap graph, whose folder is created.
    normalize (bool): normalize the PDF so that min and max values range from 0-1.

    Returns:
    pdfs, groups, sessions, subjectNames: the output of `compute_all_pdf_data`.
    """

    # Get loaded index dicts via decorator
    _, sorted_index = init_wrapper_function(index_file, output_file=output_file)

    # Load scalar dataframe to compute position PDF heatmap
    scalar_df = scalars_to_dataframe(sorted_index)

    return compute_all_pdf_data(scalar_df, normalize=normalize)


def plot_mean_group_position_pdf_wrapper(
    index_file, output_file, normalize=False, norm_color=mpl.colors.LogNorm()
):
    """
    Compute the position PDF for each session, averages the PDFs within each group, and plots the averaged PDFs.

    Args:
    index_file (str): path to index file.
    output_file (str): filename for the group heatmap graph.
    normalize (bool): normalize the PDF so that min and max values range from 0-1.
    norm_color (mpl.colors Color Scheme or None): a color scheme to use when plotting heatmaps.

    Returns:
    fig (pyplot.figure): figure to graph in Jupyter Notebook.
    """

    pdfs, groups, _, _ = _position_pdf_data(index_file, output_file, normalize)

    # Plot the average Position PDF Heatmap for each group
    fig = plot_mean_group_heatmap(
        pdfs, groups, normalize=normalize, norm_color=norm_color
    )

    # Save figure
    save_fig(fig, output_file, bbox_inches="tight")

    return fig


def plot_verbose_pdfs_wrapper(
    index_file, output_file, normalize=False, norm_color=mpl.colors.LogNorm()
):
    """
    Compute the PDF for the animal's position for each session in the index file.

    Args:
    index_file (str): path to index file.
    output_file (str): filename for the verbose heatmap graph.
    normalize (bool): normalize the PDF so that min and max values range from 0-1.
    norm_color (mpl.colors Color Scheme or None): color scheme to use when plotting heatmaps.

    Returns:
    fig (pyplot.figure): figure to graph in Jupyter Notebook.
    """

    pdfs, groups, sessions, subjectNames = _position_pdf_data(
        index_file, output_file, normalize
    )

    # Plot all session heatmaps in columns organized by groups
    fig = plot_verbose_heatmap(
        pdfs, sessions, groups, subjectNames, normalize=normalize, norm_color=norm_color
    )

    # Save figure
    save_fig(fig, output_file, bbox_inches="tight")

    return fig


def plot_transition_graph_wrapper(index_file, model_fit, output_file, config_data):
    """
    plot transition graphs.

    Args:
    index_file (str): path to index file
    model_fit (str): path to trained model.
    output_file (str): filename for syllable usage graph.
    config_data (dict): dictionary containing the user specified keys and values

    Returns:
    plt (pyplot.figure): graph to show in Jupyter Notebook.
    """

    # Load index file and model data
    model_data = parse_model_results(model_fit)
    _, sorted_index = init_wrapper_function(index_file, output_file=output_file)

    # Optionally load pygraphviz for transition graph layout configuration
    if "graphviz" in config_data.get("layout").lower():
        try:
            import pygraphviz
        except ImportError:
            raise ImportError(
                "pygraphviz must be installed to use graphviz layout engines"
            )

    # Resolve max_syllable before it's used downstream
    if config_data["max_syllable"] is None:
        config_data["max_syllable"] = get_num_syllables_for_coverage(
            model_data["labels"], n_explained=config_data.get("n_explained", 99)
        )
        print(f'Using {config_data["max_syllable"]} syllables '
              f'({config_data.get("n_explained", 99)}% usage coverage)')

    # The labels in the model's own numbering, by occurrences, or numbered by frames
    if config_data["sort"]:
        model_data["labels"] = model_numbering(model_data, count=config_data["count"])[0]

    report_group_changes(model_data, sorted_index, model_fit)

    # Get modeled session uuids to compute group-mean transition graph for: the groups in config.yaml,
    # or those a separate-transition model was fit with
    label_group, _ = get_trans_graph_groups(model_data, sorted_index, model_fit)

    if (config_data.get("group") is not None) and len(config_data.get("group")) > 0:
        group = sorted(list(config_data.get("group")))
    else:
        group = sorted({g for g in label_group if g is not None})

    print("Computing transition matrices...")
    try:
        # Compute and plot Transition Matrices
        plt = compute_and_graph_grouped_TMs(
            config_data, model_data["labels"], label_group, group
        )
    except Exception as e:
        print("Error:", e)
        print("Incorrectly inputted group, plotting all groups.")

        label_group = [f["group"] for f in sorted_index["files"].values()]
        group = sorted(list(set(label_group)))

        print("Recomputing transition matrices...")
        plt = compute_and_graph_grouped_TMs(
            config_data, model_data["labels"], label_group, group
        )

    # Save figure
    save_fig(plt, output_file)

    return plt


def make_crowd_movies_wrapper(index_file, model_path, output_dir, config_data, syllables=None):
    """
    create crowd movie videos for each syllable, most used first, one progress step per syllable.

    Args:
    index_file (str): path to index file
    model_path (str): path to trained model.
    output_dir (str): directory to store crowd movies in.
    config_data (dict): dictionary conataining all the necessary parameters to generate the crowd movies.
    syllables (list or None): the syllables to render, in that order; None for ``specific_syllable``, else the
        first ``max_syllable``.

    Returns:
    cm_paths (dict): Dictionary of syllables and their generated crowd movie paths
    """

    # Load index file and model data
    model_fit = parse_model_results(model_path)
    _, sorted_index = init_wrapper_function(index_file, output_dir=output_dir)

    # Get list of syllable labels for all sessions
    labels = model_fit["labels"]

    # Resolve max_syllable before it's used by either branch
    if config_data["max_syllable"] is None:
        config_data["max_syllable"] = get_num_syllables_for_coverage(
            labels, n_explained=config_data.get("n_explained", 99)
        )
        print(f'Using {config_data["max_syllable"]} syllables '
              f'({config_data.get("n_explained", 99)}% usage coverage)')

    # The labels in the model's own numbering (by occurrences) or numbered by frames, with each number's original
    # for the crowd movies' file names
    if config_data.get("sort", True):
        labels, ordering = model_numbering(model_fit, count=config_data.get("count", "usage"))
    else:
        ordering = list(range(max([config_data["max_syllable"], *[s + 1 for s in (syllables or [])]])))

    # get train list uuids if available, otherwise default to 'keys'
    label_uuids = model_fit.get("train_list", model_fit["keys"])
    label_dict = dict(zip(label_uuids, labels))

    # Get uuids found in both the labels and the index
    uuid_set = set(label_uuids) & set(sorted_index["files"])
    # Make sure the files exist
    uuid_set = [
        uuid for uuid in uuid_set if exists(sorted_index["files"][uuid]["path"][0])
    ]
    # filter to only include existing UUIDs
    sorted_index["files"] = keyfilter(lambda k: k in uuid_set, sorted_index["files"])
    label_dict = keyfilter(lambda k: k in uuid_set, label_dict)

    labels = list(label_dict.values())
    label_uuids = list(label_dict)

    # Get syllable(s) to create crowd movies of
    if syllables is not None:
        config_data["crowd_syllables"] = list(syllables)
        config_data["max_syllable"] = len(config_data["crowd_syllables"])
    elif config_data["specific_syllable"] is not None:
        config_data["crowd_syllables"] = [config_data["specific_syllable"]]
        config_data["max_syllable"] = 1
    else:
        config_data["crowd_syllables"] = range(config_data["max_syllable"])

    # Ensuring movie separation parameter is found
    separate_by = config_data.get("separate_by", "default").lower()

    # Optionally generate crowd movies from independent sources, i.e. groups, or individual sessions.
    if separate_by == "groups":
        # Get the groups to separate the arrays by: each session's group in config.yaml now
        _grp = {k: sorted_index["files"][k]["group"] for k in model_fit["metadata"]["groups"]
                if k in sorted_index["files"]}
        group_keys = groupby(lambda k: _grp[k], _grp)

        # Write crowd movies for each group
        cm_paths = make_separate_crowd_movies(
            config_data, sorted_index, group_keys, label_dict, output_dir, ordering
        )
    elif separate_by in ("sessions", "subjects"):
        grouping = "SessionName"
        if separate_by == "subjects":
            grouping = "SubjectName"
        # group UUIDs by grouping
        group_keys = groupby(
            lambda k: sorted_index["files"][k]["metadata"][grouping], label_uuids
        )

        # filter group keys if user selected specific sessions
        if config_data.get("session_names") is not None:
            group_keys = {
                k: v for k, v in group_keys.items() if k in config_data["session_names"]
            }

        # Write crowd movies for each session
        cm_paths = make_separate_crowd_movies(
            config_data, sorted_index, group_keys, label_dict, output_dir, ordering
        )
    else:
        # Write movies using all sessions as the source
        cm_paths = {
            "all": write_crowd_movies(
                sorted_index, config_data, ordering, labels, label_uuids, output_dir
            )
        }

    return cm_paths
