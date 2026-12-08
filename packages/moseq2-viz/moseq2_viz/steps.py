"""The analysis steps on files named: the file layer.

Each function here computes one part of Analysis from the files it is given,
with one set of settings, and reads no ``config.yaml``, ``session_config.yaml``
or ``moseq2-project.yaml``. The project layer (``moseq2_viz.project``) calls them
with the project's files, which is how ``moseq2 analyze`` and the notebook's
Analysis step run them. From a script::

    extractions = ["aggregate_results/a/results.h5", "aggregate_results/b/results.h5"]
    make_df("models/model.p", extractions, "_pca/pca_scores.h5", "models/model",
            groups={"<uuid of a>": "saline", "<uuid of b>": "amphetamine"})

The recordings are given as their extractions (each recording's ``.h5``, which
holds its uuid and acquisition metadata, ``recordings``), with the PC scores
file for the steps that line labels up with frames, and the model file for the
steps that read syllable labels. ``groups`` maps a recording's uuid to its group;
a recording it does not name is in group ``default``. Syllables are numbered as
the model numbers them, everywhere here: by how many times each occurred in the
recordings it was fitted to, the one that occurred most numbered 0
(``moseq2_common.syllables``, 1.x's "usage sort"), whatever recordings it
labelled.

- ``make_df`` writes the frame-by-frame table of scalars and syllables
  (``moseq_df``) and the per-recording syllable statistics (``stats_df``), each
  as ``.parquet`` and ``.csv``.
- ``transition_matrices`` writes each group's transition matrix and syllable
  counts as ``.csv`` (``{group}_bigram_transition_matrix.csv``,
  ``{group}_syllable_counts.csv``), with a figure of the matrices.
- ``fingerprints`` draws each recording's fingerprint from ``moseq_df`` and
  ``stats_df``; ``dendrogram`` draws the syllables clustered by how alike their
  movements are.
- ``make_crowd_movies`` renders a crowd movie of each syllable, most used first,
  each written and reported as it is done; ``crowd_movies_out_of_date`` says why a
  folder of them cannot be reused, and ``rerender_message`` says so.
- ``plot_scalar_summary``, ``plot_group_position_heatmaps``,
  ``plot_verbose_position_heatmaps``, ``plot_transition_graph`` and ``plot_stats``
  draw the figures of 1.x's plotting commands.

Each function takes ``record``, the record of the run it is part of
(``moseq2_common.records.start_record``), and starts its own when given none.
Every output carries it: a ``.yaml`` beside it (``sidecar_path``:
``moseq_df.yaml`` for ``moseq_df.parquet`` and ``moseq_df.csv``,
``<figure>.yaml`` for a figure named without ``.png``/``.pdf``,
``crowd_movies.yaml`` for the crowd-movie folder). Tables and figures are written
with their record under temporary names and renamed into place when complete
(``atomic_outputs``); a crowd-movie folder's record is removed before its movies
are rendered and written when they are all done, so movies rendered partway never
carry one.

Before any work, a step stops on a model, scores or extraction file that does not
exist, is empty or cannot be read (``moseq2_common.records.check_inputs``).
What a step prints is its interface's to catch (``moseq2_common.capture``); its
progress goes through ``moseq2_common.report``.
"""

from __future__ import annotations

import io
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from moseq2_common.bookkeeping import DEFAULT_GROUP, SESSION_ADVICE, recording_order
from moseq2_common.figures import save_figure
from moseq2_common.h5 import extraction_labels
from moseq2_common.records import (InputError, Record, atomic_output, atomic_outputs, check_inputs, read_record,
                                   record_text, sidecar_path, start_record, unchanged, write_record)
from moseq2_common.yaml import read_yaml
from moseq2_viz.options import (CrowdMovieOptions, HeatmapOptions, ScalarSummaryOptions, StatsPlotOptions,
                                TransitionGraphOptions)

__all__ = ["CHANGEPOINTS_ADVICE", "FINGERPRINT", "MODEL_ADVICE", "SCORES_ADVICE", "STATISTICS", "CrowdMoviesResult",
           "FiguresResult", "MakeDfResult", "TransitionsResult", "crowd_movies_out_of_date", "dendrogram",
           "fingerprints", "make_crowd_movies", "make_df", "plot_group_position_heatmaps", "plot_scalar_summary",
           "plot_stats", "plot_transition_graph", "plot_verbose_position_heatmaps", "recordings", "rerender_message",
           "transition_matrices"]

#: What to do about each kind of file an analysis step reads, when it is unusable.
MODEL_ADVICE = ("Fit the model again (`moseq2 fit-model`, or the notebook's Fit model step), or give the path of "
                "a model file that exists.")
SCORES_ADVICE = ("Compute the PC scores again (`moseq2 scores-and-changepoints`, or the notebook's Scores and "
                 "changepoints step), or give the scores file it wrote.")
CHANGEPOINTS_ADVICE = ("Compute the changepoints again (`moseq2 scores-and-changepoints`, or the notebook's "
                       "Scores and changepoints step), or give the changepoints file it wrote.")

#: How ``make_df`` computes ``stats_df`` from ``moseq_df``: usage as a share of each recording's syllables, one
#: row per recording per syllable, syllables numbered by how often they are used.
STATISTICS = {"count": "usage", "groupby": ["group", "uuid"], "usage_normalization": True,
              "syllable_key": "labels (usage sort)"}

#: How ``fingerprints`` bins each scalar and scales each recording's row, as the 1.x Analysis notebook did.
FINGERPRINT = {"n_bins": 100, "range_type": "robust", "preprocessor": "MinMaxScaler"}

#: How ``transition_matrices`` normalizes: every entry is the share of all transitions in the group.
TRANSITION_NORMALIZE = "bigram"


@dataclass(frozen=True)
class MakeDfResult:
    #: ``moseq_df.parquet`` and ``stats_df.parquet``; each has a ``.csv`` beside it.
    dataframe_file: Path
    stats_file: Path
    #: Every table written.
    files: list[Path]


@dataclass(frozen=True)
class TransitionsResult:
    #: Each group's transition matrix and syllable counts, by group.
    matrices: dict[str, Path]
    counts: dict[str, Path]
    #: The figure of the matrices, ``.png`` and ``.pdf``.
    figure_files: list[Path]


@dataclass(frozen=True)
class CrowdMoviesResult:
    #: The movies written, ``{"all": [...]}``, or one list per group or session with ``separate_by``.
    movies: dict


@dataclass(frozen=True)
class FiguresResult:
    #: The figure's ``.png`` and ``.pdf``.
    figure_files: list[Path]


# ------------------------------------------------------------------------------- the recordings


def recordings(extractions: Sequence[str | os.PathLike], scores_file: str | os.PathLike | None = None,
               groups: Mapping[str, str] | None = None) -> dict:
    """The recordings of ``extractions`` as the analysis reads them: 1.5.0's session index shape, in memory.

    ``{"files": [{"uuid", "group", "metadata", "path": (h5,), "key"}], "pca_path": scores_file or ""}``, each
    recording's uuid and acquisition metadata read from its extraction, its group from ``groups`` (by uuid;
    ``default`` for one it does not name), its ``key`` its ``SessionName``, in the order they were recorded.
    """
    groups = {str(uuid): str(group) for uuid, group in (groups or {}).items()}
    files = []
    for h5 in extractions:
        uuid, metadata = extraction_labels(h5)
        if uuid is None:
            raise InputError(f"{h5} holds no recording uuid (`metadata/uuid`), so its syllables cannot be found in "
                             f"the model. {SESSION_ADVICE}")
        name = str(metadata.get("SessionName") or Path(h5).parent.name)
        metadata.setdefault("SessionName", name)
        metadata.setdefault("SubjectName", name)
        files.append({"uuid": uuid, "group": groups.get(uuid, DEFAULT_GROUP), "metadata": metadata,
                      "path": (str(h5),), "key": name})
    files.sort(key=lambda entry: recording_order(entry["metadata"], entry["key"]))
    return {"files": files, "pca_path": str(scores_file) if scores_file else ""}


def _check(extractions, *files):
    """Stop before any work when one of ``files`` (each with what to do about it) or an extraction does not exist,
    is empty or cannot be read."""
    check_inputs("Analysis", {**dict(files), **{h5: SESSION_ADVICE for h5 in extractions}})


def _record(record: Record | None, step: str, options, *inputs) -> Record:
    """``record``, or a new one for ``step`` on ``inputs`` when None."""
    if record is not None:
        return record
    return start_record(step, options if options is not None else {}, [path for path in inputs if path])


def _figures(stem, suffix=""):
    return [Path(f"{stem}{suffix}.png"), Path(f"{stem}{suffix}.pdf")]


def _figures_written(record: Record, output_file, write, suffix=""):
    """Run ``write(stem)``, which draws a figure with pyplot and saves it as ``<stem><suffix>.png`` and ``.pdf``,
    under a temporary stem; write ``record`` beside them and rename all three to ``output_file``'s name when
    complete (``atomic_outputs``). The figures it opened are closed."""
    import matplotlib.pyplot as plt

    final = Path(f"{output_file}{suffix}")
    final.parent.mkdir(parents=True, exist_ok=True)
    before = set(plt.get_fignums())
    with atomic_outputs(output_file, (f"{suffix}.png", f"{suffix}.pdf", f"{suffix}.yaml")) as temporary:
        try:
            write(str(temporary))
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)
        written = [final.with_name(f"{final.name}{ext}") for ext in (".png", ".pdf")]
        Path(f"{temporary}{suffix}.yaml").write_text(record_text(record.finish({"files": [str(f) for f in written]})))
    return _figures(output_file, suffix)


def _labels(model_file) -> tuple[dict, list]:
    """The model, its labels in its own numbering (``model_numbering``), and the number the fit first gave each
    syllable (``ordering[number] == original``)."""
    from moseq2_viz.model.util import model_numbering, parse_model_results

    model = parse_model_results(str(model_file))
    model["labels"], ordering = model_numbering(model)
    return model, ordering


# ------------------------------------------------------------------------------- the tables


def _write_table(table, stem: Path, record: dict) -> list[Path]:
    """Write ``table`` as ``<stem>.parquet`` and ``<stem>.csv``, ``record`` beside them as ``<stem>.yaml``."""
    with atomic_outputs(stem, (".parquet", ".csv", ".yaml")) as temporary:
        table.to_parquet(f"{temporary}.parquet", compression="brotli")
        table.to_csv(f"{temporary}.csv", index=False)
        Path(f"{temporary}.yaml").write_text(record_text(record))
    return [stem.with_name(f"{stem.name}.parquet"), stem.with_name(f"{stem.name}.csv")]


def make_df(model_file: str | os.PathLike, extractions: Sequence[str | os.PathLike], scores_file: str | os.PathLike,
            output_folder: str | os.PathLike, *, groups: Mapping[str, str] | None = None,
            record: Record | None = None) -> MakeDfResult:
    """Write ``moseq_df`` (one row per frame: each recording's scalars beside the syllable the model labels the
    frame with) and ``stats_df`` (one row per recording per syllable: usage, duration and the scalars' means,
    ``STATISTICS``) into ``output_folder``, each as ``.parquet`` and ``.csv``.

    Only the recordings the model labels are in them; their frames are lined up with the labels through the PC
    scores file's frame index.
    """
    from moseq2_viz.model.util import compute_behavioral_statistics
    from moseq2_viz.scalars.util import scalars_to_dataframe
    from moseq2_viz.util import parse_index

    _check(extractions, (model_file, MODEL_ADVICE), (scores_file, SCORES_ADVICE))
    record = _record(record, "make-df", STATISTICS, model_file, scores_file, *extractions)
    _, index = parse_index(recordings(extractions, scores_file, groups))
    moseq_df = scalars_to_dataframe(index, model_path=str(model_file), disable_output=True)
    stats_df = compute_behavioral_statistics(moseq_df, **STATISTICS)
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = [folder / f"{stem}.{ext}" for stem in ("moseq_df", "stats_df") for ext in ("parquet", "csv")]
    finished = record.finish({"files": [str(name) for name in names]})
    files = [*_write_table(stats_df, folder / "stats_df", finished),
             *_write_table(moseq_df, folder / "moseq_df", finished)]
    return MakeDfResult(dataframe_file=folder / "moseq_df.parquet", stats_file=folder / "stats_df.parquet",
                        files=files)


# ------------------------------------------------------------------------------- transitions


def _matrices_figure(groups: Sequence[str], matrices: Sequence[np.ndarray], normalize: str):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(5 * len(groups) + 1, 5))
    axes = figure.subplots(1, len(groups), squeeze=False)[0]
    top = max((float(np.max(matrix)) for matrix in matrices if matrix.size), default=1.0) or 1.0
    for ax, group, matrix in zip(axes, groups, matrices):
        image = ax.imshow(matrix, cmap="cubehelix", vmin=0, vmax=top, interpolation="none")
        ax.set_title(group, fontsize=11)
        ax.set_xlabel("Next syllable")
        ax.set_ylabel("Syllable")
    figure.colorbar(image, ax=list(axes), shrink=0.8, label=f"Transition probability ({normalize})")
    return figure


def transition_matrices(model_file: str | os.PathLike, extractions: Sequence[str | os.PathLike],
                        output_folder: str | os.PathLike, figure_stem: str | os.PathLike, *,
                        max_syllable: int, groups: Mapping[str, str] | None = None,
                        normalize: str = TRANSITION_NORMALIZE, record: Record | None = None) -> TransitionsResult:
    """Write each group's transition matrix among the first ``max_syllable`` syllables and its syllable counts into
    ``output_folder`` (``{group}_{normalize}_transition_matrix.csv``, ``{group}_syllable_counts.csv``, as the 1.x
    Analysis notebook exported them: numpy text, no row or column labels, the counts' header a comment), and a
    figure of the matrices at ``figure_stem`` (``.png``, ``.pdf``, record)."""
    from moseq2_viz.model.trans_graph import get_group_trans_mats, get_trans_graph_groups

    _check(extractions, (model_file, MODEL_ADVICE))
    record = _record(record, "transition-matrices", {"normalize": normalize, "max_syllable": max_syllable},
                     model_file, *extractions)
    model, _ = _labels(model_file)
    label_group, _ = get_trans_graph_groups(model, recordings(extractions, None, groups), str(model_file))
    names = sorted({group for group in label_group if group is not None})
    trans_mats, usages = get_group_trans_mats(model["labels"], label_group, names, max_syllable, normalize=normalize)
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    matrices, counts = {}, {}
    for group, matrix, usage in zip(names, trans_mats, usages):
        matrices[group] = folder / f"{group}_{normalize}_transition_matrix.csv"
        with atomic_output(matrices[group]) as temporary:
            with open(temporary, "w") as handle:
                np.savetxt(handle, matrix, delimiter=",")
        counts[group] = folder / f"{group}_syllable_counts.csv"
        with atomic_output(counts[group]) as temporary:
            with open(temporary, "w") as handle:
                np.savetxt(handle, np.array(list(usage.items())), delimiter=",", header="syllable id,counts")
    figure = _matrices_figure(names, trans_mats, normalize)
    finished = record.finish({"files": [str(path) for path in [*matrices.values(), *counts.values()]]})
    figure_files = save_figure(figure, figure_stem, finished)
    return TransitionsResult(matrices=matrices, counts=counts, figure_files=figure_files)


# ------------------------------------------------------------------------------- fingerprints and the dendrogram


def fingerprints(dataframe_file: str | os.PathLike, stats_file: str | os.PathLike, output_stem: str | os.PathLike, *,
                 record: Record | None = None) -> FiguresResult:
    """Draw each recording's fingerprint, its scalars' distributions beside its syllable usage, grouped, from
    ``moseq_df`` and ``stats_df`` (``make_df``'s ``.parquet`` files) as the 1.x Analysis notebook did
    (``FINGERPRINT``), and save it at ``output_stem``."""
    import pandas as pd
    from sklearn.preprocessing import MinMaxScaler

    from moseq2_viz.model.fingerprint_classifier import create_fingerprint_dataframe, plotting_fingerprint

    advice = "Write it first: `moseq2 analyze` does, in a project, and make_df does on files named."
    check_inputs("Analysis", {dataframe_file: advice, stats_file: advice})
    record = _record(record, "fingerprints", FINGERPRINT, dataframe_file, stats_file)
    summary, range_dict = create_fingerprint_dataframe(pd.read_parquet(dataframe_file), pd.read_parquet(stats_file),
                                                       n_bins=FINGERPRINT["n_bins"],
                                                       range_type=FINGERPRINT["range_type"])
    figure = plotting_fingerprint(summary, None, range_dict, preprocessor=MinMaxScaler())
    return FiguresResult(figure_files=save_figure(figure, output_stem, record.finish({})))


def dendrogram(model_file: str | os.PathLike, extractions: Sequence[str | os.PathLike], scores_file: str | os.PathLike,
               output_stem: str | os.PathLike, *, max_syllable: int, names: Mapping[int, str] | None = None,
               record: Record | None = None) -> FiguresResult:
    """Draw the first ``max_syllable`` syllables as a tree, joined by how alike the movements their
    autoregressive dynamics trace from the same starting point are (``ar[init]`` distance, complete linkage), and
    save it at ``output_stem``. Each leaf is its syllable's number, after its name in ``names`` when it has one."""
    from matplotlib.figure import Figure
    from scipy.cluster.hierarchy import dendrogram as draw
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    from moseq2_viz.model.dist import get_behavioral_distance
    from moseq2_viz.util import parse_index

    _check(extractions, (model_file, MODEL_ADVICE), (scores_file, SCORES_ADVICE))
    record = _record(record, "dendrogram", {"distance": "ar[init]", "linkage": "complete",
                                            "max_syllable": max_syllable}, model_file, scores_file, *extractions)
    _, index = parse_index(recordings(extractions, scores_file))
    distances = get_behavioral_distance(index, str(model_file), max_syllable=max_syllable, distances="ar[init]",
                                        sort_labels_by_usage=False)["ar[init]"]
    tree = linkage(squareform(distances), "complete")
    names = {int(key): str(value) for key, value in (names or {}).items() if value}
    labels = [f"{names[i]}-{i}" if i in names else str(i) for i in range(len(distances))]
    figure = Figure(figsize=(20, 10))
    axes = figure.add_subplot()
    draw(tree, distance_sort=False, labels=labels, color_threshold=0, leaf_font_size=15, leaf_rotation=90, ax=axes)
    axes.set_ylabel("Distance")
    figure.tight_layout()
    return FiguresResult(figure_files=save_figure(figure, output_stem, record.finish({})))


# ------------------------------------------------------------------------------- crowd movies


def make_crowd_movies(model_file: str | os.PathLike, extractions: Sequence[str | os.PathLike],
                      scores_file: str | os.PathLike, output_dir: str | os.PathLike, opts: CrowdMovieOptions, *,
                      groups: Mapping[str, str] | None = None, syllables: Sequence[int] | None = None,
                      record: Record | None = None) -> CrowdMoviesResult:
    """Render a crowd movie of each syllable into ``output_dir``: ``syllables``, else ``opts.specific_syllable``,
    else the first ``opts.max_syllable`` (enough to cover ``opts.n_explained`` percent of the syllables when
    None), most used first. The scores file lines each label up with its frame.

    The folder's record is removed first, and written again once every movie is done, so a render stopped
    partway leaves none. Each movie is written as it is done, in order, and advances the progress bar by one
    (``moseq2_common.report``); a stop asked for between movies (``checkpoint``) ends the render, leaving the
    movies done. With ``separate_by`` set, each group, session or subject gets a folder of its own.
    """
    from moseq2_viz.helpers.wrappers import make_crowd_movies_wrapper

    _check(extractions, (model_file, MODEL_ADVICE), (scores_file, SCORES_ADVICE))
    record = _record(record, "make-crowd-movies", opts, model_file, scores_file, *extractions)
    if opts.separate_by == "groups":
        record.note("movie_groups", {entry["uuid"]: entry["group"] for entry in
                                     recordings(extractions, None, groups)["files"]})
    output_dir = Path(output_dir)
    sidecar_path(output_dir).unlink(missing_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    movies = make_crowd_movies_wrapper(recordings(extractions, scores_file, groups), str(model_file),
                                       str(output_dir), opts.as_dict(), syllables=syllables)
    write_record(output_dir, record.finish({"files": [str(movie) for found in movies.values() for movie in found]}))
    return CrowdMoviesResult(movies=movies)


#: Crowd-movie settings that say how the movies are rendered or which syllables get one, not what a movie shows.
NOT_COMPARED = ("processes", "progress_bar", "max_syllable", "n_explained", "specific_syllable")


def _as_recorded(values: Mapping) -> dict:
    """``values`` as a record holds them once read back (tuples as lists)."""
    return read_yaml(io.StringIO(record_text(dict(values)))) or {}


def compared_settings(opts: CrowdMovieOptions) -> dict:
    """The settings of ``opts`` that decide what a crowd movie shows, as a record holds them."""
    return {name: value for name, value in _as_recorded(opts.as_dict()).items() if name not in NOT_COMPARED}


def _recorded(entries: Sequence[Mapping], path: str | os.PathLike) -> Mapping | None:
    """The entry of a record's inputs for the file at ``path``: the one recorded at that path, else the one whose
    path in its project (``relative_path``) ``path`` ends with, as in a project copied or moved since."""
    absolute = os.path.abspath(path)
    for entry in entries:
        if entry.get("path") == absolute:
            return entry
    posix = Path(absolute).as_posix()
    for entry in entries:
        relative = entry.get("relative_path")
        if relative and posix.endswith(f"/{relative}"):
            return entry
    return None


def crowd_movies_out_of_date(output_dir: str | os.PathLike, model_file: str | os.PathLike,
                             extractions: Sequence[str | os.PathLike], scores_file: str | os.PathLike,
                             opts: CrowdMovieOptions, *, groups: Mapping[str, str] | None = None) -> list[str]:
    """Why the crowd movies in ``output_dir`` cannot be reused for ``model_file``, ``extractions``, ``scores_file``
    and ``opts``; an empty list when they can.

    The folder's record (``crowd_movies.yaml`` beside it) names what the movies were rendered from: the model with
    the run that fit it, the scores, the extractions and the settings. A file is matched by its path, or by its
    path in the project for a project copied or moved since, and then by the run that wrote it or its content
    (``unchanged``), never by file time. The groups count only when the movies are rendered per group
    (``separate_by: groups``), against the record's ``movie_groups``.
    """
    try:
        record = read_record(output_dir)
    except FileNotFoundError:
        return ["there is no record of what they were rendered from"]
    entries = [entry for entry in record.get("inputs") or [] if isinstance(entry, Mapping)]
    reasons = []
    model, scores = _recorded(entries, model_file), _recorded(entries, scores_file)
    if model is None or not unchanged(model, model_file):
        reasons.append("the model changed since they were made")
    if scores is None or not unchanged(scores, scores_file):
        reasons.append("the PC scores changed since they were made")
    recorded, current = record.get("options") or {}, compared_settings(opts)
    changed = sorted(name for name in set(recorded) | set(current)
                     if name not in NOT_COMPARED and recorded.get(name) != current.get(name))
    if changed:
        reasons.append(f"the crowd_movies settings changed: {', '.join(changed)}")
    sessions = [(_recorded(entries, h5), h5) for h5 in extractions]
    others = [entry for entry in entries if entry is not model and entry is not scores]
    if any(entry is None or not unchanged(entry, h5) for entry, h5 in sessions) \
            or sorted(map(id, others)) != sorted(id(entry) for entry, _ in sessions):
        reasons.append("the sessions changed")
    elif opts.separate_by == "groups":
        now = {entry["uuid"]: entry["group"] for entry in recordings(extractions, None, groups)["files"]}
        if (record.get("notes") or {}).get("movie_groups") != now:
            reasons.append("the groups changed")
    return reasons


def rerender_message(output_dir: str | os.PathLike, reasons: list[str]) -> str:
    """What is said before the crowd movies in ``output_dir`` are rendered again, for ``reasons``."""
    return f"Rendering the crowd movies in {str(output_dir).rstrip(os.sep + '/')} again: {'; '.join(reasons)}."


# ------------------------------------------------------------------------------- 1.x's plotting commands


def plot_scalar_summary(extractions: Sequence[str | os.PathLike], output_file: str | os.PathLike,
                        opts: ScalarSummaryOptions, *, groups: Mapping[str, str] | None = None,
                        record: Record | None = None) -> FiguresResult:
    """Plot each group's scalar summary to ``<output_file>_summary``."""
    from moseq2_viz.helpers.wrappers import plot_scalar_summary_wrapper

    _check(extractions)
    record = _record(record, "plot-scalar-summary", opts, *extractions)
    index = recordings(extractions, None, groups)
    return FiguresResult(figure_files=_figures_written(
        record, output_file, lambda stem: plot_scalar_summary_wrapper(index, stem, colors=opts.colors), "_summary"))


def plot_group_position_heatmaps(extractions: Sequence[str | os.PathLike], output_file: str | os.PathLike,
                                 opts: HeatmapOptions, *, groups: Mapping[str, str] | None = None,
                                 record: Record | None = None) -> FiguresResult:
    """Plot each group's mean position heatmap to ``output_file``."""
    from moseq2_viz.helpers.wrappers import plot_mean_group_position_pdf_wrapper

    _check(extractions)
    record = _record(record, "plot-group-position-heatmaps", opts, *extractions)
    index = recordings(extractions, None, groups)
    return FiguresResult(figure_files=_figures_written(
        record, output_file, lambda stem: plot_mean_group_position_pdf_wrapper(index, stem, normalize=opts.normalize)))


def plot_verbose_position_heatmaps(extractions: Sequence[str | os.PathLike], output_file: str | os.PathLike,
                                   opts: HeatmapOptions, *, groups: Mapping[str, str] | None = None,
                                   record: Record | None = None) -> FiguresResult:
    """Plot each recording's position heatmap to ``output_file``."""
    from moseq2_viz.helpers.wrappers import plot_verbose_pdfs_wrapper

    _check(extractions)
    record = _record(record, "plot-verbose-position-heatmaps", opts, *extractions)
    index = recordings(extractions, None, groups)
    return FiguresResult(figure_files=_figures_written(
        record, output_file, lambda stem: plot_verbose_pdfs_wrapper(index, stem, normalize=opts.normalize)))


def plot_transition_graph(model_file: str | os.PathLike, extractions: Sequence[str | os.PathLike],
                          output_file: str | os.PathLike, opts: TransitionGraphOptions, *,
                          groups: Mapping[str, str] | None = None, record: Record | None = None) -> FiguresResult:
    """Plot each group's transition graph to ``output_file``."""
    from moseq2_viz.helpers.wrappers import plot_transition_graph_wrapper

    _check(extractions, (model_file, MODEL_ADVICE))
    record = _record(record, "plot-transition-graph", opts, model_file, *extractions)
    index = recordings(extractions, None, groups)
    return FiguresResult(figure_files=_figures_written(
        record, output_file, lambda stem: plot_transition_graph_wrapper(index, str(model_file), stem,
                                                                        opts.as_dict())))


def plot_stats(model_file: str | os.PathLike, extractions: Sequence[str | os.PathLike],
               scores_file: str | os.PathLike, output_file: str | os.PathLike, opts: StatsPlotOptions, *,
               groups: Mapping[str, str] | None = None, record: Record | None = None) -> FiguresResult:
    """Plot a syllable statistic (``opts.stat``, usage by default) for each group to ``output_file``."""
    from moseq2_viz.helpers.wrappers import plot_syllable_stat_wrapper

    _check(extractions, (model_file, MODEL_ADVICE), (scores_file, SCORES_ADVICE))
    record = _record(record, "plot-stats", opts, model_file, scores_file, *extractions)
    index = recordings(extractions, scores_file, groups)
    return FiguresResult(figure_files=_figures_written(
        record, output_file, lambda stem: plot_syllable_stat_wrapper(str(model_file), index, stem, **opts.as_dict())))
