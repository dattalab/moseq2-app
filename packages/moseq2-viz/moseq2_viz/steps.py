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
  as ``.parquet`` and ``.csv``, and warns about each recording it leaves out
  because its timestamps don't match its frames.
- ``transition_matrices`` writes each group's transition matrix and syllable
  counts as ``.csv`` (``{group}_bigram_transition_matrix.csv``,
  ``{group}_syllable_counts.csv``, each group named in the file name by the safe
  form ``group_file_names`` gives), as 1.x wrote them, with a figure of the
  matrices titled with each group's name as typed.
- ``fingerprints`` draws each recording's fingerprint from ``moseq_df`` and
  ``stats_df``; ``dendrogram`` draws the syllables clustered by how alike their
  movements are. Each saves the numbers it draws beside its figure
  (``<figure>.json``: ``fingerprint_data``, ``tree_data``), which the notebook's
  Analysis step draws in the page, and each figure is drawn at the page's width
  in the page's colors.
- ``make_crowd_movies`` renders a crowd movie of each syllable, most used first,
  each written and reported as it is done; ``crowd_movies_out_of_date`` says why a
  folder of them cannot be reused, and ``rerender_message`` says so.
- ``plot_scalar_summary``, ``plot_group_position_heatmaps``,
  ``plot_verbose_position_heatmaps``, ``plot_transition_graph`` and ``plot_stats``
  draw the figures of 1.x's plotting commands.

A group's name reaches a file or folder name only through ``group_file_names``,
so any name a lab uses ("Shank3 -/-", "5 mg/kg") can be written on every system,
and two groups whose names differ only in case don't share a file.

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
import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from moseq2_common import report
from moseq2_common.bookkeeping import DEFAULT_GROUP, SESSION_ADVICE, recording_order
from moseq2_common.figures import save_figure
from moseq2_common.h5 import extraction_labels
from moseq2_common.records import (InputError, Record, atomic_output, atomic_outputs, check_inputs, read_record,
                                   record_text, sidecar_path, start_record, unchanged, write_record)
from moseq2_common.yaml import read_yaml
from moseq2_viz.options import (CrowdMovieOptions, HeatmapOptions, ScalarSummaryOptions, StatsPlotOptions,
                                TransitionGraphOptions)

__all__ = ["CHANGEPOINTS_ADVICE", "FINGERPRINT", "FINGERPRINT_CAPTION", "FINGERPRINT_PANELS", "GROUP_COLORS",
           "MODEL_ADVICE", "SCORES_ADVICE", "STATISTICS", "TIMESTAMPS_LEFT_OUT", "TIMESTAMPS_LEFT_OUT_FIX",
           "CrowdMoviesResult", "FiguresResult", "MakeDfResult", "TransitionsResult", "crowd_movies_out_of_date",
           "dendrogram", "fingerprint_data", "fingerprints", "group_file_names", "make_crowd_movies", "make_df",
           "plot_group_position_heatmaps", "plot_scalar_summary", "plot_stats", "plot_transition_graph",
           "plot_verbose_position_heatmaps", "recordings", "rerender_message", "transition_matrices", "tree_data"]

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

#: How ``fingerprints`` bins each scalar and scales each recording's row: each scalar's frames in 99 equal bins
#: (100 edges) between its 1st and 99th percentile over every recording ("robust"), each bin the share of the
#: recording's frames in it; each recording's row of each panel then scaled to run from 0 (its least) to 1 (its
#: most) ("MinMaxScaler").
FINGERPRINT = {"n_bins": 100, "range_type": "robust", "preprocessor": "MinMaxScaler"}

#: The fingerprints' panels, in order: each measure's column in ``moseq_df`` (``MoSeq``: each syllable's usage, from
#: ``stats_df``), its title and its axis's label (Claude's drafts).
FINGERPRINT_PANELS = (
    ("dist_to_center_px", "Position", "Distance from center (px)"),
    ("velocity_2d_mm", "Speed", "Speed (mm/s)"),
    ("height_ave_mm", "Height", "Height (mm)"),
    ("length_mm", "Length", "Length (mm)"),
    ("MoSeq", "Syllables", "Syllable"),
)

#: What the fingerprints' colors mean, under them in the figure and on the page (Claude's draft).
FINGERPRINT_CAPTION = "A stronger blue is more often, for that recording (each row is scaled on its own)."

#: How ``transition_matrices`` normalizes: every entry is the share of all transitions in the group.
TRANSITION_NORMALIZE = "bigram"

#: A recording ``make_df`` leaves out because its timestamps don't match its frames (Claude's draft).
TIMESTAMPS_LEFT_OUT = ("{name} is left out of the syllable statistics: its extraction ({path}) has {times} timestamps "
                       "for {frames} frames, so its frames can't be lined up with their times.")
TIMESTAMPS_LEFT_OUT_FIX = ("extract it again (the notebook's Extract step, or `moseq2 extract` with the recording "
                           "named), or leave it out in Setup; then run `moseq2 analyze` again.")

#: The figures' colors, as the notebook's page draws them: its navy, for the heat maps and the tree; each group's
#: color, in the groups' sorted order (``analysis.js``'s ``GROUP_COLORS``); text, and the heat maps' empty cells.
NAVY = "#5279c1"
GROUP_COLORS = ("#3987e5", "#d95926", "#2aa654", "#9b5fd0", "#00a0ce", "#c69214")
INK, SOFT, WASH = "#1f1f1f", "#5f5f5f", "#eeeeee"
#: How wide the figures are drawn, in inches at matplotlib's 100 dots per inch: the notebook page's 780 pixels.
PAGE_WIDTH = 7.8

#: Any run of characters a file name doesn't keep (``group_file_names``); names Windows keeps for devices.
_UNSAFE = re.compile(r"[^\w.+-]+")
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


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
    #: The numbers the figure draws (``<figure>.json``), for the figures that save them.
    data_file: Path | None = None


# ------------------------------------------------------------------------------- the recordings


def group_file_names(groups: Iterable[str]) -> dict[str, str]:
    """The form of each of ``groups`` that a file or folder name holds, by group.

    Every run of characters other than letters, digits, ``.``, ``_``, ``+`` and ``-`` becomes one ``_`` ("Shank3
    -/-": ``Shank3_-_-``; "5 mg/kg": ``5_mg_kg``), at most 64 characters, without ``.`` or ``_`` at either end
    (``group`` when nothing is left), with ``_`` after a name Windows keeps for a device (``CON``). A name that
    would read the same as one before it in sorted order, ignoring case ("wt" after "WT"), gets ``_2``, ``_3`` and
    so on, so no two groups share a file on a file system that ignores case. The group's own name stays as typed
    on the figures and in the records.
    """
    names, taken = {}, set()
    for group in sorted({str(group) for group in groups}):
        base = _UNSAFE.sub("_", group)[:64].strip("._") or "group"
        if base.split(".")[0].upper() in _RESERVED:
            base = f"{base}_"
        name, n = base, 1
        while name.casefold() in taken:
            n += 1
            name = f"{base}_{n}"
        taken.add(name.casefold())
        names[group] = name
    return names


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
    scores file's frame index. A recording whose scalars don't have one value per timestamp is left out, with a
    warning naming it (``TIMESTAMPS_LEFT_OUT``).
    """
    from moseq2_viz.model.util import compute_behavioral_statistics
    from moseq2_viz.scalars.util import scalars_to_dataframe, unmatched_timestamps
    from moseq2_viz.util import parse_index

    _check(extractions, (model_file, MODEL_ADVICE), (scores_file, SCORES_ADVICE))
    record = _record(record, "make-df", STATISTICS, model_file, scores_file, *extractions)
    found = recordings(extractions, scores_file, groups)
    for entry in found["files"]:
        unmatched = unmatched_timestamps(entry["path"][0])
        if unmatched is not None:
            times, frames = unmatched
            left_out = TIMESTAMPS_LEFT_OUT.format(name=entry["key"], path=entry["path"][0], times=f"{times:,}",
                                                  frames=f"{frames:,}")
            report.current().warning(f"{left_out} To fix it: {TIMESTAMPS_LEFT_OUT_FIX}")
    _, index = parse_index(found)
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
    ``output_folder`` (``{group}_{normalize}_transition_matrix.csv``, ``{group}_syllable_counts.csv``, each group
    named by ``group_file_names``), and a figure of the matrices at ``figure_stem`` (``.png``, ``.pdf``, record).

    Each file is numpy text, as 1.x's Analysis notebook exported it, so ``numpy.loadtxt`` and
    ``pandas.read_csv(path, header=None)`` read it: the matrix is numbers only, with no row or column labels, and
    the counts have their columns on a comment line (``# syllable id,counts``) above the numbers. The group's name
    as typed titles its matrix in the figure, and the record notes each group's name with the form its files are
    named by (``group_files``)."""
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
    safe = group_file_names(names)
    matrices, counts = {}, {}
    for group, matrix, usage in zip(names, trans_mats, usages):
        matrices[group] = folder / f"{safe[group]}_{normalize}_transition_matrix.csv"
        with atomic_output(matrices[group]) as temporary:
            with open(temporary, "w", encoding="utf-8") as handle:
                np.savetxt(handle, matrix, delimiter=",")
        counts[group] = folder / f"{safe[group]}_syllable_counts.csv"
        with atomic_output(counts[group]) as temporary:
            with open(temporary, "w", encoding="utf-8") as handle:
                np.savetxt(handle, np.array(list(usage.items())), delimiter=",", header="syllable id,counts")
    figure = _matrices_figure(names, trans_mats, normalize)
    record.note("group_files", safe)
    finished = record.finish({"files": [str(path) for path in [*matrices.values(), *counts.values()]]})
    figure_files = save_figure(figure, figure_stem, finished)
    return TransitionsResult(matrices=matrices, counts=counts, figure_files=figure_files)


# ------------------------------------------------------------------------------- fingerprints and the dendrogram


def _natural(text: str) -> list:
    """Sort key putting ``example_2`` before ``example_10``, ignoring case."""
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", str(text))]


def _nice_step(span: float, most: int) -> float:
    """A round step (1, 2, 2.5 or 5 times a power of ten) that divides ``span`` into at most ``most`` steps: the
    ticks the notebook's page draws (``analysis.js``'s ``niceScale``)."""
    if not span > 0:
        return 1.0
    power = 10.0 ** math.floor(math.log10(span / most))
    return next(m * power for m in (1, 2, 2.5, 5, 10) if span / (m * power) <= most + 1e-9)


def _inner_ticks(low: float, high: float, most: int = 4) -> list[float]:
    """Round values between ``low`` and ``high``, about ``most`` of them, for a fingerprint panel's axis."""
    step = _nice_step(high - low, most)
    first = math.ceil(low / step - 1e-9) * step
    return [round(first + i * step, 10) for i in range(int((high - first) / step + 1e-9) + 1)]


def _tick_text(value: float) -> str:
    return f"{value:g}"


def fingerprint_data(dataframe_file: str | os.PathLike, stats_file: str | os.PathLike) -> dict:
    """The numbers the fingerprints draw, from ``moseq_df`` and ``stats_df`` (``make_df``'s ``.parquet`` files).

    ``rows``: one per recording, ``{"group", "recording", "uuid"}``, by group (sorted) and then recording name;
    ``groups``: the groups, sorted; ``panels``: one per ``FINGERPRINT_PANELS`` entry, ``{"key", "title", "axis",
    "values"}``, ``values`` a row of numbers from 0 to 1 per recording (``FINGERPRINT``: the share of its frames in
    each bin of the measure, or its usage of each syllable, scaled from its least to its most), with ``range``, the
    bins' first and last edge, for a measure, and ``syllables``, the syllable of each column, for the syllables.
    """
    import pandas as pd

    from moseq2_viz.model.fingerprint_classifier import create_fingerprint_dataframe

    moseq_df = pd.read_parquet(dataframe_file)
    summary, ranges = create_fingerprint_dataframe(moseq_df, pd.read_parquet(stats_file),
                                                   n_bins=FINGERPRINT["n_bins"], range_type=FINGERPRINT["range_type"])
    summary = summary.fillna(0.0)
    named = (moseq_df.groupby("uuid")["SessionName"].first().astype(str).to_dict()
             if "SessionName" in moseq_df.columns else {})
    keys = [(str(group), str(uuid)) for group, uuid in summary.index]
    order = sorted(range(len(keys)), key=lambda i: (keys[i][0], _natural(named.get(keys[i][1], keys[i][1]))))
    panels = []
    for column, title, axis in FINGERPRINT_PANELS:
        values = summary[column].to_numpy(dtype=float)[order]
        low, high = values.min(axis=1, keepdims=True), values.max(axis=1, keepdims=True)
        scaled = np.divide(values - low, high - low, out=np.zeros_like(values), where=(high - low) > 0)
        panel = {"key": column, "title": title, "axis": axis, "values": np.round(scaled, 3).tolist()}
        if column == "MoSeq":
            panel["syllables"] = [int(syllable) for syllable in summary[column].columns]
        else:
            panel["range"] = [float(ranges[column].iloc[0]), float(ranges[column].iloc[1])]
        panels.append(panel)
    return {"rows": [{"group": keys[i][0], "recording": named.get(keys[i][1], keys[i][1]), "uuid": keys[i][1]}
                     for i in order],
            "groups": sorted({group for group, _ in keys}), "panels": panels}


def _blocks(rows: Sequence[Mapping]) -> list[tuple[str, int, int]]:
    """Each run of rows in one group: (group, first row, how many)."""
    blocks: list[tuple[str, int, int]] = []
    for i, row in enumerate(rows):
        if blocks and blocks[-1][0] == row["group"]:
            group, first, count = blocks[-1]
            blocks[-1] = (group, first, count + 1)
        else:
            blocks.append((row["group"], i, 1))
    return blocks


def _fingerprint_figure(data: Mapping):
    """The fingerprints as the notebook's page draws them (``analysis.js``'s ``fingerprintChart``): a heat map per
    panel, a row per recording, the groups apart and named on the left in their colors, a stronger blue where the
    recording spends more of its time."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    rows, panels, groups = data["rows"], data["panels"], data["groups"]
    color = {group: GROUP_COLORS[i % len(GROUP_COLORS)] for i, group in enumerate(groups)}
    blocks = _blocks(rows)
    row = min(0.16, max(0.03, 2.4 / max(len(rows), 1)))
    gap, label, between, top, bottom = 0.05, 1.3, 0.12, 0.35, 0.9
    plot = row * len(rows) + gap * (len(blocks) - 1)
    height = top + plot + bottom
    width = (PAGE_WIDTH - label - 0.1 - between * (len(panels) - 1)) / len(panels)
    figure = Figure(figsize=(PAGE_WIDTH, height), dpi=100, facecolor="white")
    cmap = LinearSegmentedColormap.from_list("page_navy", [WASH, NAVY])

    def box(left, y_top, w, h):
        return [left / PAGE_WIDTH, 1 - (y_top + h) / height, w / PAGE_WIDTH, h / height]

    for k, panel in enumerate(panels):
        left = label + k * (width + between)
        values = np.asarray(panel["values"], dtype=float)
        columns = values.shape[1] if values.ndim == 2 else 0
        for b, (group, first, count) in enumerate(blocks):
            y_top = top + row * first + gap * b
            axes = figure.add_axes(box(left, y_top, width, row * count))
            axes.imshow(values[first:first + count], cmap=cmap, vmin=0, vmax=1, aspect="auto",
                        interpolation="none", extent=(0, columns, count, 0))
            axes.set_xticks([])
            axes.set_yticks([])
            for side in axes.spines.values():
                side.set_visible(False)
            if b == 0:
                axes.set_title(panel["title"], fontsize=10, fontweight="bold", color=INK, pad=6)
            if b == len(blocks) - 1:
                if "range" in panel:
                    low, high = panel["range"]
                    ticks = [(v - low) / (high - low) * columns for v in _inner_ticks(low, high)] \
                        if high > low else []
                    texts = [_tick_text(v) for v in _inner_ticks(low, high)] if high > low else []
                else:
                    syllables = panel["syllables"]
                    step = max(1, math.ceil(_nice_step(max(syllables[-1] - syllables[0], 1), 4))) if syllables else 1
                    shown = [(i, s) for i, s in enumerate(syllables) if s % step == 0]
                    ticks, texts = [i + 0.5 for i, _ in shown], [str(s) for _, s in shown]
                axes.set_xticks(ticks, texts, fontsize=8, color=SOFT)
                axes.tick_params(axis="x", length=3, color=SOFT, pad=2)
                axes.set_xlabel(panel["axis"], fontsize=8.5, color=SOFT, labelpad=3)
    for b, (group, first, count) in enumerate(blocks):
        y_top = top + row * first + gap * b
        figure.patches.append(Rectangle(((label - 0.12) / PAGE_WIDTH, 1 - (y_top + row * count) / height),
                                        0.05 / PAGE_WIDTH, row * count / height, transform=figure.transFigure,
                                        facecolor=color[group], edgecolor="none"))
        figure.text((label - 0.18) / PAGE_WIDTH, 1 - (y_top + row * count / 2) / height, group, fontsize=9,
                    color=INK, ha="right", va="center")
    counts = {group: sum(1 for item in rows if item["group"] == group) for group in groups}
    legend = "    ".join(f"{group} ({counts[group]} recording{'' if counts[group] == 1 else 's'})" for group in groups)
    figure.text(0.1 / PAGE_WIDTH, 0.3 / height, legend, fontsize=8, color=SOFT, ha="left", va="bottom")
    figure.text(0.1 / PAGE_WIDTH, 0.1 / height, FINGERPRINT_CAPTION, fontsize=8, color=SOFT, ha="left",
                va="bottom")
    return figure


def _save_with_data(figure, stem: str | os.PathLike, record: Mapping, data: Mapping) -> FiguresResult:
    """Write the numbers ``figure`` draws as ``<stem>.json``, then the figure with its record (``save_figure``).
    The record goes last, so a save cut short leaves the part's record as it was: out of date, and never shown."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    data_file = stem.with_name(f"{stem.name}.json")
    with atomic_output(data_file) as temporary:
        temporary.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return FiguresResult(figure_files=save_figure(figure, stem, record), data_file=data_file)


def fingerprints(dataframe_file: str | os.PathLike, stats_file: str | os.PathLike, output_stem: str | os.PathLike, *,
                 record: Record | None = None) -> FiguresResult:
    """Draw each recording's fingerprint, its scalars' distributions beside its syllable usage, grouped, from
    ``moseq_df`` and ``stats_df`` (``make_df``'s ``.parquet`` files; ``fingerprint_data``, binned and scaled as
    ``FINGERPRINT`` says), and save it at ``output_stem``, with the numbers it draws beside it (``.json``)."""
    advice = "Write it first: `moseq2 analyze` does, in a project, and make_df does on files named."
    check_inputs("Analysis", {dataframe_file: advice, stats_file: advice})
    record = _record(record, "fingerprints", FINGERPRINT, dataframe_file, stats_file)
    data = fingerprint_data(dataframe_file, stats_file)
    return _save_with_data(_fingerprint_figure(data), output_stem, record.finish({}), data)


def _leaf(syllable: int, names: Mapping, most: int = 40) -> str:
    """A leaf's label: the syllable's number, then its name when it has one, cut to ``most`` characters."""
    name = names.get(str(syllable))
    text = f"{syllable} {name}" if name else str(syllable)
    return text if len(text) <= most else f"{text[:most - 1]}…"


def tree_data(distances: np.ndarray, names: Mapping[int, str] | None = None) -> dict:
    """The numbers the dendrogram draws, from the syllables' distances (a square matrix, syllable ``i`` in row
    ``i``), joined by complete linkage.

    ``leaves``: the syllables, left to right; ``names``: the name of each named one, by its number as text;
    ``links``: each join as its four corners' ``x`` and ``y`` (``scipy.cluster.hierarchy.dendrogram``'s, with leaf
    ``i`` at x = 10 i + 5 and y the distance); ``height``: the highest join."""
    from scipy.cluster.hierarchy import dendrogram as drawn
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    n = len(distances)
    tree = linkage(squareform(np.asarray(distances, dtype=float), checks=False), "complete")
    found = drawn(tree, no_plot=True, distance_sort=False, labels=list(range(n)))
    named = {int(key): str(value) for key, value in (names or {}).items() if value}
    return {"leaves": [int(leaf) for leaf in found["ivl"]],
            "names": {str(key): value for key, value in sorted(named.items()) if key < n},
            "links": [[[round(float(v), 6) for v in xs], [round(float(v), 6) for v in ys]]
                      for xs, ys in zip(found["icoord"], found["dcoord"])],
            "height": float(tree[:, 2].max()) if len(tree) else 0.0}


def _tree_figure(data: Mapping):
    """The dendrogram as the notebook's page draws it (``analysis.js``'s ``treeChart``): navy joins, a leaf per
    syllable labelled with its number and name, side by side while the numbers fit and turned upright otherwise."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MultipleLocator

    leaves, names = data["leaves"], data["names"]
    n = max(len(leaves), 1)
    labels = [_leaf(s, names) for s in leaves]
    upright = not names and (PAGE_WIDTH - 0.6) * 100 / n >= 18
    bottom = 0.45 if upright else 0.15 + 0.06 * max((len(text) for text in labels), default=1)
    height = 2.6 + bottom
    figure = Figure(figsize=(PAGE_WIDTH, height), dpi=100, facecolor="white")
    axes = figure.add_axes([0.6 / PAGE_WIDTH, bottom / height, (PAGE_WIDTH - 0.7) / PAGE_WIDTH, 2.45 / height])
    for xs, ys in data["links"]:
        axes.plot(xs, ys, color=NAVY, linewidth=1.3, solid_capstyle="butt")
    step = _nice_step(data["height"], 4)
    axes.set_xlim(0, 10 * n)
    axes.set_ylim(0, math.ceil(data["height"] / step - 1e-9) * step if data["height"] > 0 else 1)
    axes.yaxis.set_major_locator(MultipleLocator(step))
    axes.set_xticks([10 * i + 5 for i in range(len(leaves))], labels, fontsize=8, color=SOFT,
                    rotation=0 if upright else 90)
    axes.tick_params(axis="x", length=0, pad=4)
    axes.tick_params(axis="y", labelsize=8, labelcolor=SOFT, color=SOFT, length=3)
    axes.grid(axis="y", color=WASH, linewidth=1)
    axes.set_axisbelow(True)
    axes.set_ylabel("Distance", fontsize=8.5, color=SOFT)
    for side in ("top", "right", "bottom"):
        axes.spines[side].set_visible(False)
    axes.spines["left"].set_color(SOFT)
    return figure


def dendrogram(model_file: str | os.PathLike, extractions: Sequence[str | os.PathLike], scores_file: str | os.PathLike,
               output_stem: str | os.PathLike, *, max_syllable: int, names: Mapping[int, str] | None = None,
               record: Record | None = None) -> FiguresResult:
    """Draw the first ``max_syllable`` syllables as a tree, joined by how alike the movements their
    autoregressive dynamics trace from the same starting point are (``ar[init]`` distance, complete linkage), and
    save it at ``output_stem``, with the numbers it draws beside it (``.json``, ``tree_data``). Each leaf is its
    syllable's number, then its name in ``names`` when it has one."""
    from moseq2_viz.model.dist import get_behavioral_distance
    from moseq2_viz.util import parse_index

    _check(extractions, (model_file, MODEL_ADVICE), (scores_file, SCORES_ADVICE))
    record = _record(record, "dendrogram", {"distance": "ar[init]", "linkage": "complete",
                                            "max_syllable": max_syllable}, model_file, scores_file, *extractions)
    _, index = parse_index(recordings(extractions, scores_file))
    distances = get_behavioral_distance(index, str(model_file), max_syllable=max_syllable, distances="ar[init]",
                                        sort_labels_by_usage=False)["ar[init]"]
    data = tree_data(distances, names)
    return _save_with_data(_tree_figure(data), output_stem, record.finish({}), data)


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
