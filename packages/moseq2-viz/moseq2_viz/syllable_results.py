"""The syllables' results Fit model's run computes once the model is saved: the project layer.

Once Fit model's run has saved the model and made it the project's current one
(``moseq2_model.project.run_job``), it goes on to ``compute(project)``, which
the app hands it (the ``moseq2 fit-model`` process, the notebook's fit process
and a cluster job alike), so moseq2-model never imports this package. The run
counts as finished only once these are done. Everything is over the included
recordings the model was fitted to, whatever their groups, since groups are
assigned later (labels Apply model adds to the model afterwards are left out, as
Fit model's own results leave them out, and adding them leaves these up to
date), and over the syllables every view shows: the n that make up 99% of the
times syllables occur, syllables 0 to n - 1 in the model's numbering
(``moseq2_common.syllables.shown_syllables``).

Four stages, each named as its progress bar is (``STAGES``, from
``moseq2_common.syllables.AFTER_FIT``), each written with its record into the
model's syllables folder (``moseq2_viz.syllable_files``, which holds where
everything is: ``results_folder``, ``models/model/syllables/`` for
``models/model.p``):

1. **Each syllable's statistics** (``statistics.yaml`` is its record):
   ``statistics.csv``, one row per recording and syllable: how many bouts and
   frames it has, its share of the recording's bouts (usage) and of its frames,
   its mean and median bout duration, and the mean over its frames of every
   measure in ``MEASURES`` (speed, angular velocity, height, area, length and
   the others) and of every other scalar the extraction has, under its own
   name; ``summary.csv``, the same per syllable over every recording together;
   ``bouts.csv``, every bout of every syllable (the recording, the syllable,
   its first frame, its frames and seconds, whether the syllable is among the n
   shown); ``transition_counts.csv``, how many times each of the n syllables
   followed each other one, over every recording; and ``transition_order.csv``,
   the Louvain communities of those transitions (networkx, a fixed seed) and the
   order that places each community's syllables together
   (``moseq2_viz.grouping.transition_communities``).
2. **Each syllable's crowd movie** (``crowd_movies.yaml``):
   ``crowd_movies/syllable_NN.mp4``, the bouts nearest its median duration, each
   animal turned in place to face right at onset, all movies one length and
   size (``moseq2_viz.crowd_in_place``, settings ``MOVIE_SETTINGS``), and
   ``crowd_movies.csv``, which bouts each shows. A syllable with no bout the
   movie can draw has no movie, and the run says so.
3. **Groups of similar syllables** (``grouping.yaml``, whose options hold the
   cut, ``tau``): in ``grouping/``, the label-alignment check
   (``alignment.csv``), each syllable's frames and bouts (``usage.csv``), the
   rollout-direction similarity (``similarity.npz``: ``states``, ``C_dir``,
   ``S``, ``n_starts``, ``movement_mm``, ``horizon``), the Louvain sweep
   (``sweep.npz``: ``states``, ``k_values``, ``labels``, and ``P``, the
   co-assignment; ``sweep_runs.csv``, ``sweep_summary.csv``), and the groups at
   ``tau`` (``groups.csv``, one row per group; ``members.csv``, one row per
   syllable in the tree's order) (``moseq2_viz.grouping``). ``regroup`` cuts
   the saved co-assignment at another ``tau``.
4. **The Syllable explorer's measures** (``explorer.yaml``): in ``explorer/``,
   every instance of every syllable at least ``explorer_measures.MIN_FRAMES``
   frames long, with its recording, first frame, duration and measures
   (``instances.csv``); each syllable's measures over its instances
   (``syllables.csv``); the map at each perplexity (``maps.csv``, one row per
   perplexity and syllable); and the tags drawn from the measures
   (``tags.yaml``) (``moseq2_viz.explorer_measures``).

Each stage is skipped when it is up to date: its record names the model as it
is now, and every file it lists is there. A stage stopped part way keeps what
it finished: the crowd movies already written are kept, and the next run
writes only those missing. A stage that fails, or a stop, ends the
run with the model kept and the stages before it written. Whether the results
are up to date is part of Fit model's judgement (``syllable_files.DECLARED_STEPS``,
joined to Fit model's own by ``moseq2_common.up_to_date.JOINED``), once a run
has started computing them: unfinished results leave Fit model out of date, and
its next run finishes them without fitting again.

What reads them: ``statistics``, ``summary``, ``bouts``, ``transitions``,
``crowd_movie``, ``groups``, ``regroup`` and ``explorer``, each for the
project's current model, and ``MEASURES``, each measure's column, name and
unit. Analysis (``moseq2_viz.project``) computes each recording's rows for the
recordings Apply model labels too, by the same functions: ``recording_measures``
(each frame's measures), ``syllable_rows`` (a recording's rows of
``statistics.csv``), ``labelled_rows`` and ``transition_counts``.

The file layer is reached through its modules (``grouping``, ``crowd_in_place``, ``explorer_measures``), never by
a name imported from them.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from moseq2_common import report
from moseq2_common.bookkeeping import BookkeepingError, load, resolve_path
from moseq2_common.errors import ExpectedError, in_sentence, listed_last, with_list
from moseq2_common.project import Project
from moseq2_common.records import Record, atomic_output, read_record, start_record, unchanged, write_sidecar
from moseq2_common.report import Reporter, checkpoint, reporting
from moseq2_common.syllables import SHARE, shown_syllables
from moseq2_common.up_to_date import Walk, input_entry
from moseq2_common.yaml import read_yaml, write_yaml
from moseq2_viz import crowd_in_place, explorer_measures, grouping
from moseq2_viz.syllable_files import (BOUTS, CROWD_MOVIES, EXPLORER, GROUPING, STAGES, STATISTICS, SUMMARY,
                                       TRANSITION_COUNTS, TRANSITION_ORDER, results_folder, stage_output,
                                       stage_record)

__all__ = ["GROUPING_SETTINGS", "MEASURES", "MOVIE_SETTINGS", "STAGES", "Explored", "SyllableResults",
           "bouts", "compute", "crowd_movie", "explorer", "groups", "labelled_rows", "recording_measures",
           "regroup", "results_folder", "statistics", "summary", "syllable_rows", "transition_counts",
           "transitions"]

#: How each stage is named in what the run says (Claude's drafts).
TITLES = {"statistics": "each syllable's statistics", "crowd_movies": "each syllable's crowd movie",
          "grouping": "the groups of similar syllables", "explorer": "the Syllable explorer's measures"}

#: The crowd movies' settings: the grouping method's (``crowd_in_place.CROWD_MOVIE_SETTINGS``), with the height range
#: the extraction keeps by default as the colour range.
MOVIE_SETTINGS = {**crowd_in_place.CROWD_MOVIE_SETTINGS, "min_height": 10, "max_height": 120}
#: The grouping method's settings: its defaults, cut at ``tau`` 0.9.
GROUPING_SETTINGS = grouping.GroupingSettings()

#: Each measure ``statistics.csv`` holds per syllable, as (column, name, unit): the mean over the syllable's frames.
#: Speeds are the extraction's per-frame velocities times the frame rate; angular velocity is the change of the
#: extraction's angle from frame to frame, taken the short way round, counter-clockwise positive, and turning speed
#: its size.
MEASURES = (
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

#: How the run says what it wrote and skipped, what it warns of and why it stops (Claude's drafts).
WROTE = "Wrote {title}."
SKIPPED = "Up to date, so not computed again: {title}."
CLOSING = ("Computed each syllable's statistics, crowd movie, group and Syllable explorer measures for the {n} "
           "syllables that make up 99% of "
           "the times syllables occur in {duration}: {groups}. They are in {folder}.")
#: The two warnings name every syllable they are about at once (``_warn_syllables``): "Syllable 7 has", "Syllables
#: 3 and 7 have", or "The 12 syllables listed below have", with the list last.
NO_MOVIE = ("{which} no bout between {low} and {high} frames long that starts at least {pad} frames from either end "
            "of a recording, so {they} no crowd movie.")
LEFT_OUT = ("{which} no bout that has {nlags} frames before it and {horizon} after it, so {they} left out of the "
            "groups.")
WHITENING = ("Fit model whitened the scores {how} (`whiten: {whiten}`), and similar syllables can be grouped only "
             "for a model whose scores were whitened over every recording together or not at all.")
WHITENING_FIX = "fit again with `whiten` set to all, the default (`moseq2 fit-model --whiten all`)."
OTHER_SCORES = ("The PC scores in {scores} aren't the ones the model in {model} was fitted to: whitening them gives "
                "a mean and spread {gap:.3g} away from the model's own.")
OTHER_SCORES_FIX = "run Fit model again on these scores (`moseq2 fit-model`)."
ORDER = ("The model in {model} lists its recordings in one order in `train_list` and in another in `keys`, so it "
         "can't be told which recording each set of labels belongs to.")
ORDER_FIX = "run Fit model again (`moseq2 fit-model`)."
MISALIGNED = ("The model's labels in {model} match its syllables' dynamics best when each label is read {where}, "
              "not on the frame it is written for, so similar syllables can't be found from them.")
MISALIGNED_FIX = ("report it at https://github.com/dattalab/moseq2-app/issues with the model's record ({record}); "
                  "the model itself is kept.")
NO_COMPONENTS = ("Grouping similar syllables reads the PCA's components from {path}, and there is no file there.")
NO_COMPONENTS_FIX = "run Train PCA again (`moseq2 train-pca`), then Fit model (`moseq2 fit-model`)."


@dataclass(frozen=True)
class SyllableResults:
    """What ``compute`` did."""

    folder: Path
    #: How many syllables the results cover, and how many groups of similar syllables were found among them.
    syllables: int
    groups: int
    #: The stages written and those skipped as up to date (``STAGES`` keys).
    written: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    seconds: float = 0.0


# ------------------------------------------------------------------------------- where things are


def _components_file(project: Project) -> Path:
    """The PCA's components: the file ``moseq2-project.yaml`` names, else ``_pca/pca.h5``."""
    try:
        stored = load(project).pca.get("components")
    except BookkeepingError:
        stored = None
    return resolve_path(project, stored) if stored else Path(project.folder) / "_pca" / "pca.h5"


# ------------------------------------------------------------------------------- what the results read


@dataclass
class _Context:
    project: Project
    model: Path
    folder: Path
    scores: Path
    components: Path
    #: The recordings the results cover (included, and fitted by the model), by session key in recording order,
    #: with each one's uuid and extraction.
    keys: list[str]
    uuids: dict[str, str]
    extractions: dict[str, Path]
    #: The model file's contents as read (its syllables in the model's numbering), the labels of the recordings it
    #: was fitted to by uuid, those uuids in the order of its labels, its frame rate, and how many syllables every
    #: view shows.
    contents: dict
    labels: dict[str, np.ndarray]
    order: list[str]
    fps: float
    n: int


def _context(project: Project) -> _Context:
    """What the results of ``project``'s current model read; W47 without a model."""
    from moseq2_viz.model.util import parse_model_results
    from moseq2_viz.project import NO_MODEL, NO_MODEL_FIX, _index, _scores_file, model_file

    model = model_file(project)
    if model is None:
        raise ExpectedError(NO_MODEL, fix=NO_MODEL_FIX)
    contents = parse_model_results(str(model))
    keys = [str(key) for key in contents["keys"]]
    train = [str(key) for key in contents.get("train_list") or keys]
    if train != keys:
        raise ExpectedError(ORDER.format(model=model), fix=ORDER_FIX)
    added = _added_uuids(model)
    labels = {uuid: np.asarray(item) for uuid, item in zip(keys, contents["labels"]) if uuid not in added}
    index = _index(project, quiet=True)
    files = [entry for entry in index["files"] if str(entry["uuid"]) in labels]
    return _Context(
        project=project, model=model, folder=results_folder(project), scores=_scores_file(project),
        components=_components_file(project), keys=[entry["key"] for entry in files],
        uuids={entry["key"]: str(entry["uuid"]) for entry in files},
        extractions={entry["key"]: Path(entry["path"][0]) for entry in files},
        contents=contents, labels=labels, order=[uuid for uuid in keys if uuid not in added],
        fps=float((contents.get("run_parameters") or {}).get("fps") or 30.0),
        n=shown_syllables(list(labels.values())))


def _added_uuids(model: Path) -> set[str]:
    """The uuids of the recordings whose labels Apply model added to ``model`` after it was fitted, as the model's
    record notes them (``applied``, moseq2-model's labelling); none when its record can't be read."""
    try:
        record = read_record(model)
    except Exception:  # noqa: BLE001 -- a record that can't be read notes no labels added
        return set()
    applied = (record.get("notes") or {}).get("applied") if isinstance(record, Mapping) else None
    noted = (applied.get("notes") or {}) if isinstance(applied, Mapping) else {}
    return {str(uuid) for uuid in noted.get("uuids") or []}


def _scores_index(scores: Path, uuids: Sequence[str]) -> dict[str, np.ndarray]:
    """Each recording's extraction frame for every row of its scores (``scores_idx``), NaN for a dropped frame."""
    with h5py.File(scores, "r") as f:
        return {uuid: np.asarray(f["scores_idx"][uuid][()], dtype=float) for uuid in uuids}


def labelled_rows(run_parameters: Mapping | None, rows: int) -> int:
    """How many of a fitted recording's first ``rows`` rows of scores a model fitted with ``run_parameters`` (its
    file's) labels: every one, or, for a model fitted with ``percent_split`` and no recordings held out, those
    before the last ``percent_split`` percent, which the fit kept out to check against (as moseq2-model's
    ``get_training_data_splits`` splits them)."""
    run = run_parameters or {}
    split = float(run.get("percent_split") or 0)
    if run.get("hold_out") or split <= 0:
        return rows
    return rows - int(np.ceil(rows * split / 100))


def _labelled_rows(ctx: _Context, rows: int) -> int:
    return labelled_rows(ctx.contents.get("run_parameters"), rows)


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Each run of one label in ``labels`` as (label, first index, length), runs of labels below 0 left out."""
    labels = np.asarray(labels)
    if labels.size == 0:
        return []
    starts = np.flatnonzero(np.concatenate(([True], labels[1:] != labels[:-1])))
    lengths = np.diff(np.concatenate((starts, [labels.size])))
    return [(int(labels[s]), int(s), int(n)) for s, n in zip(starts, lengths) if labels[s] >= 0]


# ------------------------------------------------------------------------------- stage 1: statistics


def _scalars(path: Path) -> tuple[dict[str, np.ndarray], float | None, np.ndarray | None]:
    """The extraction's scalars; its frame rate; its arena mask, when it has one."""
    from moseq2_common.timestamps import frame_rate

    with h5py.File(path, "r") as h5:
        found = {name: np.asarray(h5["scalars"][name][()], dtype=float) for name in h5.get("scalars", {})}
        try:
            fps = float(frame_rate(h5))
        except (KeyError, ValueError, TypeError):
            fps = None
        roi = np.asarray(h5["metadata/extraction/roi"][()]) if "metadata/extraction/roi" in h5 else None
    return found, fps, roi


def _measures(scalars: Mapping[str, np.ndarray], fps: float, roi: np.ndarray | None) -> dict[str, np.ndarray]:
    """Each frame's value of every measure (``MEASURES``) the extraction's scalars give, then every other scalar
    under its own name."""
    from moseq2_viz.scalars.util import compute_mouse_dist_to_center, mm_per_pixel

    out: dict[str, np.ndarray] = {}
    if "velocity_2d_mm" in scalars:
        out["speed_mm_s"] = scalars["velocity_2d_mm"] * fps
    if "velocity_3d_mm" in scalars:
        out["speed_3d_mm_s"] = scalars["velocity_3d_mm"] * fps
    if "angle" in scalars:
        # each frame's turn taken the short way round, so an angle passing ±180° is not a full turn
        step = (np.diff(np.asarray(scalars["angle"], dtype=float)) + np.pi) % (2 * np.pi) - np.pi
        turn = np.concatenate(([np.nan], step)) * fps
        out["angular_velocity_deg_s"] = np.rad2deg(turn)
        out["turning_speed_deg_s"] = np.abs(np.rad2deg(turn))
    for column, name in (("height_mm", "height_ave_mm"), ("area_mm2", "area_mm"), ("length_mm", "length_mm"),
                         ("width_mm", "width_mm")):
        if name in scalars:
            out[column] = scalars[name]
    if roi is not None and roi.any() and {"centroid_x_px", "centroid_y_px", "width_mm", "width_px"} <= set(scalars):
        out["distance_to_center_mm"] = np.asarray(
            compute_mouse_dist_to_center(roi, scalars["centroid_x_px"], scalars["centroid_y_px"],
                                         mm_per_pixel(scalars)), dtype=float)
    for name, values in scalars.items():
        out.setdefault(name, values)
    return out


def recording_measures(path: Path, fps: float) -> tuple[dict[str, np.ndarray], float]:
    """Each frame's value of every measure of the recording whose extraction is ``path`` (``_measures``), and its
    frame rate: the extraction's, or ``fps`` when it records none."""
    scalars, found, roi = _scalars(path)
    fps = found or fps
    return _measures(scalars, fps, roi), fps


def syllable_rows(key: str, uuid: str, labels: np.ndarray, index: np.ndarray, measures: Mapping[str, np.ndarray],
                  fps: float, syllables: range, n: int) -> tuple[list[dict], list[dict], dict]:
    """One recording's rows of ``statistics.csv`` and ``bouts.csv``, and what ``summary.csv`` pools from it (its
    bouts and labelled frames in all, ``bouts`` and ``frames``, and each syllable's bout lengths and frames'
    values)."""
    runs = _runs(labels)
    total_bouts = len(runs)
    labelled = labels >= 0
    total_frames = int(labelled.sum())
    frame = np.where(np.isnan(index), -1, index).astype(int)
    rows, bouts = [], []
    pooled = {"lengths": {s: [] for s in syllables}, "values": {s: {name: [] for name in measures} for s in syllables}}
    for syllable, start, length in runs:
        bouts.append({"recording": key, "uuid": uuid, "syllable": syllable,
                      "start_frame": int(frame[start]) if frame[start] >= 0 else None, "frames": length,
                      "seconds": length / fps, "shown": syllable < n})
        if syllable in pooled["lengths"]:
            pooled["lengths"][syllable].append(length)
    for syllable in syllables:
        own = [length for s, _, length in runs if s == syllable]
        at = labelled & (labels == syllable) & (frame >= 0)
        where = frame[at]
        row = {"recording": key, "uuid": uuid, "syllable": syllable, "bouts": len(own),
               "frames": int((labels == syllable).sum()),
               "share_of_bouts": len(own) / total_bouts if total_bouts else 0.0,
               "share_of_frames": float((labels == syllable).sum()) / total_frames if total_frames else 0.0,
               "mean_bout_s": float(np.mean(own)) / fps if own else np.nan,
               "median_bout_s": float(np.median(own)) / fps if own else np.nan}
        for name, values in measures.items():
            picked = values[where[where < len(values)]]
            picked = picked[np.isfinite(picked)]
            row[name] = float(picked.mean()) if picked.size else np.nan
            pooled["values"][syllable][name].append(picked)
        rows.append(row)
    pooled["bouts"] = total_bouts
    pooled["frames"] = total_frames
    return rows, bouts, pooled


def _summary(per_recording: Sequence[dict], names: Sequence[str], fps: float, syllables: range) -> pd.DataFrame:
    """``summary.csv``: each syllable over every recording together."""
    all_bouts = sum(item["bouts"] for item in per_recording)
    all_frames = sum(item["frames"] for item in per_recording)
    rows = []
    for syllable in syllables:
        lengths = [n for item in per_recording for n in item["lengths"][syllable]]
        row = {"syllable": syllable, "bouts": len(lengths), "frames": int(sum(lengths)),
               "share_of_bouts": len(lengths) / all_bouts if all_bouts else 0.0,
               "share_of_frames": sum(lengths) / all_frames if all_frames else 0.0,
               "mean_bout_s": float(np.mean(lengths)) / fps if lengths else np.nan,
               "median_bout_s": float(np.median(lengths)) / fps if lengths else np.nan}
        for name in names:
            parts = [part for item in per_recording for part in item["values"][syllable].get(name, [])]
            values = np.concatenate(parts) if parts else np.array([])
            row[name] = float(values.mean()) if values.size else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def transition_counts(sequences: Sequence[np.ndarray], n: int) -> np.ndarray:
    """How many times each of syllables 0 to n - 1 followed each other one, over every recording's runs."""
    counts = np.zeros((n, n), dtype=np.int64)
    for labels in sequences:
        order = [syllable for syllable, _, _ in _runs(labels)]
        for a, b in zip(order[:-1], order[1:]):
            if a < n and b < n:
                counts[a, b] += 1
    return counts


def _start(ctx: _Context, stage: str, options: Mapping, inputs: Sequence[Path]) -> Record:
    record = start_record("fit-model", dict(options), [ctx.model, *inputs], project=ctx.project)
    record.note("part", stage)
    record.note("sessions", list(ctx.keys))
    record.note("syllables", ctx.n)
    return record


def _statistics(ctx: _Context) -> None:
    """Stage 1 (module docstring)."""
    out = report.current()
    folder = ctx.folder
    syllables = range(ctx.n)
    indexes = _scores_index(ctx.scores, [ctx.uuids[key] for key in ctx.keys])
    record = _start(ctx, "statistics", {"share": SHARE, "transition_seed": grouping.TRANSITION_SEED,
                                        "transition_resolution": grouping.LOUVAIN_RESOLUTION},
                    [ctx.scores, *ctx.extractions.values()])
    rows, bout_rows, pooled, names = [], [], [], {}
    with out.progress(STAGES["statistics"], len(ctx.keys), unit="recordings") as bar:
        for key in ctx.keys:
            checkpoint()
            uuid = ctx.uuids[key]
            measures, fps = recording_measures(ctx.extractions[key], ctx.fps)
            names.update(dict.fromkeys(measures))
            labels = ctx.labels[uuid]
            index = indexes[uuid]
            if len(labels) != _labelled_rows(ctx, len(index)):
                raise ExpectedError(
                    f"The model in {ctx.model} has {len(labels)} labels for {key}, and the PC scores in {ctx.scores} "
                    f"have {len(index)} frames for it, so its labels can't be matched to its frames.",
                    fix="run Fit model again on these scores (`moseq2 fit-model`).")
            index = index[:len(labels)]
            found, bouts_found, summed = syllable_rows(key, uuid, labels, index, measures, fps, syllables, ctx.n)
            rows += found
            bout_rows += bouts_found
            pooled.append(summed)
            bar.advance()
    columns = ["recording", "uuid", "syllable", "bouts", "frames", "share_of_bouts", "share_of_frames", "mean_bout_s",
               "median_bout_s", *names]
    table = pd.DataFrame(rows).reindex(columns=columns)
    summary_table = _summary(pooled, list(names), ctx.fps, syllables).reindex(columns=columns[2:])
    bout_table = pd.DataFrame(bout_rows, columns=["recording", "uuid", "syllable", "start_frame", "frames", "seconds",
                                                  "shown"])
    counts = transition_counts([ctx.labels[ctx.uuids[key]] for key in ctx.keys], ctx.n)
    community, order = grouping.transition_communities(counts)
    position = np.empty(ctx.n, dtype=int)
    position[order] = np.arange(ctx.n)
    count_table = pd.DataFrame(counts, columns=[str(s) for s in syllables])
    count_table.insert(0, "from", list(syllables))
    order_table = pd.DataFrame({"syllable": list(syllables), "community": community, "position": position})
    outputs = {STATISTICS: table, SUMMARY: summary_table, BOUTS: bout_table, TRANSITION_COUNTS: count_table,
               TRANSITION_ORDER: order_table}
    folder.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        for name, frame in outputs.items():
            temporary = stack.enter_context(atomic_output(folder / name))
            frame.to_csv(temporary, index=False)
    write_sidecar(folder / STATISTICS, record.finish({"files": list(outputs)}))


# ------------------------------------------------------------------------------- stage 2: crowd movies


def _movie_name(syllable: int) -> str:
    return f"syllable_{int(syllable):02d}.mp4"


def _bouts_of(ctx: _Context, indexes: Mapping[str, np.ndarray], n: int) -> dict[int, list[tuple[int, int, str]]]:
    """Each of syllables 0 to n - 1's bouts, as (first extraction frame, one past its last, recording key), in
    recording order then time order; a bout with a dropped frame in it is left out."""
    found: dict[int, list] = {s: [] for s in range(n)}
    for key in ctx.keys:
        index = indexes[ctx.uuids[key]]
        for syllable, start, length in _runs(ctx.labels[ctx.uuids[key]]):
            if syllable >= n:
                continue
            frames = index[start:start + length]
            if np.isnan(frames).any() or np.any(np.diff(frames) != 1):
                continue
            found[syllable].append((int(frames[0]), int(frames[-1]) + 1, key))
    return found


def _movie_settings(ctx: _Context) -> dict:
    """``MOVIE_SETTINGS`` with the extractions' frame rate and crop size, and the arena size (the largest of their
    arena masks' bounding boxes, which the centroids are measured in)."""
    sizes = []
    crop = None
    for path in ctx.extractions.values():
        with h5py.File(path, "r") as h5:
            crop = crop or list(h5[MOVIE_SETTINGS["frame_path"]].shape[1:])
            if "metadata/extraction/roi" in h5:
                roi = np.asarray(h5["metadata/extraction/roi"][()])
                if roi.any():
                    rows, cols = np.nonzero(roi)
                    sizes.append((int(cols.max() - cols.min() + 1), int(rows.max() - rows.min() + 1)))
    settings = dict(MOVIE_SETTINGS, fps=ctx.fps, crop_size=crop or [80, 80])
    if sizes:
        settings["raw_size"] = [max(size[0] for size in sizes), max(size[1] for size in sizes)]
    return settings


def _current(record_file: Path, model: Path, project: Project) -> dict | None:
    """The record in ``record_file`` when it names ``model`` as it is now; None otherwise."""
    try:
        record = read_yaml(str(record_file)) if record_file.is_file() else None
    except Exception:  # noqa: BLE001 -- a record that can't be read records nothing
        return None
    if not isinstance(record, Mapping):
        return None
    entry = input_entry(record, project, model)
    return dict(record) if entry is not None and unchanged(entry, model) else None


def _resumed(ctx: _Context, stage: str, folder: Path, pattern: str, options: Mapping, inputs: Sequence[Path],
             notes: Mapping, expected: Sequence[str]) -> Record:
    """The record ``stage`` writes when it ends, begun; the movies already in ``folder`` are kept when its record
    names this model as it is now and the same ``notes``, and deleted otherwise. Until the stage ends its record
    lists every movie ``expected``, so a stage stopped part way is unfinished and its next run writes only the
    movies missing."""
    record_file = stage_record(ctx.folder, stage)
    kept = _current(record_file, ctx.model, ctx.project)
    same = kept is not None and all((kept.get("notes") or {}).get(key) == value for key, value in notes.items())
    if not same:
        record_file.unlink(missing_ok=True)
        if folder.is_dir():
            for movie in folder.glob(pattern):
                movie.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    record = _start(ctx, stage, options, inputs)
    for key, value in notes.items():
        record.note(key, value)
    if not same:
        begun = _start(ctx, stage, options, inputs)
        for key, value in notes.items():
            begun.note(key, value)
        write_sidecar(folder, begun.finish({"files": [f"{folder.name}/{name}" for name in expected]}))
    return record


def _warn_syllables(template: str, syllables: Sequence[int], verbs: tuple[str, str], **values) -> None:
    """One warning about every one of ``syllables`` (none when there are none): ``template`` with ``which`` naming
    them as ``moseq2_common.errors.in_sentence`` does, ``they`` the pronoun and the verb ``verbs`` gives for one or
    for more, and the list last when there are more than two (``with_list``)."""
    names = [str(s) for s in syllables]
    if not names:
        return
    one = len(names) == 1
    said = in_sentence(names, below="the {n} syllables listed below")
    if one:
        which = f"Syllable {said} has"
    elif len(listed_last(names)) == 0:
        which = f"Syllables {said} have"
    else:
        which = f"{said[0].upper()}{said[1:]} have"
    they = f"it {verbs[0]}" if one else f"they {verbs[1]}"
    report.current().warning(with_list(template.format(which=which, they=they, **values), names))


def _crowd_movies(ctx: _Context) -> None:
    """Stage 2 (module docstring)."""
    out = report.current()
    folder = ctx.folder / CROWD_MOVIES
    settings = _movie_settings(ctx)
    record = _resumed(ctx, CROWD_MOVIES, folder, "syllable_*.mp4", settings, [ctx.scores, *ctx.extractions.values()],
                      {}, [_movie_name(s) for s in range(ctx.n)])
    indexes = _scores_index(ctx.scores, [ctx.uuids[key] for key in ctx.keys])
    bouts = _bouts_of(ctx, indexes, ctx.n)
    sessions = {key: crowd_in_place.ExtractionFrames(ctx.extractions[key], settings["frame_path"])
                for key in ctx.keys}
    n_frames = {key: len(source) for key, source in sessions.items()}
    selection, written, missing = [], [], []
    with out.progress(STAGES["crowd_movies"], ctx.n, unit="syllables") as bar:
        for syllable in range(ctx.n):
            checkpoint()
            path = folder / _movie_name(syllable)
            chosen = crowd_in_place.crowd_movie_selection(bouts[syllable], settings, n_frames)
            if not path.is_file():
                frames = crowd_in_place.crowd_matrix_rotated_in_place(bouts[syllable], sessions, settings)
                if frames is not None:
                    crowd_in_place.write_crowd_movie(frames, path, settings)
                else:
                    missing.append(syllable)
            selection.append({"syllable": syllable, "movie": path.name if path.is_file() else None, **chosen})
            if path.is_file():
                written.append(f"{CROWD_MOVIES}/{path.name}")
            bar.advance()
    _warn_syllables(NO_MOVIE, missing, ("has", "have"), low=settings["min_dur"] + 1, high=settings["max_dur"] - 1,
                    pad=settings["pad"])
    with atomic_output(ctx.folder / f"{CROWD_MOVIES}.csv") as temporary:
        pd.DataFrame(selection).to_csv(temporary, index=False)
    write_sidecar(folder, record.finish({"files": [*written, f"{CROWD_MOVIES}.csv"]}))


# ------------------------------------------------------------------------------- stage 3: grouping


def _whitening(ctx: _Context, raw: Mapping[str, np.ndarray], npcs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The model's whitening (mean, Cholesky factor, offset), checked against the scores: whitened over the frames
    the model was fitted to (each recording it was fitted to up to its validation frames, ``_labelled_rows``), they
    must give the model's own within 1e-6, which confirms these are the scores the model was fitted to."""
    run = ctx.contents.get("run_parameters") or {}
    whiten = str(run.get("whiten", "all"))
    if whiten == "none":
        return np.zeros(npcs), np.eye(npcs), np.zeros(npcs)
    if whiten != "all":
        how = "each recording on its own" if whiten == "each" else f"as `{whiten}`"
        raise ExpectedError(WHITENING.format(how=how, whiten=whiten), fix=WHITENING_FIX)
    stored = ctx.contents.get("whitening_parameters") or {}
    fitted = [x[:_labelled_rows(ctx, len(x))] for x in raw.values()]
    valid = np.concatenate([x[~np.isnan(x).any(axis=1)] for x in fitted])
    mu, L = valid.mean(0), np.linalg.cholesky(np.cov(valid, rowvar=False, bias=1))
    if stored.get("mu") is None or stored.get("L") is None:
        return np.asarray(mu, float), np.asarray(L, float), np.zeros(npcs)
    gap = max(float(np.abs(np.asarray(mu) - np.asarray(stored["mu"])).max()),
              float(np.abs(np.asarray(L) - np.asarray(stored["L"])).max()))
    if gap > 1e-6:
        raise ExpectedError(OTHER_SCORES.format(scores=ctx.scores, model=ctx.model, gap=gap), fix=OTHER_SCORES_FIX)
    offset = np.broadcast_to(np.asarray(stored.get("offset", 0.0), float), (npcs,)).copy()
    return np.asarray(stored["mu"], float), np.asarray(stored["L"], float), offset


def _grouping_inputs(ctx: _Context) -> grouping.GroupingInputs:
    """The grouping method's inputs from the project's model, PCA and scores: the model's autoregressive matrices,
    noise and degrees of freedom, the first ``npcs`` components, and each of the model's recordings' scores with
    the model's whitening, in the order of its labels."""
    run = ctx.contents.get("run_parameters") or {}
    parameters = ctx.contents["model_parameters"]
    npcs = int(run.get("npcs") or np.asarray(parameters["ar_mat"][0]).shape[0])
    if not ctx.components.is_file():
        raise ExpectedError(NO_COMPONENTS.format(path=ctx.components), fix=NO_COMPONENTS_FIX)
    with h5py.File(ctx.components, "r") as f:
        components = np.asarray(f["components"][:npcs], dtype=np.float64)
    with h5py.File(ctx.scores, "r") as f:
        stored = {uuid: np.asarray(f["scores"][uuid][()])[:, :npcs] for uuid in ctx.order}
    mu, chol, offset = _whitening(ctx, stored, npcs)
    robust = bool(run.get("robust", False))
    n_states = len(parameters["ar_mat"])
    return grouping.GroupingInputs(
        ar_mats=np.stack([np.asarray(a, dtype=np.float64) for a in parameters["ar_mat"]]),
        noise_covs=np.stack([np.asarray(s, dtype=np.float64) for s in parameters["sig"]]),
        nu=np.array([float(np.asarray(parameters["nu"][k])) for k in range(n_states)]) if robust else None,
        components=components, whiten_mean=mu, whiten_chol=chol, whiten_offset=offset,
        scores=[stored[uuid][:len(ctx.labels[uuid])].astype(np.float64) for uuid in ctx.order],
        labels=[ctx.labels[uuid] for uuid in ctx.order], session_ids=list(ctx.order))


def _offset_words(offset: int, lag_order: str) -> str:
    """Where the labels match best, as ``MISALIGNED`` says it: "2 frames later", "on its own frame with the
    autoregressive lags read newest first"."""
    where = f"{abs(offset)} frame{'' if abs(offset) == 1 else 's'} {'later' if offset > 0 else 'earlier'}" if offset \
        else "on its own frame"
    return where if lag_order == "oldest_first" else f"{where} with the autoregressive lags read newest first"


def _nothing_grouped(horizon: int) -> tuple:
    """What the grouping method's steps give when no syllable can be grouped: empty arrays and tables."""
    similarity = grouping.DirectionSimilarity(states=np.zeros(0, dtype=int), C_dir=np.zeros((0, 0)),
                                              n_starts=np.zeros(0, dtype=int), movement_mm=np.zeros(0),
                                              horizon=horizon)
    sweep = grouping.LouvainSweep(k_values=[], labels=np.zeros((0, 0, 0), dtype=int), P=np.zeros((0, 0)),
                                  runs=pd.DataFrame(columns=["k", "seed", "n_communities", "mean_silhouette",
                                                             "modularity"]),
                                  summary=pd.DataFrame(columns=["k"]))
    groups_found = pd.DataFrame(columns=["group", "states", "size", "min_pair_coassignment", "mean_pair_coassignment",
                                         "together_fraction", "n_k_held", "k_min_held", "k_max_held", "frame_share",
                                         "mean_within_similarity"])
    members = pd.DataFrame(columns=["state", "group", "leaf_position", "mean_coassignment_with_group",
                                    "strongest_partner", "strongest_partner_coassignment"])
    return similarity, sweep, groups_found, members


def _grouping(ctx: _Context) -> None:
    """Stage 3 (module docstring)."""
    out = report.current()
    settings = GROUPING_SETTINGS
    folder = ctx.folder / GROUPING
    inputs = _grouping_inputs(ctx)
    candidates = list(range(ctx.n))
    k_planned = [k for k in settings.k_values if k < len(candidates)]
    options = {"tau": settings.tau, "k_values": list(settings.k_values), "seeds": settings.seeds,
               "max_starts": settings.max_starts, "horizon": settings.horizon,
               "resolution": grouping.LOUVAIN_RESOLUTION, "start_seed": grouping.START_SEED,
               "alignment_sample": grouping.ALIGNMENT_SAMPLE, "alignment_seed": grouping.ALIGNMENT_SEED}
    record = _start(ctx, GROUPING, options, [ctx.scores, ctx.components])
    with out.progress(STAGES["grouping"], 1 + len(candidates) + len(k_planned), unit="steps") as bar:
        try:
            alignment = grouping.check_label_alignment(inputs)
        except grouping.LabelAlignmentError as error:
            raise ExpectedError(MISALIGNED.format(model=ctx.model, where=_offset_words(error.offset, error.lag_order)),
                                fix=MISALIGNED_FIX.format(record=ctx.model.with_suffix(".yaml"))) from None
        usage, bout_summary = grouping.summarize_syllable_usage(inputs, candidates)
        horizon = settings.horizon or max(1, int(round(bout_summary["median_bout_frames"])))
        states = grouping.usable_states(inputs, candidates, horizon)
        _warn_syllables(LEFT_OUT, sorted(set(candidates) - set(states)), ("is", "are"), nlags=inputs.nlags,
                        horizon=horizon)
        bar.advance()
        k_values = [k for k in settings.k_values if k < len(states)]
        if states:
            similarity = grouping.compute_direction_similarity(inputs, np.asarray(states, dtype=int), horizon,
                                                               settings.max_starts, advance=bar.advance)
            sweep = grouping.run_louvain_sweep(similarity.S, k_values, settings.seeds if k_values else 0,
                                               advance=bar.advance)
            if not k_values:
                sweep.P = np.eye(len(states))
            frames = usage.set_index("state").loc[states, "n_frames"].to_numpy()
            group_table, member_table = grouping.find_consensus_groups(np.asarray(states, dtype=int), sweep.P,
                                                                       sweep.labels, k_values, similarity.S, frames,
                                                                       settings.tau)
        else:
            similarity, sweep, group_table, member_table = _nothing_grouped(horizon)
        bar.advance(max(0, 1 + len(candidates) + len(k_planned) - (1 + len(states) + len(k_values))))
    record.note("horizon", horizon)
    record.note("k_values_run", k_values)
    record.note("grouped", states)
    record.note("left_out", sorted(set(candidates) - set(states)))
    record.note("groups", len(group_table))
    partial = folder.with_name(f".{folder.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    alignment.to_csv(partial / "alignment.csv", index=False)
    usage.to_csv(partial / "usage.csv", index=False)
    np.savez(partial / "similarity.npz", states=np.asarray(states, dtype=int), C_dir=similarity.C_dir,
             S=similarity.S, n_starts=similarity.n_starts, movement_mm=similarity.movement_mm, horizon=horizon)
    np.savez(partial / "sweep.npz", states=np.asarray(states, dtype=int), k_values=np.asarray(k_values, dtype=int),
             labels=sweep.labels, P=sweep.P)
    sweep.runs.to_csv(partial / "sweep_runs.csv", index=False)
    sweep.summary.to_csv(partial / "sweep_summary.csv", index=False)
    group_table.to_csv(partial / "groups.csv", index=False)
    member_table.to_csv(partial / "members.csv", index=False)
    files = sorted(path.name for path in partial.iterdir())
    stage_record(ctx.folder, GROUPING).unlink(missing_ok=True)
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(partial, folder)
    write_sidecar(folder, record.finish({"files": [f"{GROUPING}/{name}" for name in files]}))


# ------------------------------------------------------------------------------- stage 4: the explorer's measures


#: The Syllable explorer's files in ``explorer/`` (module docstring).
EXPLORER_FILES = {"instances": "instances.csv", "syllables": "syllables.csv", "maps": "maps.csv", "tags": "tags.yaml"}


def _explorer_frames(path: Path, fps: float) -> pd.DataFrame:
    """Each frame's measures of the recording whose extraction is ``path`` (``explorer_measures.frame_measures``):
    its times from its timestamps, else from its frame rate (``fps`` when it records none)."""
    from moseq2_common.timestamps import read_timestamps

    scalars, found, roi = _scalars(path)
    n = len(next(iter(scalars.values()), []))
    try:
        times, _ = read_timestamps(path, "seconds")
        times = np.asarray(times, dtype=float)[:n]
    except Exception:  # noqa: BLE001 -- an extraction without timestamps is timed by its frame rate
        times = np.array([])
    if len(times) != n:
        times = np.arange(n) / (found or fps)
    distance = _measures(scalars, found or fps, roi).get("distance_to_center_mm")
    return explorer_measures.frame_measures(scalars, times, distance)


def _explorer(ctx: _Context) -> None:
    """Stage 4 (module docstring)."""
    out = report.current()
    folder = ctx.folder / EXPLORER
    options = {"min_frames": explorer_measures.MIN_FRAMES, "map": list(explorer_measures.MAP_COLUMNS),
               "perplexities": list(explorer_measures.PERPLEXITIES), "seed": explorer_measures.SEED,
               "tag_share": explorer_measures.TAG_SHARE, "turn_least_deg_s": explorer_measures.TURN_LEAST_DEG_S,
               "turn_interval": explorer_measures.TURN_INTERVAL}
    record = _start(ctx, EXPLORER, options, [ctx.scores, *ctx.extractions.values()])
    indexes = _scores_index(ctx.scores, [ctx.uuids[key] for key in ctx.keys])
    recordings = []
    with out.progress(STAGES["explorer"], len(ctx.keys), unit="recordings") as bar:
        for key in ctx.keys:
            checkpoint()
            uuid = ctx.uuids[key]
            labels = np.asarray(ctx.labels[uuid])
            index = indexes[uuid][:len(labels)]
            labels = labels[:len(index)]
            frames = _explorer_frames(ctx.extractions[key], ctx.fps)
            kept = np.isfinite(index) & (index < len(frames))
            recordings.append((key, labels[kept], frames.iloc[index[kept].astype(int)]))
            bar.advance()
    found = explorer_measures.instances(recordings)
    found = found[found["syllable"] < ctx.n].reset_index(drop=True)
    table = explorer_measures.syllable_table(found, range(ctx.n))
    drawn = explorer_measures.maps(table)
    tags = explorer_measures.found_tags(table, found)
    record.note("instances", len(found))
    partial = folder.with_name(f".{folder.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    found.to_csv(partial / EXPLORER_FILES["instances"], index=False)
    table.reset_index().to_csv(partial / EXPLORER_FILES["syllables"], index=False)
    pd.DataFrame([{"perplexity": item["perplexity"], "syllable": int(s), "x": x, "y": y}
                  for item in drawn for s, (x, y) in zip(table.index, item["xy"])],
                 columns=["perplexity", "syllable", "x", "y"]).to_csv(partial / EXPLORER_FILES["maps"], index=False)
    write_yaml({int(s): list(own) for s, own in tags.items()}, str(partial / EXPLORER_FILES["tags"]))
    stage_record(ctx.folder, EXPLORER).unlink(missing_ok=True)
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(partial, folder)
    write_sidecar(folder, record.finish({"files": [f"{EXPLORER}/{name}" for name in EXPLORER_FILES.values()]}))


# ------------------------------------------------------------------------------- compute


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60} min"
    if seconds >= 60:
        return f"{seconds // 60} min {seconds % 60} s"
    return f"{seconds} s"


_RUN: dict[str, Callable[[_Context], None]] = {"statistics": _statistics, "crowd_movies": _crowd_movies,
                                               "grouping": _grouping, "explorer": _explorer}


def compute(project: Project, *, reporter: Reporter | None = None) -> SyllableResults:
    """The syllables' results of ``project``'s current model (module docstring): every stage not up to date, in
    order. Fit model's run calls it once the model is saved, holding Fit model's lock; a stop asked for between
    recordings, movies or syllables (``checkpoint``) ends it, keeping what is done."""
    with reporting(reporter):
        started = time.monotonic()
        out = report.current()
        ctx = _context(project)
        ctx.folder.mkdir(parents=True, exist_ok=True)
        written, skipped = [], []
        for stage, run in _RUN.items():
            checkpoint()
            walk = Walk(project)
            if walk.output(stage_output(ctx.folder, ctx.model, stage, walk), "fit-model").state == "current":
                out.status(SKIPPED.format(title=TITLES[stage]))
                skipped.append(stage)
                continue
            run(ctx)
            out.status(WROTE.format(title=TITLES[stage]))
            written.append(stage)
        found = groups(project)
        count = len(found["groups"]) if found else 0
        words = (f"{count} group{'' if count == 1 else 's'} of similar syllables" if count
                 else "no syllables similar enough to group")
        seconds = time.monotonic() - started
        out.status(CLOSING.format(n=ctx.n, duration=_duration(seconds), groups=words, folder=ctx.folder))
        return SyllableResults(folder=ctx.folder, syllables=ctx.n, groups=count, written=written, skipped=skipped,
                               seconds=seconds)


# ------------------------------------------------------------------------------- reading them


def _read(project: Project, stage: str) -> Path | None:
    """The syllables folder when ``stage``'s record names the project's model as it is now; None otherwise."""
    from moseq2_viz.project import model_file

    model = model_file(project)
    if model is None:
        return None
    folder = results_folder(project)
    return folder if _current(stage_record(folder, stage), model, project) is not None else None


def _table(project: Project, stage: str, name: str) -> pd.DataFrame | None:
    folder = _read(project, stage)
    if folder is None or not (folder / name).is_file():
        return None
    return pd.read_csv(folder / name)


def statistics(project: Project) -> pd.DataFrame | None:
    """``statistics.csv`` (module docstring): one row per recording and syllable, for the project's current model;
    None when it hasn't been computed for that model."""
    return _table(project, "statistics", STATISTICS)


def summary(project: Project) -> pd.DataFrame | None:
    """``summary.csv``: one row per syllable over every recording; None when not computed for the current model."""
    return _table(project, "statistics", SUMMARY)


def bouts(project: Project) -> pd.DataFrame | None:
    """``bouts.csv``: every bout of every syllable; None when not computed for the current model."""
    return _table(project, "statistics", BOUTS)


def transitions(project: Project) -> dict | None:
    """The transitions among the syllables every view shows, for the current model: ``syllables`` (0 to n - 1),
    ``counts`` (n x n, ``counts[a, b]`` the times b followed a over every recording), ``community`` (each
    syllable's Louvain community) and ``order`` (the syllables, each community's together, communities in order);
    None when not computed for that model."""
    counts = _table(project, "statistics", TRANSITION_COUNTS)
    order = _table(project, "statistics", TRANSITION_ORDER)
    if counts is None or order is None:
        return None
    order = order.sort_values("syllable")
    return {"syllables": order["syllable"].astype(int).tolist(),
            "counts": counts.drop(columns="from").to_numpy(dtype=np.int64),
            "community": order["community"].astype(int).to_numpy(),
            "order": order.sort_values("position")["syllable"].astype(int).to_numpy()}


def crowd_movie(project: Project, syllable: int) -> Path | None:
    """The crowd movie of ``syllable`` (in the model's numbering) for the current model; None when it has none, or
    the movies are another model's."""
    folder = _read(project, CROWD_MOVIES)
    if folder is None:
        return None
    path = folder / CROWD_MOVIES / _movie_name(syllable)
    return path if path.is_file() else None


def groups(project: Project) -> dict | None:
    """The groups of similar syllables for the current model: ``tau``, the cut they were found at; ``groups`` and
    ``members`` (``groups.csv`` and ``members.csv``); ``states``, the syllables grouped, in the row order of
    ``similarity`` (S, symmetric) and ``coassignment`` (P, the share of Louvain runs each pair shared a community
    in); ``tree``, the complete-linkage tree of 1 - P that the groups cut (scipy's linkage matrix, rows of
    ``states``); ``k_values``, ``horizon``, ``sweep_summary``; ``left_out``, the syllables with no bout the
    rollouts could start from, in no group; None when not computed for that model."""
    folder = _read(project, GROUPING)
    if folder is None:
        return None
    record = read_yaml(str(stage_record(folder, GROUPING))) or {}
    where = folder / GROUPING
    try:
        sweep = np.load(where / "sweep.npz")
        similarity = np.load(where / "similarity.npz")
        return {"tau": float((record.get("options") or {}).get("tau", GROUPING_SETTINGS.tau)),
                "groups": pd.read_csv(where / "groups.csv"), "members": pd.read_csv(where / "members.csv"),
                "states": sweep["states"].astype(int), "similarity": similarity["S"], "coassignment": sweep["P"],
                "tree": grouping.linkage_tree(sweep["P"]), "k_values": sweep["k_values"].astype(int).tolist(),
                "horizon": int(similarity["horizon"]), "sweep_summary": pd.read_csv(where / "sweep_summary.csv"),
                "left_out": [int(s) for s in (record.get("notes") or {}).get("left_out") or []]}
    except (OSError, KeyError, ValueError, pd.errors.EmptyDataError):
        return None


def regroup(project: Project, tau: float) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """The groups of similar syllables cut at ``tau`` instead (``groups.csv``'s and ``members.csv``'s columns), from
    the co-assignment the run saved; nothing is computed again or written. None when there are no groups for the
    current model."""
    found = groups(project)
    if found is None:
        return None
    where = results_folder(project) / GROUPING
    sweep = np.load(where / "sweep.npz")
    usage = pd.read_csv(where / "usage.csv").set_index("state")
    states = found["states"]
    frames = usage.loc[[int(s) for s in states], "n_frames"].to_numpy() if len(states) else np.array([])
    return grouping.find_consensus_groups(states, sweep["P"], sweep["labels"], sweep["k_values"].tolist(),
                                          found["similarity"], frames, float(tau))


@dataclass(frozen=True)
class Explored:
    """The Syllable explorer's measures for the current model (``explorer``)."""

    #: One row per syllable shown, indexed by its number (``explorer_measures.syllable_table``).
    syllables: pd.DataFrame
    #: One row per instance (``explorer_measures.instances``).
    instances: pd.DataFrame
    #: The map at each perplexity: ``{"perplexity", "xy"}``, ``xy`` one ``[x, y]`` per syllable in ``syllables``'s
    #: order (``explorer_measures.maps``).
    maps: list
    #: The tags drawn from the measures, by syllable.
    tags: dict


def explorer(project: Project) -> Explored | None:
    """The Syllable explorer's measures (stage 4) for the current model; None when not computed for that model."""
    folder = _read(project, EXPLORER)
    if folder is None:
        return None
    where = folder / EXPLORER
    try:
        table = pd.read_csv(where / EXPLORER_FILES["syllables"]).set_index("syllable")
        found = pd.read_csv(where / EXPLORER_FILES["instances"])
        placed = pd.read_csv(where / EXPLORER_FILES["maps"])
        tags = read_yaml(str(where / EXPLORER_FILES["tags"])) or {}
    except (OSError, KeyError, ValueError, pd.errors.EmptyDataError):
        return None
    drawn = []
    for perplexity, rows in placed.groupby("perplexity", sort=True):
        at = rows.set_index("syllable").reindex(table.index)
        drawn.append({"perplexity": float(perplexity), "xy": at[["x", "y"]].to_numpy(float).tolist()})
    return Explored(syllables=table, instances=found, maps=drawn,
                    tags={int(s): [str(t) for t in (own or [])] for s, own in tags.items()})
