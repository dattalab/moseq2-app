"""The Syllable explorer, the step after Fit model: the project layer.

Fit model's run computes the syllables' results once the model is saved
(``moseq2_viz.syllable_results``), the explorer's measures among them: every
instance of every syllable shown (the n that make up 99% of the times syllables
occur), each syllable's measures over its instances, the map of the syllables at
each perplexity, and the tags drawn from the measures
(``moseq2_viz.explorer_measures``). The explorer has no names and no strict
groupings: it shows the map, lets the person compare a group of syllables
against another and plays their crowd movies, and keeps free tags per syllable.

``page(project)`` is what the explorer draws, all of it small: per syllable its
place on each map and how many instances it has; per row of the chart (``ROWS``)
its range, the median of every syllable's value, each syllable's value and
percentile, and each syllable's instances as a histogram on the row's axis; for
the heading, each syllable's mean direction, how strongly it holds one, and a
histogram of its instances' headings.

The tags are the project's, kept per model: ``TAGS_FILE`` in the model's
analysis folder (``models/model/syllable_tags.yaml`` for ``models/model.p``),
keyed by syllable number in the model's numbering, each a list of tags, with its
record beside it naming the model. Until the person changes one, the tags are
those drawn from the measures; ``save_syllable_tags`` saves every syllable's tags
on each change. ``syllable_tags`` is what every later step reads: the saved tags
when they were saved for the model as it is now, else those drawn from its
measures. Tags saved for an earlier fit, or another model, are reported
(``SyllableTags.earlier``) and never shown as this model's; the next change
replaces them.

A model whose results are missing or unfinished (a run stopped after the model
was saved) has ``missing_results``, the stages not up to date for the model as
it is now. ``compute_results`` computes them as Fit model's run does, holding
Fit model's lock and this step's, so neither runs meanwhile, and writes the
exports. Fit model's run itself goes on to ``after_fit`` once the model is saved:
the results, then the exports.

The exports (``write_exports``: ``exports/syllable-explorer/``, written by
``moseq2_common.exports.write_exports``) are ``EXPORT_TABLES``:

- ``syllables.csv``: one row per syllable, its number and tags (joined by
  commas), then its measures over its instances as the explorer shows them, every
  statistic ``summary.csv`` holds for it over every recording, and its crowd
  movie's path in the project;
- ``syllables_by_recording.csv``, the statistics per recording and syllable,
  with the tags;
- ``bouts.csv``, every bout of every syllable shown, with its tags;
- ``instances.csv``, every instance the explorer's measures are made from.

``syllable_explorer(project, tags_file=...)`` is the command line's run
(``moseq2 syllable-explorer``): it computes missing results, saves the tags an
edited copy of ``syllables.csv`` gives (``read_tags_file``: its ``syllable`` and
``tags`` columns; an empty cell clears that syllable's tags, and syllables the
file leaves out keep theirs), and writes the exports.

``DECLARED_STEPS`` declares the step to the judgement of whether each step's
output is up to date (``moseq2_common.up_to_date``): it runs on Fit model, and
its output is the tags file, compared against the model its record names, so
tags saved before Fit model ran again are out of date. Its status line says how
many syllables have tags.
"""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from moseq2_common.errors import ExpectedError, in_sentence
from moseq2_common.project import Project
from moseq2_common.up_to_date import Input, Judged, Output, Step, Walk

__all__ = ["DECLARED_STEPS", "EXPORT_TABLES", "MOST", "ROWS", "STEP", "TAGS_FILE", "ExplorerRun", "SyllableTags",
           "after_fit", "compute_results", "missing_results", "page", "read_tags_file", "save_syllable_tags",
           "spreadsheet_file", "syllable_explorer", "syllable_tags", "tags_file", "write_exports"]

#: The step, as ``moseq2_common.up_to_date.STEPS`` keys it.
STEP = "syllable-explorer"
#: The tags' file in the model's analysis folder (module docstring).
TAGS_FILE = "syllable_tags.yaml"
#: The tables the step exports, in ``exports/syllable-explorer/`` (module docstring).
EXPORT_TABLES = ("syllables", "syllables_by_recording", "bouts", "instances")
#: How tags are joined in the exports and in the views that show them.
TAG_JOIN = ", "

#: The most syllables in each of the two groups the explorer compares.
MOST = 5
#: The chart's histograms: how many bins a row's axis has, and how many the heading's circle has.
GRID = 72
ROSE_BINS = 24

#: The chart's rows: key, label, unit, the syllable column its value comes from, the instance column its histogram
#: draws, and whether its color scale on the map is centered on 0.
ROWS = (
    ("speed", "Speed", "mm/s", "speed", "speed", False),
    ("height", "Height", "mm", "height", "height", False),
    ("length", "Length", "mm", "length", "length", False),
    ("width", "Width", "mm", "width", "width", False),
    ("area", "Area", "mm²", "area", "area", False),
    ("angular_velocity", "Turning (clockwise +)", "°/s", "angular_velocity", "angular_velocity", True),
    ("distance_to_center", "Distance from the arena's center", "mm", "distance_to_center", "distance_to_center",
     False),
    ("speed_slope", "Speeding up (+) or slowing down (−)", "mm/s²", "speed_slope", "speed_slope", True),
    ("height_slope", "Rising (+) or lowering (−)", "mm/s", "height_slope", "height_slope", True),
    ("length_slope", "Lengthening (+) or shortening (−)", "mm/s", "length_slope", "length_slope", True),
    ("width_slope", "Widening (+) or narrowing (−)", "mm/s", "width_slope", "width_slope", True),
    ("area_slope", "Area growing (+) or shrinking (−)", "mm²/s", "area_slope", "area_slope", True),
    ("duration", "Duration, median", "s", "duration", "duration", False),
    ("duration_p95", "Duration, 95th percentile", "s", "duration_p95", "duration", False),
)
#: The heading's row.
HEADING = ("heading", "Heading in the camera image", "°")

#: The step's status line (Claude's drafts, for John).
TAGGED = "{k} of the {n} syllables tagged."
FOUND = "{k} of the {n} syllables have tags drawn from the data; none changed yet."
NONE_TAGGED = "No syllables tagged yet."

#: What saving tags stops with without a model (W47's form, Claude's drafts).
NO_MODEL = "This project has no fitted model yet, so there are no syllables to tag."
NO_MODEL_FIX = "run Fit model first (`moseq2 fit-model`, or the notebook's Fit model step)."

#: What reading an edited spreadsheet stops with (Claude's drafts, for John). ``{path}`` is the file given.
AGAIN = "then run `moseq2 syllable-explorer --tags {path}` again."
TAGS_MISSING = "The tags file {path} doesn't exist."
TAGS_MISSING_FIX = ("check the path. `moseq2 syllable-explorer` writes the spreadsheet to {spreadsheet}; give it an "
                    "edited copy of that file.")
TAGS_UNREADABLE = "The tags file {path} can't be read as a CSV file: {error}."
TAGS_UNREADABLE_FIX = "save it from your spreadsheet program as CSV (comma-separated values), " + AGAIN
TAGS_COLUMNS = ("The tags file {path} has no {columns}, so it can't be told which tags belong to which "
                "syllable.")
TAGS_COLUMNS_FIX = ("keep the `syllable` and `tags` columns of the spreadsheet `moseq2 syllable-explorer` writes "
                    "(other columns are ignored), " + AGAIN)
TAGS_NOT_NUMBERS = "In the tags file {path}, the syllable column holds {which} where a syllable's number belongs."
TAGS_NOT_NUMBERS_FIX = "write each row's syllable as its number, as the spreadsheet has it (0, 1, 2 and on), " + AGAIN
TAGS_TWICE = "The tags file {path} gives {which} more than one row of tags."
TAGS_TWICE_FIX = "keep one row for each syllable, " + AGAIN
TAGS_UNKNOWN = ("The tags file {path} tags {which}, and the syllables to tag are numbered 0 to {last}, the {n} "
                "that make up 99% of the times syllables occur.")
TAGS_UNKNOWN_FIX = "remove those rows, or check that the file is the spreadsheet written for this model, " + AGAIN
NO_RESULTS = ("The syllables of the model in {model} have no measures for the Syllable explorer yet, so there is "
              "nothing to tag them beside.")
NO_RESULTS_FIX = "run `moseq2 syllable-explorer` again, which computes them first."


# ------------------------------------------------------------------------------- the results it shows


def _model(project: Project) -> Path | None:
    from moseq2_viz.project import model_file

    return model_file(project)


def missing_results(project: Project) -> list[str]:
    """The stages of the syllables' results (``moseq2_viz.syllable_files.STAGES`` keys) not up to date for the
    project's model as it is now, in order; every stage without a model."""
    from moseq2_viz.syllable_files import STAGES, results_folder, stage_output

    model = _model(project)
    if model is None:
        return list(STAGES)
    folder = results_folder(project)
    walk = Walk(project)
    return [stage for stage in STAGES
            if walk.output(stage_output(folder, model, stage, walk), "fit-model").state != "current"]


def compute_results(project: Project, *, reporter=None, exports: bool = True):
    """Compute the syllables' results not up to date for the project's model (``syllable_results.compute``),
    holding Fit model's lock and this step's (``moseq2_common.project.step_lock``: ``StepRunning`` while either
    runs), then, with ``exports``, write the exports (``write_exports``). What ``compute`` returns."""
    from moseq2_common.project import step_lock
    from moseq2_common.report import reporting
    from moseq2_viz import syllable_results

    with reporting(reporter), step_lock(project, "fit-model"), step_lock(project, STEP):
        done = syllable_results.compute(project)
        if exports:
            write_exports(project)
    return done


def after_fit(project: Project) -> None:
    """What Fit model's run does once the model is saved (the ``after`` the app hands it): the syllables' results
    (``syllable_results.compute``), then this step's exports."""
    from moseq2_viz import syllable_results

    syllable_results.compute(project)
    write_exports(project)


def _smooth(counts: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    k = np.arange(-4, 5)
    kernel = np.exp(-0.5 * (k / sigma) ** 2)
    return np.convolve(counts, kernel / kernel.sum(), mode="same")


def _percentiles(values: np.ndarray) -> np.ndarray:
    """Each value's percentile among ``values`` (0 to 1, ties sharing theirs); 0.5 for a missing one."""
    from scipy.stats import rankdata

    ok = np.isfinite(values)
    out = np.full(len(values), 0.5)
    if ok.any():
        out[ok] = (rankdata(values[ok]) - 0.5) / ok.sum()
    return out


def _range(every: np.ndarray, values: np.ndarray, centered: bool) -> tuple[float, float]:
    """A row's axis: the middle 95% of every instance's values, made symmetric about 0 when ``centered``, widened
    to take in every syllable's value."""
    lo, hi = np.percentile(every, [2.5, 97.5]) if every.size else (0.0, 1.0)
    if centered:
        edge = max(abs(lo), abs(hi))
        lo, hi = -edge, edge
    if np.isfinite(values).any():
        lo, hi = min(lo, np.nanmin(values)), max(hi, np.nanmax(values))
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def _number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def page(project: Project) -> dict:
    """What the explorer draws for the project's model (module docstring): ``syllables`` (``{"id", "instances"}``
    each), ``rows``, ``maps`` (``{"perplexity", "xy"}`` each), ``map_start`` (the map the slider starts at),
    ``most`` and ``found_tags``; empty when the explorer's measures aren't computed for the model as it is now."""
    from moseq2_viz import explorer_measures, syllable_results

    found = syllable_results.explorer(project)
    if found is None or found.syllables.empty:
        return {}
    table, inst = found.syllables, found.instances
    ids = [int(s) for s in table.index]
    rows = []
    for key, label, unit, column, inst_column, centered in ROWS:
        values = table[column].to_numpy(float)
        every = inst[inst_column].to_numpy(float)
        every = every[np.isfinite(every)]
        log = key.startswith("duration")
        if log:  # durations are right-skewed: their histograms are drawn on a log axis
            every = np.log10(every[every > 0])
            values = np.log10(np.where(values > 0, values, np.nan))
        lo, hi = _range(every, values, centered)
        edges = np.linspace(lo, hi, GRID + 1)
        violins = {}
        for s in ids:
            v = inst.loc[inst["syllable"] == s, inst_column].to_numpy(float)
            if log:
                v = np.log10(v[v > 0])
            counts, _ = np.histogram(v[np.isfinite(v)], bins=edges)
            d = _smooth(counts.astype(float))
            violins[str(s)] = [round(float(x), 3) for x in d / d.max()] if d.max() > 0 else [0.0] * GRID
        median = np.nanmedian(values) if np.isfinite(values).any() else np.nan
        rows.append({"key": key, "label": label, "unit": unit, "kind": "line", "lo": lo, "hi": hi,
                     "centered": centered, "log": log, "median": _number(median),
                     "values": {str(s): _number(v) for s, v in zip(ids, values)},
                     "pct": {str(s): float(p) for s, p in zip(ids, _percentiles(values))}, "violins": violins})
    # The heading: each syllable's mean direction, its distance from every instance's mean direction, and a
    # histogram of its instances' headings. Degrees as the camera image shows them: 0 points right, 90 points down.
    direction = np.degrees(np.arctan2(table["heading_sin"], table["heading_cos"])).to_numpy(float)
    overall = float(np.degrees(np.arctan2(inst["heading_sin"].mean(), inst["heading_cos"].mean())))
    off = np.abs((direction - overall + 180) % 360 - 180)
    headings = np.degrees(np.arctan2(inst["heading_sin"], inst["heading_cos"])).to_numpy(float) % 360
    roses = {}
    for s in ids:
        h = headings[(inst["syllable"] == s).to_numpy()]
        counts, _ = np.histogram(h[np.isfinite(h)], bins=ROSE_BINS, range=(0, 360))
        roses[str(s)] = [round(float(x), 3) for x in counts / max(counts.max(), 1)]
    key, label, unit = HEADING
    rows.append({"key": key, "label": label, "unit": unit, "kind": "angle", "median": overall,
                 "values": {str(s): _number(v) for s, v in zip(ids, direction)},
                 "pct": {str(s): float(p) for s, p in zip(ids, _percentiles(off))},
                 "strength": {str(s): _number(float(np.hypot(c, si))) for s, c, si in
                              zip(ids, table["heading_cos"], table["heading_sin"])},
                 "roses": roses})
    maps = [{"perplexity": item["perplexity"], "xy": [[round(float(u), 3), round(float(v), 3)] for u, v in item["xy"]]}
            for item in found.maps]
    if not maps:  # fewer syllables than a map needs: in a row
        maps = [{"perplexity": 0, "xy": [[float(i), 0.0] for i in range(len(ids))]}]
    perplexities = [item["perplexity"] for item in maps]
    start = explorer_measures.START_PERPLEXITY
    return {"syllables": [{"id": s, "instances": int(table.loc[s, "instances"])} for s in ids],
            "rows": rows, "most": MOST, "maps": maps,
            "map_start": perplexities.index(start) if start in perplexities else 0,
            "found_tags": {str(s): list(found.tags.get(s, [])) for s in ids}}


# ------------------------------------------------------------------------------- the tags


@dataclass(frozen=True)
class SyllableTags:
    """The tags of the project's model's syllables (``syllable_tags``)."""

    #: Each syllable's tags, by its number in the model's numbering: saved for the model as it is now, else drawn
    #: from its measures.
    tags: dict[int, list[str]] = field(default_factory=dict)
    #: Where they are saved (``tags_file``).
    file: Path | None = None
    #: Whether they are the saved ones (False while they are those drawn from the measures).
    saved: bool = False
    #: The file they come from: the tags file when saved, the measures' found tags otherwise; None when there are
    #: none.
    source: Path | None = None
    #: Tags saved for an earlier fit, or another model: ``{"count", "fitted"}``, how many syllables they tag and
    #: when that model was fitted (ISO, None when its record says no time); None when there are none.
    earlier: dict | None = None


def tags_file(project: Project) -> Path:
    """Where the tags of the project's model's syllables are saved: ``TAGS_FILE`` in its analysis folder
    (``moseq2_viz.project.analysis_folder``)."""
    from moseq2_viz.project import analysis_folder

    return analysis_folder(project) / TAGS_FILE


def _read_tags(path: Path) -> dict[int, list[str]]:
    """The tags in ``path``, by syllable; none when it can't be read."""
    from moseq2_common.yaml import read_yaml

    try:
        saved = read_yaml(str(path)) or {}
    except Exception:  # noqa: BLE001 -- a tags file that can't be read tags nothing
        return {}
    out: dict[int, list[str]] = {}
    for key, value in saved.items() if isinstance(saved, Mapping) else ():
        try:
            syllable = int(key)
        except (TypeError, ValueError):
            continue
        items = value if isinstance(value, (list, tuple)) else [value] if value else []
        out[syllable] = [str(item).strip() for item in items if str(item).strip()]
    return out


def _tags_output(project: Project, model: Path, path: Path) -> Output:
    return Output(path, "the syllable tags", "the syllable tags were saved", plural=True,
                  inputs=[Input(model, "fit-model", "Fit model ran again", gone="the model is gone")])


def syllable_tags(project: Project) -> SyllableTags:
    """The tags of the project's model's syllables as they are now (module docstring); none without a model."""
    from moseq2_common.up_to_date import walk_for
    from moseq2_viz import syllable_results
    from moseq2_viz.labels import labelled_in
    from moseq2_viz.syllable_files import EXPLORER, results_folder

    path = tags_file(project)
    model = _model(project)
    if model is None:
        return SyllableTags(file=path)
    earlier = None
    if path.is_file():
        if walk_for(project).output(_tags_output(project, model, path), STEP).state == "current":
            return SyllableTags(tags=_read_tags(path), file=path, saved=True, source=path)
        entry = (labelled_in(path) or [{}])[0]
        ended = (entry.get("run") or {}).get("ended")
        count = sum(1 for tags in _read_tags(path).values() if tags)
        earlier = {"count": count, "fitted": str(ended) if ended else None} if count else None
    found = syllable_results.explorer(project)
    if found is None:
        return SyllableTags(file=path, earlier=earlier)
    source = results_folder(project) / EXPLORER / syllable_results.EXPLORER_FILES["tags"]
    return SyllableTags(tags={int(s): list(tags) for s, tags in found.tags.items()}, file=path, source=source,
                        earlier=earlier)


def save_syllable_tags(project: Project, tags: Mapping[int, Sequence[str]]) -> dict[int, list[str]]:
    """Save ``tags`` (syllable number to its tags, as typed; an empty list clears them) as the tags of the project's
    model's syllables, with every other syllable's as they are now (``syllable_tags``), and the record of saving
    them naming the model; every syllable's tags now. Nothing is written when no tag changes. Stops without a
    model."""
    from moseq2_common.records import atomic_output
    from moseq2_common.yaml import write_yaml
    from moseq2_viz.labels import SYLLABLE_LABELS_STEP, save_record

    model = _model(project)
    if model is None:
        raise ExpectedError(NO_MODEL, fix=NO_MODEL_FIX)
    found = syllable_tags(project)
    now = {s: list(own) for s, own in found.tags.items()}
    changed = not found.saved
    for syllable, typed in tags.items():
        cleaned = []
        for tag in typed or []:
            tag = str(tag).strip()
            if tag and tag not in cleaned:
                cleaned.append(tag)
        if now.get(int(syllable), []) != cleaned:
            now[int(syllable)] = cleaned
            changed = True
    if changed:
        path = found.file
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(path) as temporary:
            write_yaml({s: now[s] for s in sorted(now)}, str(temporary))
        save_record(path, SYLLABLE_LABELS_STEP, [model], project=project)
    return dict(sorted(now.items()))


# ------------------------------------------------------------------------------- the exports


def _joined(tags: Mapping[int, Sequence[str]], syllables) -> list[str]:
    return [TAG_JOIN.join(tags.get(int(s), [])) for s in syllables]


def _measure_columns() -> list[tuple[str, str]]:
    """The explorer's measures as the spreadsheet names them: (column of its table, column of the spreadsheet)."""
    from moseq2_viz import explorer_measures

    out = [(column, f"explorer_{column}") for key, _, _, column, _, _ in ROWS]
    out += [("heading_cos", "explorer_heading_cos"), ("heading_sin", "explorer_heading_sin"),
            ("instances", "explorer_instances")]
    shown = {column for column, _ in out}
    return out + [(key, f"explorer_{key}") for key, _, _, kind in explorer_measures.MEASURES
                  if kind in ("mean", "slope") and key not in shown]


def spreadsheet_tables(project: Project) -> dict:
    """The exports' tables (module docstring), by name; empty when the syllables have no statistics for the
    project's model."""
    import pandas as pd

    from moseq2_viz import syllable_results

    summary = syllable_results.summary(project)
    if summary is None:
        return {}
    tags = syllable_tags(project).tags
    shown = [int(s) for s in summary["syllable"]]
    sheet = summary.copy()
    sheet.insert(1, "tags", _joined(tags, shown))
    found = syllable_results.explorer(project)
    if found is not None:
        for column, name in _measure_columns():
            if column in found.syllables.columns:
                sheet[name] = found.syllables[column].reindex(shown).to_numpy()
    folder = Path(project.folder)
    movies = []
    for s in shown:
        movie = syllable_results.crowd_movie(project, s)
        movies.append(Path(os.path.relpath(movie, folder)).as_posix() if movie is not None else None)
    sheet["crowd_movie"] = movies
    tables = {"syllables": sheet}
    by_recording = syllable_results.statistics(project)
    if by_recording is not None:
        by_recording = by_recording.copy()
        by_recording.insert(list(by_recording.columns).index("syllable") + 1, "tags",
                            _joined(tags, by_recording["syllable"]))
        tables["syllables_by_recording"] = by_recording
    bouts = syllable_results.bouts(project)
    if bouts is not None:
        bouts = bouts[bouts["shown"].astype(str).str.lower().isin(("true", "1"))].drop(columns="shown").copy()
        bouts.insert(list(bouts.columns).index("syllable") + 1, "tags", _joined(tags, bouts["syllable"]))
        tables["bouts"] = bouts
    if found is not None:
        tables["instances"] = pd.DataFrame(found.instances)
    return tables


def write_exports(project: Project, *, reporter=None) -> list[Path]:
    """Write the exports (module docstring) to ``exports/syllable-explorer/``; the files written, none when the
    syllables have no statistics for the project's model (the exports there are left as they are)."""
    from moseq2_common.exports import write_exports as write

    tables = spreadsheet_tables(project)
    if not tables:
        return []
    return write(project, STEP, tables, reporter=reporter)


def spreadsheet_file(project: Project) -> Path:
    """Where the spreadsheet (``syllables.csv``) is written."""
    from moseq2_common.exports import export_folder

    return export_folder(project, STEP) / "syllables.csv"


# ------------------------------------------------------------------------------- tags from an edited spreadsheet


def _which(items: Sequence) -> str:
    """Syllables in a sentence: "syllable 4", "syllables 4 and 9", "the 5 syllables listed below"."""
    items = [str(item) for item in items]
    if len(items) == 1:
        return f"syllable {items[0]}"
    if len(items) == 2:
        return f"syllables {items[0]} and {items[1]}"
    return in_sentence(items, below="the {n} syllables listed below")


def _values(items: Sequence) -> str:
    return in_sentence([f'"{item}"' for item in items], below="the {n} values listed below")


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")  # a spreadsheet program's own encoding on Windows


def read_tags_file(path: str | os.PathLike, syllables: Sequence[int] | None = None) -> dict[int, list[str]]:
    """The tags an edited copy of the spreadsheet at ``path`` gives, by syllable: its ``syllable`` and ``tags``
    columns (other columns are ignored, rows with no syllable skipped), each cell's tags split at its commas, an
    empty cell clearing that syllable's. With ``syllables``, the syllables there are to tag: a row tagging another
    stops. Stops, saying what to change, when the file is missing or unreadable, lacks either column, holds a
    syllable that is not a number, or gives a syllable two different rows of tags."""
    path = Path(path)
    if not path.is_file():
        raise ExpectedError(TAGS_MISSING.format(path=path),
                            fix=TAGS_MISSING_FIX.format(spreadsheet=Path("exports") / STEP / "syllables.csv"))
    try:
        text = _read_text(path)
        rows = list(csv.DictReader(io.StringIO(text)))
        header = next(csv.reader(io.StringIO(text)), [])
    except (OSError, csv.Error) as error:
        raise ExpectedError(TAGS_UNREADABLE.format(path=path, error=error),
                            fix=TAGS_UNREADABLE_FIX.format(path=path)) from None
    columns = {str(name).strip().lower(): name for name in header}
    lacking = [name for name in ("syllable", "tags") if name not in columns]
    if lacking:
        said = f"`{lacking[0]}` column" if len(lacking) == 1 else "`syllable` or `tags` column"
        raise ExpectedError(TAGS_COLUMNS.format(path=path, columns=said), fix=TAGS_COLUMNS_FIX.format(path=path))
    tags: dict[int, list[str]] = {}
    bad, twice = [], []
    for row in rows:
        number = str(row.get(columns["syllable"]) or "").strip()
        if not number:
            continue
        try:
            value = float(number)
            if value != int(value):
                raise ValueError(number)
            syllable = int(value)
        except (TypeError, ValueError, OverflowError):
            bad.append(number)
            continue
        own = []
        for tag in str(row.get(columns["tags"]) or "").split(","):
            if tag.strip() and tag.strip() not in own:
                own.append(tag.strip())
        if syllable in tags and tags[syllable] != own and syllable not in twice:
            twice.append(syllable)
        tags[syllable] = own
    if bad:
        raise ExpectedError(TAGS_NOT_NUMBERS.format(path=path, which=_values(bad)),
                            fix=TAGS_NOT_NUMBERS_FIX.format(path=path), items=[f'"{item}"' for item in bad])
    if twice:
        raise ExpectedError(TAGS_TWICE.format(path=path, which=_which(twice)), fix=TAGS_TWICE_FIX.format(path=path),
                            items=twice)
    if syllables is not None:
        check_syllables(path, tags, syllables)
    return tags


def check_syllables(path: Path, tags: Mapping[int, Sequence[str]], syllables: Sequence[int]) -> None:
    """Stop when ``tags`` (read from ``path``) tags a syllable not among ``syllables``, those there are to tag."""
    known = {int(s) for s in syllables}
    unknown = sorted(s for s in tags if s not in known)
    if unknown:
        raise ExpectedError(TAGS_UNKNOWN.format(path=path, which=_which(unknown), last=max(known, default=0),
                                                n=len(known)),
                            fix=TAGS_UNKNOWN_FIX.format(path=path), items=unknown)


# ------------------------------------------------------------------------------- the command line's run


@dataclass(frozen=True)
class ExplorerRun:
    """What ``syllable_explorer`` did."""

    #: What computing the missing results did (``syllable_results.SyllableResults``); None when none were missing.
    computed: object = None
    #: The tags file given, and how many syllables' tags it changed; None and 0 without one.
    tags_file: Path | None = None
    changed: int = 0
    #: The tags now (``SyllableTags``).
    tags: object = None
    #: The syllables there are to tag, in order.
    syllables: list[int] = field(default_factory=list)
    #: The files exported.
    exports: list[Path] = field(default_factory=list)


def syllable_explorer(project: Project, *, tags_file: str | os.PathLike | None = None,
                      reporter=None) -> ExplorerRun:
    """The command line's Syllable explorer (module docstring): compute the syllables' results missing for the
    project's model, save the tags ``tags_file`` gives, and write the exports. Stops without a model (W47's
    form)."""
    from moseq2_common.report import reporting
    from moseq2_viz import syllable_results

    with reporting(reporter):
        model = _model(project)
        if model is None:
            raise ExpectedError(NO_MODEL, fix=NO_MODEL_FIX)
        typed = read_tags_file(tags_file) if tags_file is not None else None
        computed = compute_results(project, exports=False) if missing_results(project) else None
        found = syllable_results.explorer(project)
        if found is None:
            raise ExpectedError(NO_RESULTS.format(model=model), fix=NO_RESULTS_FIX)
        syllables = [int(s) for s in found.syllables.index]
        changed = 0
        if typed is not None:
            check_syllables(Path(tags_file), typed, syllables)
            before = syllable_tags(project).tags
            after = save_syllable_tags(project, typed)
            changed = sum(1 for s in set(before) | set(after) if before.get(s, []) != after.get(s, []))
        exports = write_exports(project)
        return ExplorerRun(computed=computed, tags_file=Path(tags_file) if tags_file else None, changed=changed,
                           tags=syllable_tags(project), syllables=syllables, exports=exports)


# ------------------------------------------------------------------------------- the judgement


def _outputs(project: Project, walk: Walk) -> list[Output]:
    """The tags file, compared against the model its record names (module docstring); nothing without a model,
    so the step waits for Fit model."""
    model = _model(project)
    if model is None:
        return []
    return [_tags_output(project, model, tags_file(project))]


def _text(project: Project, judged: Judged) -> str | None:
    """The status line: how many syllables have tags, saved or drawn from the data, when the tags are up to date
    or none are saved; the judgement's own otherwise."""
    if judged.state not in ("none", "current"):
        return None
    found = syllable_tags(project)
    k = sum(1 for tags in found.tags.values() if tags)
    n = len(found.tags)
    if not n:
        return None if judged.state == "none" else NONE_TAGGED
    if found.saved:
        return TAGGED.format(k=k, n=n)
    return FOUND.format(k=k, n=n)


#: The Syllable explorer as the judgement of whether each step's output is up to date reads it.
DECLARED_STEPS = (Step(STEP, ("fit-model",), _outputs, text=_text),)
