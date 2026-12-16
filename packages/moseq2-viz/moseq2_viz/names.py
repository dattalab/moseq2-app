"""Name syllables, the step after Fit model: the project layer.

Fit model's run computes the syllables' results once the model is saved
(``moseq2_viz.syllable_results``): each syllable's statistics and crowd movie,
the groups of similar syllables, and each group's movie. Name syllables shows
them group by group, so the person can check that each syllable is one movement
and give it a name. Names are saved as typed through
``moseq2_viz.labels.save_syllable_names`` (``syll_info.yaml`` in the model's
analysis folder, keyed by syllable number in the model's numbering, with its
record naming the model), and every later step reads them through
``moseq2_viz.labels.syllable_names``.

``page(project, tau)`` is what the step shows: the syllables every view shows
(the n that make up 99% of the times syllables occur), each with its key numbers
(usage, median duration, speed and height) and whether it has a crowd movie, in
their groups, most central syllable first, then the syllables in no group;
with ``tau``, the groups the saved co-assignment gives at that cut instead
(``syllable_results.regroup``). Another cut is for exploring only: nothing is
saved, and the exports keep the groups at the fit's cut.

A model whose results are missing or unfinished (fitted before Fit model's run
computed them, or a run stopped after the model was saved) has
``missing_results``, the stages not up to date for the model as it is now.
``compute_results`` computes them as Fit model's run does, holding Fit model's
lock and this step's, so neither runs meanwhile, and writes the exports. Fit
model's run itself goes on to ``after_fit`` once the model is saved: the
results, then the exports.

The exports (``write_spreadsheet``: ``exports/name-syllables/``, written by
``moseq2_common.exports.write_exports``) are ``EXPORT_TABLES``:

- ``syllables.csv``, the spreadsheet: one row per syllable, its number, name and
  group (the group's number at the fit's cut; empty for a syllable in no group),
  then every statistic ``summary.csv`` holds for it over every recording (bouts,
  frames, share of bouts, which is its usage, and of frames, mean and median
  bout duration, every measure and scalar), and its crowd movie's path in the
  project;
- ``syllables_by_recording.csv``, the same statistics per recording and
  syllable, with the name and group;
- ``bouts.csv``, every bout of every syllable shown, with its name: what each
  median duration is the median of;
- ``groups.csv``, one row per group at the fit's cut (its number, its syllables
  most central first, size, share of frames and how strongly its syllables were
  grouped together), with the cut;
- ``grouped_together.csv``, for every pair of syllables grouped, the share of
  the grouping's tries that put them together, from which the groups at any
  cut follow; and ``similarity.csv``, how alike each pair's movements are.

``name_syllables(project, names_file=..., clear_old_names=...)`` is the command
line's run (``moseq2 name-syllables``): it computes missing results, clears names
given for an earlier fit when told to, saves the names an edited copy of
``syllables.csv`` gives (``read_names_file``: its ``syllable`` and ``name``
columns; an empty name clears that syllable's, and syllables the file leaves out
keep theirs), and writes the exports.

``DECLARED_STEPS`` declares the step to the judgement of whether each step's
output is up to date (``moseq2_common.up_to_date``): it runs on Fit model, and
its output is the names file, compared against the model its record names, so
names given before Fit model ran again are out of date. A names file with no
record (written by MoSeq2 1.5.0 or by hand) has nothing to compare and is up to
date. Its status line says how many syllables have names.
"""

from __future__ import annotations

import csv
import io
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from moseq2_common.errors import ExpectedError, in_sentence
from moseq2_common.project import Project
from moseq2_common.up_to_date import Input, Judged, Output, Step, Walk

__all__ = ["DECLARED_STEPS", "EXPORT_TABLES", "STEP", "NamingRun", "Page", "after_fit", "compute_results",
           "missing_results", "name_syllables", "page", "read_names_file", "spreadsheet_file", "spreadsheet_tables",
           "write_spreadsheet"]

#: The step, as ``moseq2_common.up_to_date.STEPS`` keys it.
STEP = "name-syllables"
#: The tables the step exports, in ``exports/name-syllables/`` (module docstring).
EXPORT_TABLES = ("syllables", "syllables_by_recording", "bouts", "groups", "grouped_together", "similarity")

#: What each syllable shows beside its name, as (key, column of ``summary.csv``).
KEY_NUMBERS = (("usage", "share_of_bouts"), ("median_s", "median_bout_s"), ("speed", "speed_mm_s"),
               ("height", "height_mm"))

#: The step's status line with names saved, and with none (Claude's drafts, for John).
NAMED = "{k} of the {n} syllables named."
NAMED_SOME = "{k} syllables named."
NAMED_ONE = "1 syllable named."
NONE_NAMED = "No syllables named yet."

#: What reading an edited spreadsheet stops with (Claude's drafts, for John). ``{path}`` is the file given.
AGAIN = "then run `moseq2 name-syllables --names {path}` again."
NAMES_MISSING = "The names file {path} doesn't exist."
NAMES_MISSING_FIX = ("check the path. `moseq2 name-syllables` writes the spreadsheet to {spreadsheet}; give it an "
                     "edited copy of that file.")
NAMES_UNREADABLE = "The names file {path} can't be read as a CSV file: {error}."
NAMES_UNREADABLE_FIX = "save it from your spreadsheet program as CSV (comma-separated values), " + AGAIN
NAMES_COLUMNS = ("The names file {path} has no {columns}, so it can't be told which name belongs to which "
                 "syllable.")
NAMES_COLUMNS_FIX = ("keep the `syllable` and `name` columns of the spreadsheet `moseq2 name-syllables` writes "
                     "(other columns are ignored), " + AGAIN)
NAMES_NOT_NUMBERS = "In the names file {path}, the syllable column holds {which} where a syllable's number belongs."
NAMES_NOT_NUMBERS_FIX = "write each row's syllable as its number, as the spreadsheet has it (0, 1, 2 and on), " + AGAIN
NAMES_TWICE = "The names file {path} gives {which} more than one name."
NAMES_TWICE_FIX = "keep one row for each syllable, " + AGAIN
NAMES_UNKNOWN = ("The names file {path} names {which}, and the syllables to name are numbered 0 to {last}, the {n} "
                 "that make up 99% of the times syllables occur.")
NAMES_UNKNOWN_FIX = ("remove those rows, or check that the file is the spreadsheet written for this model, " + AGAIN)
NO_RESULTS = ("The syllables of the model in {model} have no statistics yet, so there is nothing to name them "
              "beside.")
NO_RESULTS_FIX = "run `moseq2 name-syllables` again, which computes them first."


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
    runs), then, with ``exports``, write the exports (``write_spreadsheet``). What ``compute`` returns."""
    from moseq2_common.project import step_lock
    from moseq2_common.report import reporting
    from moseq2_viz import syllable_results

    with reporting(reporter), step_lock(project, "fit-model"), step_lock(project, STEP):
        done = syllable_results.compute(project)
        if exports:
            write_spreadsheet(project)
    return done


def after_fit(project: Project) -> None:
    """What Fit model's run does once the model is saved (the ``after`` the app hands it): the syllables' results
    (``syllable_results.compute``), then this step's exports, so the spreadsheet is there as soon as they are."""
    from moseq2_viz import syllable_results

    syllable_results.compute(project)
    write_spreadsheet(project)


@dataclass(frozen=True)
class Page:
    """What Name syllables shows (``page``)."""

    #: The syllables every view shows, in order: ``{"syllable", "usage", "median_s", "speed", "height", "movie"}``,
    #: usage the share of bouts (0 to 1), the median bout duration in seconds, the mean speed (mm/s) and height (mm)
    #: over its frames (None when the extraction has no such measure), and whether it has a crowd movie.
    syllables: list[dict] = field(default_factory=list)
    #: The groups: ``{"key", "number", "syllables", "share"}``, the key as the results name it (``G1``, or
    #: ``ungrouped`` for the syllables in no group, last), its number (None for the syllables in no group), its
    #: syllables, most central first, and its share of frames (None for the syllables in no group). Empty without
    #: groups.
    groups: list[dict] = field(default_factory=list)
    #: The cut the groups are at, and the cut the fit's run grouped at; None without groups.
    tau: float | None = None
    fitted_tau: float | None = None
    #: The syllables left out of the grouping (no bout the rollouts could start from).
    left_out: list[int] = field(default_factory=list)
    #: The session keys of the included recordings whose labels Apply model added to the model after it was
    #: fitted: the results leave them out.
    added: list[str] = field(default_factory=list)
    #: The stages of the results not up to date (``missing_results``).
    missing: list[str] = field(default_factory=list)


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None  # NaN is no number


def _group_number(key: str) -> int | None:
    found = re.fullmatch(r"G(\d+)", str(key))
    return int(found.group(1)) if found else None


def _groups(project: Project, found: Mapping, tau: float | None) -> tuple[list[dict], float]:
    """The groups at ``tau`` (the fit's cut when None) as ``Page.groups`` holds them, and the cut."""
    from moseq2_viz import syllable_results

    table, members = found["groups"], found["members"]
    cut = float(found["tau"])
    if tau is not None and abs(float(tau) - cut) > 1e-9:
        cut = float(tau)
        table, members = syllable_results.regroup(project, cut)
    shares = ({str(row.group): _number(row.frame_share) for row in table.itertuples()}
              if "frame_share" in table.columns else {})
    return [{"key": key, "number": _group_number(key), "syllables": [int(s) for s in syllables],
             "share": shares.get(key)}
            for key, syllables in syllable_results._page_groups(members, table, found["left_out"])], cut


def _added(project: Project, model: Path) -> list[str]:
    """The session keys of the included recordings whose labels Apply model added to ``model`` after the fit."""
    from moseq2_viz.project import _index
    from moseq2_viz.syllable_results import _added_uuids

    uuids = _added_uuids(model)
    if not uuids:
        return []
    try:
        files = _index(project, quiet=True)["files"]
    except Exception:  # noqa: BLE001 -- a project that can't be read names no recording
        return []
    return [str(entry["key"]) for entry in files if str(entry["uuid"]) in uuids]


def page(project: Project, tau: float | None = None) -> Page:
    """What Name syllables shows for the project's model (module docstring); empty without a model."""
    from moseq2_viz import syllable_results

    model = _model(project)
    if model is None:
        return Page(missing=missing_results(project))
    summary = syllable_results.summary(project)
    syllables = []
    if summary is not None:
        movies = syllable_results._read(project, "crowd_movies") is not None
        for row in summary.to_dict("records"):
            s = int(row["syllable"])
            shown = {key: _number(row.get(column)) for key, column in KEY_NUMBERS}
            syllables.append({"syllable": s, **shown,
                              "movie": movies and syllable_results.crowd_movie(project, s) is not None})
    found = syllable_results.groups(project)
    groups, cut = _groups(project, found, tau) if found is not None and syllables else ([], None)
    return Page(syllables=syllables, groups=groups, tau=cut, fitted_tau=float(found["tau"]) if found else None,
                left_out=list(found["left_out"]) if found else [], added=_added(project, model),
                missing=missing_results(project))


# ------------------------------------------------------------------------------- the exports


def _with_names(table, names: Mapping[int, str], groups: Mapping[int, int | None]):
    """``table`` (a DataFrame with a ``syllable`` column) with ``name`` and ``group`` after ``syllable``, the group
    a whole number, empty for a syllable in no group."""
    import pandas as pd

    table = table.copy()
    at = list(table.columns).index("syllable") + 1
    table.insert(at, "name", [names.get(int(s), "") for s in table["syllable"]])
    table.insert(at + 1, "group", pd.array([groups.get(int(s)) for s in table["syllable"]], dtype="Int64"))
    return table


def _matrix(states: Sequence[int], values) -> list[dict]:
    return [{"syllable": int(a), **{str(int(b)): float(values[i][j]) for j, b in enumerate(states)}}
            for i, a in enumerate(states)]


def spreadsheet_tables(project: Project) -> dict:
    """The exports' tables (module docstring), by name; empty when the syllables have no statistics for the
    project's model."""
    import pandas as pd

    from moseq2_viz import labels, syllable_results

    summary = syllable_results.summary(project)
    if summary is None:
        return {}
    names = labels.syllable_names(project).names
    found = syllable_results.groups(project)
    shown = [int(s) for s in summary["syllable"]]
    groups: dict[int, int | None] = dict.fromkeys(shown)
    tables: dict = {}
    if found is not None:
        for group in _groups(project, found, None)[0]:
            for s in group["syllables"]:
                groups[s] = group["number"]
    sheet = _with_names(summary, names, groups)
    folder = Path(project.folder)
    movies = []
    for s in shown:
        movie = syllable_results.crowd_movie(project, s)
        movies.append(Path(os.path.relpath(movie, folder)).as_posix() if movie is not None else None)
    sheet["crowd_movie"] = movies
    tables["syllables"] = sheet
    by_recording = syllable_results.statistics(project)
    if by_recording is not None:
        tables["syllables_by_recording"] = _with_names(by_recording, names, groups)
    bouts = syllable_results.bouts(project)
    if bouts is not None:
        bouts = bouts[bouts["shown"].astype(str).str.lower().isin(("true", "1"))].drop(columns="shown")
        bouts = bouts.copy()
        bouts.insert(list(bouts.columns).index("syllable") + 1, "name",
                     [names.get(int(s), "") for s in bouts["syllable"]])
        tables["bouts"] = bouts
    if found is not None:
        table = found["groups"].copy()
        table.insert(0, "group", pd.array([_group_number(key) for key in table.pop("group")], dtype="Int64"))
        table = table.rename(columns={"states": "syllables"})
        table["cut"] = float(found["tau"])
        tables["groups"] = table
        states = [int(s) for s in found["states"]]
        tables["grouped_together"] = pd.DataFrame(_matrix(states, found["coassignment"]))
        tables["similarity"] = pd.DataFrame(_matrix(states, found["similarity"]))
    return tables


def write_spreadsheet(project: Project, *, reporter=None) -> list[Path]:
    """Write the exports (module docstring) to ``exports/name-syllables/``; the files written, none when the
    syllables have no statistics for the project's model (the exports there are left as they are)."""
    from moseq2_common.exports import write_exports

    tables = spreadsheet_tables(project)
    if not tables:
        return []
    return write_exports(project, STEP, tables, reporter=reporter)


def spreadsheet_file(project: Project) -> Path:
    """Where the spreadsheet (``syllables.csv``) is written."""
    from moseq2_common.exports import export_folder

    return export_folder(project, STEP) / "syllables.csv"


# ------------------------------------------------------------------------------- names from an edited spreadsheet


def _which(items: Sequence) -> str:
    """Syllables (or values) in a sentence: "syllable 4", "syllables 4 and 9", "the 5 syllables listed below"."""
    items = [str(item) for item in items]
    if len(items) == 1:
        return f"syllable {items[0]}"
    if len(items) == 2:
        return f"syllables {items[0]} and {items[1]}"
    return in_sentence(items, below="the {n} syllables listed below")


def _values(items: Sequence) -> str:
    items = [f'"{item}"' for item in items]
    return in_sentence(items, below="the {n} values listed below")


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")  # a spreadsheet program's own encoding on Windows


def read_names_file(path: str | os.PathLike, syllables: Sequence[int] | None = None) -> dict[int, str]:
    """The names an edited copy of the spreadsheet at ``path`` gives, by syllable: its ``syllable`` and ``name``
    columns (other columns are ignored, rows with no syllable skipped), each name as typed, an empty one clearing
    that syllable's. With ``syllables``, the syllables there are to name: a row naming another stops. Stops,
    saying what to change, when the file is missing or unreadable, lacks either column, holds a syllable that is
    not a number, or names a syllable twice with different names."""
    path = Path(path)
    if not path.is_file():
        raise ExpectedError(NAMES_MISSING.format(path=path),
                            fix=NAMES_MISSING_FIX.format(spreadsheet=Path("exports") / STEP / "syllables.csv"))
    try:
        rows = list(csv.DictReader(io.StringIO(_read_text(path))))
    except (OSError, csv.Error) as error:
        raise ExpectedError(NAMES_UNREADABLE.format(path=path, error=error),
                            fix=NAMES_UNREADABLE_FIX.format(path=path)) from None
    columns = {str(name).strip().lower(): name for name in (rows[0].keys() if rows else ()) if name is not None}
    if not rows:
        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            header = next(csv.reader(stream), [])
        columns = {str(name).strip().lower(): name for name in header}
    lacking = [name for name in ("syllable", "name") if name not in columns]
    if lacking:
        said = f"`{lacking[0]}` column" if len(lacking) == 1 else "`syllable` or `name` column"
        raise ExpectedError(NAMES_COLUMNS.format(path=path, columns=said), fix=NAMES_COLUMNS_FIX.format(path=path))
    names: dict[int, str] = {}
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
        name = str(row.get(columns["name"]) or "").strip()
        if syllable in names and names[syllable] != name and syllable not in twice:
            twice.append(syllable)
        names[syllable] = name
    if bad:
        raise ExpectedError(NAMES_NOT_NUMBERS.format(path=path, which=_values(bad)),
                            fix=NAMES_NOT_NUMBERS_FIX.format(path=path), items=[f'"{item}"' for item in bad])
    if twice:
        raise ExpectedError(NAMES_TWICE.format(path=path, which=_which(twice)), fix=NAMES_TWICE_FIX.format(path=path),
                            items=twice)
    if syllables is not None:
        check_syllables(path, names, syllables)
    return names


def check_syllables(path: Path, names: Mapping[int, str], syllables: Sequence[int]) -> None:
    """Stop when ``names`` (read from ``path``) names a syllable not among ``syllables``, those there are to name."""
    known = {int(s) for s in syllables}
    unknown = sorted(s for s in names if s not in known)
    if unknown:
        raise ExpectedError(NAMES_UNKNOWN.format(path=path, which=_which(unknown), last=max(known, default=0),
                                                 n=len(known)),
                            fix=NAMES_UNKNOWN_FIX.format(path=path), items=unknown)


# ------------------------------------------------------------------------------- the command line's run


@dataclass(frozen=True)
class NamingRun:
    """What ``name_syllables`` did."""

    #: What computing the missing results did (``syllable_results.SyllableResults``); None when none were missing.
    computed: object = None
    #: How many names given for an earlier fit were cleared.
    cleared: int = 0
    #: The names file given, and how many syllables' names it changed; None and 0 without one.
    names_file: Path | None = None
    changed: int = 0
    #: The names saved now (``moseq2_viz.labels.SyllableNames``).
    names: object = None
    #: The syllables there are to name, in order, and their groups (``Page.groups``).
    syllables: list[int] = field(default_factory=list)
    groups: list[dict] = field(default_factory=list)
    #: The files exported.
    exports: list[Path] = field(default_factory=list)


def name_syllables(project: Project, *, names_file: str | os.PathLike | None = None, clear_old_names: bool = False,
                   reporter=None) -> NamingRun:
    """The command line's Name syllables (module docstring): compute the syllables' results missing for the
    project's model, clear names given for an earlier fit with ``clear_old_names``, save the names ``names_file``
    gives, and write the exports. Stops without a model (W47's form) and, while names given for an earlier fit
    are kept, before saving any (``moseq2_viz.labels.EarlierNames``)."""
    from moseq2_common.report import reporting
    from moseq2_viz import labels, syllable_results

    with reporting(reporter):
        model = _model(project)
        if model is None:
            raise ExpectedError(labels.NO_MODEL, fix=labels.NO_MODEL_FIX)
        typed = read_names_file(names_file) if names_file is not None else None
        computed = compute_results(project, exports=False) if missing_results(project) else None
        summary = syllable_results.summary(project)
        if summary is None:
            raise ExpectedError(NO_RESULTS.format(model=model), fix=NO_RESULTS_FIX)
        syllables = [int(s) for s in summary["syllable"]]
        if typed is not None:
            check_syllables(Path(names_file), typed, syllables)
        cleared = labels.clear_earlier_names(project) if clear_old_names else 0
        changed = 0
        if typed is not None:
            before = labels.syllable_names(project)
            if before.earlier:
                raise labels.earlier_error(before.file, before.earlier)
            after = labels.save_syllable_names(project, typed)
            changed = sum(1 for s in set(before.names) | set(after) if before.names.get(s, "") != after.get(s, ""))
        exports = write_spreadsheet(project)
        found = syllable_results.groups(project)
        groups = _groups(project, found, None)[0] if found is not None else []
        return NamingRun(computed=computed, cleared=cleared, names_file=Path(names_file) if names_file else None,
                         changed=changed, names=labels.syllable_names(project), syllables=syllables, groups=groups,
                         exports=exports)


# ------------------------------------------------------------------------------- the judgement


def _shown_count(project: Project) -> int | None:
    """How many syllables there are to name, from the statistics computed for the project's model; None when
    there are none."""
    from moseq2_common.up_to_date import walk_for
    from moseq2_viz.syllable_files import SUMMARY, results_folder, stage_output

    model = _model(project)
    folder = results_folder(project)
    path = folder / SUMMARY
    if model is None or not path.is_file():
        return None
    walk = walk_for(project)
    if walk.output(stage_output(folder, model, "statistics", walk), "fit-model").state != "current":
        return None
    with path.open(encoding="utf-8") as stream:
        return max(sum(1 for line in stream if line.strip()) - 1, 0)


def _outputs(project: Project, walk: Walk) -> list[Output]:
    """The names file, compared against the model its record names (module docstring); nothing without a model,
    so the step waits for Fit model."""
    from moseq2_viz.labels import labelled_in, names_file

    model = _model(project)
    if model is None:
        return []
    path = names_file(project)
    inputs = [Input(model, "fit-model", "Fit model ran again", gone="the model is gone")]
    if path.is_file() and not labelled_in(path):
        return [Output(path, "the syllable names", "the syllable names were given", plural=True,
                       record={"options": {}}, only_check=True, check=lambda record: ())]
    return [Output(path, "the syllable names", "the syllable names were given", plural=True, inputs=inputs)]


def _text(project: Project, judged: Judged) -> str | None:
    """The status line: how many syllables have names, when the names are up to date or there are none; the
    judgement's own otherwise."""
    if judged.state not in ("none", "current"):
        return None
    from moseq2_viz.labels import syllable_names

    k = len(syllable_names(project).names) if judged.state == "current" else 0
    if not k:
        return NONE_NAMED
    n = _shown_count(project)
    if n:
        return NAMED.format(k=k, n=n)
    return NAMED_ONE if k == 1 else NAMED_SOME.format(k=k)


#: Name syllables as the judgement of whether each step's output is up to date reads it.
DECLARED_STEPS = (Step(STEP, ("fit-model",), _outputs, text=_text),)
