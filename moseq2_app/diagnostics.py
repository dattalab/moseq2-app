"""Extraction diagnostics: the recordings with the most extreme values, worth looking at first, why, and how every
recording compares.

``check_extractions(project)`` is the step's project layer: the notebook's
Extraction diagnostics GUI (``moseq2_app.notebook.diagnostics``) and
``moseq2 check-extractions`` both call it. It compares every session the
project lists in ``moseq2-project.yaml``, those left out by ``exclude`` too, so
a recording left out still shows how it compares. Since the comparison needs
every included recording, it first stops (``UnfinishedExtractionsError``, W25)
when a session that is not left out has no extraction yet, saying both ways on:
finish extracting it, or leave it out in Setup. A run holds the step's lock
(``moseq2_common.project.step_lock``), so two at once in one project are
refused. Asked to reuse what it saved (the GUI, which reads it on opening and
whenever another GUI saves), it returns the last run's result without comparing
or writing anything while that result is up to date, as the judgement of whether
each step's output is up to date finds it (``moseq2_common.up_to_date``, which
reads the step as ``DECLARED_STEPS`` declares it): made from the extractions
there are now, each unchanged since, covering every recording the project
lists, with the ``mouse_threshold`` set now and every file it wrote there, its
exports included.

The tests are in ``moseq2_app.validation``: a comparison
of the recordings' mean scalars that names a recording far from the others,
and for each recording the share of its frames the camera dropped, with no
animal, where the animal barely moves, where it measures very small and whose
scalars could not be measured, each named at five percent. They suggest where to
start looking rather than judge an extraction, and a project of ordinary
recordings can have none named. A recording whose first frames average no more than
``DiagnosticsOptions.mouse_threshold`` holds no animal there. Each reason is a
plain sentence (``reasons``); a recording that stands out from the others is
said to look bigger, smaller, longer, shorter, taller or flatter, or to move
faster or slower, on the measure of ``MEASURES`` it stands out on most.

It writes into ``_diagnostics/`` in the project:

- ``how_recordings_compare.png`` and ``.pdf``, the chart the GUI draws (one row
  per measure, a dot per recording, the flagged ones named), with the run's
  record beside them (``moseq2_common.figures.save_figure``);
- ``flagged.yaml``: each recording's numbers, and the reasons and clip of each
  one flagged, with the run's record as ``flagged.record.yaml``;
- ``clips/``: a clip of each flagged recording's extraction (``write_clip``),
  its middle 20 seconds or all of it when it is shorter, each with its record.
  A clip whose extraction is unchanged since it was cut is kept; the clip of a
  recording no longer flagged is removed.

and its exports (``moseq2_common.exports``) into ``exports/check-extractions/``:
``recordings.csv`` (each recording's mean of each measure the chart compares,
and whether it was flagged), ``reasons.csv`` (one row per reason a recording
was flagged), ``typical ranges.csv`` (each per-frame measure's middle 90% over
every frame of every recording, ``typical_range``) and, for each recording,
``frames <recording>.csv``: every per-frame measure (``FRAME_MEASURES``) at
every frame, the numbers the GUI's timeline draws.

A clip (``write_clip``) shows a stretch of one recording's extraction in two
panels side by side and in step: on the left each frame of its extraction movie
(``results.mp4``) as extraction drew it, the arena coloured by height; on the
right the cropped animal the extraction saved
(``results.h5``'s ``frames``), turned to face the same way in every frame,
enlarged, in the movie's colours. That is what the steps after extraction use.
It is H.264 in 4:2:0 with its index first and an even width and height, so a
browser plays it. The GUI asks for clips of any stretch of any recording, at
most ``LONGEST_STRETCH`` seconds long; they are written to a temporary file and
sent to the page, never kept in the project.

The step lives in moseq2-app, beside the tests it runs, because they need
scikit-learn, which moseq2-extract does not depend on.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath

import numpy as np

from moseq2_common.bookkeeping import SESSION_FILE, load, relative_path, resolve_path, sessions_folder
from moseq2_common.errors import ExpectedError, in_sentence, with_list
from moseq2_common.project import Project, read_exclude, step_lock
from moseq2_common.report import Reporter, reporting

__all__ = ["CLIP_SECONDS", "FOLDER", "FRAME_MEASURES", "LONGEST_STRETCH", "MEASURES", "STEP", "ClipStopped",
           "Diagnostics", "FrameSeries", "Flagged", "UnfinishedExtractionsError", "check_extractions",
           "export_paths", "extraction_files", "frame_series", "measure_behind", "reasons", "typical_range",
           "write_clip"]

#: The step, as records name it.
STEP = "check-extractions"
#: The folder in the project that holds what the step writes.
FOLDER = "_diagnostics"
#: The comparison chart's name, without its extension.
FIGURE = "how_recordings_compare"
#: The list of what was found.
FLAGGED_FILE = "flagged.yaml"
#: The folder of the clips, in ``FOLDER``.
CLIPS = "clips"
#: How long a flagged recording's saved clip is, in seconds.
CLIP_SECONDS = 20
#: The longest stretch a clip the GUI asks for may cover, in seconds: four recordings' clips of it take about
#: 15 s to make on a shared cluster node, and about 0.8 MB each to send to the page.
LONGEST_STRETCH = 30
#: A clip's height in pixels: the whole frame is scaled to it, and the cropped animal enlarged to a square of it.
CLIP_HEIGHT = 320
#: The gap between a clip's two panels, in pixels.
CLIP_GAP = 4
#: What a clip's record says it shows, so a clip cut another way is cut again.
_CLIP_OPTIONS = {"seconds": CLIP_SECONDS, "panels": ["movie", "cropped mouse"], "height": CLIP_HEIGHT}
#: The step's exports (``moseq2_common.exports``): each recording's means and whether it was flagged, the reasons,
#: each per-frame measure's typical range, and each recording's per-frame measures (``frames <recording>``).
EXPORT_RECORDINGS, EXPORT_REASONS, EXPORT_RANGES, EXPORT_FRAMES = ("recordings", "reasons", "typical ranges",
                                                                   "frames {name}")

#: The measures the recordings are compared on: each scalar, how it is shown, and how a recording that stands
#: out on it is described. Speed is a scalar in mm per frame, shown per second.
MEASURES: tuple[dict, ...] = (
    {"key": "area_mm", "label": "Animal area", "unit": "mm²", "per_second": False,
     "high": "Looks bigger", "low": "Looks smaller"},
    {"key": "length_mm", "label": "Animal length", "unit": "mm", "per_second": False,
     "high": "Looks longer", "low": "Looks shorter"},
    {"key": "height_ave_mm", "label": "Animal height", "unit": "mm", "per_second": False,
     "high": "Looks taller", "low": "Looks flatter"},
    {"key": "velocity_2d_mm", "label": "Speed", "unit": "mm/s", "per_second": True,
     "high": "Moves faster", "low": "Moves slower"},
)

#: The per-frame measures the GUI's timeline offers, in its menu's order, and the exports hold: every measure the
#: outlier test reads (the four the chart compares, and width and speed counting up and down), then how fast the
#: animal turns, where it is, and the time between frames, which show a lost animal, a head-and-tail flip and dropped
#: frames. ``source`` is the extraction's scalar each is read from; ``per_second`` turns a value per frame into one
#: per second; ``turning`` is the change in the animal's heading (``angle``) since the frame before, the shorter way
#: round, in degrees per second, and ``frame_gap`` the time since the frame before, from the timestamps. The first
#: frame has neither.
FRAME_MEASURES: tuple[dict, ...] = (
    {"key": "area_mm", "label": "Animal area", "unit": "mm²"},
    {"key": "length_mm", "label": "Animal length", "unit": "mm"},
    {"key": "width_mm", "label": "Animal width", "unit": "mm"},
    {"key": "height_ave_mm", "label": "Animal height", "unit": "mm"},
    {"key": "velocity_2d_mm", "label": "Speed", "unit": "mm/s", "per_second": True},
    {"key": "velocity_3d_mm", "label": "Speed, counting up and down", "unit": "mm/s", "per_second": True},
    {"key": "turning", "label": "Turning speed", "unit": "°/s"},
    {"key": "centroid_x_mm", "label": "Position, left to right", "unit": "mm"},
    {"key": "centroid_y_mm", "label": "Position, top to bottom", "unit": "mm"},
    {"key": "frame_gap", "label": "Time between frames", "unit": "ms"},
)
#: The share of every recording's frames the timeline's typical range leaves below it and above it.
TYPICAL_TAILS = (5, 95)

#: The reasons that are a share of a recording's frames, in the order they are given: the flag
#: ``moseq2_app.validation`` sets, and its sentence (W24).
_SHARES = (
    ("dropped_frames", "{}% of its frames are missing"),
    ("missing", "The animal isn't found in {}% of its frames"),
    ("stationary", "The animal barely moves in {}% of its frames"),
    ("size_anomaly", "The animal looks very small in {}% of its frames"),
    ("corrupted", "{}% of its frames couldn't be measured"),
)
#: The reason for a recording whose first frames hold no animal (W24).
NO_ANIMAL = "No animal in its first frames"

#: The chart's colours: the GUI's amber for a flagged recording, a grey for the rest.
_FLAGGED_COLOUR, _OTHER_COLOUR = "#fab219", "#8c8c8c"


@dataclass(frozen=True)
class Flagged:
    """A recording worth a look, for its extreme values: its session key, why, and its clip (None without a
    movie)."""

    key: str
    reasons: list[str]
    clip: Path | None


@dataclass(frozen=True)
class Diagnostics:
    """What ``check_extractions`` found: each recording's numbers (``values[key][measure]``, NaN where there are
    none), the recordings flagged in session order, and the files written."""

    values: dict[str, dict[str, float]]
    flagged: list[Flagged]
    #: The comparison chart, ``.png`` then ``.pdf``.
    figure: list[Path]
    flagged_file: Path


#: W25's fix, for one recording and for several, in the notebook and on the command line (Claude's drafts, from the
#: walkthrough note's, for John).
UNFINISHED_FIX = {
    "one": ("wait for Extract to finish, or run it again if it failed. To leave the recording out instead, untick it "
            "in Setup's recording list (step 1). Then run this cell again."),
    "many": ("wait for Extract to finish, or run it again for any that failed. To leave them out instead, untick them "
             "in Setup's recording list (step 1). Then run this cell again."),
}
UNFINISHED_COMMAND_LINE_FIX = {
    "one": ("wait for `moseq2 extract` to finish, or run it again if it failed. To leave the recording out instead, "
            "run `moseq2 setup --exclude RECORDING`. Then run `moseq2 check-extractions` again."),
    "many": ("wait for `moseq2 extract` to finish, or run it again for any that failed. To leave them out instead, "
             "run `moseq2 setup --exclude RECORDING` for each. Then run `moseq2 check-extractions` again."),
}


class UnfinishedExtractionsError(ExpectedError):
    """Diagnostics compares every included recording, and some have no extraction yet (W25): the fix names both
    ways on, and more than two recordings are listed after it, one per line.

    The recordings are named by ``label``, a session key to its name: the key itself by default, which
    ``moseq2 setup --exclude`` takes on the command line; the GUI names them by folder (``named_by``)."""

    def __init__(self, keys: Sequence[str], label: Callable[[str], str] = str):
        self.keys = list(keys)
        named = [label(key) for key in self.keys]
        many = "one" if len(self.keys) == 1 else "many"
        super().__init__(
            f"Diagnostics compares every included recording, and {in_sentence(named)} "
            f"{'hasn' if many == 'one' else 'haven'}'t finished extracting.",
            fix=UNFINISHED_FIX[many], command_line_fix=UNFINISHED_COMMAND_LINE_FIX[many], items=named)

    def named_by(self, label: Callable[[str], str]) -> UnfinishedExtractionsError:
        """The same error naming each recording by ``label``."""
        return UnfinishedExtractionsError(self.keys, label)


# ------------------------------------------------------------------ the reasons


def _percent(share: float) -> int:
    """``share`` as a whole percentage that never says all or none of something that is neither."""
    percent = round(100 * share)
    return min(max(percent, 1), 99) if 0 < share < 1 else percent


def reasons(flags: Mapping, *, standing_out: str | None = None, higher: bool = True,
            no_mouse: bool = False) -> list[str]:
    """Why a recording was flagged, as plain sentences in a fixed order (W24).

    ``flags`` is its status from ``moseq2_app.validation``: ``scalar_anomaly`` True when the outlier test
    flagged it, and each share flag a share of its frames, or False. ``standing_out`` is the key of the measure
    (``MEASURES``) it stands out on most, above the others when ``higher``; ``no_mouse`` says its first frames
    hold no animal.
    """
    found = []
    if flags.get("scalar_anomaly") and standing_out is not None:
        measure = next(m for m in MEASURES if m["key"] == standing_out)
        found.append(f"{measure['high'] if higher else measure['low']} than in the other recordings")
    for name, sentence in _SHARES:
        share = flags.get(name)
        if isinstance(share, bool) or not share:
            continue
        found.append(sentence.format(_percent(float(share))))
    if no_mouse:
        found.append(NO_ANIMAL)
    return found


#: The per-frame measure that shows each share reason (``_SHARES``) along a recording: dropped frames as gaps
#: between frames, a missing or very small animal and unmeasured frames in its area, a still animal in its speed.
_SHARE_MEASURES = {"dropped_frames": "frame_gap", "missing": "area_mm", "stationary": "velocity_2d_mm",
                   "size_anomaly": "area_mm", "corrupted": "area_mm"}


def measure_behind(reason: str) -> str | None:
    """The per-frame measure (a key of ``FRAME_MEASURES``) along which ``reason``, a sentence of ``reasons``, shows:
    the measure a recording stands out on, or the one each share of its frames is counted on; its height for one
    whose first frames hold no animal; None for a sentence ``reasons`` does not write."""
    for measure in MEASURES:
        if reason.startswith((f"{measure['high']} ", f"{measure['low']} ")):
            return measure["key"]
    for name, sentence in _SHARES:
        head, _, tail = sentence.partition("{}")
        if reason.startswith(head) and reason.endswith(tail):
            return _SHARE_MEASURES[name]
    return "height_ave_mm" if reason == NO_ANIMAL else None


def _standing_out(values: Mapping[str, Mapping[str, float]], key: str) -> tuple[str, bool]:
    """The measure ``key`` stands out on most among the recordings in ``values``, by how many robust standard
    deviations (1.4826 times the median absolute deviation) it lies from their median, as the comparison in
    ``moseq2_app.validation`` measures it, and whether it lies above."""
    best, best_z = MEASURES[0]["key"], 0.0
    for measure in MEASURES:
        column = np.array([v[measure["key"]] for v in values.values()], dtype=float)
        column = column[np.isfinite(column)]
        value = values[key][measure["key"]]
        spread = 1.4826 * np.median(np.abs(column - np.median(column))) if len(column) else 0.0
        if len(column) < 2 or not math.isfinite(value) or spread == 0:
            continue
        z = (value - np.median(column)) / spread
        if abs(z) > abs(best_z):
            best, best_z = measure["key"], z
    return best, best_z >= 0


# ------------------------------------------------------------------ the step


def check_extractions(project: Project, *, settings: Mapping | None = None, reuse_saved: bool = False,
                      reporter: Reporter | None = None) -> Diagnostics:
    """Compare every extracted recording of ``project`` and name the ones worth looking at first (module docstring).

    ``settings`` are ``DiagnosticsOptions`` settings typed for this run, saved to ``config.yaml`` first. With
    ``reuse_saved`` (and no ``settings``), the last run's result is returned, nothing written, while it is up
    to date. Raises ``UnfinishedExtractionsError`` (W25) when a session not left out has no extraction, the
    ``BookkeepingError`` of a project that lists no sessions yet, and ``StepRunning`` (W8) while another run
    holds the step's lock, before anything is written.
    """
    with reporting(reporter):
        if reuse_saved and not settings:
            opts = _options(project)
            _, extracted = _extractions(project)
            found = _saved(project, opts, extracted)
            if found is not None:
                return found
        with step_lock(project, STEP):
            return _check(project, settings)


def _options(project: Project):
    """``DiagnosticsOptions`` as ``project``'s ``config.yaml`` sets them."""
    from moseq2_common.options import read_settings
    from moseq2_extract.options import EXTRACT_STAGE, DiagnosticsOptions

    config = (read_settings(project.config_file, DiagnosticsOptions, stage_classes=EXTRACT_STAGE)
              if Path(project.config_file).is_file() else {})
    return DiagnosticsOptions.resolve(config)


def extraction_files(project: Project) -> dict[str, Path]:
    """The extraction (``results.h5``) of each recording ``check_extractions`` compares, by session key in order;
    W25 (``UnfinishedExtractionsError``) when a session that is not left out has none, or none has one."""
    return _extractions(project)[1]


def _extractions(project: Project):
    """``project``'s bookkeeping and each session's extraction, by session key in order; W25 when a session that
    is not left out has none, or none has one."""
    bookkeeping = load(project)
    sessions_folder(project, bookkeeping)  # a project that lists no sessions yet stops here
    h5s = {key: resolve_path(project, session.folder) / SESSION_FILE if session.folder else None
           for key, session in sorted(bookkeeping.sessions.items())}
    extracted = {key: h5 for key, h5 in h5s.items() if h5 is not None and h5.is_file()}
    left_out = set(read_exclude(project))
    unfinished = [key for key in h5s if key not in extracted and key not in left_out]
    if unfinished or not extracted:
        raise UnfinishedExtractionsError(unfinished or [key for key in h5s if key not in extracted])
    return bookkeeping, extracted


def _check(project: Project, settings: Mapping | None) -> Diagnostics:
    """``check_extractions``' comparison, with the step's lock held."""
    from moseq2_common.h5 import extraction_labels
    from moseq2_common.options import save_settings
    from moseq2_extract.options import DiagnosticsOptions
    from moseq2_extract.util import mouse_threshold_filter

    from moseq2_app import validation

    if settings:
        save_settings(project, DiagnosticsOptions, settings)
    opts = _options(project)
    bookkeeping, extracted = _extractions(project)

    # each test reads the .h5 beside the movie path it is given
    paths = {key: str(h5.with_suffix(".mp4")) for key, h5 in extracted.items()}
    with warnings.catch_warnings():
        # the outlier test warns about a small or degenerate set of recordings, which the flags already say
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", UserWarning)
        status = validation.make_session_status_dicts(paths)
        scalars = validation.get_scalar_df(paths)
        status = validation.get_scalar_anomaly_sessions(scalars, status)
        status = validation.run_validation_tests(scalars, status)

    uuids = {key: extraction_labels(h5)[0] for key, h5 in extracted.items()}
    values = _values(scalars, extracted, uuids)
    found = []
    for key, h5 in extracted.items():
        flags = status.get(uuids[key], {})
        measure, higher = _standing_out(values, key) if flags.get("scalar_anomaly") else (None, True)
        no_mouse = not mouse_threshold_filter(str(h5), thresh=opts.mouse_threshold)
        why = reasons(flags, standing_out=measure, higher=higher, no_mouse=no_mouse)
        if why:
            found.append((key, why))

    folder = Path(project.folder) / FOLDER
    run = _start_record(project, opts, list(extracted.values()))
    clips = _clips(project, {key: extracted[key] for key, _ in found},
                   {key: bookkeeping.sessions[key].folder for key, _ in found})
    flagged = [Flagged(key=key, reasons=why, clip=clips.get(key)) for key, why in found]
    figure, flagged_file = _save(project, run, folder, values, flagged)
    _write_exports(project, extracted, values, flagged)
    return Diagnostics(values=values, flagged=flagged, figure=figure, flagged_file=flagged_file)


#: Extraction diagnostics' status lines that are its own, in W43's form (Claude's drafts): what the last run found
#: while it is up to date, and why it waits while no session is listed yet.
DIAGNOSTICS_FLAGGED = "{n} of {total} recordings had the most extreme values: a place to start looking."
DIAGNOSTICS_FINE = "No recording's values were far from the others'."
DIAGNOSTICS_WAITING_NONE = "Waiting for Extract, which hasn't been run yet. Run it first."
#: Its reasons of its own (Claude's drafts, for John).
NOT_COMPARED = "the comparison doesn't cover {names}"
NO_LONGER_LISTED = "the comparison includes {names}, which the project no longer lists"
UNFINISHED = "some of the comparison's files are missing"


def _comparison(project: Project, walk, opts, extracted: Mapping[str, Path]):
    """What the last run saved, as the judgement compares it (``moseq2_common.up_to_date.Output``): its list and
    record against the extractions there are now, each unchanged since, the ``mouse_threshold`` of ``opts`` and
    every file it wrote."""
    from moseq2_common.options import setting_named
    from moseq2_common.records import read_record
    from moseq2_common.up_to_date import Input, Output, Reason, Setting, named
    from moseq2_common.yaml import read_yaml

    folder = Path(project.folder) / FOLDER
    flagged = folder / FLAGGED_FILE
    try:
        data = read_yaml(str(flagged)) or {}
    except Exception:  # noqa: BLE001 -- a list that can't be read compares nothing; the record says the rest
        data = {}
    recordings = dict(data.get("recordings") or {}) if isinstance(data, Mapping) else {}
    listed_flags = dict(data.get("flagged") or {}) if isinstance(data, Mapping) else {}
    try:
        record = read_record(flagged)
    except Exception:  # noqa: BLE001 -- no record: nothing records how it was made
        record = None
    if isinstance(record, Mapping) and record.get("step") != STEP:
        record = None
    clips = [resolve_path(project, item["clip"]) for item in listed_flags.values()
             if isinstance(item, Mapping) and item.get("clip")]

    def check(_record):
        found = []
        added = [key for key in extracted if key not in recordings]
        gone = [key for key in recordings if key not in extracted]
        if added:
            names, listed = named([walk.label(key) for key in added], len(extracted))
            found.append(Reason("added", ("added", tuple(added)), NOT_COMPARED.format(names=names), STEP,
                                lists=(listed,)))
        if gone:
            names, listed = named([walk.label(key) for key in gone])
            found.append(Reason("left out", ("no longer listed", tuple(gone)), NO_LONGER_LISTED.format(names=names),
                                STEP, lists=(listed,)))
        return found

    return Output(
        path=flagged, noun="the comparison", since="the recordings were compared", record=record,
        files=[folder / f"{FIGURE}.png", folder / f"{FIGURE}.pdf", *clips, *export_paths(project, recordings)],
        whose="Extraction diagnostics' settings",
        inputs=[Input(h5, "extract", "{keys} {was} extracted again",
                      gone=f"the extraction of {walk.label(key)} is gone", key=key)
                for key, h5 in extracted.items() if key in recordings],
        settings=[Setting("mouse_threshold", setting_named(type(opts), "mouse_threshold"), opts.mouse_threshold)],
        unfinished=UNFINISHED, check=check)


def _saved(project: Project, opts, extracted: Mapping[str, Path]) -> Diagnostics | None:
    """What the last run saved, when it is up to date by its own record (``_comparison``); None otherwise."""
    from moseq2_common.up_to_date import walk_for
    from moseq2_common.yaml import read_yaml

    walk = walk_for(project)
    if walk.output(_comparison(project, walk, opts, extracted), STEP).state != "current":
        return None
    folder = Path(project.folder) / FOLDER
    listed = folder / FLAGGED_FILE
    data = read_yaml(str(listed))
    recordings, listed_flags = data.get("recordings") or {}, data.get("flagged") or {}
    values = {key: {name: math.nan if value is None else float(value) for name, value in recordings[key].items()}
              for key in extracted}
    flagged = [Flagged(key=key, reasons=list(item["reasons"]),
                       clip=resolve_path(project, item["clip"]) if item.get("clip") else None)
               for key, item in listed_flags.items()]
    figure = [folder / f"{FIGURE}.png", folder / f"{FIGURE}.pdf"]
    return Diagnostics(values=values, flagged=flagged, figure=figure, flagged_file=listed)


def _outputs(project: Project, walk) -> list:
    """The judgement's view of the step (``DECLARED_STEPS``): what the last run saved, against the extractions
    there are now. Waits while a session not left out has no extraction (W25), or none is listed yet."""
    from moseq2_common.bookkeeping import BookkeepingError
    from moseq2_common.up_to_date import Waits, waiting_for_extractions

    try:
        _, extracted = _extractions(project)
    except UnfinishedExtractionsError as unfinished:
        raise Waits(waiting_for_extractions(unfinished.keys)) from None
    except BookkeepingError:
        raise Waits(DIAGNOSTICS_WAITING_NONE) from None
    return [_comparison(project, walk, _options(project), extracted)]


def _found(project: Project, judged) -> str:
    """The step's line while what it saved is up to date: how many recordings it flagged."""
    from moseq2_common.yaml import read_yaml

    data = read_yaml(str(Path(project.folder) / FOLDER / FLAGGED_FILE)) or {}
    n, total = len(data.get("flagged") or {}), len(data.get("recordings") or {})
    return DIAGNOSTICS_FLAGGED.format(n=n, total=total) if n else DIAGNOSTICS_FINE


def _declared():
    from moseq2_common.up_to_date import Step

    return (Step(STEP, ("extract",), _outputs, current=_found),)


#: Extraction diagnostics as the judgement of whether each step's output is up to date reads it
#: (``moseq2_common.up_to_date``). It never asks before comparing: it is what shows the extractions as they are.
DECLARED_STEPS = _declared()


def _values(scalars, extracted: Mapping[str, Path], uuids: Mapping[str, str]) -> dict[str, dict[str, float]]:
    """Each recording's mean of each measure over its frames, speed per second at its frame rate."""
    import h5py

    from moseq2_common.timestamps import frame_rate

    means = scalars.groupby("uuid").mean(numeric_only=True)
    values = {}
    for key, h5 in extracted.items():
        try:
            with h5py.File(h5, "r") as f:
                fps = frame_rate(f)
        except ValueError:  # an extraction that records no frame rate has no speed per second
            fps = math.nan
        row = means.loc[uuids[key]] if uuids[key] in means.index else None
        values[key] = {}
        for measure in MEASURES:
            mean = float(row[measure["key"]]) if row is not None and measure["key"] in row else math.nan
            values[key][measure["key"]] = mean * fps if measure["per_second"] else mean
    return values


def _start_record(project: Project, opts, inputs: Sequence[Path]):
    from moseq2_common.records import start_record

    return start_record(STEP, opts, list(inputs), project=project)


# ------------------------------------------------------------------ the clips


def _clips(project: Project, h5s: Mapping[str, Path], folders: Mapping[str, str]) -> dict[str, Path]:
    """A clip of each of the extractions ``h5s`` whose movie exists, named after its session's folder, in
    ``_diagnostics/clips``; every other file there is removed."""
    folder = Path(project.folder) / FOLDER / CLIPS
    clips, names = {}, set()
    for key, h5 in h5s.items():
        if not h5.with_suffix(".mp4").is_file():
            continue
        name = PurePosixPath(folders[key]).name
        while name in names:
            name = f"{name}_"
        names.add(name)
        clips[key] = _clip(project, h5, folder / f"{name}.mp4")
    if folder.is_dir():
        kept = {clip.stem for clip in clips.values()}
        for path in folder.iterdir():
            if path.is_file() and path.stem not in kept:
                path.unlink()
    return clips


def _clip(project: Project, h5: Path, clip: Path) -> Path:
    """``clip``, cut from the extraction ``h5`` unless it already was, the same way, from that extraction and its
    movie as they are now; its record beside it."""
    from moseq2_common.records import read_record, start_record, unchanged, write_sidecar

    movie = h5.with_suffix(".mp4")
    if clip.is_file():
        try:
            record = read_record(clip)
            inputs = record["inputs"]
            if record.get("options") == _CLIP_OPTIONS and len(inputs) == 2 and unchanged(inputs[0], movie) \
                    and unchanged(inputs[1], h5):
                return clip
        except Exception:  # noqa: BLE001 -- a clip without a readable record is cut again
            pass
    clip.parent.mkdir(parents=True, exist_ok=True)
    run = start_record(STEP, dict(_CLIP_OPTIONS), [movie, h5], project=project)
    start = write_clip(h5, clip)
    write_sidecar(clip, run.finish({"files": [relative_path(project, clip)], "start_seconds": start}))
    return clip


class ClipStopped(Exception):
    """A clip abandoned part way through, because the stretch it shows is no longer wanted."""


def _heights(h5: Path) -> tuple[float, float]:
    """The heights above the floor, in mm, that the extraction's movie colours with its first colour and its last:
    ``movie_heights_mm`` as the extraction's record holds it, else extraction's
    (``moseq2_extract.depth.output.MOVIE_HEIGHTS_MM``)."""
    from moseq2_common.records import read_record

    try:
        low, high = read_record(h5)["options"]["movie_heights_mm"]
        return float(low), float(high)
    except Exception:  # noqa: BLE001 -- an extraction without a readable record was coloured as extraction colours
        from moseq2_extract.depth.output import MOVIE_HEIGHTS_MM

        return float(MOVIE_HEIGHTS_MM[0]), float(MOVIE_HEIGHTS_MM[1])


def _colours() -> np.ndarray:
    """The extraction movie's colours, matplotlib's ``jet`` as ``moseq2_common.video.write_frames_preview`` draws
    it, as 256 RGB rows."""
    import matplotlib

    return (matplotlib.colormaps["jet"](np.arange(256))[:, :3] * 255).astype(np.uint8)


def _mouse_panels(crops: np.ndarray, low: float, high: float) -> np.ndarray:
    """The cropped animals ``crops`` (heights in mm) in the movie's colours, each enlarged to fit a square of
    ``CLIP_HEIGHT`` and centred on the colour of the floor."""
    import cv2

    colours = _colours()
    shares = np.clip((crops.astype(np.float32) - low) / max(high - low, 1e-6), 0, 1)
    coloured = colours[np.minimum((shares * 256).astype(np.int32), 255)]
    rows, cols = crops.shape[1:3]
    scale = CLIP_HEIGHT / max(rows, cols)
    size = (max(1, round(cols * scale)), max(1, round(rows * scale)))
    top, left = (CLIP_HEIGHT - size[1]) // 2, (CLIP_HEIGHT - size[0]) // 2
    panels = np.empty((len(crops), CLIP_HEIGHT, CLIP_HEIGHT, 3), np.uint8)
    panels[:] = colours[0]
    for i, image in enumerate(coloured):
        panels[i, top:top + size[1], left:left + size[0]] = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
    return panels


def write_clip(h5: str | Path, clip: str | Path, *, start: float | None = None, seconds: float = CLIP_SECONDS,
               stop: Callable[[], bool] | None = None) -> float:
    """Write ``seconds`` of the extraction ``h5`` to ``clip``, from ``start`` seconds into it (frame ``i`` lies
    ``i / fps`` seconds in), its middle when ``start`` is None, all of it when it is shorter, in two panels
    (module docstring): each frame of its movie (``results.mp4`` beside it) scaled to ``CLIP_HEIGHT``, then the
    cropped animal it saved enlarged to a square of that height. ``stop`` is asked between frames; once it says so,
    the clip is abandoned (``ClipStopped``) and ``clip`` is not written. Returns where the clip starts, in seconds."""
    import av
    import cv2
    import h5py

    from moseq2_common.records import atomic_output, partial_name
    from moseq2_common.video import VideoWriter

    h5 = Path(h5)
    with h5py.File(h5, "r") as f:
        total = len(f["frames"])
        fps = _fps(f)
        first = 0 if start is None else min(max(int(round(start * fps)), 0), max(total - 1, 0))
        count = max(1, min(int(round(seconds * fps)), total))
        if start is None:
            first = max(0, (total - count) // 2)
        count = min(count, total - first)
        panels = _mouse_panels(f["frames"][first:first + count], *_heights(h5))
    with av.open(str(h5.with_suffix(".mp4"))) as source:
        stream = source.streams.video[0]
        rate = stream.average_rate or stream.base_rate or Fraction(fps).limit_denominator(1000)
        base = float(stream.time_base) if stream.time_base is not None else 1 / float(rate)
        origin = stream.start_time or 0
        width, height = stream.codec_context.width, stream.codec_context.height
        left = max(2, round(width * CLIP_HEIGHT / height / 2) * 2)
        canvas = np.zeros((CLIP_HEIGHT, left + CLIP_GAP + CLIP_HEIGHT, 3), np.uint8)
        if first > 0:
            source.seek(int(first / float(rate) / base) + origin, stream=stream)
        with atomic_output(clip, partial_name(clip)) as temporary:
            writer = VideoWriter(temporary, "h264", "yuv420p", (canvas.shape[1], canvas.shape[0]), rate, 2)
            writer.stream.codec_context.options = {"preset": "veryfast"}
            try:
                written, index = 0, None
                for frame in source.decode(stream):
                    index = (round((frame.pts - origin) * base * float(rate)) if frame.pts is not None
                             else (index + 1 if index is not None else first))
                    if index < first:
                        continue
                    if index >= first + count:
                        break
                    if stop is not None and stop():
                        raise ClipStopped(str(clip))
                    canvas[:, :left] = cv2.resize(frame.to_ndarray(format="rgb24"), (left, CLIP_HEIGHT),
                                                  interpolation=cv2.INTER_AREA)
                    canvas[:, left + CLIP_GAP:] = panels[index - first]
                    writer.write(canvas, format="rgb24")
                    written += 1
            finally:
                writer.communicate()
    return first / fps


# ------------------------------------------------------------------ the per-frame measures


#: The frame rate a recording is placed on the timeline at when its extraction records none.
FALLBACK_FPS = 30.0


@dataclass(frozen=True)
class FrameSeries:
    """One per-frame measure of one recording: its value at every frame, NaN where there is none, in the unit
    ``FRAME_MEASURES`` gives; and the recording's frames per second, which put frame ``i`` at ``i / fps`` seconds."""

    values: np.ndarray
    fps: float


def _fps(f) -> float:
    """The open extraction ``f``'s frames per second; ``FALLBACK_FPS`` when it records none."""
    from moseq2_common.timestamps import frame_rate

    try:
        return frame_rate(f)
    except ValueError:
        return FALLBACK_FPS


def _frame_measure(key: str) -> dict:
    for measure in FRAME_MEASURES:
        if measure["key"] == key:
            return measure
    keys = [m["key"] for m in FRAME_MEASURES]
    raise ValueError(with_list(f"{key!r} is not a per-frame measure; the measures are {in_sentence(keys)}.", keys))


#: Where an extraction marks, frame by frame, whether the animal was found (``moseq2_extract.depth.qc``).
FOUND = "metadata/extraction/qc/found"


def _series(f, measure: Mapping, fps: float) -> np.ndarray:
    """``measure`` (one of ``FRAME_MEASURES``) at every frame of the open extraction ``f``, in its unit, float32;
    NaN throughout when the extraction lacks what it is read from, and, but for the time between frames, at every
    frame where the animal was not found (``FOUND``), whose area and height the extraction stores as 0."""
    from moseq2_common.timestamps import read_timestamps

    key = measure["key"]
    frames = len(f["frames"]) if "frames" in f else None
    source = "angle" if key == "turning" else key
    try:
        if key == "frame_gap":
            stored = np.asarray(read_timestamps(f, "milliseconds")[0], dtype=np.float64)
        else:
            stored = np.asarray(f[f"scalars/{source}"][()], dtype=np.float64)
    except (KeyError, ValueError):
        return np.full(frames or 0, np.nan, np.float32)
    if key != "frame_gap" and FOUND in f:
        found = np.asarray(f[FOUND][()], dtype=bool)
        if len(found) == len(stored):
            stored[~found] = np.nan
    if key in ("frame_gap", "turning"):
        values = np.full(len(stored), np.nan)
        changes = np.diff(stored)
        if key == "turning":  # the shorter way round: a heading from just below a half turn to just above is a step
            changes = np.degrees((changes + np.pi) % (2 * np.pi) - np.pi) * fps
        values[1:] = changes
    else:
        values = stored * fps if measure.get("per_second") else stored
    return values.astype(np.float32)


def frame_series(h5: str | Path, measure: str) -> FrameSeries:
    """``measure``, a key of ``FRAME_MEASURES``, at every frame of the extraction ``h5``."""
    import h5py

    with h5py.File(h5, "r") as f:
        fps = _fps(f)
        return FrameSeries(_series(f, _frame_measure(measure), fps), fps)


def _typical(values: Iterable[np.ndarray]) -> tuple[float, float] | None:
    """The values below which ``TYPICAL_TAILS`` of every finite one of ``values`` lie; None when there are none."""
    finite = [v[np.isfinite(v)] for v in values]
    together = np.concatenate(finite) if finite else np.empty(0, np.float32)
    if not together.size:
        return None
    low, high = np.percentile(together, TYPICAL_TAILS)
    return float(low), float(high)


def typical_range(h5s: Iterable[str | Path], measure: str) -> tuple[float, float] | None:
    """The middle 90% of ``measure`` (a key of ``FRAME_MEASURES``) over every frame of every extraction of ``h5s``:
    the values 5% and 95% of those frames lie below; None when no frame has a value."""
    return _typical(frame_series(h5, measure).values for h5 in h5s)


# ------------------------------------------------------------------ the exports


def _frame_tables(keys: Sequence[str]) -> dict[str, str]:
    """Each recording's per-frame export's table name, by session key: ``frames <recording>``, named as the GUI
    names it (``session_labels``), with what a file name cannot hold made ``_`` and a repeat numbered."""
    from moseq2_common.bookkeeping import session_labels

    labels = session_labels(list(keys))
    names, taken = {}, set()
    for key in keys:
        base = EXPORT_FRAMES.format(name=re.sub(r"[^A-Za-z0-9 ._-]", "_", labels[key]).rstrip(". "))
        name, n = base, 2
        while name.lower() in taken:
            name, n = f"{base} {n}", n + 1
        taken.add(name.lower())
        names[key] = name
    return names


def export_paths(project: Project, keys: Sequence[str]) -> list[Path]:
    """The files the step exports for the recordings ``keys`` (module docstring)."""
    from moseq2_common.exports import export_folder

    folder = export_folder(project, STEP)
    names = [EXPORT_RECORDINGS, EXPORT_REASONS, EXPORT_RANGES, *_frame_tables(list(keys)).values()]
    return [folder / f"{name}.csv" for name in names]


def _column(measure: Mapping, mean: bool = False) -> str:
    """An export's column for ``measure``: its label and unit, "Mean animal area (mm²)" for a recording's mean."""
    label = measure["label"]
    return f"Mean {label[0].lower()}{label[1:]} ({measure['unit']})" if mean else f"{label} ({measure['unit']})"


def _rounded(value: float | None) -> float | None:
    """A number as the exports hold it, to three decimals; None where there is none."""
    return round(float(value), 3) if value is not None and math.isfinite(value) else None


def _padded(values: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    out[:min(n, len(values))] = values[:n]
    return out


def _write_exports(project: Project, extracted: Mapping[str, Path], values: Mapping[str, Mapping[str, float]],
                   flagged: Sequence[Flagged]) -> None:
    """Write the step's exports (module docstring), replacing those of the run before."""
    import h5py
    import pandas as pd

    from moseq2_common.bookkeeping import session_labels
    from moseq2_common.exports import Table, write_exports

    labels = session_labels(list(extracted))
    why = {item.key: list(item.reasons) for item in flagged}
    tables: dict[str, object] = {
        EXPORT_RECORDINGS: [{"recording": labels[key], "session": key, "flagged": "yes" if key in why else "no",
                             **{_column(m, mean=True): _rounded(values[key][m["key"]]) for m in MEASURES}}
                            for key in extracted],
        EXPORT_REASONS: Table(["recording", "session", "reason"],
                              [{"recording": labels[key], "session": key, "reason": reason}
                               for key in extracted for reason in why.get(key, [])]),
    }
    every: dict[str, list[np.ndarray]] = {m["key"]: [] for m in FRAME_MEASURES}
    frames = {}
    for key, name in _frame_tables(list(extracted)).items():
        with h5py.File(extracted[key], "r") as f:
            fps = _fps(f)
            series = {m["key"]: _series(f, m, fps) for m in FRAME_MEASURES}
        n = max(len(s) for s in series.values())
        table = pd.DataFrame({"frame": np.arange(n), "time (s)": np.round(np.arange(n) / fps, 4)})
        for measure in FRAME_MEASURES:
            table[_column(measure)] = np.round(_padded(series[measure["key"]], n), 3)
            every[measure["key"]].append(series[measure["key"]])
        frames[name] = table
    ranges = []
    for measure in FRAME_MEASURES:
        found = _typical(every[measure["key"]])
        low, high = found if found is not None else (None, None)
        ranges.append({"measure": measure["label"], "unit": measure["unit"],
                       f"{TYPICAL_TAILS[0]}th percentile": _rounded(low),
                       f"{TYPICAL_TAILS[1]}th percentile": _rounded(high)})
    tables[EXPORT_RANGES] = ranges
    tables.update(frames)
    write_exports(project, STEP, tables)


# ------------------------------------------------------------------ the chart and the list


def _plain(value: float) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


def comparison_figure(values: Mapping[str, Mapping[str, float]], flagged: Sequence[str]):
    """The chart the GUI draws: one row per measure, a dot per recording, the ``flagged`` ones in amber and
    named. A matplotlib figure made without pyplot, so a notebook does not show it beside the GUI."""
    from matplotlib.figure import Figure

    from moseq2_app.notebook._widget import session_labels

    labels = session_labels(list(values))
    figure = Figure(figsize=(8, 1.5 * len(MEASURES) + 0.6), layout="constrained")
    axes = figure.subplots(len(MEASURES), 1)
    for axis, measure in zip(np.atleast_1d(axes), MEASURES):
        points = [(key, v[measure["key"]]) for key, v in values.items() if math.isfinite(v[measure["key"]])]
        others = [value for key, value in points if key not in flagged]
        named = sorted((value, key) for key, value in points if key in flagged)
        axis.scatter(others, [0] * len(others), s=36, color=_OTHER_COLOUR, alpha=0.55, edgecolors="white",
                     linewidths=1, zorder=3)
        axis.scatter([value for value, _ in named], [0] * len(named), s=64, color=_FLAGGED_COLOUR,
                     edgecolors="white", linewidths=1.5, zorder=4)
        for i, (value, key) in enumerate(named):
            axis.annotate(labels[key], (value, 0), xytext=(0, 10 + 12 * (i % 2)), textcoords="offset points",
                          ha="center", fontsize=8, fontweight="bold")
        axis.set_title(f"{measure['label']} ({measure['unit']})", loc="left", fontsize=10)
        axis.set_yticks([])
        axis.set_ylim(-1, 3)
        axis.spines["bottom"].set_position(("data", 0))
        for side in ("left", "right", "top"):
            axis.spines[side].set_visible(False)
    figure.suptitle("How every recording compares", x=0.01, ha="left", fontsize=12, fontweight="bold")
    return figure


def _save(project: Project, run, folder: Path, values, flagged: Sequence[Flagged]) -> tuple[list[Path], Path]:
    """Write the chart and the list of what was found, each with the run's record."""
    from moseq2_common.figures import save_figure
    from moseq2_common.records import atomic_output, write_sidecar
    from moseq2_common.yaml import write_yaml

    stem = folder / FIGURE
    listed = folder / FLAGGED_FILE
    files = [stem.with_name(f"{FIGURE}.png"), stem.with_name(f"{FIGURE}.pdf"), listed]
    files += [item.clip for item in flagged if item.clip is not None]
    record = run.finish({"files": [relative_path(project, path) for path in files],
                         "flagged": [item.key for item in flagged]})
    figure = save_figure(comparison_figure(values, [item.key for item in flagged]), stem, record)
    data = {
        "recordings": {key: {name: _plain(value) for name, value in measures.items()}
                       for key, measures in values.items()},
        "flagged": {item.key: {"reasons": list(item.reasons),
                               "clip": relative_path(project, item.clip) if item.clip is not None else None}
                    for item in flagged},
    }
    with atomic_output(listed) as temporary:
        write_yaml(data, str(temporary))
    write_sidecar(listed, record)
    return figure, listed
