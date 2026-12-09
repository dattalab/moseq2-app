"""Extraction diagnostics: which recordings extracted unusually, why, and how every recording compares.

``check_extractions(project)`` is the step's project layer: the notebook's
Extraction diagnostics GUI (``moseq2_app.notebook.diagnostics``) and
``moseq2 check-extractions`` both call it. It compares every session the
project lists in ``moseq2-project.yaml``, those left out by ``exclude`` too, so
a recording left out still shows how it compares. Since the comparison needs
every recording, it first stops (``UnfinishedExtractionsError``) when a session
that is not left out has no extraction yet. A run holds the step's lock
(``moseq2_common.project.step_lock``), so two at once in one project are
refused. Asked to reuse what it saved (the GUI, which reads it on opening and
whenever another GUI saves), it returns the last run's result without comparing
or writing anything while that result is up to date, as the judgement of whether
each step's output is up to date finds it (``moseq2_common.up_to_date``, which
reads the step as ``DECLARED_STEPS`` declares it): made from the extractions
there are now, each unchanged since, covering every recording the project
lists, with the ``mouse_threshold`` set now and every file it wrote there.

The tests are in ``moseq2_app.roi.validation``: an outlier
test across the recordings' mean scalars, and for each recording the share of
its frames the camera dropped, with no mouse, where the mouse barely moves,
where it measures very small and whose scalars could not be measured, each
named at five percent. A recording whose first frames average no more than
``DiagnosticsOptions.mouse_threshold`` holds no mouse there. Each reason is a
plain sentence (``reasons``); a recording that stands out from the others is
said to look bigger, smaller, longer, shorter, taller or flatter, or to move
faster or slower, on the measure of ``MEASURES`` it stands out on most.

It writes into ``_diagnostics/`` in the project:

- ``how_recordings_compare.png`` and ``.pdf``, the chart the GUI draws (one row
  per measure, a dot per recording, the flagged ones named), with the run's
  record beside them (``moseq2_common.figures.save_figure``);
- ``flagged.yaml``: each recording's numbers, and the reasons and clip of each
  one flagged, with the run's record as ``flagged.record.yaml``;
- ``clips/``: a clip of each flagged recording's extraction movie
  (``results.mp4``), its middle 20 seconds or the whole movie when it is
  shorter, H.264 in 4:2:0 with its index first so a browser plays it, each with
  its record. A clip whose movie is unchanged since it was cut is kept; the
  clip of a recording no longer flagged is removed.

The step lives in moseq2-app, beside the tests it runs, because they need
scikit-learn, which moseq2-extract does not depend on.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath

import numpy as np

from moseq2_common.bookkeeping import SESSION_FILE, load, relative_path, resolve_path, sessions_folder
from moseq2_common.errors import ExpectedError
from moseq2_common.project import Project, read_exclude, step_lock
from moseq2_common.report import Reporter, reporting

__all__ = ["CLIP_SECONDS", "FOLDER", "MEASURES", "STEP", "Diagnostics", "Flagged", "UnfinishedExtractionsError",
           "check_extractions", "reasons"]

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
#: How long a clip is, in seconds.
CLIP_SECONDS = 20

#: The measures the recordings are compared on: each scalar, how it is shown, and how a recording that stands
#: out on it is described. Speed is a scalar in mm per frame, shown per second.
MEASURES: tuple[dict, ...] = (
    {"key": "area_mm", "label": "Mouse area", "unit": "mm²", "per_second": False,
     "high": "Looks bigger", "low": "Looks smaller"},
    {"key": "length_mm", "label": "Mouse length", "unit": "mm", "per_second": False,
     "high": "Looks longer", "low": "Looks shorter"},
    {"key": "height_ave_mm", "label": "Mouse height", "unit": "mm", "per_second": False,
     "high": "Looks taller", "low": "Looks flatter"},
    {"key": "velocity_2d_mm", "label": "Speed", "unit": "mm/s", "per_second": True,
     "high": "Moves faster", "low": "Moves slower"},
)

#: The reasons that are a share of a recording's frames, in the order they are given: the flag
#: ``moseq2_app.roi.validation`` sets, and its sentence (W24).
_SHARES = (
    ("dropped_frames", "{}% of its frames are missing"),
    ("missing", "The mouse isn't found in {}% of its frames"),
    ("stationary", "The mouse barely moves in {}% of its frames"),
    ("size_anomaly", "The mouse looks very small in {}% of its frames"),
    ("corrupted", "{}% of its frames couldn't be measured"),
)
#: The reason for a recording whose first frames hold no mouse (W24).
NO_MOUSE = "No mouse in its first frames"

#: The chart's colours: the GUI's amber for a flagged recording, a grey for the rest.
_FLAGGED_COLOUR, _OTHER_COLOUR = "#fab219", "#8c8c8c"


@dataclass(frozen=True)
class Flagged:
    """A recording that extracted unusually: its session key, why, and its clip (None without a movie)."""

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


class UnfinishedExtractionsError(ExpectedError):
    """Diagnostics compares every recording, and some have no extraction yet (W25)."""

    def __init__(self, keys: Sequence[str]):
        self.keys = list(keys)
        n = len(self.keys)
        super().__init__(
            f"Diagnostics compares every recording, and {n} {'hasn' if n == 1 else 'haven'}'t finished extracting: "
            f"{', '.join(self.keys)}.",
            fix="wait for Extract to finish, or run it again for the ones that failed, then run this cell again.",
            command_line_fix="wait for `moseq2 extract` to finish, or run it again for the ones that failed, then "
                             "run `moseq2 check-extractions` again.")


# ------------------------------------------------------------------ the reasons


def _percent(share: float) -> int:
    """``share`` as a whole percentage that never says all or none of something that is neither."""
    percent = round(100 * share)
    return min(max(percent, 1), 99) if 0 < share < 1 else percent


def reasons(flags: Mapping, *, standing_out: str | None = None, higher: bool = True,
            no_mouse: bool = False) -> list[str]:
    """Why a recording was flagged, as plain sentences in a fixed order (W24).

    ``flags`` is its status from ``moseq2_app.roi.validation``: ``scalar_anomaly`` True when the outlier test
    flagged it, and each share flag a share of its frames, or False. ``standing_out`` is the key of the measure
    (``MEASURES``) it stands out on most, above the others when ``higher``; ``no_mouse`` says its first frames
    hold no mouse.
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
        found.append(NO_MOUSE)
    return found


def _standing_out(values: Mapping[str, Mapping[str, float]], key: str) -> tuple[str, bool]:
    """The measure ``key`` stands out on most among the recordings in ``values``, by how many standard deviations
    it lies from their mean, and whether it lies above."""
    best, best_z = MEASURES[0]["key"], 0.0
    for measure in MEASURES:
        column = np.array([v[measure["key"]] for v in values.values()], dtype=float)
        column = column[np.isfinite(column)]
        value = values[key][measure["key"]]
        if len(column) < 2 or not math.isfinite(value) or column.std() == 0:
            continue
        z = (value - column.mean()) / column.std()
        if abs(z) > abs(best_z):
            best, best_z = measure["key"], z
    return best, best_z >= 0


# ------------------------------------------------------------------ the step


def check_extractions(project: Project, *, settings: Mapping | None = None, reuse_saved: bool = False,
                      reporter: Reporter | None = None) -> Diagnostics:
    """Compare every extracted recording of ``project`` and say which extracted unusually (module docstring).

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

    from moseq2_app.roi import validation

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
    clips = _clips(project, run, {key: extracted[key].with_suffix(".mp4") for key, _ in found},
                   {key: bookkeeping.sessions[key].folder for key, _ in found})
    flagged = [Flagged(key=key, reasons=why, clip=clips.get(key)) for key, why in found]
    figure, flagged_file = _save(project, run, folder, values, flagged)
    return Diagnostics(values=values, flagged=flagged, figure=figure, flagged_file=flagged_file)


#: Extraction diagnostics' status lines that are its own, in W43's form (Claude's drafts): what the last run found
#: while it is up to date, and why it waits while no session is listed yet.
DIAGNOSTICS_FLAGGED = "{n} of {total} recordings extracted unusually."
DIAGNOSTICS_FINE = "Every recording extracted as expected."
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
            found.append(Reason("added", ("added", tuple(added)),
                                NOT_COMPARED.format(names=named([walk.label(key) for key in added],
                                                                len(extracted))), STEP))
        if gone:
            found.append(Reason("left out", ("no longer listed", tuple(gone)),
                                NO_LONGER_LISTED.format(names=named([walk.label(key) for key in gone])), STEP))
        return found

    return Output(
        path=flagged, noun="the comparison", since="the recordings were compared", record=record,
        files=[folder / f"{FIGURE}.png", folder / f"{FIGURE}.pdf", *clips], whose="Extraction diagnostics' settings",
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


def _clips(project: Project, run, movies: Mapping[str, Path], folders: Mapping[str, str]) -> dict[str, Path]:
    """A clip of each of ``movies`` that exists, named after its session's folder, in ``_diagnostics/clips``;
    every other file there is removed."""
    folder = Path(project.folder) / FOLDER / CLIPS
    clips, names = {}, set()
    for key, movie in movies.items():
        if not movie.is_file():
            continue
        name = PurePosixPath(folders[key]).name
        while name in names:
            name = f"{name}_"
        names.add(name)
        clips[key] = _clip(project, movie, folder / f"{name}.mp4")
    if folder.is_dir():
        kept = {clip.stem for clip in clips.values()}
        for path in folder.iterdir():
            if path.is_file() and path.stem not in kept:
                path.unlink()
    return clips


def _clip(project: Project, movie: Path, clip: Path) -> Path:
    """``clip``, cut from ``movie`` unless it already was and the movie is unchanged since; its record beside it."""
    from moseq2_common.records import read_record, start_record, unchanged, write_sidecar

    if clip.is_file():
        try:
            if unchanged(read_record(clip)["inputs"][0], movie):
                return clip
        except Exception:  # noqa: BLE001 -- a clip without a readable record is cut again
            pass
    clip.parent.mkdir(parents=True, exist_ok=True)
    run = start_record(STEP, {"seconds": CLIP_SECONDS}, [movie], project=project)
    start = write_clip(movie, clip)
    write_sidecar(clip, run.finish({"files": [relative_path(project, clip)], "start_seconds": start}))
    return clip


def _length(container, stream, rate: Fraction) -> float | None:
    """A movie's length in seconds, from its stream, its container or its frame count."""
    if stream.duration is not None and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        return container.duration / 1_000_000
    if stream.frames:
        return stream.frames / float(rate)
    return None


def write_clip(movie: str | Path, clip: str | Path, seconds: float = CLIP_SECONDS) -> float:
    """Write ``seconds`` from the middle of ``movie`` to ``clip`` (all of it when it is shorter), for a browser:
    H.264 in 4:2:0, its index first, its width and height even. Returns where the clip starts in the movie, in
    seconds."""
    import av

    from moseq2_common.records import atomic_output, partial_name
    from moseq2_common.video import VideoWriter

    with av.open(str(movie)) as source:
        stream = source.streams.video[0]
        rate = stream.average_rate or stream.base_rate or Fraction(30)
        length = _length(source, stream, rate)
        start = max(0.0, (length - seconds) / 2) if length else 0.0
        if start > 0:
            source.seek(int(start / stream.time_base), stream=stream)
        wanted = round(seconds * rate)
        width, height = stream.codec_context.width // 2 * 2, stream.codec_context.height // 2 * 2
        early = start - 0.5 / float(rate)
        with atomic_output(clip, partial_name(clip)) as temporary:
            writer = VideoWriter(temporary, "h264", "yuv420p", (width, height), rate, 2)
            try:
                written = 0
                for frame in source.decode(stream):
                    if frame.time is not None and frame.time < early:
                        continue
                    writer.write(frame.to_ndarray(format="rgb24")[:height, :width], format="rgb24")
                    written += 1
                    if written >= wanted:
                        break
            finally:
                writer.communicate()
    return start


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
