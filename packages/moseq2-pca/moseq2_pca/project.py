"""The PCA steps in a project: the project layer.

Two steps, each run in a project (``moseq2_common.project.Project``) by the
``moseq2`` command and the notebook alike, with the same settings:

- ``train_pca`` learns the components from the project's extractions and writes
  them to ``_pca/pca.h5``, with its figures (``_pca/pca_components``,
  ``_pca/pca_scree``); when Setup names a model fitted before
  (``moseq2_common.trained``), it copies that model's PCA there instead
  (``adopt_pca``);
- ``scores_and_changepoints`` describes every frame by those components
  (``_pca/pca_scores.h5``), then finds the changepoints (``_pca/changepoints.h5``,
  with ``_pca/changepoints_dist`` and ``_pca/changepoints_example``), in one run.

Each takes ``settings`` typed for the run (by the GUI's controls or as the
command's options): they are saved before the run, the step's settings into
``config.yaml``'s ``pca`` section and where it runs into its ``computing`` block
(``computing.train-pca``, ``computing.scores-and-changepoints``); a one-run switch
(``verbose``) applies to this run only. The step then runs on ``config.yaml``.
A step holds its lock in the project while it runs (``step_lock``), so a second
start, in another notebook or on the command line, is refused saying where the
first started.

A step stops at its reporter's next checkpoint once asked to (the GUI's Stop,
``moseq2_common.report.checkpoint``), or at Ctrl-C: each output is written
whole or not at all (``moseq2_common.records.atomic_outputs``), so the outputs
from before are kept, and the settings the run saved are put back as they were
before it. Scores and changepoints writes its two outputs one after the other,
so a run stopped while it finds the changepoints keeps the new scores and the
changepoints from before.

Each step reads the sessions the project's ``moseq2-project.yaml`` lists
(``moseq2_common.bookkeeping.session_index``), the same list the model and
analysis steps use, less those ``config.yaml``'s ``exclude`` lists, in the order
they were recorded. It starts the run's record with the project
(``start_record``), so the record names the project folder, lists ``config.yaml``,
describes each input relative to the project folder and notes the sessions used
and left out. It calls the file layer (``moseq2_pca.steps``) with the
extractions and that record, and records the file the step wrote in
``moseq2-project.yaml`` as the project's components, scores or changepoints.
Scores and changepoints reads the components ``moseq2-project.yaml`` names (or
``components_file``, such as another project's, R25).

Each step first runs the checks that only stop it: that the project was not made
by MoSeq2 1.5.0 or earlier (``check_not_old``), that ``moseq2-project.yaml``
lists sessions and can be read (``NoSessionsError``), and, for scores and
changepoints, that the components were trained with the settings
``config.yaml`` sets (``check_trained_settings``). Scores and changepoints on the
project's own components then asks, while Train PCA is out of date, whether to go
ahead with the components as they are: it raises
``moseq2_common.project.EarlierOutOfDate`` before saving anything, and the caller
answers by calling again with ``even_if_out_of_date`` (decision 9). When a step
would then write over an output that already exists and its ``overwrite_pca_*``
setting is off, it raises ``moseq2_common.project.OverwriteNeeded`` before saving
anything; the caller answers by calling again with ``replace_existing``.

``adopt_pca`` copies the PCA of a model fitted before to ``_pca/pca.h5`` with
its figures, under a record of its own (step ``adopt-pca``) that names the
source among its inputs and in its notes, and writes the settings it was trained
with into ``config.yaml``'s ``pca`` section, so Scores and changepoints runs on
it unchanged. It stops before copying when the source is missing, is this
project's own PCA, is not a PCA this version can use, or was trained on crops of
another size than the project's ``crop_size`` (W53).

``status`` says whether each step's output is up to date with the project, and
why not; ``train_pca_results`` and ``scores_results`` are what the GUIs draw.

The file layer is reached through its module (``steps.train_pca``), never by a
name imported from it.
"""

from __future__ import annotations

import base64
import io
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from os.path import abspath
from pathlib import Path

import h5py
import numpy as np

from moseq2_common import capture, records, report
from moseq2_common.changepoints import read_changepoints
from moseq2_common.clock import time_of_day
from moseq2_common.bookkeeping import BookkeepingError, load, relative_path, resolve_path, session_index, \
    sessions_folder, update
from moseq2_common.errors import StepStopped
from moseq2_common.options import Options, read_config, read_settings, save_settings, setting_fields
from moseq2_common.project import (OutOfDateEarlier, Project, StepStatus, check_not_old, earlier_out_of_date,
                                   going_ahead, settings_files, step_lock)
from moseq2_common.records import Record, read_record, unchanged
from moseq2_common.report import Reporter, reporting
from moseq2_common.trained import (ADOPT_STEP, SETTINGS_BEFORE, TrainedModel, missing_pca, own_file, project_of,
                                   settings_before_copy, trained)
from moseq2_common.yaml import read_yaml, write_config
from moseq2_pca import steps
from moseq2_pca.helpers.data import TRAINED_SETTINGS, TrainedSettingsError, read_trained_settings
from moseq2_pca.options import (PCA_STAGE, ApplyPCAOptions, ChangepointsOptions, ScoresComputing, TrainPCAComputing,
                                TrainPCAOptions)

__all__ = ["ADOPT_STEP", "CHANGEPOINTS_EXAMPLE", "PCA_FOLDER", "PROJECT_COMPONENTS_ADVICE", "CropSizeError",
           "NoSessionsError", "NotAPCAError", "ScoresResult", "StepStatus", "adopt_pca", "changepoints_path",
           "check_trained_settings", "components_path", "recorded_paths", "scores_and_changepoints", "scores_path",
           "scores_results", "status", "train_pca", "train_pca_results"]

#: The folder in the project the PCA steps write to, and the files they write there.
PCA_FOLDER = "_pca"
COMPONENTS = "pca.h5"
SCORES = "pca_scores.h5"
CHANGEPOINTS = "changepoints.h5"
#: The figure of a few seconds of one recording with its changepoints, beside the changepoints.
CHANGEPOINTS_EXAMPLE = "changepoints_example"

#: What to do about the project's components when they are unusable.
PROJECT_COMPONENTS_ADVICE = "Train PCA again (`moseq2 train-pca`, or the notebook's Train PCA step)."


class NoSessionsError(BookkeepingError):
    """The project's ``moseq2-project.yaml`` lists no sessions yet or cannot be read, so a step that reads the
    project's sessions has none to read."""


@dataclass(frozen=True)
class ScoresResult:
    #: The scores file; None when an existing one was kept (overwrite declined).
    scores_file: Path | None
    #: The changepoints file; None when none was written.
    changepoints_file: Path | None


# ------------------------------------------------------------------------------- sessions and records


@dataclass(frozen=True)
class _Sessions:
    #: (session key, extraction ``.h5``) of each session read, in the order to read them (recording order).
    pairs: list
    #: The session keys ``exclude`` left out.
    left_out: list

    @property
    def files(self) -> list[str]:
        return [h5 for _, h5 in self.pairs]


def _check_sessions(project: Project) -> None:
    """Stop with ``NoSessionsError`` when ``project``'s ``moseq2-project.yaml`` lists no sessions yet or cannot be
    read."""
    try:
        sessions_folder(project)
    except BookkeepingError as error:
        raise NoSessionsError(str(error)) from None


def _sessions(project: Project, *, quiet: bool = False) -> _Sessions:
    """The sessions ``project``'s bookkeeping file lists, less ``config.yaml``'s ``exclude``. Stops with
    ``NoSessionsError`` when it lists none or cannot be read, and when ``exclude`` leaves none. The lines
    reading them gives (the sessions left out, a name that is not a session) are status lines of the running
    step, or nothing when ``quiet``."""
    _check_sessions(project)
    printed = io.StringIO()
    capture.install()
    with capture.captured(report.current(), printed):  # this thread's printing only, never another cell's
        index = session_index(project)
    if not quiet:
        for line in printed.getvalue().splitlines():
            if line.strip():
                report.current().status(line)
    files = index["files"]
    if not files:
        raise BookkeepingError(
            f"Every session in {project.bookkeeping_file} is listed under exclude in {project.config_file}, so "
            f"there is nothing for PCA to read. Include at least one recording again in Setup's recording list "
            "(or with `moseq2 setup --include`)."
        )
    return _Sessions([(f["key"], f["path"][0]) for f in files], list(index.get("excluded") or {}))


def _start_record(step: str, opts, sessions: _Sessions, *files: str | None, project: Project,
                  computing=None) -> Record:
    """The record of ``step``: its inputs ``project``'s ``config.yaml``, the ``files`` that are not None, then the
    extractions of ``sessions``, noting the sessions used, those left out, and where it ran."""
    record = records.start_record(
        step, opts, [*settings_files(project, session_config=False), *[f for f in files if f],
                     *steps.extraction_inputs(sessions.files)], project=project)
    record.note("sessions", [key for key, _ in sessions.pairs])
    record.note("exclude", sessions.left_out)
    if computing is not None:
        record.note("computing", computing.settings())
    return record


def recorded_paths(project: Project | None) -> dict[str, str]:
    """The components, scores and changepoints files the project's bookkeeping file names (``pca_file``,
    ``pca_file_scores``, ``changepoint_file``); empty outside a project."""
    if project is None:
        return {}
    stored = load(project).pca
    names = {'components': 'pca_file', 'scores': 'pca_file_scores', 'changepoints': 'changepoint_file'}
    return {names[output]: str(resolve_path(project, path)) for output, path in stored.items() if output in names}


def _output(project: Project, name: str) -> Path:
    return Path(project.folder) / PCA_FOLDER / name


def components_path(project: Project) -> Path:
    """The project's components: those ``moseq2-project.yaml`` names, else ``_pca/pca.h5``."""
    return Path(recorded_paths(project).get("pca_file") or _output(project, COMPONENTS))


def scores_path(project: Project) -> Path:
    """The project's scores: those ``moseq2-project.yaml`` names, else ``_pca/pca_scores.h5``."""
    return Path(recorded_paths(project).get("pca_file_scores") or _output(project, SCORES))


def changepoints_path(project: Project) -> Path:
    """The project's changepoints: those ``moseq2-project.yaml`` names, else ``_pca/changepoints.h5``."""
    return Path(recorded_paths(project).get("changepoint_file") or _output(project, CHANGEPOINTS))


def _record(project, output, written):
    """Record ``written`` as the project's PCA ``output`` (``components``, ``scores``, ``changepoints``)."""
    if written is None:
        return

    def change(bookkeeping):
        bookkeeping.pca[output] = relative_path(project, written)

    update(project, change)


# ------------------------------------------------------------------------------- settings


def _shown(value):
    """A setting's value as config.yaml writes it."""
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_shown(v) for v in value) + "]"
    return str(value)


def _same(setting, trained, configured):
    """Whether two values of ``setting`` are the same once read as Train PCA reads them."""
    def plain(value):
        value = getattr(TrainPCAOptions.resolve(config={setting: value}), setting)
        return list(value) if isinstance(value, tuple) else value
    return plain(trained) == plain(configured)


def check_trained_settings(components_file: str, project: Project) -> None:
    """Stop when ``project``'s ``config.yaml`` sets a setting the components were trained with to another value.

    Each of ``TRAINED_SETTINGS`` that the ``pca`` section sets is compared with the value the components in
    ``components_file`` carry. Nothing is checked when either file does not exist yet, or when the components
    cannot be opened (the step's input check then says what is wrong with them). Prints nothing.
    """
    if not Path(components_file).is_file() or not Path(project.config_file).is_file():
        return
    section = read_config(project.config_file).get("pca") or {}
    configured = {key: section[key] for key in TRAINED_SETTINGS if section.get(key) is not None}
    if not configured:
        return
    try:
        trained = read_trained_settings(components_file)
    except OSError:
        return
    differ = [
        f"The PCA components in {components_file} were trained with {key} {_shown(trained[key])}, but the pca "
        f"section of {project.config_file} sets {_shown(value)}. Scores and changepoints must use the trained "
        f"value: set {key} back to {_shown(trained[key])} in {project.config_file}, or train PCA again with these "
        "settings."
        for key, value in configured.items() if not _same(key, trained[key], value)
    ]
    if differ:
        raise TrainedSettingsError("\n".join(differ))


def _names(cls: type[Options]) -> set[str]:
    return {f.name for f in fields(cls)}


def _resolve(project: Project, cls: type[Options], typed: Mapping):
    """``cls`` resolved from ``project``'s ``config.yaml`` (its ``computing`` block for a computing class), with
    what was typed for the run over it."""
    stage = () if cls.SECTION == "computing" else PCA_STAGE
    config = read_settings(project.config_file, cls, stage_classes=stage)
    return cls.resolve(config=config, explicit={k: v for k, v in typed.items() if k in _names(cls)})


def _check_typed(typed: Mapping, classes: Sequence[type[Options]], step: str) -> None:
    unknown = sorted(set(typed) - set().union(*(_names(cls) for cls in classes)))
    if unknown:
        raise TypeError(f"{step} has no setting {', '.join(map(repr, unknown))}.")


#: What a setting held before a run saved it, when ``config.yaml`` did not hold it.
_ABSENT = object()


def _block(data: dict, cls: type[Options], *, make: bool = False) -> dict | None:
    """The mapping of ``data``, ``config.yaml`` as read, that holds ``cls``'s settings (``computing.<STEP>`` for a
    computing class); with ``make``, made a plain mapping in place, else None when there is none."""
    def child(parent, key):
        value = parent.get(key)
        if not isinstance(value, Mapping):
            if not make:
                return None
            value = {}
        if make:
            value = parent[key] = dict(value)
        return value

    if cls.SECTION == "":
        return data
    if cls.SECTION == "computing":
        computing = child(data, "computing")
        return None if computing is None else child(computing, cls.STEP)
    return child(data, cls.SECTION)


def _save(project: Project, classes: Sequence[type[Options]], typed: Mapping) -> list:
    """Save the settings ``typed`` for a run: each class's into its section (a setting two classes share, once);
    one-run switches are not saved. What each setting saved held before (``_put_back``)."""
    data = read_config(project.config_file)
    before = []
    remaining = dict(typed)
    for cls in classes:
        mine = {name: remaining.pop(name) for name in list(remaining) if name in _names(cls)}
        block = _block(data, cls) or {}
        before += [(cls, name, block.get(name, _ABSENT)) for name in mine if name in setting_fields(cls)]
        if mine:
            save_settings(project, cls, {name: list(value) if isinstance(value, tuple) else value
                                         for name, value in mine.items()})
    return before


def _put_back(project: Project, before: list) -> None:
    """Put the settings a run saved back as they were before it (``_save``'s answer)."""
    if not before:
        return
    data = read_config(project.config_file)
    for cls, name, value in before:
        block = _block(data, cls, make=True)
        if value is _ABSENT:
            block.pop(name, None)
        else:
            block[name] = value
    path = Path(project.config_file)
    temporary = path.with_name(f".{path.name}.tmp")
    write_config(data, str(temporary))
    os.replace(temporary, path)


# ------------------------------------------------------------------------------- the steps


#: The settings ``train_pca`` takes, by the class whose section saves them.
TRAIN_CLASSES = (TrainPCAOptions, TrainPCAComputing)
#: The settings ``scores_and_changepoints`` takes.
SCORES_CLASSES = (ApplyPCAOptions, ChangepointsOptions, ScoresComputing)


def train_pca(project: Project, *, settings: Mapping | None = None, replace_existing: bool | None = None,
              reporter: Reporter | None = None) -> steps.TrainPCAResult:
    """Train PCA in ``project`` on its sessions; write ``_pca/pca.h5`` and its figures and record it as the
    project's components (module docstring).

    ``settings`` typed for the run are saved first. When ``_pca/pca.h5`` exists and ``overwrite_pca_train`` is
    off, ``replace_existing`` decides (None: raise ``OverwriteNeeded`` before anything is saved). When Setup
    names a model fitted before, the step is ``adopt_pca`` on that model's PCA.
    """
    typed = dict(settings or {})
    _check_typed(typed, TRAIN_CLASSES, "Train PCA")
    with reporting(reporter):
        check_not_old(project.folder)
        named = trained(project)
        if named is not None:
            return adopt_pca(project, named, settings=typed, replace_existing=replace_existing)
        opts = _resolve(project, TrainPCAOptions, typed)
        computing = _resolve(project, TrainPCAComputing, typed)
        _check_sessions(project)
        output = _output(project, COMPONENTS)
        if steps.keep_existing(output, opts.overwrite_pca_train, replace_existing, step="train_pca",
                               option="overwrite_pca_train"):
            return steps.TrainPCAResult(components_file=None)
        with step_lock(project, "train-pca"):
            return _train(project, opts, computing, typed, output)


def _train(project, opts, computing, typed, output) -> steps.TrainPCAResult:
    """``train_pca``'s work, once nothing stops it and its lock is held."""
    before = _save(project, TRAIN_CLASSES, typed)
    try:
        sessions = _sessions(project)
        steps.check_extractions("train-pca", sessions.files)
        record = _start_record("train-pca", opts, sessions, project=project, computing=computing)
        result = steps.train_pca(sessions.files, str(output), opts, computing=computing, record=record,
                                 replace_existing=True)
    except (StepStopped, KeyboardInterrupt):
        _put_back(project, before)
        raise
    _record(project, "components", result.components_file)
    return result


class NotAPCAError(records.StepInputError, ValueError):
    """The file Setup names as the PCA of a model fitted before is not a PCA this version can use."""


class CropSizeError(TrainedSettingsError):
    """The PCA of a model fitted before was trained on crops of another size than the project's (W53)."""


def adopt_pca(project: Project, named: TrainedModel, *, settings: Mapping | None = None,
              replace_existing: bool | None = None, reporter: Reporter | None = None) -> steps.TrainPCAResult:
    """Train PCA when Setup names a model fitted before: copy its PCA, ``named.pca``, to ``_pca/pca.h5`` with its
    figures and record the copy as the project's components (module docstring).

    The checks that stop it run first: the PCA exists (W54), is not this project's own, is a PCA this version
    can use, and was trained on the project's crop size (W53). ``settings`` typed for the run are then saved, and
    the settings the PCA was trained with over them. When ``_pca/pca.h5`` exists and ``overwrite_pca_train`` is
    off, ``replace_existing`` decides (None: raise ``OverwriteNeeded`` before anything is saved).
    """
    typed = dict(settings or {})
    _check_typed(typed, TRAIN_CLASSES, "Train PCA")
    with reporting(reporter):
        source = Path(named.pca)
        output = _output(project, COMPONENTS)
        trained_settings = _check_source(project, named, output)
        opts = _resolve(project, TrainPCAOptions, typed)
        if steps.keep_existing(output, opts.overwrite_pca_train, replace_existing, step="train_pca",
                               option="overwrite_pca_train"):
            return steps.TrainPCAResult(components_file=None)
        with step_lock(project, "train-pca"):
            return _adopt(project, named, source, output, typed, trained_settings)


def _check_source(project: Project, named: TrainedModel, output: Path) -> dict:
    """Stop when ``named.pca``, the PCA of the model Setup names, cannot be used in ``project``; the settings it
    was trained with."""
    source = Path(named.pca)
    if not source.is_file():
        raise missing_pca(source, named=named.pca_named)
    if source.resolve() in (output.resolve(), components_path(project).resolve()):
        raise own_file(source, "PCA")
    try:
        with h5py.File(source, "r") as f:
            pixels = int(f["components"].shape[1])
    except (OSError, KeyError, IndexError, TypeError):
        raise NotAPCAError(
            f"{source} isn't a PCA: it has no components a MoSeq2 PCA holds.",
            fix="find `pca.h5` in the `_pca` folder of the project the model was fitted in, and set it as Its PCA "
                "in Setup (`moseq2 setup --trained-pca PATH`).") from None
    try:
        trained_settings = read_trained_settings(str(source))
    except TrainedSettingsError:
        raise TrainedSettingsError(
            f"The PCA at {source} doesn't say which settings it was trained with (filters, height range, "
            "missing-data PCA), so these recordings can't be scored the way the model's were. It was trained by "
            "MoSeq2 1.5.0 or earlier.",
            fix=f"train PCA again in {project_of(source)} and fit its model again with this version, then name "
                "that model in Setup (`moseq2 setup --trained-model PATH`).") from None
    crop = (read_config(project.config_file).get("extract") or {}).get("crop_size")
    if isinstance(crop, (list, tuple)) and len(crop) == 2 and int(crop[0]) * int(crop[1]) != pixels:
        raise _crop_size_error(project, source, pixels, (int(crop[0]), int(crop[1])))
    return trained_settings


def _crop_size_error(project: Project, source: Path, pixels: int, crop: tuple[int, int]) -> CropSizeError:
    """W53: the PCA at ``source`` was trained on crops of ``pixels`` pixels, and ``project`` crops to ``crop``. The
    non-square and unknown forms are Claude's drafts, for John."""
    here = f"{crop[0]} × {crop[1]}"
    shape = _trained_crop(source, pixels)
    if shape is None:
        model_config = project_of(source) / "config.yaml"
        return CropSizeError(
            f"The PCA at {source} was trained on crops of {pixels} pixels, and this project crops to {here} "
            f"({crop[0] * crop[1]} pixels).",
            fix=f"set `crop_size` in the extract section of {project.config_file} to the crop size the model's "
                f"recordings were extracted with (`crop_size` in {model_config}) and extract again, so the "
                "recordings match the model.")
    rows, columns = shape
    if rows == columns:
        return CropSizeError(
            f"The PCA at {source} was trained on {rows} × {rows} pixel crops, and this project crops to {here}.",
            fix=f"set the crop size to {rows} pixels in Extract's More settings (`crop_size` in "
                f"{project.config_file}) and extract again, so the recordings match the model.")
    return CropSizeError(
        f"The PCA at {source} was trained on {rows} × {columns} pixel crops, and this project crops to {here}.",
        fix=f"set `crop_size` to [{rows}, {columns}] in the extract section of {project.config_file} and extract "
            "again, so the recordings match the model.")


def _frames_shape(path: Path) -> tuple[int, ...] | None:
    """The shape of one frame of the extraction at ``path``; None when it can't be read."""
    try:
        with h5py.File(path, "r") as f:
            return tuple(int(n) for n in f["frames"].shape[1:])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _trained_crop(source: Path, pixels: int) -> tuple[int, int] | None:
    """The crop size, (rows, columns), the PCA at ``source`` was trained on, ``pixels`` pixels in all: that of the
    first extraction its record names that can be read (at its path, else at its path in the PCA's project), else
    the ``crop_size`` of the PCA's project, else a square; None when none of them has that many pixels."""
    folder = project_of(source)
    candidates = []
    try:
        inputs = read_record(source).get("inputs") or []
    except Exception:  # noqa: BLE001 -- a PCA whose record can't be read names no extractions
        inputs = []
    for item in inputs:
        if isinstance(item, Mapping) and str(item.get("path", "")).endswith(".h5"):
            places = [Path(item["path"])] + ([folder / item["relative_path"]] if item.get("relative_path") else [])
            shape = next(filter(None, map(_frames_shape, places)), None)
            if shape is not None:
                candidates.append(shape)
                break
    try:
        crop = ((read_yaml(str(folder / "config.yaml")) or {}).get("extract") or {}).get("crop_size")
    except Exception:  # noqa: BLE001 -- a project whose config.yaml can't be read names no crop size
        crop = None
    if isinstance(crop, (list, tuple)) and len(crop) == 2:
        candidates.append((int(crop[0]), int(crop[1])))
    side = int(round(np.sqrt(pixels)))
    candidates.append((side, side))
    return next((shape for shape in candidates if len(shape) == 2 and shape[0] * shape[1] == pixels), None)


def _adopt(project, named, source, output, typed, trained_settings) -> steps.TrainPCAResult:
    """``adopt_pca``'s work, once nothing stops it and its lock is held. The record notes what the ``pca``
    section held of each trained setting before the copy (``SETTINGS_BEFORE``), for Setup to put back when it goes
    back to learning the syllables (``moseq2_common.trained.restore_learned_settings``)."""
    import shutil

    before = settings_before_copy(project)
    _save(project, TRAIN_CLASSES, typed)
    save_settings(project, TrainPCAOptions, trained_settings)
    record = records.start_record(ADOPT_STEP, trained_settings,
                                  [*settings_files(project, session_config=False), str(source)], project=project)
    record.note("source", str(source))
    record.note("model", str(named.model))
    record.note(SETTINGS_BEFORE, {key: before[key] for key in trained_settings if key in before})
    stem = output.with_suffix("")
    figures = [(figure, suffix) for figure in steps.TRAIN_FIGURES for suffix in (".png", ".pdf")
               if Path(f"{source.with_suffix('')}{figure}{suffix}").is_file()]
    record_suffixes = sorted({f"{figure}.yaml" for figure, _ in figures})
    output.parent.mkdir(parents=True, exist_ok=True)
    with records.atomic_outputs(stem, (".h5", *[f"{f}{s}" for f, s in figures], *record_suffixes)) as temporary:
        partial = Path(f"{temporary}.h5")
        shutil.copyfile(source, partial)
        for figure, suffix in figures:
            shutil.copyfile(f"{source.with_suffix('')}{figure}{suffix}", f"{temporary}{figure}{suffix}")
        with h5py.File(partial, "a") as f:
            arrays = {}
            f.visititems(lambda name, node: arrays.setdefault(name, node)
                         if isinstance(node, h5py.Dataset) and not name.startswith("metadata") else None)
            finished = record.finish({**arrays, "files": [str(output), *[f"{stem}{f}{s}" for f, s in figures]]})
            records.write_h5_record(f, finished)
        for suffix in record_suffixes:
            Path(f"{temporary}{suffix}").write_text(records.record_text(finished))
    for figure in steps.TRAIN_FIGURES:
        if not any(name == figure for name, _ in figures):
            for suffix in (".png", ".pdf", ".yaml"):
                Path(f"{stem}{figure}{suffix}").unlink(missing_ok=True)
    _record(project, "components", output)
    report.current().status(f"Copied the PCA from {project_of(source)} to {output}, and the settings it was "
                            f"trained with to the pca section of {project.config_file}.")
    return steps.TrainPCAResult(components_file=output)


def scores_and_changepoints(project: Project, *, settings: Mapping | None = None, components_file: str | None = None,
                            replace_existing: bool | None = None, even_if_out_of_date: bool | None = None,
                            reporter: Reporter | None = None) -> ScoresResult:
    """Compute the PC scores of ``project``'s sessions, then their changepoints, in one run; write
    ``_pca/pca_scores.h5``, ``_pca/changepoints.h5`` and their figures, and record both in the project (module
    docstring).

    The components are ``components_file`` when given (such as another project's), else the project's
    (``components_path``). With the project's, while Train PCA is out of date, ``even_if_out_of_date`` decides
    whether to go ahead with them as they are (None: raise ``EarlierOutOfDate`` before anything is saved; False:
    nothing is computed). ``settings`` typed for the run are saved first. When ``_pca/pca_scores.h5`` exists and
    ``overwrite_pca_apply`` is off, ``replace_existing`` decides (None: raise ``OverwriteNeeded`` before anything
    is saved); kept, nothing is computed.
    """
    typed = dict(settings or {})
    _check_typed(typed, SCORES_CLASSES, "Scores and changepoints")
    with reporting(reporter):
        check_not_old(project.folder)
        apply_opts = _resolve(project, ApplyPCAOptions, typed)
        changepoint_opts = _resolve(project, ChangepointsOptions, typed)
        computing = _resolve(project, ScoresComputing, typed)
        _check_sessions(project)
        components = str(components_file or components_path(project))
        check_trained_settings(components, project)
        if components_file is None and not going_ahead(earlier_out_of_date(project, "scores-and-changepoints"),
                                                       even_if_out_of_date):
            return ScoresResult(scores_file=None, changepoints_file=None)
        scores_output = _output(project, SCORES)
        if steps.keep_existing(scores_output, apply_opts.overwrite_pca_apply, replace_existing, step="apply_pca",
                               option="overwrite_pca_apply"):
            return ScoresResult(scores_file=None, changepoints_file=None)
        with step_lock(project, "scores-and-changepoints"):
            return _scores(project, apply_opts, changepoint_opts, computing, typed, components, scores_output)


def _scores(project, apply_opts, changepoint_opts, computing, typed, components, scores_output) -> ScoresResult:
    """``scores_and_changepoints``' work, once nothing stops it and its lock is held. Stopped before the scores
    are written, every setting the run saved is put back; once they are, those of the changepoints and where it
    runs, since the scores kept were computed with the rest."""
    before = _save(project, SCORES_CLASSES, typed)
    try:
        sessions = _sessions(project)
        steps.check_extractions("apply-pca", sessions.files, (components, PROJECT_COMPONENTS_ADVICE))
        record = _start_record("apply-pca", apply_opts, sessions, components, project=project, computing=computing)
        scores = steps.apply_pca(sessions.files, components, str(scores_output), apply_opts, computing=computing,
                                 record=record, replace_existing=True, components_advice=PROJECT_COMPONENTS_ADVICE)
    except (StepStopped, KeyboardInterrupt):
        _put_back(project, before)
        raise
    _record(project, "scores", scores.scores_file)
    if scores.scores_file is None:
        return ScoresResult(scores_file=None, changepoints_file=None)
    try:
        record = _start_record("compute-changepoints", changepoint_opts, sessions, components,
                               str(scores.scores_file), project=project, computing=computing)
        changepoints = steps.compute_changepoints(
            sessions.files, components, str(_output(project, CHANGEPOINTS)), changepoint_opts,
            scores_file=str(scores.scores_file), computing=computing, record=record,
            components_advice=PROJECT_COMPONENTS_ADVICE)
    except (StepStopped, KeyboardInterrupt):
        _put_back(project, [(cls, name, value) for cls, name, value in before if cls is not ApplyPCAOptions])
        raise
    _record(project, "changepoints", changepoints.changepoints_file)
    if changepoints.changepoints_file is not None:
        _save_example(project, changepoints.changepoints_file)
    return ScoresResult(scores_file=scores.scores_file, changepoints_file=changepoints.changepoints_file)


# ------------------------------------------------------------------------------- status


#: What each status says (Claude's drafts, for John).
NOT_RUN = "Not run yet."
WAITING_STALE = "Waiting for Train PCA, which is out of date. Run it again first."
WAITING_NONE = "Waiting for Train PCA, which hasn't been run yet. Run it first."
NO_RECORD = "Out of date: nothing records how {it} made."
CURRENT_TRAINED = "Up to date: trained on all {n} included recordings, {when}."
CURRENT_SCORES = "Up to date: computed for all {n} included recordings, {when}."
TRAINED_AGAIN = "Out of date: Train PCA ran again since they were computed."
#: Train PCA's status when Setup names a model fitted before, and after it stops naming one (the first two
#: W56, the rest Claude's drafts, for John).
CURRENT_ADOPTED = "Up to date: uses the PCA from {project}, copied {when}."
OTHER_PCA = "Out of date: Setup names a different PCA."
SOURCE_AGAIN = "Out of date: the PCA from {project} was trained again since it was copied."
TRAINED_HERE = ("Out of date: it was trained on these recordings, and Setup now says to use the PCA of a model "
                "fitted before.")
ADOPTED_IN_LEARN = ("Out of date: it's the PCA from {project}, and Setup now says to learn syllables from these "
                    "recordings.")


def _included(project: Project) -> list[tuple[str, str]]:
    """The (session key, extraction) of each session a step would read now; none when the project lists none."""
    try:
        return _sessions(project, quiet=True).pairs
    except BookkeepingError:
        return []


def _were(keys: Sequence[str], label: Callable[[str], str]) -> str:
    return f"{', '.join(label(key) for key in keys)} {'was' if len(keys) == 1 else 'were'}"


def _input_for(record: Mapping, project: Project, path: str | os.PathLike) -> Mapping | None:
    """The input of ``record`` that is ``path``: by its path relative to the project, else its absolute path."""
    absolute = abspath(path)
    try:
        relative = Path(os.path.relpath(absolute, Path(project.folder).resolve())).as_posix()
    except ValueError:
        relative = None
    for item in record.get("inputs") or []:
        if not isinstance(item, Mapping):
            continue
        if (relative is not None and item.get("relative_path") == relative) or item.get("path") == absolute:
            return item
    return None


def _sessions_changed(record: Mapping, project: Project, included, since: str, label) -> str | None:
    """Why ``record``'s output no longer matches the sessions ``included`` now: one left out, one included again,
    or one extracted again since (``since``); None when none is."""
    notes = record.get("notes") or {}
    recorded = list(notes.get("sessions") or [])
    keys = [key for key, _ in included]
    gone = [key for key in recorded if key not in keys]
    if gone:
        return f"{_were(gone, label)} left out after {since}."
    back = [key for key in keys if key not in recorded]
    if back:
        return f"{_were(back, label)} included again since {since}."
    again = []
    for key, h5 in included:
        entry = _input_for(record, project, h5)
        if entry is None or not Path(h5).is_file() or not unchanged(entry, h5):
            again.append(key)
    if again:
        return f"{_were(again, label)} extracted again since {since}."
    return None


def _settings_changed(project: Project, trained_settings: Mapping) -> list[str]:
    """The ``TRAINED_SETTINGS`` that ``config.yaml`` sets to another value than the components were trained with."""
    configured = _resolve(project, TrainPCAOptions, {})
    return [key for key in TRAINED_SETTINGS if not _same(key, trained_settings[key], getattr(configured, key))]


def _train_status(project: Project, label) -> StepStatus:
    path = components_path(project)
    if not path.is_file():
        return StepStatus("none", NOT_RUN)
    try:
        record = read_record(path)
        trained_settings = read_trained_settings(str(path))
    except Exception:  # noqa: BLE001 -- components a person can't tell the making of are out of date
        return StepStatus("stale", NO_RECORD.format(it="it was"))
    named = trained(project)
    if named is not None:
        return _adopted_status(project, named, record, trained_settings)
    if record.get("step") == ADOPT_STEP:
        source = (record.get("notes") or {}).get("source") or path
        return StepStatus("stale", ADOPTED_IN_LEARN.format(project=project_of(source)))
    why = _sessions_changed(record, project, _included(project), "it was trained", label)
    if why is None:
        changed = _settings_changed(project, trained_settings)
        if changed:
            why = f"its settings changed since it was trained ({', '.join(changed)})."
    if why is not None:
        return StepStatus("stale", f"Out of date: {why}")
    return StepStatus("current", CURRENT_TRAINED.format(n=len(record["notes"]["sessions"]),
                                                        when=time_of_day(record["ended"])))


def _adopted_status(project: Project, named: TrainedModel, record: Mapping, trained_settings: Mapping) -> StepStatus:
    """Train PCA's status when Setup names a model fitted before: whether the project's components are a copy of
    its PCA, ``named.pca``, as that PCA is now (by the run that wrote it), with the settings it was trained with."""
    if record.get("step") != ADOPT_STEP:
        return StepStatus("stale", TRAINED_HERE)
    source = (record.get("notes") or {}).get("source")
    if not source or abspath(source) != abspath(named.pca):
        return StepStatus("stale", OTHER_PCA)
    entry = _input_for(record, project, source)
    if Path(source).is_file() and (entry is None or not unchanged(entry, source)):
        return StepStatus("stale", SOURCE_AGAIN.format(project=project_of(source)))
    changed = _settings_changed(project, trained_settings)
    if changed:
        return StepStatus("stale", f"Out of date: its settings changed since it was copied ({', '.join(changed)}).")
    return StepStatus("current", CURRENT_ADOPTED.format(project=project_of(source),
                                                        when=time_of_day(record["ended"])))


def _scores_status(project: Project, label) -> StepStatus:
    train = _train_status(project, label)
    if train.state == "stale":
        return StepStatus("blocked", WAITING_STALE, _going_ahead_on(project, train))
    if train.state != "current":
        return StepStatus("blocked", WAITING_NONE)
    outputs = (scores_path(project), changepoints_path(project))
    if not all(path.is_file() for path in outputs):
        return StepStatus("none", NOT_RUN)
    try:
        made = [read_record(path) for path in outputs]
    except Exception:  # noqa: BLE001 -- outputs a person can't tell the making of are out of date
        return StepStatus("stale", NO_RECORD.format(it="they were"))
    components = components_path(project)
    for record in made:
        entry = _input_for(record, project, components)
        if entry is None or not unchanged(entry, components):
            return StepStatus("stale", TRAINED_AGAIN)
    for record in made:
        why = _sessions_changed(record, project, _included(project), "they were computed", label)
        if why is not None:
            return StepStatus("stale", f"Out of date: {why}")
    return StepStatus("current", CURRENT_SCORES.format(n=len(made[-1]["notes"]["sessions"]),
                                                       when=time_of_day(made[-1]["ended"])))


def _going_ahead_on(project: Project, train: StepStatus) -> OutOfDateEarlier | None:
    """Train PCA, out of date as ``train`` says, as the step Scores and changepoints can go ahead on with the
    components as they are; None when it can't, since they cannot be opened (the step's input check says what is
    wrong with them) or were trained with other settings than ``config.yaml`` sets (``check_trained_settings``)."""
    components = components_path(project)
    if not components.is_file() or not h5py.is_hdf5(components):
        return None
    try:
        check_trained_settings(str(components), project)
    except TrainedSettingsError:
        return None
    return OutOfDateEarlier.of("scores-and-changepoints", "train-pca", train)


def status(project: Project, step: str, *, label: Callable[[str], str] | None = None) -> StepStatus:
    """Whether ``step``'s output (``train-pca``, ``scores-and-changepoints``) is up to date with ``project``, and
    why not (Claude's drafts, for John).

    Train PCA is out of date when the sessions included differ from those its record notes, when an extraction
    is not the one it read (``moseq2_common.records.unchanged``), or when ``config.yaml`` sets one of
    ``TRAINED_SETTINGS`` to another value. When Setup names a model fitted before, it is up to date when the
    components are a copy of that model's PCA (``adopt_pca``) as the PCA is now, with the settings it was trained
    with; components copied while Setup names none are out of date. Scores and changepoints waits while Train PCA
    is not up to date, and can go ahead anyway on components out of date unless they were trained with other
    settings than ``config.yaml`` sets (``StepStatus.earlier``); it is out of date when the components it read are
    not the project's components now, or when its sessions changed as Train PCA's can. ``label`` names each session
    in the text (its key when None).
    """
    label = label or (lambda key: key)
    if step == "train-pca":
        return _train_status(project, label)
    if step == "scores-and-changepoints":
        return _scores_status(project, label)
    raise ValueError(f"No PCA step {step!r}: the steps are train-pca and scores-and-changepoints.")


# ------------------------------------------------------------------------------- results


#: The colors of the components' images: lower than the average shape, no change, higher. "No change" is the
#: page's own background, so the images read in light and dark: each pixel is clear there and the more opaque blue
#: or red the more the shape changes.
DIVERGING = ("#2a78d6", "transparent", "#e34948")
#: How many components are shown.
SHOWN_COMPONENTS = 10


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _component_image(component: np.ndarray) -> str:
    """One component as a small PNG data URL: blue where the mouse is lower than its average shape, red where
    higher, each the more opaque the larger the change, and clear where there is none (``DIVERGING``)."""
    from PIL import Image

    side = int(round(np.sqrt(component.size)))
    image = component.reshape(side, side)
    limit = float(np.abs(image).max()) or 1.0
    rgba = np.zeros((*image.shape, 4), np.uint8)
    rgba[..., :3] = np.where(image[..., None] < 0, _rgb(DIVERGING[0]), _rgb(DIVERGING[2]))
    rgba[..., 3] = np.round(np.clip(np.abs(image) / limit, 0, 1) * 255)
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").resize((96, 96), Image.NEAREST).save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def train_pca_results(project: Project) -> dict:
    """What Train PCA's GUI shows of the project's components: each component's share of how the mouse's shape
    changes (``ratio``) and the share of the first 1 to all of them (``cumulative``), how many reach 90%
    (``n_for_90``) and their share (``share_at_n``), and the first ten components as images; empty when there are
    none, or none that can be read."""
    path = components_path(project)
    try:
        with h5py.File(path, "r") as f:
            ratio = f["explained_variance_ratio"][()].astype(float)
            components = f["components"][()]
    except (OSError, KeyError):  # none yet, or not components this can show
        return {}
    cumulative = np.cumsum(ratio)
    n_for_90 = int(min(np.searchsorted(cumulative, 0.9) + 1, len(cumulative)))
    return {"ratio": ratio.tolist(), "cumulative": cumulative.tolist(), "n_for_90": n_for_90,
            "share_at_n": float(cumulative[n_for_90 - 1]),
            "components": [_component_image(c) for c in components[:SHOWN_COMPONENTS]]}


#: The histogram of how long the mouse holds a movement: 0 to 2 s in tenths.
DURATION_EDGES = np.round(np.arange(0, 2.05, 0.1), 2)
#: How many seconds of one recording the example shows.
EXAMPLE_SECONDS = 6


def scores_results(project: Project) -> dict:
    """What Scores and changepoints' GUI shows of the project's changepoints and scores: how long the mouse holds
    a movement before switching (its ``median`` and a histogram, ``hist`` over ``edges``, in seconds), and up to
    six seconds from the middle of the first session's recording (``session``, its key): its first three
    components, each scaled to its own mean and spread (``scores``), with the changepoints found in it (``cps``,
    seconds from the window's start) over ``seconds``; empty when there are none, or none that can be read."""
    try:
        return _scores_results(project)
    except (OSError, KeyError, ValueError, BookkeepingError):  # none yet, or none that can be read
        return {}


def _scores_results(project: Project) -> dict:
    scores_file, changepoints_file = scores_path(project), changepoints_path(project)
    if not scores_file.is_file() or not changepoints_file.is_file():
        return {}
    found = read_changepoints(changepoints_file)
    changes = found.times
    durations = found.durations()
    if durations.size == 0:
        return {}
    hist, _ = np.histogram(durations, bins=DURATION_EDGES)
    results = {"median": float(np.median(durations)), "hist": hist.tolist(), "edges": DURATION_EDGES.tolist()}
    uuids = {session.uuid: key for key, session in load(project).sessions.items() if session.uuid}
    order = [key for key, _ in _included(project)]
    candidates = sorted((uuid for uuid in changes if uuid in uuids),
                        key=lambda uuid: order.index(uuids[uuid]) if uuids[uuid] in order else len(order))
    if not candidates:
        return results
    uuid = candidates[0]
    rate = found.rate_of(uuid) or 30.0
    with h5py.File(scores_file, "r") as f:
        scores = f["scores"][uuid][()]
    window = int(min(len(scores), round(EXAMPLE_SECONDS * rate)))
    start = max(0, (len(scores) - window) // 2)
    part = scores[start:start + window, :3]
    with np.errstate(invalid="ignore", divide="ignore"):
        part = (part - np.nanmean(part, 0)) / (np.nanstd(part, 0) + 1e-9)
    frames = changes[uuid] * rate
    results.update(session=uuids[uuid], scores=np.nan_to_num(part).T.tolist(),
                   cps=[float((c - start) / rate) for c in frames if start <= c < start + window],
                   seconds=round(window / rate, 2))
    return results


#: The colors of the example's three components, as the GUI draws them.
TRACE_COLORS = ("#3987e5", "#d95926", "#199e70")


def _save_example(project: Project, changepoints_file: Path) -> None:
    """Draw the GUI's example, a few seconds of one recording's first three components with the changepoints
    found, and save it beside the changepoints with their record (``_pca/changepoints_example``)."""
    from matplotlib.figure import Figure

    from moseq2_common.figures import save_figure

    results = scores_results(project)
    if "scores" not in results:
        return

    figure = Figure(figsize=(8, 3))
    axes = figure.add_subplot()
    seconds = results["seconds"]
    for k, trace in enumerate(results["scores"]):
        times = np.linspace(0, seconds, len(trace))
        axes.plot(times, trace, color=TRACE_COLORS[k], linewidth=1, label=f"Component {k + 1}")
    for change in results["cps"]:
        axes.axvline(change, color="0.5", linestyle="--", linewidth=0.8)
    axes.plot([], [], color="0.5", linestyle="--", linewidth=0.8, label="change found")
    axes.set_xlim(0, seconds)
    axes.set_xlabel("Seconds")
    axes.set_yticks([])
    axes.set_title(f"{seconds:g} seconds of {results['session']}: the first three components, with the switches "
                   "found", fontsize=10)
    axes.legend(loc="upper right", fontsize=8, frameon=False, ncol=4)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    figure.tight_layout()
    save_figure(figure, Path(changepoints_file).with_name(CHANGEPOINTS_EXAMPLE), read_record(changepoints_file))
