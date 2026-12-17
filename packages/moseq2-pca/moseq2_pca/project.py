"""The PCA steps in a project: the project layer.

Two steps, each run in a project (``moseq2_common.project.Project``) by the
``moseq2`` command and the notebook alike, with the same settings:

- ``train_pca`` learns the components from the project's extractions and writes
  them to ``_pca/pca.h5``, with its figures (``_pca/pca_components``,
  ``_pca/pca_scree``);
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
first started, before it reads any extraction (``check_not_running``). An
extraction a step can't read while Extract runs stops it saying to wait for
Extract, not to extract the recording again (``EXTRACT_RUNNING``). A run that
finishes says last what it made and what runs next (``trained_line``,
``scores_line``).

Where the step runs is its ``computing`` block. On this computer it runs in the
process that called it, its dask workers there too. On a SLURM cluster the call
does the checks, saves the settings and submits the whole step as one job
(``_submit``): the job asks for ``PCA_JOB_CPUS`` cores and the block's memory
and time (``wall_time``, 6 hours for ``auto``), runs ``moseq2 run-job`` on the
step's job file, ``_pca/<step>-job.yaml`` (the step's settings, and a ``job:``
block naming the project, the step, the sessions and their extractions, those
left out, where it runs and, for the scores, the components), and starts dask on
its own node, sized to the job's cores and memory. The call returns at once,
with where the job stands (a ``PCARun``). Where it went is recorded in
``_pca/<step>-submitted.yaml`` (its id, when, the ``sbatch`` line, its memory and
time, its log ``_pca/<step>-job.log``), and the job (``run_job``) reports how
far along it is into ``_pca/<step>-progress.json``, through a
``ProgressFileReporter``: one count of percent done (``PROGRESS_BAR``), into
which ``PercentReporter`` turns the bars of the step's phases (``phases``), with
the times of its latest steps, from which a time left is estimated. Before
Train PCA is submitted, its training data is compared with the memory the job
asks for (``moseq2_pca.util.check_training_memory``). ``pca_run`` says where
the job stands, from the record, the progress file and SLURM (``job_states``);
``follow`` reports it until it ends, and ``stop`` cancels it (``scancel``). A
run of either step, wherever it was started, is refused while the step's job is
queued or running, and starting one forgets the job before it (its record and
progress). A lock a job left on its node when SLURM ended it outright, which
``step_lock`` cannot take over from another computer, is removed once that job
is known to have failed or stopped and SLURM no longer lists it as queued or
running.

Each run that finishes writes the numbers behind what the step's GUI shows to
``exports/<step>/`` (``moseq2_common.exports``), on the command line and in a
job alike: Train PCA ``variance`` (each component's share of how the animal's
shape changes, and the share of the first 1 to all of them) and ``components``
(each component's value at each pixel, beside the average shape); Scores and
changepoints ``changepoints`` (every changepoint of every recording, with the
time the animal held the movement before it), ``recordings`` (each recording's
frames, changepoints and the median time held) and ``example`` (the scores of
the first three components over the seconds of the recording the GUI draws).

A step stops at its reporter's next checkpoint once asked to (the GUI's Stop,
``moseq2_common.report.checkpoint``), or at Ctrl-C: each output is written
whole or not at all (``moseq2_common.records.atomic_outputs``), so the outputs
from before are kept, and the settings the run saved stay in ``config.yaml`` as
typed, for the next run. Scores and changepoints writes its two outputs one
after the other, so a run stopped while it finds the changepoints keeps the new
scores and the changepoints from before.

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
lists sessions and can be read (``NoSessionsError``), for Train PCA that every
extraction it reads can be read and holds a timestamp for each frame, and, for
scores and changepoints on components named with ``components_file``, that they
were trained with the settings ``config.yaml`` sets (``check_trained_settings``).
Each then asks, while the step it runs on is out of date or running (Extract for
Train PCA; Train PCA for Scores and changepoints on the project's own
components, including when it was trained with other settings than
``config.yaml`` sets now), whether to go ahead with what that step made before:
it raises ``moseq2_common.project.EarlierOutOfDate`` before saving anything, and
the caller answers by calling again with ``even_if_out_of_date`` (decision 9).
Scores and changepoints prepares each extraction with the settings the
components carry, so going ahead computes the scores with the PCA as it was
trained. When a step would then write over an output that already exists and
its ``overwrite_pca_*`` setting is off, it raises
``moseq2_common.project.OverwriteNeeded`` before saving anything; the caller
answers by calling again with ``replace_existing``.

Whether each step's output is up to date is the judgement's
(``moseq2_common.up_to_date``), which reads the steps as ``DECLARED_STEPS``
declares them: what each runs on, its outputs and their records, the settings
that change each (every ``pca`` setting but those of ``HOW_IT_RUNS``), and,
while a step's job is queued or running, how far it has got
(``pca_running_text``). ``train_pca_results`` and ``scores_results`` are what
the GUIs draw.

The file layer is reached through its module (``steps.train_pca``), never by a
name imported from it, and imported only by the work that runs it: it brings in
dask, and the judgement of whether each step is up to date imports this module
to read its declarations (``moseq2 show-status``, every GUI).
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import socket
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from moseq2_common import capture, records, report
from moseq2_common.changepoints import read_changepoints
from moseq2_common.clock import time_of_day
from moseq2_common.bookkeeping import BookkeepingError, load, relative_path, resolve_path, session_index, \
    session_labels, sessions_folder, update
from moseq2_common.computing import gigabytes, hours
from moseq2_common.errors import ExpectedError, StepRunning
from moseq2_common.exports import Table, write_exports
from moseq2_common.options import Options, check_top_level, read_config, read_settings, save_settings, \
    setting_fields, setting_named, unknown_names
from moseq2_common.project import LOCK_FOLDER, Project, check_not_old, check_not_running, earlier_out_of_date, \
    going_ahead, lock_holder, settings_files, step_lock
from moseq2_common.records import Record, read_record
from moseq2_common.report import ProgressFileReporter, Reporter, checkpoint, read_progress, reporting
from moseq2_common.slurm import SubmitError, cancel, job_command, job_settings_file, job_states, sbatch_command, \
    submit, terminate_as_interrupt
from moseq2_common.up_to_date import Input, Judged, Output, Setting, Step, Walk, waiting_for_extractions
from moseq2_common.yaml import dump_block_yaml, read_yaml, write_config
from moseq2_pca.helpers.data import TRAINED_SETTINGS, TrainedSettingsError, read_trained_settings
from moseq2_pca.options import (PCA_JOB_CPUS, PCA_STAGE, ApplyPCAOptions, ChangepointsOptions, ScoresComputing,
                                TrainPCAComputing, TrainPCAOptions)

if TYPE_CHECKING:  # the file layer brings in dask (module docstring)
    from moseq2_pca import steps

__all__ = ["CHANGEPOINTS_EXAMPLE", "DECLARED_STEPS", "HOW_IT_RUNS", "JOB_FILE", "JOB_LOG", "JOB_NAMES", "PCA_FOLDER",
           "PROGRESS_BAR", "PROGRESS_FILE", "PROJECT_COMPONENTS_ADVICE", "QUEUED", "RUNNING_TEXTS",
           "STALLED_AFTER", "SUBMITTED_FILE", "NoSessionsError", "PCARun", "PercentReporter", "ScoresResult",
           "changepoints_path", "check_trained_settings", "components_path", "follow", "job_path", "pca_run",
           "pca_running_text", "phases", "recorded_paths", "run_job", "scores_and_changepoints", "scores_line",
           "scores_path", "scores_results", "state_line", "stop", "train_pca", "trained_line",
           "train_pca_results"]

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
    from moseq2_pca import steps

    record = records.start_record(
        step, opts, [*settings_files(project), *[f for f in files if f],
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
    if isinstance(value, bool):
        return "true" if value else "false"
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
        raise unknown_names(step, unknown)


def _save(project: Project, classes: Sequence[type[Options]], typed: Mapping) -> None:
    """Save the settings ``typed`` for a run: each class's into its section (a setting two classes share, once);
    one-run switches are not saved."""
    remaining = dict(typed)
    for cls in classes:
        mine = {name: remaining.pop(name) for name in list(remaining) if name in _names(cls)}
        if mine:
            save_settings(project, cls, {name: list(value) if isinstance(value, tuple) else value
                                         for name, value in mine.items()})


# ------------------------------------------------------------------------------- the steps


#: The two steps, as ``step_lock`` and ``moseq2_common.up_to_date`` name them.
TRAIN_STEP = "train-pca"
SCORES_STEP = "scores-and-changepoints"
#: The settings ``train_pca`` takes, by the class whose section saves them.
TRAIN_CLASSES = (TrainPCAOptions, TrainPCAComputing)
#: The settings ``scores_and_changepoints`` takes.
SCORES_CLASSES = (ApplyPCAOptions, ChangepointsOptions, ScoresComputing)


def train_pca(project: Project, *, settings: Mapping | None = None, replace_existing: bool | None = None,
              even_if_out_of_date: bool | None = None,
              reporter: Reporter | None = None) -> steps.TrainPCAResult | PCARun:
    """Train PCA in ``project`` on its sessions; write ``_pca/pca.h5`` and its figures, record it as the project's
    components and write its exports (module docstring). On a SLURM cluster, submit it as one job instead and
    return where the job stands, a ``PCARun``.

    It stops while Train PCA's job is queued or running (``StepRunning``). While Extract is out of date or
    running, ``even_if_out_of_date`` decides whether to go ahead with the extractions as they are (None: raise
    ``EarlierOutOfDate`` before anything is saved; False: nothing is trained). ``settings`` typed for the run are
    saved first. When ``_pca/pca.h5`` exists and ``overwrite_pca_train`` is off, ``replace_existing`` decides
    (None: raise ``OverwriteNeeded`` before anything is saved).
    """
    from moseq2_pca import steps
    from moseq2_pca.util import check_training_memory

    typed = dict(settings or {})
    _check_typed(typed, TRAIN_CLASSES, "Train PCA")
    with reporting(reporter):
        check_not_old(project.folder)
        opts = _resolve(project, TrainPCAOptions, typed)
        computing = _resolve(project, TrainPCAComputing, typed)
        _check_sessions(project)
        # a run going on stops it before it reads any extraction, and an extraction it can't train on before it
        # asks whether to go ahead
        left = _check_not_running(project, TRAIN_STEP)
        if left is None:
            check_not_running(project, TRAIN_STEP)
        _check_extractions(project, TRAIN_STEP, _sessions(project, quiet=True).files)
        if not going_ahead(earlier_out_of_date(project, TRAIN_STEP), even_if_out_of_date):
            return steps.TrainPCAResult(components_file=None)
        output = _output(project, COMPONENTS)
        if steps.keep_existing(output, opts.overwrite_pca_train, replace_existing, step="train_pca",
                               option="overwrite_pca_train"):
            return steps.TrainPCAResult(components_file=None)
        _forget_job(project, TRAIN_STEP, left)
        if computing.cluster_type == "slurm":
            with step_lock(project, TRAIN_STEP):  # a run going on here or elsewhere stops it, as it stops a run
                _save(project, TRAIN_CLASSES, typed)
                sessions = _sessions(project)
                check_training_memory(sessions.files, {**opts.as_dict(), "dask_cache_path": _cache(opts, output)},
                                      job_memory=computing.memory)
            return _submit(project, TRAIN_STEP, [opts], computing, sessions)
        with step_lock(project, TRAIN_STEP):
            _save(project, TRAIN_CLASSES, typed)
            return _train(project, opts, computing, _sessions(project), output)


def _train(project: Project, opts: TrainPCAOptions, computing, sessions: _Sessions,
           output: Path) -> steps.TrainPCAResult:
    """Train PCA's work, here or in its job, once nothing stops it and its lock is held: the components of
    ``sessions``, recorded as the project's, and their exports; then its closing line (``trained_line``)."""
    from moseq2_pca import steps

    record = _start_record(TRAIN_STEP, opts, sessions, project=project, computing=computing)
    result = steps.train_pca(sessions.files, str(output), opts, computing=computing, record=record,
                             replace_existing=True)
    _record(project, "components", result.components_file)
    if result.components_file is not None:
        write_exports(project, TRAIN_STEP, train_pca_exports(project))
        report.current().status(trained_line(project))
    return result


def scores_and_changepoints(project: Project, *, settings: Mapping | None = None, components_file: str | None = None,
                            replace_existing: bool | None = None, even_if_out_of_date: bool | None = None,
                            reporter: Reporter | None = None) -> ScoresResult | PCARun:
    """Compute the PC scores of ``project``'s sessions, then their changepoints, in one run; write
    ``_pca/pca_scores.h5``, ``_pca/changepoints.h5`` and their figures, record both in the project and write
    their exports (module docstring). On a SLURM cluster, submit it as one job instead and return where the job
    stands, a ``PCARun``.

    It stops while the step's job is queued or running (``StepRunning``). The components are
    ``components_file`` when given (such as another project's), which must have been trained with the settings
    ``config.yaml`` sets (``check_trained_settings``), else the project's (``components_path``). With the
    project's, while Train PCA is out of date or running, ``even_if_out_of_date`` decides whether to go ahead
    with them as they are (None: raise ``EarlierOutOfDate`` before anything is saved; False: nothing is
    computed). ``settings`` typed for the run are saved first. When ``_pca/pca_scores.h5`` exists and
    ``overwrite_pca_apply`` is off, ``replace_existing`` decides (None: raise ``OverwriteNeeded`` before anything
    is saved); kept, nothing is computed.
    """
    from moseq2_pca import steps

    typed = dict(settings or {})
    _check_typed(typed, SCORES_CLASSES, "Scores and changepoints")
    with reporting(reporter):
        check_not_old(project.folder)
        apply_opts = _resolve(project, ApplyPCAOptions, typed)
        changepoint_opts = _resolve(project, ChangepointsOptions, typed)
        computing = _resolve(project, ScoresComputing, typed)
        _check_sessions(project)
        left = _check_not_running(project, SCORES_STEP)
        if left is None:
            check_not_running(project, SCORES_STEP)
        components = str(components_file or components_path(project))
        if components_file is not None:
            check_trained_settings(components, project)
        if components_file is None and not going_ahead(earlier_out_of_date(project, SCORES_STEP),
                                                       even_if_out_of_date):
            return ScoresResult(scores_file=None, changepoints_file=None)
        scores_output = _output(project, SCORES)
        if steps.keep_existing(scores_output, apply_opts.overwrite_pca_apply, replace_existing, step="apply_pca",
                               option="overwrite_pca_apply"):
            return ScoresResult(scores_file=None, changepoints_file=None)
        _forget_job(project, SCORES_STEP, left)
        if computing.cluster_type == "slurm":
            with step_lock(project, SCORES_STEP):  # a run going on here or elsewhere stops it, as it stops a run
                _save(project, SCORES_CLASSES, typed)
                sessions = _sessions(project)
                _check_extractions(project, SCORES_STEP, sessions.files, (components, PROJECT_COMPONENTS_ADVICE))
            return _submit(project, SCORES_STEP, [apply_opts, changepoint_opts], computing, sessions,
                           components=components)
        with step_lock(project, SCORES_STEP):
            _save(project, SCORES_CLASSES, typed)
            return _scores(project, apply_opts, changepoint_opts, computing, _sessions(project), components,
                           scores_output)


def _scores(project: Project, apply_opts: ApplyPCAOptions, changepoint_opts: ChangepointsOptions, computing,
            sessions: _Sessions, components: str, scores_output: Path) -> ScoresResult:
    """Scores and changepoints' work, here or in its job, once nothing stops it and its lock is held: the scores
    of ``sessions`` with ``components``, then their changepoints, each recorded as the project's, and their
    exports; then its closing line (``scores_line``)."""
    from moseq2_pca import steps

    _check_extractions(project, SCORES_STEP, sessions.files, (components, PROJECT_COMPONENTS_ADVICE))
    record = _start_record("apply-pca", apply_opts, sessions, components, project=project, computing=computing)
    scores = steps.apply_pca(sessions.files, components, str(scores_output), apply_opts, computing=computing,
                             record=record, replace_existing=True, components_advice=PROJECT_COMPONENTS_ADVICE)
    _record(project, "scores", scores.scores_file)
    if scores.scores_file is None:
        return ScoresResult(scores_file=None, changepoints_file=None)
    record = _start_record("compute-changepoints", changepoint_opts, sessions, components,
                           str(scores.scores_file), project=project, computing=computing)
    changepoints = steps.compute_changepoints(
        sessions.files, components, str(_output(project, CHANGEPOINTS)), changepoint_opts,
        scores_file=str(scores.scores_file), computing=computing, record=record,
        components_advice=PROJECT_COMPONENTS_ADVICE)
    _record(project, "changepoints", changepoints.changepoints_file)
    if changepoints.changepoints_file is not None:
        _save_example(project, changepoints.changepoints_file)
        write_exports(project, SCORES_STEP, scores_exports(project))
        report.current().status(scores_line(project))
    return ScoresResult(scores_file=scores.scores_file, changepoints_file=changepoints.changepoints_file)


#: What a step says when an extraction it reads can't be read while Extract runs: wait for Extract, then run the
#: step again, in the notebook's words and on the command line (Claude's drafts, for John).
EXTRACT_RUNNING = "{title} reads every included recording's extraction, and Extract is still running ({since})."
EXTRACT_RUNNING_FIX = "wait for it to finish, then press {button} again."
EXTRACT_RUNNING_COMMAND = "wait for it to finish, then run `moseq2 {step}` again."


def _extract_running(project: Project) -> str | None:
    """Since when and where Extract runs in ``project``, as a message says it ("started 12:13 am on the command
    line", or "on the cluster" for its jobs); None while it doesn't run, or isn't installed."""
    from moseq2_common.up_to_date import running_where, step_status

    holder = lock_holder(project, "extract")
    if holder is not None:
        return f"started {time_of_day(holder.get('started')) or 'earlier'}{running_where(holder)}"
    try:
        running = step_status(project, "extract").state == "running"
    except ValueError:  # Extract is not installed here
        return None
    return "on the cluster" if running else None


def _check_extractions(project: Project, step: str, extractions: Sequence[str], *files: tuple[str, str]) -> None:
    """Stop ``step`` before its work when an extraction it reads, or one of ``files``, is unusable
    (``steps.check_extractions``); while Extract runs, saying to wait for it rather than to extract again."""
    from moseq2_pca import steps

    try:
        steps.check_extractions("train-pca" if step == TRAIN_STEP else "apply-pca", extractions, *files)
    except ExpectedError:
        since = _extract_running(project)
        if since is None:
            raise
        words = _WORDS[step]
        raise ExpectedError(EXTRACT_RUNNING.format(title=words.title, since=since),
                            fix=EXTRACT_RUNNING_FIX.format(button=words.button),
                            command_line_fix=EXTRACT_RUNNING_COMMAND.format(step=words.command)) from None


#: What each step says last, and what runs next in the notebook and on the command line (Claude's drafts, for John).
TRAINED = ("Trained PCA: the first {n} components capture {share}% of how the animal's shape changes from frame to "
           "frame. Saved them as {path}.")
TRAINED_SHORT = ("Trained PCA: all {n} components capture {share}% of how the animal's shape changes from frame to "
                 "frame, short of 90%. Saved them as {path}.")
SCORES_DONE = ("Computed the scores and changepoints: the animal switches movement every {median:.2f} s at the "
               "median, the syllable length Fit model aims for. Saved them as {scores} and {changepoints}.")
_NEXT = {TRAIN_STEP: ("Next: Scores and changepoints (step 6), the cell below.",
                     "Next: `moseq2 scores-and-changepoints`."),
         SCORES_STEP: ("Next: Fit model (step 7), the cell below.", "Next: `moseq2 fit-model`.")}


def _next(step: str) -> str:
    """What runs after ``step``, in the words of the front end the run was started from."""
    from moseq2_common.project import started_from

    in_notebook, on_command_line = _NEXT[step]
    return in_notebook if started_from() == "notebook" else on_command_line


def trained_line(project: Project) -> str:
    """What a run of Train PCA says last: how much the first components capture (as its GUI's "Results" says),
    where they are, and what runs next."""
    results = train_pca_results(project)
    if not results:
        return f"Trained PCA. Saved it as {components_path(project)}. {_next(TRAIN_STEP)}"
    n, share = results["n_for_90"], round(100 * results["share_at_n"])
    line = TRAINED if results["cumulative"][n - 1] >= 0.9 else TRAINED_SHORT
    return f"{line.format(n=n, share=share, path=components_path(project))} {_next(TRAIN_STEP)}"


def scores_line(project: Project) -> str:
    """What a run of Scores and changepoints says last: the median time between changepoints, which Fit model aims
    for (as its GUI's "Results" says), where the scores and changepoints are, and what runs next."""
    results = scores_results(project)
    scores, changepoints = scores_path(project), changepoints_path(project)
    if "median" not in results:
        return f"Computed the scores and changepoints. Saved them as {scores} and {changepoints}. {_next(SCORES_STEP)}"
    return (f"{SCORES_DONE.format(median=results['median'], scores=scores, changepoints=changepoints)} "
            f"{_next(SCORES_STEP)}")


# ------------------------------------------------------------------------------- cluster jobs


#: What a step's cluster job keeps in ``_pca``, by kind, ``{step}`` the step (module docstring): its settings file
#: (``moseq2_common.slurm.job_settings_file``), where and when it was submitted, its progress and its output.
JOB_FILE = "{step}-job.yaml"
SUBMITTED_FILE = "{step}-submitted.yaml"
PROGRESS_FILE = "{step}-progress.json"
JOB_LOG = "{step}-job.log"
#: Each step's job, as the cluster's queue names it.
JOB_NAMES = {"train-pca": "moseq2-train-pca", "scores-and-changepoints": "moseq2-scores-and-changepoints"}
#: Seconds without a word from a job SLURM no longer knows before it counts as failed.
STALLED_AFTER = 600
#: The one bar a PCA step's progress counts, in percent done (``PercentReporter``).
PROGRESS_BAR = "Percent done"


def phases(step: str) -> tuple[str, ...]:
    """The bars of ``step``'s phases, in order: the percent done moves through each in an equal share."""
    from moseq2_pca.pca.util import CHANGEPOINTS_BAR, SCORES_BAR, TRAINING_BAR

    return {TRAIN_STEP: (TRAINING_BAR,), SCORES_STEP: (SCORES_BAR, CHANGEPOINTS_BAR)}[step]


@dataclass(frozen=True)
class _Words:
    """How messages name a step and its run."""

    title: str
    #: Its run while it runs (``Training``), its button in the notebook and its command.
    doing: str
    button: str
    command: str
    #: What stopping it keeps.
    kept: str


_WORDS = {
    "train-pca": _Words("Train PCA", "Training", "Train PCA", "train-pca", "the PCA from before is kept"),
    "scores-and-changepoints": _Words("Scores and changepoints", "Computing the scores and changepoints", "Compute",
                                      "scores-and-changepoints",
                                      "whatever it hadn't finished stays as it was"),
}

#: What a step's status says while its job runs, by step (``{percent}`` done, started ``{when}``, ``{where}`` it
#: runs), and while the job waits in the cluster's queue (Claude's drafts, for John).
RUNNING_TEXTS = {"train-pca": "Training: {percent}% done, started {when}{where}.",
                 "scores-and-changepoints": "Computing the scores and changepoints: {percent}% done, started "
                                            "{when}{where}."}
QUEUED = "Waiting in the cluster's queue since {when}."


@dataclass(frozen=True)
class PCARun:
    """Where a PCA step's cluster job stands (``pca_run``)."""

    #: The step, ``train-pca`` or ``scores-and-changepoints``.
    step: str
    #: ``queued``, ``running``, ``done``, ``failed`` or ``stopped``.
    state: str
    #: When it was submitted, with its UTC offset, and its SLURM job.
    started: str | None = None
    job_id: str | None = None
    #: How far along it is, in percent, and the ``[seconds, percent]`` marks of its latest steps
    #: (``moseq2_common.report.mark_step``), from its progress file.
    done: int = 0
    step_times: tuple = ()
    #: Why it failed: what happened and what to do.
    problem: ExpectedError | None = None
    #: Its output.
    log: Path | None = None

    @property
    def live(self) -> bool:
        """Whether the job is queued or running."""
        return self.state in ("queued", "running")

    @property
    def total(self) -> int:
        """What ``done`` counts up to."""
        return 100


def job_path(project: Project, step: str, kind: str) -> Path:
    """The file of ``step``'s job in ``project`` named by ``kind`` (``JOB_FILE``, ``SUBMITTED_FILE``,
    ``PROGRESS_FILE``, ``JOB_LOG``)."""
    return Path(project.folder) / PCA_FOLDER / kind.format(step=step)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _submission(project: Project, step: str) -> dict | None:
    path = job_path(project, step, SUBMITTED_FILE)
    try:
        record = read_yaml(str(path)) if path.is_file() else None
    except Exception:  # noqa: BLE001 -- a record half written by hand is no record
        record = None
    return dict(record) if isinstance(record, Mapping) else None


def _write_submission(project: Project, step: str, record: Mapping) -> None:
    """Write the submission record whole, through a temporary name, so a reader never sees half of one."""
    path = job_path(project, step, SUBMITTED_FILE)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(dump_block_yaml(dict(record)))
    os.replace(partial, path)


def _seconds_since(text) -> float | None:
    try:
        when = datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return None
    when = when if when.tzinfo is not None else when.astimezone()
    return (datetime.now().astimezone() - when).total_seconds()


def _hours_text(value: float) -> str:
    return f"{value:g} hour" + ("" if value == 1 else "s")


def _wall_time(value: float) -> str:
    seconds = round(value * 3600)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _job_problem(step: str, log: Path | None, record: Mapping, job) -> ExpectedError:
    """Why ``step``'s job failed, from SLURM's state for it: out of memory (W12), out of time (W13), anything else
    (W14), in the step's words."""
    words = _WORDS[step]
    if job is not None and job.slurm_state == "OUT_OF_MEMORY":
        with contextlib.suppress(ValueError):
            memory = gigabytes(record.get("memory") or "")
            more = memory + 8
            return ExpectedError(f"The job ran out of its {memory:g} GB of memory.",
                                 fix=f"raise Memory per job to {more:g} GB and press {words.button} again.",
                                 command_line_fix=f"run `moseq2 {words.command} --memory {more:g}GB`.")
    if job is not None and job.slurm_state == "TIMEOUT":
        with contextlib.suppress(ValueError, TypeError):
            allowed = hours(record.get("wall_time") or "")
            if allowed:
                return ExpectedError(f"The job ran out of its {_hours_text(allowed)}.",
                                     fix=f"raise Time per job to {_hours_text(2 * allowed)} and press "
                                         f"{words.button} again.",
                                     command_line_fix=f"run `moseq2 {words.command} --wall-time "
                                                      f"{_wall_time(2 * allowed)}`.")
    fix = f"read the job's log, {log}, then press {words.button} again (`moseq2 {words.command}` on the command line)."
    if job is not None and job.slurm_state:
        reason = f" ({job.reason})" if job.reason else ""
        return ExpectedError(f"The job stopped with SLURM state {job.slurm_state}{reason}.", fix=fix)
    return ExpectedError("The job left the queue without finishing, and the cluster keeps no record of why.",
                         fix=fix)


def pca_run(project: Project, step: str) -> PCARun | None:
    """Where ``step``'s cluster job in ``project`` stands; None when none was submitted since the step last
    started.

    Read from ``SUBMITTED_FILE``, ``PROGRESS_FILE`` and SLURM (``job_states``). A job Stop or ``moseq2 <step>
    --stop`` cancelled is ``stopped``. One whose progress file says it finished is ``done``, and one that failed
    on a problem it names is ``failed`` with that problem, its fixes and its help page. Otherwise it is as SLURM
    says (its failures as W12 to W14); a job SLURM no longer knows is ``running`` while its progress file is
    rewritten and ``failed`` once it has not been for ``STALLED_AFTER`` seconds. Reading it writes nothing.
    """
    record = _submission(project, step)
    if record is None or record.get("job_id") is None:
        return None
    job_id = str(record["job_id"])
    progress = read_progress(job_path(project, step, PROGRESS_FILE))
    if progress is not None and str(progress.get("job")) != job_id:
        progress = None
    log = Path(project.folder) / PCA_FOLDER / record["log"] if record.get("log") else None
    run = dict(step=step, started=record.get("started"), job_id=job_id, log=log,
               done=int(progress.get("done") or 0) if progress is not None else 0,
               step_times=tuple(tuple(mark) for mark in (progress or {}).get("step_times") or ()))
    if progress is not None and progress["state"] == "finished":
        return PCARun(state="done", **{**run, "done": 100})
    if record.get("cancelled"):
        return PCARun(state="stopped", **run)
    if progress is not None and progress["state"] == "failed" and progress.get("message"):
        problem = ExpectedError(str(progress["message"]), fix=progress.get("fix"),
                                command_line_fix=progress.get("command_line_fix"), help_page=progress.get("help_page"))
        return PCARun(state="failed", problem=problem, **run)
    job = job_states([job_id]).get(job_id)
    if job is not None and job.state in ("queued", "running"):
        return PCARun(state=job.state, **run)
    if job is not None and job.state == "done":
        return PCARun(state="done", **{**run, "done": 100})
    if job is not None and job.state == "cancelled":
        return PCARun(state="stopped", **run)
    if job is not None and job.state == "failed":
        return PCARun(state="failed", problem=_job_problem(step, log, record, job), **run)
    since = _seconds_since((progress or {}).get("updated") or record.get("started"))
    if (progress is not None and progress["state"] == "failed") or (since is not None and since > STALLED_AFTER):
        return PCARun(state="failed", problem=_job_problem(step, log, record, None), **run)
    return PCARun(state="running", **run)


def _already_running(run: PCARun) -> StepRunning:
    """The step's job ``run`` is queued or running, so the step does not start again (Claude's draft, after W35)."""
    words = _WORDS[run.step]
    when = time_of_day(run.started, at=True)
    where = (f"is waiting in the cluster's queue as job {run.job_id}, submitted {when}" if run.state == "queued"
             else f"was submitted to the cluster {when} as job {run.job_id} and is {run.done or 0}% done")
    return StepRunning(f"{words.title} is already running in this project: it {where}.",
                       fix=f"wait for it (`moseq2 {words.command} --wait`), or stop it (`moseq2 {words.command} "
                           f"--stop`, or Stop in the notebook's {words.title} step).")


def _check_not_running(project: Project, step: str) -> Path | None:
    """Stop when ``step``'s job is queued or running. The lock its last job left, when there is one to remove
    (module docstring), else None.

    A lock naming a cluster job (its own ``job``, else the last job's, for a lock a job holds) on another computer
    stays while SLURM lists that job as queued or running, as it does a cancelled job until its process has ended:
    that process still holds the lock, and the start stops as for a job still running."""
    last = pca_run(project, step)
    if last is not None and last.live:
        raise _already_running(last)
    if last is None or last.state not in ("failed", "stopped"):
        return None
    path = Path(project.folder) / LOCK_FOLDER / f"{step}.running"
    try:
        holder = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(holder, dict) or holder.get("host") == socket.gethostname():
        return None
    job = holder.get("job") or (last.job_id if holder.get("where") == "cluster" else None)
    if job is None:
        return None
    found = job_states([str(job)]).get(str(job))
    if found is not None and found.state in ("queued", "running"):
        raise _already_running(replace(last, job_id=str(job), state="running"))
    return path


def _forget_job(project: Project, step: str, left: Path | None) -> None:
    """Before a run of ``step`` starts, here or as a job: forget the job before it (its submission record and
    progress) and remove the lock it left, ``left``."""
    for kind in (SUBMITTED_FILE, PROGRESS_FILE):
        job_path(project, step, kind).unlink(missing_ok=True)
    if left is not None:
        with contextlib.suppress(FileNotFoundError):
            left.unlink()


def _cache(opts, output: Path) -> str:
    """Where dask spills to: ``dask_cache_path``, else the folder of the step's output."""
    return opts.dask_cache_path or str(output.parent)


def _job_wall_time(computing) -> str:
    """The time the job asks for: ``wall_time``, or the step's default for ``auto``, as ``H:MM:SS``."""
    allowed = hours(computing.wall_time)
    return _wall_time(allowed if allowed is not None else hours(type(computing)().wall_time))


def _refused(step: str, partition: str, answer: str) -> SubmitError:
    """W16 in the step's words: sbatch refused its job."""
    words = _WORDS[step]
    check = (f"check that the partition {partition} exists and that this computer can submit jobs "
             "(`sbatch --version`), then")
    return SubmitError(f"The cluster refused {words.title}'s job. sbatch said: {answer}", answer=answer,
                       fix=f"{check} press {words.button} again.",
                       command_line_fix=f"{check} run `moseq2 {words.command}` again.")


def _submit(project: Project, step: str, options: Sequence[Options], computing, sessions: _Sessions, *,
            components: str | None = None) -> PCARun:
    """Write ``step``'s job file, holding ``options``' settings and its ``job:`` block, submit it as one SLURM job
    and record it (module docstring); where the job stands."""
    folder = Path(project.folder) / PCA_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    job = {"project": str(Path(project.folder).absolute()), "step": step,
           "sessions": [[key, h5] for key, h5 in sessions.pairs], "exclude": list(sessions.left_out),
           "computing": computing.settings(), "where": "cluster", "started": _now()}
    if components is not None:
        job["components"] = components
    section = {}
    for opts in options:
        section.update(opts.settings())
    job_file = job_settings_file(folder, step)
    partial = job_file.with_name(f".{job_file.name}.tmp")
    write_config({"pca": section, "job": job}, str(partial))
    os.replace(partial, job_file)
    wall_time = _job_wall_time(computing)
    command = job_command("run-job", job_file) + "; "
    log = job_path(project, step, JOB_LOG)
    resources = dict(memory=computing.memory, partition=computing.partition, wall_time=wall_time,
                     prefix=computing.prefix)
    try:
        job_id = submit(command, cpus=PCA_JOB_CPUS, name=JOB_NAMES[step], log=log, **resources)
    except SubmitError as error:
        raise _refused(step, computing.partition, error.answer) from error
    _write_submission(project, step, {
        "where": "cluster", "job_id": job_id, "started": _now(),
        "sbatch": sbatch_command(command, ncpus=PCA_JOB_CPUS, name=JOB_NAMES[step], log=log, parsable=True,
                                 **resources),
        "memory": computing.memory, "wall_time": wall_time, "settings_file": job_file.name, "log": log.name})
    return pca_run(project, step)


class _PhaseBar:
    """A bar of one of a step's phases: its own bar, and the percent done moved through the phase's share."""

    def __init__(self, owner: PercentReporter, index: int, total: int | None, inner):
        self._owner, self._index, self._total, self._inner = owner, index, total, inner
        self._done = 0
        owner._move(index, 0.0)

    def advance(self, n: int = 1) -> None:
        self._inner.advance(n)
        self._done += n
        if self._total:
            self._owner._move(self._index, self._done / self._total)

    def __enter__(self) -> _PhaseBar:
        self._inner.__enter__()
        return self

    def __exit__(self, kind, error, traceback) -> None:
        self._inner.__exit__(kind, error, traceback)
        if error is None:
            self._owner._move(self._index, 1.0)


class PercentReporter:
    """The reporter a PCA step runs with where its progress is followed (its job's progress file, the notebook's
    step): the bars of the step's phases (``phases``) also move one bar, ``PROGRESS_BAR``, of 100 steps, the
    percent done, each phase an equal share of it, never moving back; everything is passed on to ``reporter``.
    The percent bar begins with the first phase, before that phase's own bar, so a progress file's ``stage``
    names the phase. Used as a context manager, it ends the percent bar when the block ends."""

    def __init__(self, step: str, reporter: Reporter):
        self._phases = phases(step)
        self._reporter = reporter
        self._lock = threading.Lock()
        self._bar = None
        self._percent = 0

    def status(self, text: str) -> None:
        self._reporter.status(text)

    def warning(self, text: str) -> None:
        self._reporter.warning(text)

    def stop_requested(self) -> bool:
        return self._reporter.stop_requested()

    def progress(self, label: str, total: int | None = None, *, unit: str = ""):
        if label not in self._phases:
            return self._reporter.progress(label, total, unit=unit)
        self._begin()
        return _PhaseBar(self, self._phases.index(label), total, self._reporter.progress(label, total, unit=unit))

    def _begin(self) -> None:
        with self._lock:
            if self._bar is None:
                self._bar = self._reporter.progress(PROGRESS_BAR, 100, unit="%")
                self._bar.__enter__()

    def _move(self, index: int, fraction: float) -> None:
        percent = int(100 * (index + min(1.0, fraction)) / len(self._phases))
        with self._lock:
            if self._bar is not None and percent > self._percent:
                self._bar.advance(percent - self._percent)
                self._percent = percent

    def __enter__(self) -> PercentReporter:
        return self

    def __exit__(self, kind, error, traceback) -> None:
        with self._lock:
            bar, self._bar = self._bar, None
        if bar is not None:
            bar.__exit__(kind, error, traceback)


def run_job(job_file: str | os.PathLike, *,
            reporter: Reporter | None = None) -> steps.TrainPCAResult | ScoresResult:
    """Run the PCA step a job file names, as its cluster job does (``moseq2 run-job``): the file's ``pca`` section
    is the step's settings, its ``job:`` block the project, the step, the sessions with their extractions, those
    left out, where the step was set to run and, for the scores, the components.

    Holding the step's lock, it runs the step on the job's node, dask sized to the job's cores and memory, and
    writes what the step writes here (module docstring). What it does goes to ``reporter`` (the job's log) and,
    through a ``ProgressFileReporter``, into the step's ``PROGRESS_FILE``: its percent done (``PercentReporter``)
    and how it ended.
    """
    data = read_config(job_file)
    check_top_level(job_file, data)
    job = data.get("job") or {}
    project = Project.at(job["project"])
    step = str(job.get("step") or TRAIN_STEP)
    sessions = _Sessions([(str(key), str(h5)) for key, h5 in job.get("sessions") or []],
                         list(job.get("exclude") or []))
    cls = TrainPCAComputing if step == TRAIN_STEP else ScoresComputing
    # dask on the job's node uses every core the job was given
    computing = cls.resolve(explicit={**(job.get("computing") or {}), "cores": None})
    with reporting(reporter) as reporter:
        progress = ProgressFileReporter(job_path(project, step, PROGRESS_FILE), bar=PROGRESS_BAR, also=reporter)
        with progress, PercentReporter(step, progress) as percent, reporting(percent), terminate_as_interrupt():
            with step_lock(project, step, where=job.get("where")):
                if step == TRAIN_STEP:
                    opts = TrainPCAOptions.resolve(config=read_settings(job_file, TrainPCAOptions,
                                                                        stage_classes=PCA_STAGE))
                    return _train(project, opts, computing, sessions, _output(project, COMPONENTS))
                apply_opts = ApplyPCAOptions.resolve(config=read_settings(job_file, ApplyPCAOptions,
                                                                          stage_classes=PCA_STAGE))
                changepoint_opts = ChangepointsOptions.resolve(config=read_settings(job_file, ChangepointsOptions,
                                                                                    stage_classes=PCA_STAGE))
                return _scores(project, apply_opts, changepoint_opts, computing, sessions, str(job["components"]),
                               _output(project, SCORES))


def state_line(run: PCARun) -> str:
    """What following a step's job says when it reaches ``run``'s state (Claude's drafts)."""
    words = _WORDS[run.step]
    if run.state == "queued":
        return f"{words.title} is waiting in the queue as job {run.job_id}."
    if run.state == "running":
        return f"{words.doing} as job {run.job_id}."
    if run.state == "stopped":
        return f"{words.title} was stopped at {run.done or 0}%; {words.kept}."
    if run.state == "done":
        return f"{words.title} finished."
    return f"{words.title} failed: {run.problem}"


def follow(project: Project, step: str, *, reporter: Reporter | None = None, every: float = 3.0) -> PCARun | None:
    """Follow ``step``'s job until it ends, checking every ``every`` seconds (``pca_run``): a status line each time
    it changes state, and its percent done on the bar ``PROGRESS_BAR``. A job that failed raises its problem; one
    that was stopped says so. Returns the run as it ended; None when no job was submitted."""
    with reporting(reporter) as reporter:
        said = None
        shown = 0
        bar = None
        try:
            while True:
                run = pca_run(project, step)
                if run is None:
                    return None
                line = state_line(run) if run.state in ("queued", "running", "stopped", "done") else None
                if line is not None and line != said:
                    reporter.status(line)
                    said = line
                if run.state == "running":
                    if bar is None:
                        bar = reporter.progress(PROGRESS_BAR, 100, unit="%")
                        bar.__enter__()
                    if run.done > shown:
                        bar.advance(run.done - shown)
                        shown = run.done
                if not run.live:
                    break
                checkpoint()
                time.sleep(every)
        finally:
            if bar is not None:
                bar.__exit__(None, None, None)
        if run.state == "failed":
            raise run.problem
        return run


def stop(project: Project, step: str) -> PCARun | None:
    """Stop ``step``'s job when it is queued or running: cancel it (``scancel``), and note when in its submission
    record. What the step had not finished keeps what was there before. Returns the run as it stood when stopped;
    None when no job was queued or running."""
    run = pca_run(project, step)
    if run is None or not run.live:
        return None
    words = _WORDS[step]
    try:
        cancel([run.job_id])
    except SubmitError as error:
        check = "check that this computer can submit jobs (`sbatch --version`), then"
        raise SubmitError(f"{words.title}'s job {run.job_id} could not be cancelled: {error.answer}",
                          answer=error.answer, fix=f"{check} press Stop again.",
                          command_line_fix=f"{check} run `moseq2 {words.command} --stop` again.") from error
    record = _submission(project, step)
    if record is not None and str(record.get("job_id")) == run.job_id:
        _write_submission(project, step, {**record, "cancelled": _now()})
    return run


# ------------------------------------------------------------------------------- exports


def train_pca_exports(project: Project) -> dict:
    """The numbers behind what Train PCA's GUI shows, as ``moseq2_common.exports`` tables, from the project's
    components: ``variance``, a row per component (its number, its share of how the animal's shape changes, the
    share of the first 1 to it, its explained variance and its singular value), and ``components``, a row per
    pixel of the crop (its row and column, the average shape there, and the value there of every component the
    PCA holds, not only the ten the GUI draws); empty when the components hold none of these, or cannot be read."""
    try:
        return _train_pca_exports(project)
    except (OSError, KeyError, ValueError, BookkeepingError):  # nothing the GUI shows either (train_pca_results)
        return {}


def _train_pca_exports(project: Project) -> dict:
    with h5py.File(components_path(project), "r") as f:
        ratio = f["explained_variance_ratio"][()].astype(float)
        variance = f["explained_variance"][()].astype(float) if "explained_variance" in f else None
        singular = f["singular_values"][()].astype(float) if "singular_values" in f else None
        components = f["components"][()].astype(float)
        mean = f["mean"][()].astype(float).reshape(-1) if "mean" in f else None
    cumulative = np.cumsum(ratio)
    variance_rows = [{"component": k + 1, "share_of_shape_change": ratio[k], "cumulative_share": cumulative[k],
                      "explained_variance": None if variance is None else variance[k],
                      "singular_value": None if singular is None else singular[k]} for k in range(len(ratio))]
    pixels = components.shape[1]
    side = int(round(np.sqrt(pixels)))
    square = side * side == pixels
    component_rows = []
    for pixel in range(pixels):
        row = {"row": pixel // side, "column": pixel % side} if square else {"pixel": pixel}
        if mean is not None and mean.size == pixels:
            row["average_shape"] = mean[pixel]
        row.update({f"component_{k + 1}": components[k, pixel] for k in range(len(components))})
        component_rows.append(row)
    return {"variance": variance_rows, "components": component_rows}


def scores_exports(project: Project) -> dict:
    """The numbers behind what Scores and changepoints' GUI shows, as ``moseq2_common.exports`` tables:
    ``changepoints``, a row per changepoint of every recording (the recording, its session, the changepoint's
    number in it, its time from the recording's first frame, and how long the animal held the movement before it,
    the times the GUI's histogram counts); ``recordings``, a row per recording (its frames with scores, the frames
    the camera dropped, its minutes, its changepoints, the median time held and its frame rate); and ``example``,
    the GUI's few seconds of one recording, a row per frame with the scores of its first three components as
    computed (the GUI draws each scaled to its own mean and spread, and marks the changepoints the
    ``changepoints`` table lists); empty when there are no changepoints and scores, or none that can be read."""
    try:
        return _scores_exports(project)
    except (OSError, KeyError, ValueError, BookkeepingError):  # nothing the GUI shows either (scores_results)
        return {}


def _scores_exports(project: Project) -> dict:
    found = read_changepoints(changepoints_path(project))
    sessions = load(project).sessions
    keys = {session.uuid: key for key, session in sessions.items() if session.uuid}
    labels = session_labels(list(sessions))
    order = [key for key, _ in _included(project)]
    uuids = sorted(found.times, key=lambda uuid: (order.index(keys[uuid]) if keys.get(uuid) in order else len(order),
                                                  keys.get(uuid, uuid)))
    changepoint_rows, recording_rows = [], []
    with h5py.File(scores_path(project), "r") as f:
        scored = f["scores"]
        for uuid in uuids:
            key = keys.get(uuid)
            named = {"recording": labels.get(key, key or uuid), "session": key or uuid}
            times = found.times[uuid]
            held = np.diff(times)
            for n, seconds in enumerate(times):
                changepoint_rows.append({**named, "changepoint": n + 1, "seconds": seconds,
                                         "seconds_held": held[n - 1] if n else None})
            rate = found.rate_of(uuid)
            scores = scored[uuid][()] if uuid in scored else None
            dropped = int(np.isnan(scores[:, 0]).sum()) if scores is not None and scores.size else 0
            frames = len(scores) - dropped if scores is not None else None
            recording_rows.append({**named, "frames": frames, "dropped_frames": dropped,
                                   "minutes": len(scores) / rate / 60 if scores is not None and rate else None,
                                   "changepoints": len(times),
                                   "median_seconds_held": float(np.median(held)) if held.size else None,
                                   "frame_rate": rate})
    tables = {"changepoints": Table(["recording", "session", "changepoint", "seconds", "seconds_held"],
                                    changepoint_rows),
              "recordings": recording_rows}
    example = _example_rows(project, found, keys, order)
    if example:
        tables["example"] = example
    return tables


def _example_rows(project: Project, found, keys: Mapping, order: Sequence[str]) -> list[dict]:
    """The rows of the ``example`` export: the frames ``scores_results`` draws, with their raw scores."""
    candidates = sorted((uuid for uuid in found.times if uuid in keys),
                        key=lambda uuid: order.index(keys[uuid]) if keys[uuid] in order else len(order))
    if not candidates:
        return []
    uuid = candidates[0]
    rate = found.rate_of(uuid) or 30.0
    with h5py.File(scores_path(project), "r") as f:
        scores = f["scores"][uuid][()]
    window = int(min(len(scores), round(EXAMPLE_SECONDS * rate)))
    start = max(0, (len(scores) - window) // 2)
    return [{"seconds": (frame - start) / rate, "seconds_into_recording": frame / rate,
             **{f"component_{k + 1}": scores[frame, k] for k in range(min(3, scores.shape[1]))}}
            for frame in range(start, start + window)]


# ------------------------------------------------------------------------------- whether they are up to date


#: What each step's status says when it is up to date (Claude's drafts, for John). A PCA trained without some of
#: the recordings included now is up to date too, with ``ADDED_NOTE`` after.
CURRENT_TRAINED = "Up to date: trained on all {n} included recordings, {when}."
CURRENT_TRAINED_SOME = "Up to date: trained on {n} of the {total} included recordings, {when}."
CURRENT_SCORES = "Up to date: computed for all {n} included recordings, {when}."
#: Train PCA's note about a recording Setup includes that the PCA wasn't trained on, which leaves it up to date;
#: Scores and changepoints' reasons when a run stopped part way; its wait for components it can't read (Claude's
#: drafts, for John).
ADDED_NOTE = "The PCA was trained without {keys}; Scores and changepoints computes {its} scores with the PCA as it is."
SCORES_UNFINISHED = "the scores are gone"
CHANGEPOINTS_UNFINISHED = "a run stopped after computing the scores, before finding the changepoints"
UNREADABLE_PCA = "Waiting for Train PCA: {path} isn't a PCA this version can read. Run Train PCA again first."

#: The settings that say how fast or where a PCA step runs, never what it makes.
HOW_IT_RUNS = ("chunk_size", "dask_cache_path", "dask_port", "local_processes")
#: The setting naming the components the scores read, which the judgement compares as an input instead.
_AS_INPUT = ("pca_path",)


def _included(project: Project) -> list[tuple[str, str]]:
    """The (session key, extraction) of each session a step would read now; none when the project lists none."""
    try:
        return _sessions(project, quiet=True).pairs
    except BookkeepingError:
        return []


def _compared(cls: type[Options], opts) -> list[Setting]:
    """The settings of ``cls`` that change what its step makes, as ``opts`` holds them now."""
    return [Setting(name, setting_named(cls, name), getattr(opts, name)) for name in setting_fields(cls)
            if name not in HOW_IT_RUNS + _AS_INPUT]


def _extractions(walk: Walk, included) -> list[Input]:
    return [Input(Path(h5), "extract", "{keys} {was} extracted again",
                  gone=f"the extraction of {walk.label(key)} is gone", key=key) for key, h5 in included]


def _missing_extractions(project: Project, walk: Walk) -> str | None:
    """Why a PCA step has nothing to run on: an included session's extraction is missing."""
    missing = [key for key, h5 in _included(project) if not Path(h5).is_file()]
    return waiting_for_extractions(missing) if missing else None


def _train_outputs(project: Project, walk: Walk) -> list[Output]:
    """The project's components as the judgement compares them (``moseq2_common.up_to_date``): against the included
    recordings' extractions, the recordings included and the ``pca`` settings that change them."""
    path = components_path(project)
    included = _included(project)
    return [Output(path, "the PCA", "the PCA was trained", record=walk.record(path), whose="Train PCA's settings",
                   inputs=_extractions(walk, included),
                   settings=_compared(TrainPCAOptions, _resolve(project, TrainPCAOptions, {})),
                   recordings=[key for key, _ in included], added_as_note=ADDED_NOTE)]


def _train_current(project: Project, judged: Judged) -> str:
    record = judged.outputs[""].record
    n = len((record.get("notes") or {}).get("sessions") or [])
    added = sum(len(note.root[1]) for note in judged.notes if note.kind == "added")
    if added:
        return CURRENT_TRAINED_SOME.format(n=n, total=n + added, when=time_of_day(record["ended"]))
    return CURRENT_TRAINED.format(n=n, when=time_of_day(record["ended"]))


def _scores_outputs(project: Project, walk: Walk) -> list[Output]:
    """The project's scores and changepoints as the judgement compares them: against the project's components, the
    included recordings' extractions, the recordings included and the ``pca`` settings that change each; the
    changepoints against the scores too."""
    included = _included(project)
    keys = [key for key, _ in included]
    components = Input(components_path(project), "train-pca", "Train PCA was trained again", gone="the PCA is gone")
    extractions = _extractions(walk, included)
    scores = scores_path(project)
    whose = "Scores and changepoints' settings"
    return [
        Output(scores, "the scores", "the scores were computed", plural=True, name="scores", whose=whose,
               inputs=[components, *extractions],
               settings=_compared(ApplyPCAOptions, _resolve(project, ApplyPCAOptions, {})), recordings=keys,
               unfinished=SCORES_UNFINISHED),
        Output(changepoints_path(project), "the changepoints", "the changepoints were found", plural=True,
               name="changepoints", whose=whose,
               inputs=[components, Input(scores, "scores-and-changepoints", ""), *extractions],
               settings=_compared(ChangepointsOptions, _resolve(project, ChangepointsOptions, {})), recordings=keys,
               unfinished=CHANGEPOINTS_UNFINISHED),
    ]


def _scores_waits(project: Project, walk: Walk) -> str | None:
    """Why Scores and changepoints has nothing to run on although Train PCA has run: an included session's
    extraction is missing, or the components can't be read."""
    components = components_path(project)
    if components.is_file() and not h5py.is_hdf5(components):
        return UNREADABLE_PCA.format(path=components)
    return _missing_extractions(project, walk)


def _scores_current(project: Project, judged: Judged) -> str:
    record = judged.outputs["changepoints"].record
    return CURRENT_SCORES.format(n=len((record.get("notes") or {}).get("sessions") or []),
                                 when=time_of_day(record["ended"]))


def pca_running_text(run) -> str | None:
    """What a PCA step's status says while its job ``run`` is queued or running (``RUNNING_TEXTS``, ``QUEUED``);
    None for a run holding the step's lock here or elsewhere, which the judgement says in its own words."""
    if not isinstance(run, PCARun):
        return None
    if run.state == "queued":
        return QUEUED.format(when=time_of_day(run.started))
    return RUNNING_TEXTS[run.step].format(percent=run.done or 0, when=time_of_day(run.started),
                                          where=" on the cluster")


def _running(step: str):
    """What runs of ``step`` now: its job while queued or running, else the run holding its lock."""
    def running(project: Project):
        run = pca_run(project, step)
        return run if run is not None and run.live else lock_holder(project, step)
    return running


def _queued(run) -> bool:
    return isinstance(run, PCARun) and run.state == "queued"


#: The PCA steps as the judgement of whether each step's output is up to date reads them
#: (``moseq2_common.up_to_date``).
DECLARED_STEPS = (
    Step("train-pca", ("extract",), _train_outputs, running=_running(TRAIN_STEP), queued=_queued,
         waits=_missing_extractions, current=_train_current, running_text=pca_running_text),
    Step("scores-and-changepoints", ("train-pca", "extract"), _scores_outputs, running=_running(SCORES_STEP),
         queued=_queued, waits=_scores_waits, current=_scores_current, running_text=pca_running_text),
)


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
    """One component as a small PNG data URL: blue where the animal is lower than its average shape, red where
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
    """What Train PCA's GUI shows of the project's components: each component's share of how the animal's shape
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


#: The histogram of how long the animal holds a movement: 0 to 2 s in tenths.
DURATION_EDGES = np.round(np.arange(0, 2.05, 0.1), 2)
#: How many seconds of one recording the example shows.
EXAMPLE_SECONDS = 6


def scores_results(project: Project) -> dict:
    """What Scores and changepoints' GUI shows of the project's changepoints and scores: how long the animal holds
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
