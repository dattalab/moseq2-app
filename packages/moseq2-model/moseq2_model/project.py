"""Fit model in a project: the project layer.

``fit_model(project)`` is the Fit model step, which ``moseq2 fit-model`` calls;
``start(project)`` starts the same fit for the notebook's step and returns at
once. Both take ``settings`` typed for the run (by the GUI's controls or as the
command's options). Each holds the project's claim to start a fit
(``STARTING_FILE``) until the fit it starts is recorded, so two started at once
take turns and the second finds the first running, and:

1. stop when a fit is already running in the project (W35, ``fit_run``); when
   the last fit is known to have failed or stopped, remove the Fit model lock it
   left on another computer (``LOCK_FILE``), since a cluster job SLURM ends
   outright (out of memory, a failed node) never removes its own and
   ``step_lock`` takes over a leftover lock only on the computer that wrote it.
   A lock naming a cluster job is removed only once SLURM no longer lists that
   job as queued or running: Stop cancels a job at once, SLURM ends its process
   afterwards, and until then the job holds the lock and the start stops with
   W35. Then, while Scores and changepoints is out of date or running, ask
   whether to go ahead with the scores as they are
   (``moseq2_common.project.EarlierOutOfDate``, answered by
   ``even_if_out_of_date``, decision 9), and do nothing when told not to;
2. save the settings typed: the fit's into ``config.yaml``'s ``model`` section,
   where it runs into its ``computing.fit-model`` block;
3. stop when the project has no PC scores, or no changepoints when the fit aims
   for their median (W28), and when ``separate_trans`` is on and every included
   recording is in one group (W30);
4. settle what the fit aims for: ``target_duration`` seconds, or the median time
   between the project's changepoints (``target_duration``), in frames at the
   recordings' frame rate; with ``kappa`` set, kappa stays there instead and a
   status line says so (W37);
5. write the fit's job file, ``models/fit-job.yaml``: the ``model`` settings, and
   a ``job:`` block naming the project, the included recordings with their uuids
   and groups, the target, the cores a fit on this computer may use, when it was
   prepared and where it was started from (``cluster`` for a job, so the lock it
   holds says so, W8).

Then the fit runs from that file (``run_job``): in this process for
``fit_model`` on this computer; in a child process of its own for ``start`` on
this computer, which ends when the process that started it does (the
notebook's kernel, ``moseq2_common.apart.end_with``, told through
``END_WITH_VARIABLE``); or as one SLURM job on a cluster, asking for
``FIT_JOB_CPUS`` cores, the block's memory and its time (``auto``: three times the
estimate for its frames and rounds), for both. Where it went is recorded in ``models/fit-submitted.yaml``
(``SUBMITTED_FILE``: the process and its computer, or the job's id, when and
from where), and the fit reports its rounds into ``models/fit-progress.json``
(``PROGRESS_FILE``) through a ``ProgressFileReporter``.

``run_job`` holds the step's lock (``step_lock``), keeps to the cores it may use,
and fits the included recordings' PC scores (``moseq2_model.steps.fit_model``)
into ``models/model.p`` (``MODEL_FILE``) with its record, which notes the
recordings, their groups, the target, where it ran, and what the scores were
computed from (``scores_from``: the PCA and each fitted recording's extraction,
as the scores' record lists them). It makes the model the project's current one
in ``moseq2-project.yaml``, saves its two figures beside it (``FIGURES``: how
long syllables last, how often each is used), and says W33. A fit that stops
before then (Stop, Ctrl-C, its parameters going NaN, W39) writes nothing, so the
model from before is kept.

The same run then computes the syllables' results, the stages
``moseq2_common.syllables.AFTER_FIT`` names (each syllable's statistics and
crowd movie, the groups of similar syllables and the Syllable explorer's
measures), through the ``after`` it is given: ``moseq2_viz.explorer.after_fit``
(the results, then the Syllable explorer's exports), which the app passes for ``moseq2 fit-model``, the
notebook's fit process and a cluster job alike, so this package never imports
moseq2-viz. The fit counts as finished
once they are done: its progress file counts each stage on a bar of that
stage's name, and ``FitRun.stage`` says which is running. A run stopped or
failed during them keeps the model it fitted and the stages it finished; whether
they are finished is part of Fit model's judgement (``moseq2_viz`` joins its
outputs to the step's, ``moseq2_common.up_to_date.JOINED``), and while the model
is up to date and they are not, the next run computes only them, without fitting
again (the job file's ``finish``). They are of the recordings the model was
fitted to: labels added to the model later leave them as they are.

A fit refused before it runs, once step 2 saved its settings (W28, W30, the
cluster refusing its job), puts the fit settings it saved back as they were
when there is a model from before, so that model, which is kept, stays up to
date with ``config.yaml``; with no model from before, they stay as typed for
the next try. Where it runs is never put back. A fit that has started keeps the
settings typed however it ends: stopped (Stop, Ctrl-C, W39) or failed, on this
computer or the cluster, including a process or job ended outright. The model
from before is kept, and once the settings typed differ from those it was
fitted with it reads out of date (``moseq2_common.up_to_date``), so Analysis asks
whether to go ahead with it (decision 9).

Every write a fit makes as it ends belongs to that fit: its lock is removed
only while it names that fit (``step_lock``), its progress file is written only
while it is its own (``ProgressFileReporter``), and the submission record is
marked stopped only while it is its own. A fit that ends after a newer one has
started leaves that one's record, lock and progress as they are.

``label_recordings(project)`` labels new recordings with the project's model as
it is: every included recording it was not fitted to and labels nothing of yet
(``recordings_to_label``). ``moseq2 apply-model`` and the Apply model
window reach it through ``moseq2_app.apply``, which brings the PC scores up to date
first; ``start_labelling`` starts the same run for the notebook and returns at
once. Labelling runs as a fit does, from the same job file and its ``job:``
block (which says ``labelling``), holding the same claim and lock, so a fit and
labelling never run at once; where it runs is ``config.yaml``'s
``computing.apply-model`` block. Before it starts it stops when a fit or
labelling is already running (W35), when the project has no model, when the
model's record does not say what its scores were computed from (a fit by an
earlier build), when the project's PCA is not the one they were computed with
(``check_can_label``), and when the scores have none for a recording to label.
``run_job`` labels the recordings one at a time (``moseq2_model.steps.
apply_model``, on the bar ``APPLY_BAR``) and adds their labels to ``MODEL_FILE``
(``_add_labels``) with the model's record kept as the fit wrote it, its run
included, and the labelling's own record as its note ``applied``. The syllables
are the fit's, so what was made from the model (syllable tags, crowd movies)
stays up to date with it, and Analysis takes the new recordings in as
recordings added. Labels added before are kept while the scores are those they
were labelled from, and labelled again otherwise. Labelling's messages speak of
labelling and recordings where a fit's speak of fitting and rounds
(``FitRun.labelling``). A new fit writes a model of the recordings it fits, so
the labels added to the model before go with it.

``fit_run`` says where the fit stands, from the submission record, the progress
file and, for a job, SLURM; ``follow`` reports it until it ends, and ``stop``
ends it. Whether the model is up to date is the judgement's
(``moseq2_common.up_to_date``), which reads the step as ``DECLARED_STEPS``
declares it: the scores (and the changepoints, when the fit aimed for their
median), the recordings included, less those labelled with it since, their
groups when the fit gave each group its own transitions (``separate_trans``),
and every ``model`` setting. Labels added after Scores and changepoints ran
again with the PCA and extractions the fit's scores came from
(``fitted_scores``) leave the model compared against the scores and changepoints
as they were labelled from. While a fit or labelling is queued or running, its
status says how far it has got (``fit_running_text``).
``fit_results`` is what the step's GUI draws of the model, and
``target_duration`` the syllable length a fit would aim for.

The file layer is reached through its module (``steps.fit_model``), never by a
name imported from it, and imported only by the work that runs it: it brings in
jax, and the judgement of whether each step is up to date imports this module
to read its declarations (``moseq2 show-status``, every GUI).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from moseq2_common import capture, records, report
from moseq2_common.bookkeeping import BookkeepingError, load, relative_path, resolve_path, session_index, \
    sessions_folder, update
from moseq2_common.changepoints import read_changepoints
from moseq2_common.clock import time_of_day
from moseq2_common.computing import gigabytes, hours
from moseq2_common.errors import ExpectedError, StepRunning, StepStopped, in_sentence
from moseq2_common.help_pages import APPLY_PAGE
from moseq2_common.options import Options, check_top_level, read_config, read_settings, save_settings, \
    setting_fields, setting_named, unknown_names
from moseq2_common.project import LOCK_FOLDER, Project, check_not_old, earlier_out_of_date, going_ahead, \
    process_running, read_exclude, settings_files, started_from, step_lock
from moseq2_common.records import atomic_outputs, read_record, sidecar_path, unchanged, write_record
from moseq2_common.report import ProgressFileReporter, Reporter, checkpoint, read_progress, reporting
from moseq2_common.slurm import SubmitError, cancel, job_command, job_settings_file, job_states, sbatch_command, \
    submit, terminate_as_interrupt
from moseq2_common.syllables import AFTER_FIT, occurrences
from moseq2_common.timestamps import frame_rate
from moseq2_common.up_to_date import Input, Judged, Output, Setting, Step, Walk, input_entry
from moseq2_common.yaml import dump_block_yaml, read_yaml
from moseq2_model import stages
from moseq2_model.options import FIT_JOB_CPUS, MODEL_STAGE, ApplyComputing, ApplyOptions, FitComputing, FitOptions, \
    check_targets, wall_time_hours

if TYPE_CHECKING:  # the file layer brings in jax (module docstring)
    from moseq2_model import steps

__all__ = ["APPLY_CLASSES", "APPLY_STEP", "FIGURES", "FIT_CLASSES", "JOB_FILE", "JOB_LOG", "JOB_NAME", "LOCK_FILE",
           "MODEL_FILE", "MODELS_FOLDER", "NEW_LABELS_FILE", "PROGRESS_FILE", "STALLED_AFTER", "STARTING_FILE",
           "SUBMITTED_FILE", "DECLARED_STEPS", "FitRun", "check_can_label", "fit_model", "fit_results", "fit_run",
           "fit_running_text", "follow", "label_recordings", "labelled_line", "labels_added", "recordings_to_label",
           "run_job", "start", "start_labelling", "stop", "target_duration", "what_is_kept", "where_it_ended"]

#: The folder in the project holding the model and its figures.
MODELS_FOLDER = "models"
#: The project's model.
MODEL_FILE = "models/model.p"
#: The figures saved beside the model: how long syllables last, and how often each syllable is used.
FIGURES = ("syllable_lengths", "syllable_usage")
#: The fit's job file, which every fit runs from.
JOB_FILE = "models/fit-job.yaml"
#: Where the fit went: its process and computer, or its job's id, when and from where.
SUBMITTED_FILE = "models/fit-submitted.yaml"
#: The fit's progress file, which the fit rewrites as it goes.
PROGRESS_FILE = "models/fit-progress.json"
#: The output of a fit that runs apart from what started it: a child process's, or a SLURM job's.
JOB_LOG = "models/fit-job.log"
#: The name a fit's job has in the cluster's queue.
JOB_NAME = "moseq2-fit-model"
#: Seconds after which the progress file of a fit no one can ask about, not rewritten since, counts as stopped.
STALLED_AFTER = 600
#: The lock a running fit holds (``step_lock``).
LOCK_FILE = f"{LOCK_FOLDER}/fit-model.running"
#: The claim a start holds while it checks that no fit is running and records the fit it starts (``_starting``).
STARTING_FILE = f"{LOCK_FOLDER}/fit-model.starting"
#: Seconds a start waits for another start's claim before it stops.
STARTING_WAIT = 60.0
#: The environment variable naming the process a fit's child process ends with (``start``).
END_WITH_VARIABLE = "MOSEQ2_END_WITH"

#: The settings ``fit_model`` and ``start`` take, by the class whose section saves them.
FIT_CLASSES = (FitOptions, FitComputing)
#: Labelling new recordings with the project's model: its command, its ``computing`` block and its record's step.
APPLY_STEP = "apply-model"
#: The settings ``label_recordings`` and ``start_labelling`` take.
APPLY_CLASSES = (ApplyOptions, ApplyComputing)
#: Where labelling writes the new recordings' labels, with its record, before adding them to the model file.
NEW_LABELS_FILE = "models/new-labels.p"


@dataclass(frozen=True)
class _Words:
    """How the step's messages name what it runs: a fit, or labelling new recordings with the model."""

    #: What runs, mid-sentence and as a sentence starts.
    the: str
    The: str
    #: What it is at, the GUI's button that starts it, and the command that runs it.
    unit: str
    button: str
    command: str
    #: The notebook step that runs it.
    step: str
    #: What is kept when it stops before it ends.
    kept: str


_FITTING = _Words(the="the fit", The="The fit", unit="round", button="Fit the model", command="fit-model",
                  step="Fit model", kept="the model from before is kept")
_LABELLING = _Words(the="labelling", The="Labelling", unit="recording", button="Label new recordings",
                    command=APPLY_STEP, step="Apply model", kept="the model is kept as it was")


def _words(labelling: bool) -> _Words:
    return _LABELLING if labelling else _FITTING


@dataclass(frozen=True)
class FitRun:
    """Where the project's fit stands (``fit_run``)."""

    #: ``queued``, ``running``, ``done``, ``failed`` or ``stopped``.
    state: str
    #: Where it was started: ``notebook``, ``command line``, ``script`` or ``cluster``.
    where: str
    #: When it was started or submitted, with its UTC offset.
    started: str | None = None
    #: The SLURM job running it, or the process and its computer.
    job_id: str | None = None
    pid: int | None = None
    host: str | None = None
    #: Rounds done, and the rounds it runs, as its progress file last said.
    done: int | None = None
    total: int | None = None
    #: Why it failed: what happened and what to do.
    problem: ExpectedError | None = None
    #: The fit's output, when it runs apart from what started it.
    log: Path | None = None
    #: Whether it labels new recordings with the model rather than fitting one; ``done`` and ``total`` then
    #: count recordings.
    labelling: bool = False
    #: The stage of the syllables' results it is at once the model is saved (one of
    #: ``moseq2_common.syllables.AFTER_FIT``), ``done`` and ``total`` then counting that stage's; None before.
    stage: str | None = None
    #: Whether it only computes the syllables' results of a model already fitted (the job file's ``finish``).
    finishing: bool = False
    #: The latest steps of what ``done`` counts, as ``[seconds, done]`` marks (``moseq2_common.report.mark_step``),
    #: from which the time left is estimated: the rounds, recordings or stage's steps as its progress file kept them.
    step_times: list = field(default_factory=list)
    #: The stage the run is at before its first round (or recording) ends, as its last status line said
    #: (``moseq2_model.stages``); None for any other line.
    starting: str | None = None

    @property
    def words(self) -> _Words:
        """How messages name it: the fit and its rounds, or labelling and its recordings."""
        return _words(self.labelling)

    @property
    def live(self) -> bool:
        """Whether the fit is queued or running."""
        return self.state in ("queued", "running")

    @property
    def runner(self) -> str:
        """What runs it, as a message names it: ``job 1234`` or ``process 99 on node1``."""
        return f"job {self.job_id}" if self.job_id else f"process {self.pid} on {self.host}"


# ------------------------------------------------------------------------------- files and settings


def _folder(project: Project) -> Path:
    return Path(project.folder) / MODELS_FOLDER


def _path(project: Project, name: str) -> Path:
    return Path(project.folder) / name


def _recorded(project: Project, output: str, default: str) -> Path:
    """The PCA output (``scores``, ``changepoints``) ``moseq2-project.yaml`` names, else its usual place."""
    try:
        stored = load(project).pca.get(output)
    except BookkeepingError:
        stored = None
    return resolve_path(project, stored) if stored else _path(project, default)


def _scores_file(project: Project) -> Path:
    return _recorded(project, "scores", "_pca/pca_scores.h5")


def _changepoints_file(project: Project) -> Path:
    return _recorded(project, "changepoints", "_pca/changepoints.h5")


def _names(cls: type[Options]) -> set[str]:
    return {f.name for f in fields(cls)}


def _resolve(project: Project, cls: type[Options], typed: Mapping):
    """``cls`` resolved from ``project``'s ``config.yaml`` (its ``computing`` block for a computing class), with
    what was typed for the run over it."""
    stage = () if cls.SECTION == "computing" else MODEL_STAGE
    config = read_settings(project.config_file, cls, stage_classes=stage)
    return cls.resolve(config=config, explicit={k: v for k, v in typed.items() if k in _names(cls)})


def _check_typed(typed: Mapping, classes: Sequence[type[Options]] = FIT_CLASSES, step: str = "Fit model") -> None:
    unknown = sorted(set(typed) - set().union(*(_names(cls) for cls in classes)))
    if unknown:
        raise unknown_names(step, unknown)


def _save(project: Project, typed: Mapping, classes: Sequence[type[Options]] = FIT_CLASSES) -> None:
    """Save the settings ``typed`` for a run, each class's into its section."""
    for cls in classes:
        mine = {name: value for name, value in typed.items() if name in _names(cls)}
        if mine:
            save_settings(project, cls, mine)


def _before(project: Project, typed: Mapping) -> dict:
    """The fit settings among ``typed`` as ``config.yaml``'s ``model`` section holds them before ``_save`` (None
    for one it does not hold, which reads as the setting's default)."""
    names = [name for name in typed if name in setting_fields(FitOptions)]
    if not names:
        return {}
    section = read_config(project.config_file).get(FitOptions.SECTION)
    section = section if isinstance(section, Mapping) else {}
    return {name: section.get(name) for name in names}


def _put_back(project: Project, before: Mapping | None) -> None:
    """Put the fit settings a fit refused before it ran had saved back as they were, ``before``, when the project
    has a model from before, so the kept model stays up to date (module docstring)."""
    if not before or not _path(project, MODEL_FILE).is_file():
        return
    with contextlib.suppress(Exception):  # what refused the fit is the problem to show; the settings stay as typed
        save_settings(project, FitOptions, dict(before))


def _names_this_process(record: Mapping) -> bool:
    """Whether the submission ``record`` is the one of the fit this process runs: its SLURM job (``SLURM_JOB_ID``)
    for a job, else this process on this computer."""
    if record.get("job_id") is not None:
        return str(record["job_id"]) == os.environ.get("SLURM_JOB_ID")
    return record.get("pid") == os.getpid() and record.get("host") == socket.gethostname()


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_yaml(path: Path, record: Mapping) -> None:
    """Write a small record whole, through a temporary name, so a reader never sees half of one."""
    partial = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.partial")
    partial.write_text(dump_block_yaml(dict(record)))
    os.replace(partial, path)


def _submission(project: Project) -> dict | None:
    path = _path(project, SUBMITTED_FILE)
    try:
        record = read_yaml(str(path)) if path.is_file() else None
    except Exception:  # noqa: BLE001 -- a record half written by hand is no record
        record = None
    return dict(record) if isinstance(record, Mapping) else None


def _mark(project: Project, *, of: Callable[[Mapping], bool] | None = None, **values) -> None:
    """Add ``values`` to the submission record, when there is one, and, with ``of``, only when it is the fit ``of``
    says (``_names_this_process``). Marks made at once in this process (Stop, and the waiter noting the exit code)
    are made one after the other, so neither loses the other's."""
    with _MARKING:
        record = _submission(project)
        if record is not None and (of is None or of(record)):
            _write_yaml(_path(project, SUBMITTED_FILE), {**record, **values})


_MARKING = threading.Lock()


# ------------------------------------------------------------------------------- the recordings and the target


def _index(project: Project, *, quiet: bool) -> dict:
    """``session_index(project)``; what reading it prints (recordings left out, names that are not recordings)
    becomes status lines of the running step, or nothing when ``quiet``."""
    sessions_folder(project)  # stops, saying why, when moseq2-project.yaml lists no sessions or can't be read
    printed = io.StringIO()
    capture.install()
    with capture.captured(report.current(), printed):  # this thread's printing only
        index = session_index(project)
    if not quiet:
        for line in printed.getvalue().splitlines():
            if line.strip():
                report.current().status(line)
    return index


def _included(project: Project, *, quiet: bool = False) -> list[dict]:
    """The included recordings, in recording order: each one's ``key``, ``uuid``, ``group`` and extraction."""
    index = _index(project, quiet=quiet)
    files = index["files"]
    if not files:
        raise BookkeepingError(
            f"Every recording in {project.bookkeeping_file} is listed under exclude in {project.config_file}, so "
            "there is nothing to fit. Include at least one recording again in Setup's recording list (or with "
            "`moseq2 setup --include`).")
    return [{"key": f["key"], "uuid": f["uuid"], "group": f["group"], "h5": f["path"][0]} for f in files]


def target_duration(project: Project) -> float | None:
    """The syllable length, in seconds, a fit in ``project`` aims for: ``target_duration`` in ``config.yaml``'s
    ``model`` section, else the median time between the project's changepoints; None when neither is there."""
    opts = _resolve(project, FitOptions, {})
    if opts.target_duration is not None:
        return float(opts.target_duration)
    return _changepoints_median(project)


def _changepoints_median(project: Project) -> float | None:
    path = _changepoints_file(project)
    try:
        return read_changepoints(path).median() if path.is_file() else None
    except (OSError, KeyError):
        return None


def _frame_rate(project: Project, recordings: Sequence[Mapping]) -> float:
    """The recordings' frame rate: the changepoints file's, else the median of their extractions', else 30."""
    path = _changepoints_file(project)
    with contextlib.suppress(OSError, KeyError):
        if path.is_file():
            rate = read_changepoints(path).frame_rate()
            if rate:
                return float(rate)
    rates = []
    for item in recordings:
        with contextlib.suppress(OSError, ValueError, KeyError):
            with h5py.File(item["h5"], "r") as f:
                rates.append(frame_rate(f))
    return float(np.median(rates)) if rates else 30.0


#: W28: Fit model before Scores and changepoints.
NO_SCORES = "Fit model needs the PC scores and changepoints, and this project has {has}."
SCORES_FIX = "run `moseq2 scores-and-changepoints` (or the notebook's Scores and changepoints step) first."


def _check_inputs(project: Project, opts: FitOptions) -> None:
    """W28: stop when the project has no PC scores, or no changepoints when the fit aims for their median."""
    if not _scores_file(project).is_file():
        raise ExpectedError(NO_SCORES.format(has="no PC scores yet"), fix=SCORES_FIX)
    aims_for_changepoints = opts.kappa is None and opts.target_duration is None
    if aims_for_changepoints and _changepoints_median(project) is None:
        first = SCORES_FIX[:-1]
        raise ExpectedError(
            NO_SCORES.format(has="PC scores but no changepoints"),
            fix=f"{first}, or set the target syllable length yourself.",
            command_line_fix=f"{first}, or set the syllable length yourself with `--target-duration SECONDS`.")


#: W30 when ``separate_trans`` was typed for the fit rather than set in ``config.yaml`` (Claude's drafts).
SEPARATE_TRANS_TYPED = ("`separate_trans` is on for this fit, which fits each group its own transitions, and every "
                        "included recording is in group {group}.")
SEPARATE_TRANS_TYPED_FIX = ("give the recordings their groups with `moseq2 assign-groups` (or the notebook's Assign "
                            "groups step), then fit again with `separate_trans` on.")
SEPARATE_TRANS_TYPED_COMMAND = ("give the recordings their groups with `moseq2 assign-groups`, then run "
                                "`moseq2 fit-model --separate-trans` again.")


def _check_groups(project: Project, opts: FitOptions, recordings: Sequence[Mapping], typed: Mapping) -> None:
    """W30: stop when ``separate_trans`` is on and every included recording is in one group. When it was typed
    for this fit, the message says so and says to give it again: the refusal puts the typed settings back when
    there is a model from before (module docstring), so ``config.yaml`` need not hold it."""
    found = {item["group"] for item in recordings}
    if not opts.separate_trans or len(found) >= 2:
        return
    group = next(iter(found))
    if typed.get("separate_trans"):
        raise ExpectedError(SEPARATE_TRANS_TYPED.format(group=group), fix=SEPARATE_TRANS_TYPED_FIX,
                            command_line_fix=SEPARATE_TRANS_TYPED_COMMAND)
    config = project.config_file
    raise ExpectedError(
        f"`separate_trans` is on in {config}, which fits each group its own transitions, and every included "
        f"recording is in group {group}.",
        fix=f"give the recordings their groups with `moseq2 assign-groups` before fitting, or set "
            f"`separate_trans: false` in the `model` section of {config}.")


def kappa_line(project: Project, kappa: float) -> str:
    """W37: what a fit with kappa held fixed says first."""
    return (f"Kappa stays at {kappa:g} for the whole fit, as set in {project.config_file}, so syllable length "
            "follows from it rather than from a target. To aim for a syllable length instead, remove `kappa` from "
            "the `model` section.")


# ------------------------------------------------------------------------------- starting a fit


#: W35's ``{where}``, by where a fit was started.
_STARTED_IN = {"notebook": "in a notebook", "command line": "on the command line", "cluster": "on the cluster",
               "script": "in a Python script"}


def _already_running(run: FitRun) -> StepRunning:
    """W35: the fit ``run`` is already queued or running in the project."""
    where = _STARTED_IN.get(run.where, run.where)
    what = "Labelling new recordings" if run.labelling else "A fit"
    words = run.words
    return StepRunning(
        f"{what} is already running in this project: it was started {time_of_day(run.started, at=True)} {where} "
        f"({run.runner}) and is at {words.unit} {run.done or 0} of {run.total}.",
        fix=f"wait for it (`moseq2 {words.command} --wait`), or stop it (`moseq2 {words.command} --stop`, or Stop in "
            f"the notebook's {words.step} step).")


def _check_not_running(project: Project) -> FitRun | None:
    """W35: stop when a fit is already queued or running in the project. The last fit, as it ended, otherwise."""
    run = fit_run(project)
    if run is None or not run.live:
        return run
    raise _already_running(run)


def _read_holder(path: Path) -> dict | None:
    """The process a lock or claim file names; {} when there is no file, None when it can't be read (one being
    written)."""
    try:
        holder = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return None
    return holder if isinstance(holder, dict) else None


def _lock_to_take_over(project: Project, last: FitRun | None) -> Path | None:
    """The Fit model lock the last fit, known to have failed or stopped, left on another computer, which a new fit
    removes before it starts (module docstring, step 1); None when there is none to remove.

    A lock naming a cluster job (its own ``job``, else the last fit's job for a lock a job holds) stays while SLURM
    lists that job as queued or running, as it does a cancelled job until its process has ended: that process still
    holds the lock, and the start stops with W35, as for a fit still running. Reading the fit's state still calls
    the cancelled fit stopped (``fit_run``)."""
    if last is None or last.state not in ("failed", "stopped"):
        return None
    path = _path(project, LOCK_FILE)
    holder = _read_holder(path)
    if not holder or holder.get("host") == socket.gethostname():
        return None
    job = holder.get("job") or (last.job_id if holder.get("where") == "cluster" else None)
    if job is not None:
        found = job_states([str(job)]).get(str(job))
        if found is not None and found.state in ("queued", "running"):
            raise _already_running(replace(last, job_id=str(job), where="cluster"))
    return path


def _claim_gone(path: Path, holder: Mapping | None) -> bool:
    """Whether the claim at ``path``, naming ``holder``, was left by a start that has ended: its process on this
    computer is gone, or it is older than ``STALLED_AFTER`` seconds."""
    if holder is None:  # being written now, unless it was left half written long ago
        with contextlib.suppress(OSError):
            return time.time() - path.stat().st_mtime > STALLED_AFTER
        return False
    since = _seconds_since(holder.get("started"))
    if since is not None and since > STALLED_AFTER:
        return True
    if holder.get("host") != socket.gethostname():
        return False
    try:
        return not process_running(int(holder.get("pid")))
    except (TypeError, ValueError):
        return True


#: W59: what a start says when another start has held the claim for ``STARTING_WAIT`` seconds (Claude's draft).
STILL_STARTING = ("Another fit is being started in this project {where} (process {pid} on {host}), and it hasn't "
                  "finished starting after a minute.")
STILL_STARTING_FIX = ("wait for it, then see where it stands with `moseq2 show-status`. If nothing is starting a fit, "
                      "delete {path} and start again.")


@contextlib.contextmanager
def _starting(project: Project):
    """Hold the project's claim to start a fit (``STARTING_FILE``) for the block, waiting up to ``STARTING_WAIT``
    seconds for another start to finish with it; one left by a start that has ended is taken over."""
    path = _path(project, STARTING_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    end = time.monotonic() + STARTING_WAIT
    while True:
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            break
        except FileExistsError:
            holder = _read_holder(path)
            if holder == {}:
                continue  # removed meanwhile
            if _claim_gone(path, holder):
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
                continue
            if time.monotonic() > end:
                holder = holder or {}
                raise StepRunning(STILL_STARTING.format(where=_STARTED_IN.get(holder.get("where"), "elsewhere"),
                                                        pid=holder.get("pid"), host=holder.get("host")),
                                  fix=STILL_STARTING_FIX.format(path=path)) from None
            time.sleep(0.2)
    with os.fdopen(handle, "w") as stream:
        json.dump({"pid": os.getpid(), "host": socket.gethostname(), "started": _now(), "where": started_from()},
                  stream)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


@dataclass(frozen=True)
class _Prepared:
    opts: FitOptions | ApplyOptions
    computing: FitComputing | ApplyComputing
    job_file: Path
    frames: int
    #: The rounds the fit runs, or the recordings labelling labels.
    rounds: int
    labelling: bool = False
    #: The fit settings ``config.yaml`` held before the run saved its own (``_before``), put back when the start is
    #: refused before the fit runs (``_put_back``).
    before: Mapping | None = None
    #: Whether the run only computes the syllables' results of the model as it is (``_only_results``).
    finishing: bool = False


def _count(scores: Path, uuids: Sequence[str], var_name: str) -> int:
    """How many frames of the recordings ``uuids`` have scores."""
    total = 0
    with contextlib.suppress(OSError, KeyError), h5py.File(scores, "r") as f:
        for uuid in uuids:
            values = f[var_name][uuid][()]
            total += int(np.sum(~np.isnan(values).any(axis=1)))
    return total


def _where_it_runs(computing: FitComputing | ApplyComputing, where: str) -> dict:
    """The job block's account of where the run goes: where it was started from (``cluster`` for a job, which the
    lock the job holds then names, W8) and the cores a run on this computer may use."""
    on_cluster = computing.cluster_type == "slurm"
    return {"where": "cluster" if on_cluster else where, "cluster_type": computing.cluster_type,
            "cores": None if on_cluster else computing.cores}


#: What a run says when the model is up to date and only its syllables' results are not (Claude's draft).
FINISHING = ("The model in {model} is up to date and its syllables' results are unfinished, so this run computes "
             "them without fitting again.")


def _only_results(project: Project) -> bool:
    """Whether the model is up to date with the settings saved and only the syllables' results, which
    ``moseq2_viz`` joins to Fit model's outputs (``moseq2_common.up_to_date.JOINED``), are not."""
    judged = Walk(project).step("fit-model")
    if judged is None or "" not in judged.outputs or len(judged.outputs) < 2:
        return False
    return judged.outputs[""].state == "current" and any(
        state.state != "current" for name, state in judged.outputs.items() if name != "")


def _prepare(project: Project, typed: Mapping, where: str, even_if_out_of_date: bool | None, *,
             finish: bool = False) -> _Prepared | None:
    """Steps 1 to 5 of the module docstring: the checks, the settings saved, the target and the job file; None when
    told not to go ahead while Scores and changepoints is out of date. A check that stops after the settings were
    saved puts them back (``_put_back``). A run whose model is up to date while its syllables' results are not
    computes only them (``_only_results``, the job file's ``finish``), when it computes them at all: always on the
    cluster and in ``start``'s process, which run ``moseq2 run-job``, and in ``fit_model``'s when it is given
    ``after`` (``finish``)."""
    _check_typed(typed)
    check_not_old(project.folder)
    last = _check_not_running(project)
    left = _lock_to_take_over(project, last)
    if not going_ahead(earlier_out_of_date(project, "fit-model"), even_if_out_of_date):
        return None
    if left is not None:
        with contextlib.suppress(FileNotFoundError):
            left.unlink()
    before = _before(project, typed)
    _save(project, typed)
    try:
        opts = _resolve(project, FitOptions, {})
        computing = _resolve(project, FitComputing, {})
        check_targets(opts, f"the `model` section of {project.config_file}")
        _check_inputs(project, opts)
        recordings = _included(project)
        _check_groups(project, opts, recordings, typed)
        fps = _frame_rate(project, recordings)
        finishing = (finish or computing.cluster_type == "slurm") and _only_results(project)
        seconds = None
        if finishing:
            report.current().status(FINISHING.format(model=_path(project, MODEL_FILE)))
        elif opts.kappa is None:
            seconds = float(opts.target_duration) if opts.target_duration is not None else \
                _changepoints_median(project)
        else:
            report.current().status(kappa_line(project, opts.kappa))
        folder = _folder(project)
        folder.mkdir(parents=True, exist_ok=True)
        for earlier in (SUBMITTED_FILE, PROGRESS_FILE):
            _path(project, earlier).unlink(missing_ok=True)
        left_out = [key for key in read_exclude(project) if key in load(project).sessions]
        job_file = opts.to_yaml(job_settings_file(folder, "fit"), job={
            "project": str(Path(project.folder).absolute()), "step": "fit-model",
            "sessions": [item["key"] for item in recordings],
            "uuids": {item["key"]: item["uuid"] for item in recordings},
            "groups": {item["key"]: item["group"] for item in recordings},
            "exclude": left_out,
            "target_duration": seconds, "target_frames": None if seconds is None else seconds * fps, "fps": fps,
            **_where_it_runs(computing, where), "started": _now(), **({"finish": True} if finishing else {})})
        frames = _count(_scores_file(project), [item["uuid"] for item in recordings], opts.var_name)
    except BaseException:
        _put_back(project, before)
        raise
    return _Prepared(opts=opts, computing=computing, job_file=job_file, frames=frames,
                     rounds=1 if finishing else opts.num_iter, before=before, finishing=finishing)


# ------------------------------------------------------------------------------- labelling new recordings


#: What labelling says without a model to label with, and its fixes (Claude's drafts).
NO_MODEL = "This project has no model yet, so there is nothing to label new recordings with."
NO_MODEL_FIX = "fit the model first in the Fit model step."
NO_MODEL_COMMAND = "fit the model first with `moseq2 fit-model`."
#: What labelling says about a model whose record doesn't say what its scores were computed from (Claude's draft).
UNNOTED_MODEL = ("{model} was fitted by an earlier build of MoSeq2, which didn't note what PCA its scores were "
                 "computed with, so the model can't be checked against new recordings' scores.")
#: What labelling says when the project's PCA isn't the one the model's scores were computed with (Claude's
#: drafts).
OTHER_PCA = ("Train PCA ran again after the model was fitted, so the project's PCA, {components}, isn't the one the "
             "model's scores were computed with, and the model can't label scores computed with it.")
NO_PCA = ("The project has no PCA at {components}, so new recordings' scores can't be computed with the one the "
          "model's scores were computed with.")
#: What the fixes of both say (Claude's drafts).
FIT_AGAIN_FIX = "fit the model again in the Fit model step, which labels every included recording."
FIT_AGAIN_COMMAND = "fit the model again with `moseq2 fit-model`, which labels every included recording."
#: What labelling says when the scores have none for a recording to label, named in the sentence or, past two,
#: listed after the fix, and its fixes for one recording and for several (Claude's drafts).
NO_SCORES_FOR = ("The PC scores in {scores} have none for {recordings}, which {were} extracted after the scores were "
                 "computed.")
NO_SCORES_FOR_FIX = ("run Scores and changepoints, then label the new recordings again. To leave {them} out instead, "
                     "untick {them} in Setup's recording list.")
NO_SCORES_FOR_COMMAND = ("run `moseq2 scores-and-changepoints`, then `moseq2 apply-model` again. To leave {them} out "
                         "instead, run `moseq2 setup --exclude RECORDING`{each}.")
#: What labelling says when every included recording has labels (Claude's draft).
NOTHING_TO_LABEL = "Every included recording has labels from the model, so there is nothing new to label."
#: What labelling says first: how many recordings it labels (Claude's draft).
LABELLING_LINE = "Labelling {n} recording{s} with the project's model."


def _model_record(project: Project) -> Mapping | None:
    """The record of the project's model; None when there is no model, or no record that can be read."""
    model = _path(project, MODEL_FILE)
    if not model.is_file():
        return None
    try:
        record = read_record(model)
    except Exception:  # noqa: BLE001 -- a record that can't be read says nothing about the model
        return None
    return record if isinstance(record, Mapping) else None


def _notes(record: Mapping | None) -> Mapping:
    notes = (record or {}).get("notes")
    return notes if isinstance(notes, Mapping) else {}


def _applied(record: Mapping | None) -> Mapping:
    """The record of the labelling that added labels to the model, as the model's record notes it; empty when none
    did."""
    applied = _notes(record).get("applied")
    return applied if isinstance(applied, Mapping) else {}


def _applied_keys(record: Mapping | None) -> list[str]:
    """The recordings, by session key, whose labels were added to the model after it was fitted."""
    return [str(key) for key in _notes(_applied(record)).get("sessions") or []]


def _applied_uuids(record: Mapping | None) -> list[str]:
    return [str(uuid) for uuid in _notes(_applied(record)).get("uuids") or []]


def _labels_current(project: Project, record: Mapping | None) -> bool:
    """Whether the labels added to the model were labelled from the PC scores as they are now."""
    applied = _applied(record)
    scores = _scores_file(project)
    entry = input_entry(applied, project, scores) if applied else None
    return entry is not None and scores.is_file() and unchanged(entry, scores)


def recordings_to_label(project: Project) -> list[dict]:
    """The included recordings the project's model labels nothing of: those it was not fitted to, less those whose
    labels were added to it from the PC scores as they are now (``_add_labels``); each one's ``key``, ``uuid``,
    ``group`` and extraction (``h5``), in recording order. None when there is no model, or no recording included."""
    record = _model_record(project)
    if record is None:
        return []
    try:
        included = _included(project, quiet=True)
    except BookkeepingError:
        return []
    labelled = {str(key) for key in _notes(record).get("sessions") or []}
    if _labels_current(project, record):
        labelled |= set(_applied_keys(record))
    return [item for item in included if item["key"] not in labelled]


def labels_added(project: Project) -> dict:
    """Which included recordings the project's model labels, by session key: those it was fitted to (``fitted``)
    and those whose labels were added to it after (``added``); when they were added (``when``, ISO; None when none
    were), and whether those labels are from the PC scores as they are now (``current``). Empty when there is no
    model."""
    record = _model_record(project)
    if record is None:
        return {}
    try:
        included = {item["key"] for item in _included(project, quiet=True)}
    except BookkeepingError:
        included = set()
    fitted = [str(key) for key in _notes(record).get("sessions") or [] if str(key) in included]
    return {"fitted": fitted, "added": [key for key in _applied_keys(record) if key in included],
            "when": _applied(record).get("ended"), "current": _labels_current(project, record)}


def _components_file(project: Project) -> Path:
    return _recorded(project, "components", "_pca/pca.h5")


def _same_entry(noted: Mapping | None, now: Mapping | None) -> bool:
    """Whether two records' entries for one input describe the same file: the same run when either names one, else
    the same size and content hash."""
    if not isinstance(noted, Mapping) or not isinstance(now, Mapping):
        return False
    if noted.get("run") is not None or now.get("run") is not None:
        return noted.get("run") == now.get("run")
    a, b = noted.get("fingerprint"), now.get("fingerprint")
    return isinstance(a, Mapping) and isinstance(b, Mapping) and \
        (a.get("size"), a.get("sha256")) == (b.get("size"), b.get("sha256"))


def _scores_source(project: Project, extractions: Mapping[str, str]) -> dict:
    """What the project's PC scores were computed from, as their record lists it: the PCA (``components``) and the
    extraction of each recording in ``extractions`` (session key: extraction), by key. Empty when the scores carry
    no record that can be read."""
    try:
        computed = read_record(_scores_file(project))
    except Exception:  # noqa: BLE001 -- scores whose making can't be read were made from nothing known
        return {}
    if not isinstance(computed, Mapping):
        return {}
    return {"components": input_entry(computed, project, _components_file(project)),
            "extractions": {key: input_entry(computed, project, h5) for key, h5 in extractions.items()}}


def _fitted_scores(project: Project, record: Mapping) -> bool:
    """Whether the PC scores now are, for every recording the model was fitted to, the ones it was fitted to:
    computed with the same PCA from the same extractions as the record's ``scores_from`` notes."""
    noted = _notes(record).get("scores_from")
    if not isinstance(noted, Mapping):
        return False
    try:
        extractions = {item["key"]: item["h5"] for item in _included(project, quiet=True)}
    except BookkeepingError:
        return False
    fitted = [str(key) for key in _notes(record).get("sessions") or []]
    if any(key not in extractions for key in fitted):
        return False
    now = _scores_source(project, {key: extractions[key] for key in fitted})
    if not now or not _same_entry(noted.get("components"), now["components"]):
        return False
    return all(_same_entry((noted.get("extractions") or {}).get(key), now["extractions"].get(key)) for key in fitted)


def check_can_label(project: Project) -> None:
    """Stop when labelling new recordings can't start: a fit or labelling is already running (W35), the project has
    no model, its record doesn't say what the model's scores were computed with, or the project's PCA isn't that one
    (module docstring). Reads the project and writes nothing."""
    check_not_old(project.folder)
    _check_not_running(project)
    record = _model_record(project)
    model = _path(project, MODEL_FILE)
    if record is None:
        raise ExpectedError(NO_MODEL, fix=NO_MODEL_FIX, command_line_fix=NO_MODEL_COMMAND)
    noted = _notes(record).get("scores_from")
    if not isinstance(noted, Mapping) or not isinstance(noted.get("components"), Mapping):
        raise ExpectedError(UNNOTED_MODEL.format(model=model), fix=FIT_AGAIN_FIX, command_line_fix=FIT_AGAIN_COMMAND)
    components = _components_file(project)
    if not components.is_file():
        raise ExpectedError(NO_PCA.format(components=components), fix=FIT_AGAIN_FIX,
                            command_line_fix=FIT_AGAIN_COMMAND)
    if not unchanged(noted["components"], components):
        raise ExpectedError(OTHER_PCA.format(components=components), fix=FIT_AGAIN_FIX,
                            command_line_fix=FIT_AGAIN_COMMAND)


def _check_scores_cover(project: Project, recordings: Sequence[Mapping], var_name: str) -> None:
    """Stop when the PC scores have none for some of ``recordings``."""
    scores = _scores_file(project)
    found: set = set()
    with contextlib.suppress(OSError, KeyError), h5py.File(scores, "r") as f:
        found = set(f[var_name])
    missing = [item["key"] for item in recordings if item["uuid"] not in found]
    if missing:
        one = len(missing) == 1
        them = "it" if one else "them"
        named = in_sentence(missing, below="the {n} recordings to label listed below")
        raise ExpectedError(NO_SCORES_FOR.format(scores=scores, recordings=named, were="was" if one else "were"),
                            fix=NO_SCORES_FOR_FIX.format(them=them),
                            command_line_fix=NO_SCORES_FOR_COMMAND.format(them=them, each="" if one else " for each"),
                            items=missing)


def _prepare_labelling(project: Project, typed: Mapping, where: str) -> _Prepared | None:
    """Labelling's checks (``check_can_label``), its settings saved and the job file that labels the recordings to
    label (module docstring); None, saying so, when there are none."""
    _check_typed(typed, APPLY_CLASSES, "Apply model")
    check_can_label(project)
    last = fit_run(project)
    left = _lock_to_take_over(project, last)
    recordings = recordings_to_label(project)
    if not recordings:
        report.current().status(NOTHING_TO_LABEL)
        return None
    _check_scores_cover(project, recordings, _resolve(project, ApplyOptions, typed).var_name)
    if left is not None:
        with contextlib.suppress(FileNotFoundError):
            left.unlink()
    _save(project, typed, APPLY_CLASSES)
    opts = _resolve(project, ApplyOptions, {})
    computing = _resolve(project, ApplyComputing, {})
    n = len(recordings)
    report.current().status(LABELLING_LINE.format(n=n, s="" if n == 1 else "s"))
    folder = _folder(project)
    folder.mkdir(parents=True, exist_ok=True)
    for earlier in (SUBMITTED_FILE, PROGRESS_FILE):
        _path(project, earlier).unlink(missing_ok=True)
    left_out = [key for key in read_exclude(project) if key in load(project).sessions]
    job_file = opts.to_yaml(job_settings_file(folder, "fit"), job={
        "project": str(Path(project.folder).absolute()), "step": "fit-model", "labelling": True,
        "sessions": [item["key"] for item in recordings],
        "uuids": {item["key"]: item["uuid"] for item in recordings},
        "groups": {item["key"]: item["group"] for item in recordings},
        "exclude": left_out, **_where_it_runs(computing, where), "started": _now()})
    frames = _count(_scores_file(project), [item["uuid"] for item in recordings], opts.var_name)
    return _Prepared(opts=opts, computing=computing, job_file=job_file, frames=frames, rounds=n, labelling=True)


def _refused(partition: str, answer: str, words: _Words = _FITTING) -> SubmitError:
    """W16 with Fit model's words: sbatch refused the fit's job. The command line's fix says to give the options
    again, since the refusal puts the fit settings typed back when there is a model from before (module docstring;
    Claude's draft); the GUI's fields keep what was typed."""
    check = (f"check that the partition {partition} exists and that this computer can submit jobs "
             "(`sbatch --version`), then")
    whose = "the labelling's" if words is _LABELLING else "the fit's"
    return SubmitError(f"The cluster refused {whose} job. sbatch said: {answer}", answer=answer,
                       fix=f"{check} press {words.button} again.",
                       command_line_fix=f"{check} run `moseq2 {words.command}` again with the options you gave it.")


def _submitted(prepared: _Prepared) -> dict:
    """What every submission record notes of the run: its job file, how many rounds or recordings, and whether it
    labels."""
    noted = {"settings_file": prepared.job_file.name, "rounds": prepared.rounds}
    if prepared.labelling:
        noted["labelling"] = True
    if prepared.finishing:
        noted["finishing"] = True
    return noted


def _submit(project: Project, prepared: _Prepared) -> FitRun:
    """Submit the fit as one SLURM job and record it (module docstring)."""
    computing = prepared.computing
    wall_time = computing.wall_time
    if wall_time == "auto":
        wall_time = f"{wall_time_hours(prepared.frames, 1 if prepared.labelling else prepared.rounds)}:00:00"
    command = job_command("run-job", prepared.job_file) + "; "
    log = _path(project, JOB_LOG)
    resources = dict(cpus=FIT_JOB_CPUS, memory=computing.memory, partition=computing.partition,
                     wall_time=wall_time, prefix=computing.prefix)
    try:
        job_id = submit(command, name=JOB_NAME, log=log, **resources)
    except BaseException as error:
        _put_back(project, prepared.before)
        if isinstance(error, SubmitError):
            raise _refused(computing.partition, error.answer, _words(prepared.labelling)) from error
        raise
    sbatch = sbatch_command(command, ncpus=FIT_JOB_CPUS, memory=computing.memory, partition=computing.partition,
                            wall_time=wall_time, prefix=computing.prefix, name=JOB_NAME, log=log, parsable=True)
    _write_yaml(_path(project, SUBMITTED_FILE), {
        "where": "cluster", "job_id": job_id, "started": _now(), "sbatch": sbatch, "memory": computing.memory,
        "wall_time": wall_time, "log": Path(JOB_LOG).name, **_submitted(prepared)})
    return fit_run(project)


def fit_model(project: Project, *, settings: Mapping | None = None, even_if_out_of_date: bool | None = None,
              reporter: Reporter | None = None, after: Callable[[Project], object] | None = None) -> FitRun | None:
    """Fit model in ``project`` (module docstring): on this computer, in this process, returning once the fit has
    ended; on a cluster, submitting the job and returning at once. Where the fit stands, as a ``FitRun``.

    While Scores and changepoints is out of date, ``even_if_out_of_date`` decides whether to go ahead with the
    scores as they are (None: raise ``EarlierOutOfDate`` before anything is saved; False: nothing is done, and None
    is returned). Ctrl-C, or a stop the reporter asks for, stops the fit: the model from before is kept (or, once
    the model is saved, the model and the syllables' results finished), the settings typed stay saved, and the
    submission record notes it as stopped. ``after`` computes the syllables' results once the model is saved, on
    this computer (``run_job``); a job on the cluster computes them through ``moseq2 run-job``.
    """
    typed = dict(settings or {})
    return _here(project, lambda: _prepare(project, typed, started_from(), even_if_out_of_date,
                                           finish=after is not None), reporter, after=after)


def label_recordings(project: Project, *, settings: Mapping | None = None,
                     reporter: Reporter | None = None) -> FitRun | None:
    """Label the recordings the project's model labels nothing of (``recordings_to_label``) with it, and add their
    labels to it (module docstring): on this computer, in this process, returning once labelling has ended; on a
    cluster, submitting the job and returning at once. Where it stands, as a ``FitRun``; None, saying so, when there
    is nothing to label. Ctrl-C, or a stop the reporter asks for, stops it, and the model is kept as it was."""
    typed = dict(settings or {})
    return _here(project, lambda: _prepare_labelling(project, typed, started_from()), reporter)


def _here(project: Project, prepare: Callable[[], _Prepared | None], reporter: Reporter | None, *,
          after: Callable[[Project], object] | None = None) -> FitRun | None:
    """Run what ``prepare`` prepares under the claim to start (``_starting``): in this process on this computer,
    returning once it has ended (``run_job``, with ``after``), or as one SLURM job, returning at once."""
    check_not_old(project.folder)  # before the claim, so a 1.5 project is left as it was
    with reporting(reporter):
        with _starting(project):
            prepared = prepare()
            if prepared is None:
                return None
            if prepared.computing.cluster_type == "slurm":
                return _submit(project, prepared)
            try:
                _write_yaml(_path(project, SUBMITTED_FILE), {
                    "where": started_from(), "pid": os.getpid(), "host": socket.gethostname(), "started": _now(),
                    "log": None, **_submitted(prepared)})
            except BaseException:
                _put_back(project, prepared.before)
                raise
        try:
            run_job(prepared.job_file, after=after)
        except (KeyboardInterrupt, StepStopped):
            _mark(project, of=_names_this_process, stopped=_now())
            raise
        return fit_run(project)


def _wait_for(child: subprocess.Popen, project: Project) -> None:
    """Note the exit code of the fit's child process in the submission record once it ends."""
    code = child.wait()
    record = _submission(project)
    if record is not None and record.get("pid") == child.pid:
        _mark(project, exit_code=code)


def start(project: Project, *, settings: Mapping | None = None, even_if_out_of_date: bool | None = None,
          reporter: Reporter | None = None) -> FitRun | None:
    """Start Fit model in ``project`` for the notebook's step and return at once: on this computer as a child
    process of its own (``python -m moseq2_app run-job models/fit-job.yaml``, its output in ``JOB_LOG``), which
    ends with the kernel that started it; on a cluster as the job (module docstring).
    What it says before the fit starts goes to ``reporter``. Where the fit stands, as a ``FitRun``;
    ``even_if_out_of_date`` as for ``fit_model``, None when told not to go ahead."""
    typed = dict(settings or {})
    return _apart(project, lambda: _prepare(project, typed, started_from(), even_if_out_of_date, finish=True),
                  reporter)


def start_labelling(project: Project, *, settings: Mapping | None = None,
                    reporter: Reporter | None = None) -> FitRun | None:
    """Start ``label_recordings`` for the notebook and return at once, as ``start`` starts a fit: apart from the
    kernel on this computer, or as the job. Where it stands, as a ``FitRun``; None when there is nothing to
    label."""
    typed = dict(settings or {})
    return _apart(project, lambda: _prepare_labelling(project, typed, started_from()), reporter)


def _apart(project: Project, prepare: Callable[[], _Prepared | None], reporter: Reporter | None) -> FitRun | None:
    """Start what ``prepare`` prepares under the claim to start (``_starting``) and return at once: a child process
    of its own on this computer, which ends with this process, or one SLURM job."""
    check_not_old(project.folder)  # before the claim, so a 1.5 project is left as it was
    with _starting(project):
        with reporting(reporter):
            prepared = prepare()
        if prepared is None:
            return None
        if prepared.computing.cluster_type == "slurm":
            return _submit(project, prepared)
        log = _path(project, JOB_LOG)
        try:
            with open(log, "w") as output:
                child = subprocess.Popen([sys.executable, "-m", "moseq2_app", "run-job", str(prepared.job_file)],
                                         stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                         cwd=str(project.folder),
                                         env={**os.environ, END_WITH_VARIABLE: str(os.getpid())})
        except BaseException:
            _put_back(project, prepared.before)
            raise
        _write_yaml(_path(project, SUBMITTED_FILE), {
            "where": started_from(), "pid": child.pid, "host": socket.gethostname(), "started": _now(),
            "log": log.name, **_submitted(prepared)})
    threading.Thread(target=_wait_for, args=(child, project), name="moseq2-fit-waiter", daemon=True).start()
    return fit_run(project)


# ------------------------------------------------------------------------------- the fit itself


@contextlib.contextmanager
def _cores(cores):
    """Keep this process to ``cores`` of the CPU cores it may use, for the block, where the system allows it."""
    if not cores or not hasattr(os, "sched_setaffinity"):
        yield
        return
    allowed = os.sched_getaffinity(0)
    if int(cores) >= len(allowed):
        yield
        return
    os.sched_setaffinity(0, sorted(allowed)[:int(cores)])
    try:
        yield
    finally:
        os.sched_setaffinity(0, allowed)


class _Stages:
    """The reporter the syllables' results are computed under: their bars and warnings go to the progress file
    (and on to the log), their status lines to the log alone, so the file's ``stage`` names the stage running
    (``FitRun.stage``)."""

    def __init__(self, progress: ProgressFileReporter, log: Reporter):
        self._progress = progress
        self._log = log

    def status(self, text: str) -> None:
        self._log.status(text)

    def warning(self, text: str) -> None:
        self._progress.warning(text)

    def progress(self, label: str, total: int | None = None, *, unit: str = ""):
        return self._progress.progress(label, total, unit=unit)

    def stop_requested(self) -> bool:
        return self._progress.stop_requested()


def run_job(job_file: str | os.PathLike, *, reporter: Reporter | None = None,
            after: Callable[[Project], object] | None = None) -> steps.FitResult | steps.ApplyResult | None:
    """Run the fit a job file names (``moseq2 run-job``): the file's ``model`` section is the fit's settings, its
    ``job:`` block the project, the recordings with their uuids and groups, the target and the cores. A ``job:``
    block that says ``labelling`` labels its recordings with the project's model instead (module docstring).

    Holding the step's lock, it fits into ``MODEL_FILE``, makes the model current, saves its figures and says
    W33, then computes the syllables' results with ``after`` (``moseq2_viz.explorer.after_fit``, which the app passes;
    nothing when None); with the ``job:`` block's ``finish``, it computes only them. What it does
    goes to ``reporter`` (the job's log) and, through a ``ProgressFileReporter``, into ``PROGRESS_FILE``: the
    rounds (or recordings), then each stage of the results on a bar of its name, and how it ended. A fit that
    stops or fails before its model is saved writes no model and leaves ``config.yaml`` as it is, holding the
    settings it was started with (module docstring); one that stops or fails computing the results keeps the
    model and the stages it finished. Labelling that stops or fails leaves the model as it was.
    """
    from moseq2_model import steps

    parent = os.environ.pop(END_WITH_VARIABLE, None)
    if parent:
        from moseq2_common.apart import end_with

        # the thread that started this process ends at once, so only the watch on the process itself applies
        end_with(int(parent), death_signal=False)
    data = read_config(job_file)
    check_top_level(job_file, data)
    job = data.get("job") or {}
    project = Project.at(job["project"])
    labelling = bool(job.get("labelling"))
    cls = ApplyOptions if labelling else FitOptions
    opts = cls.resolve(config=read_settings(job_file, cls, stage_classes=MODEL_STAGE))
    with reporting(reporter) as reporter:
        progress = ProgressFileReporter(_path(project, PROGRESS_FILE), bar=steps.APPLY_BAR if labelling else None,
                                        also=reporter)
        with progress, reporting(progress), terminate_as_interrupt():
            with step_lock(project, "fit-model", where=job.get("where")):
                with _cores(job.get("cores")):
                    if labelling:
                        return _label(project, opts, job)
                    result = None if job.get("finish") else _fit(project, opts, job)
                    if after is not None:
                        with reporting(_Stages(progress, reporter)):
                            after(project)
                    return result


def _start_record(project: Project, opts: FitOptions, job: Mapping, scores: Path) -> records.Record:
    inputs = [*settings_files(project), scores]
    if job.get("target_duration") is not None and opts.target_duration is None:
        inputs.append(_changepoints_file(project))
    record = records.start_record("fit-model", opts, inputs, project=project)
    record.note("sessions", list(job["sessions"]))
    record.note("exclude", list(job.get("exclude") or []))
    record.note("groups", dict(job.get("groups") or {}))
    record.note("target_duration", job.get("target_duration"))
    record.note("computing", {"cluster_type": job.get("cluster_type"), "cores": job.get("cores")})
    try:
        extractions = {item["key"]: item["h5"] for item in _included(project, quiet=True)}
    except BookkeepingError:
        extractions = {}
    record.note("scores_from", _scores_source(
        project, {key: extractions[key] for key in job["sessions"] if key in extractions}))
    return record


def _log_of(project: Project) -> str | None:
    record = _submission(project) or {}
    return str(_path(project, f"{MODELS_FOLDER}/{record['log']}")) if record.get("log") else None


def _fit(project: Project, opts: FitOptions, job: Mapping) -> steps.FitResult:
    from moseq2_model import steps
    from moseq2_model.train.util import FitNaNError

    keys = list(job["sessions"])
    uuids = [job["uuids"][key] for key in keys]
    groups = {job["uuids"][key]: job["groups"][key] for key in keys}
    scores = _scores_file(project)
    record = _start_record(project, opts, job, scores)
    output = _path(project, MODEL_FILE)
    try:
        result = steps.fit_model(scores, output, opts, target_frames=job.get("target_frames"), sessions=uuids,
                                 groups=groups, record=record, fps=float(job.get("fps") or 30.0))
    except FitNaNError as error:
        raise error.with_log(_log_of(project)) from None
    _make_current(project, output)
    _save_figures(project)
    report.current().status(closing_line(project))
    return result


def _label(project: Project, opts: ApplyOptions, job: Mapping) -> steps.ApplyResult:
    """``run_job``'s work when the job says ``labelling``: label its recordings with the project's model into
    ``NEW_LABELS_FILE``, under a record of its own, then add them to the model (``_add_labels``)."""
    from moseq2_model import steps

    keys = list(job["sessions"])
    uuids = [job["uuids"][key] for key in keys]
    groups = {job["uuids"][key]: job["groups"][key] for key in keys}
    scores = _scores_file(project)
    changepoints = _changepoints_file(project)
    model = _path(project, MODEL_FILE)
    inputs = [*settings_files(project), scores,
              *([changepoints] if changepoints.is_file() else []), model]
    record = records.start_record(APPLY_STEP, opts, inputs, project=project)
    record.note("sessions", keys)
    record.note("uuids", uuids)
    record.note("exclude", list(job.get("exclude") or []))
    record.note("groups", dict(job.get("groups") or {}))
    record.note("computing", {"cluster_type": job.get("cluster_type"), "cores": job.get("cores")})
    record.note("fitted_scores", _fitted_scores(project, _model_record(project) or {}))
    new = _path(project, NEW_LABELS_FILE)
    try:
        result = steps.apply_model(model, scores, new, opts, sessions=uuids, groups=groups, record=record)
        _add_labels(project, model, new)
    finally:
        for written in (new, sidecar_path(new)):
            written.unlink(missing_ok=True)
    report.current().status(labelled_line(project, len(keys)))
    return result


def _add_labels(project: Project, model: Path, new: Path) -> None:
    """Add the labels in ``new`` (``steps.apply_model``'s output, with its record) to the model file ``model``:
    to its ``labels``, ``keys``, ``train_list`` and ``metadata``, in that order after the recordings it was fitted
    to and those added before that are kept (module docstring). The model's record is kept as the fit wrote it,
    with the labelling's record as its note ``applied``; both files are written under temporary names and renamed
    into place together, so labelling that stops leaves the model as it was."""
    from moseq2_model.util import load_dict, save_dict

    contents = dict(load_dict(str(model)))
    added = load_dict(str(new))
    record = read_record(model)
    applied = {**read_record(new), "outputs": {"files": [str(model)]}}
    earlier = set(_applied_uuids(record))
    relabelled = {str(uuid) for uuid in added["keys"]}
    kept = earlier - relabelled if _labels_current(project, record) else set()
    order = [str(uuid) for uuid in contents.get("train_list", contents["keys"])]
    by_uuid = dict(zip(order, contents["labels"]))
    by_uuid.update(zip((str(uuid) for uuid in added["keys"]), added["labels"]))
    fitted = [uuid for uuid in order if uuid not in earlier]
    uuids = [*fitted, *(uuid for uuid in order if uuid in kept), *(str(uuid) for uuid in added["keys"])]
    contents["labels"] = [by_uuid[uuid] for uuid in uuids]
    contents["keys"] = list(uuids)
    if "train_list" in contents:
        contents["train_list"] = list(uuids)
    metadata = dict(contents.get("metadata") or {})
    groups = {str(uuid): group for uuid, group in (metadata.get("groups") or {}).items()
              if str(uuid) not in earlier or str(uuid) in kept}
    groups.update({str(uuid): group for uuid, group in (added.get("metadata") or {}).get("groups", {}).items()})
    listed = [str(uuid) for uuid in metadata.get("uuids") or [] if str(uuid) not in earlier or str(uuid) in kept]
    metadata["uuids"] = [*listed, *(uuid for uuid in uuids if uuid not in listed)]
    metadata["groups"] = groups
    contents["metadata"] = metadata
    if kept:
        notes = _notes(applied)
        before = _notes(_applied(record))
        keep = [key for key, uuid in zip(before.get("sessions") or [], before.get("uuids") or []) if str(uuid) in kept]
        applied = {**applied, "notes": {
            **notes, "sessions": [*keep, *(notes.get("sessions") or [])],
            "uuids": [*(str(uuid) for uuid in before.get("uuids") or [] if str(uuid) in kept),
                      *(notes.get("uuids") or [])],
            "groups": {**{key: group for key, group in (before.get("groups") or {}).items() if key in keep},
                       **(notes.get("groups") or {})}}}
    output = Path(os.path.abspath(model))
    with atomic_outputs(output.with_suffix(""), (output.suffix, ".yaml")) as temporary:
        partial = Path(f"{temporary}{output.suffix}")
        save_dict(str(partial), contents)
        write_record(partial, {**record, "notes": {**_notes(record), "applied": applied}})


def _make_current(project: Project, model: Path) -> None:
    stored = relative_path(project, model)

    def change(bookkeeping):
        fitted = bookkeeping.models.setdefault("fitted", [])
        if stored not in fitted:
            fitted.append(stored)
        bookkeeping.models["current"] = stored

    update(project, change)


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60} min"
    if seconds >= 60:
        return f"{seconds // 60} min {seconds % 60} s"
    return f"{seconds} s"


def closing_line(project: Project) -> str:
    """W33: what a finished fit says last."""
    model = _path(project, MODEL_FILE)
    results = fit_results(project)
    record = read_record(model)
    aiming = f" (aiming for {results['target']:.2f} s)" if results.get("target") else ""
    return (f"Fitted the model in {_duration(float(record.get('duration_seconds') or 0))}: {results['used']} "
            f"syllables make up 99% of the times syllables occur, and syllables last {results['median']:.2f} s "
            f"at the median{aiming}. Saved it as {model}, with its figures beside it; Assign groups and Analysis "
            f"use it.")


#: What labelling says last (Claude's draft).
LABELLED = ("Labelled {n} recording{s} with the model in {duration} and added {their} labels to {model}; Analysis "
            "takes {them} in when it runs again.")


def labelled_line(project: Project, n: int) -> str:
    """What labelling ``n`` new recordings says last, its time from the model's record."""
    model = _path(project, MODEL_FILE)
    applied = _applied(_model_record(project))
    return LABELLED.format(n=n, s="" if n == 1 else "s", duration=_duration(float(applied.get("duration_seconds") or 0)),
                           their="its" if n == 1 else "their", model=model, them="it" if n == 1 else "them")


# ------------------------------------------------------------------------------- where a fit stands


def _when(text) -> datetime | None:
    try:
        when = datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return None
    return when if when.tzinfo is not None else when.astimezone()


def _seconds_since(text) -> float | None:
    when = _when(text)
    return None if when is None else (datetime.now().astimezone() - when).total_seconds()


def _hours_text(value: float) -> str:
    return f"{value:g} hour" + ("" if value == 1 else "s")


def _wall_time(value: float) -> str:
    seconds = round(value * 3600)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _job_problem(log: Path | None, record: Mapping, job) -> ExpectedError:
    """Why the fit's job failed, from SLURM's state for it: out of memory (W12), out of time (W13), anything else
    (W14), in Fit model's words."""
    words = _words(bool(record.get("labelling")))
    button, command = words.button, words.command
    if job is not None and job.slurm_state == "OUT_OF_MEMORY":
        with contextlib.suppress(ValueError):
            memory = gigabytes(record.get("memory") or "")
            more = memory + 8
            return ExpectedError(f"The job ran out of its {memory:g} GB of memory.",
                                 fix=f"raise Memory per job to {more:g} GB and press {button} again.",
                                 command_line_fix=f"run `moseq2 {command} --memory {more:g}GB`.")
    if job is not None and job.slurm_state == "TIMEOUT":
        with contextlib.suppress(ValueError, TypeError):
            allowed = hours(record.get("wall_time") or "")
            if allowed:
                return ExpectedError(f"The job ran out of its {_hours_text(allowed)}.",
                                     fix=f"raise Time per job to {_hours_text(2 * allowed)} and press "
                                         f"{button} again.",
                                     command_line_fix=f"run `moseq2 {command} --wall-time "
                                                      f"{_wall_time(2 * allowed)}`.")
    fix = f"read the job's log, {log}, then press {button} again (`moseq2 {command}` on the command line)."
    if job is not None and job.slurm_state:
        reason = f" ({job.reason})" if job.reason else ""
        return ExpectedError(f"The job stopped with SLURM state {job.slurm_state}{reason}.", fix=fix)
    return ExpectedError("The job left the queue without finishing, and the cluster keeps no record of why.",
                         fix=fix)


#: The exit codes of a process the system killed (SIGKILL), as the waiter and a shell report them.
_KILLED = (-9, 137)


def _died(run: dict, record: Mapping, log: Path | None, progress: Mapping | None = None) -> ExpectedError:
    """W46: why a fit's process ended without finishing. A process on this computer that ended with its progress
    file still saying ``running`` was ended outright, as one the system killed is, even when no exit code was
    noted (the kernel that started it was restarted, so nothing waited for it)."""
    words = _words(bool(record.get("labelling")))
    where = where_it_ended(FitRun(state="failed", **run))
    verb = "label" if words is _LABELLING else "fit"
    code = record.get("exit_code")
    killed = code is None and progress is not None and progress.get("state") == "running" \
        and record.get("host") == socket.gethostname()
    if code in _KILLED or killed:
        return ExpectedError(
            f"{words.The} ended {where} without finishing: this computer stopped it, which almost always "
            "means it ran out of memory.",
            fix=f"{verb} on the cluster (Where it runs), where a job can ask for more memory, or close other "
                f"notebooks and programs and press {words.button} again.",
            command_line_fix=f"{verb} on the cluster (`moseq2 {words.command} --cluster-type slurm`), where a job "
                             f"can ask for more memory, or close other programs and run `moseq2 {words.command}` "
                             "again.")
    log_text = log if log is not None else "the output of the command that ran it"
    ended = f" (exit code {code})" if code is not None else ""
    whose = "the labelling's" if words is _LABELLING else "the fit's"
    return ExpectedError(f"{words.The} ended {where} without finishing{ended}.",
                         fix=f"read {whose} log, {log_text}, then press {words.button} again.",
                         command_line_fix=f"read {whose} log, {log_text}, then run `moseq2 {words.command}` again.")


def fit_run(project: Project) -> FitRun | None:
    """Where the project's fit stands; None when no fit was started.

    Read from ``SUBMITTED_FILE``, ``PROGRESS_FILE`` and, for a job, SLURM (``job_states``). A fit Stop or Ctrl-C
    ended is ``stopped``. One whose progress file says it finished is ``done``, and one that failed on a problem
    it names is ``failed`` with that problem, its fixes and its help page. Otherwise a job is as SLURM says (its
    failures as W12 to W14); a process on this computer is ``running`` while it runs and ``failed`` (W46) once it
    has ended; a process on another computer, or a job SLURM no longer knows, is ``running`` while its progress
    file is rewritten and ``failed`` once it has not been for ``STALLED_AFTER`` seconds. Reading it writes
    nothing.
    """
    record = _submission(project)
    if record is None:
        return None
    progress = read_progress(_path(project, PROGRESS_FILE))
    job_id = str(record["job_id"]) if record.get("job_id") is not None else None
    if job_id is not None and progress is not None and str(progress.get("job")) != job_id:
        progress = None
    return _fit_run(project, record, progress, job_id)


def _fit_run(project: Project, record: Mapping, progress: Mapping | None, job_id: str | None) -> FitRun:
    """``fit_run``'s reading of where the fit ``record`` notes stands, from its progress file and its job."""
    log = _path(project, f"{MODELS_FOLDER}/{record['log']}") if record.get("log") else None
    total = progress.get("total") if progress is not None and progress.get("total") else record.get("rounds")
    stage = progress.get("stage") if progress is not None else None
    run = dict(where=str(record.get("where") or "script"), started=record.get("started"), job_id=job_id,
               pid=record.get("pid"), host=record.get("host"),
               done=progress.get("done") if progress is not None else 0, total=total, log=log,
               labelling=bool(record.get("labelling")), stage=stage if stage in AFTER_FIT else None,
               finishing=bool(record.get("finishing")), starting=stages.starting_line(stage),
               step_times=list(progress.get("step_times") or []) if progress is not None else [])
    finished = progress is not None and progress["state"] == "finished"
    if finished:
        return FitRun(state="done", **{**run, "done": total})
    if record.get("stopped") or record.get("cancelled"):
        return FitRun(state="stopped", **run)
    if progress is not None and progress["state"] == "failed" and progress.get("message"):
        problem = ExpectedError(str(progress["message"]), fix=progress.get("fix"),
                                command_line_fix=progress.get("command_line_fix"), help_page=progress.get("help_page"))
        return FitRun(state="failed", problem=problem, **run)
    updated = progress.get("updated") if progress is not None else None
    if job_id is not None:
        job = job_states([job_id]).get(job_id)
        if job is not None and job.state in ("queued", "running"):
            return FitRun(state=job.state, **run)
        if job is not None and job.state == "done":
            return FitRun(state="done", **{**run, "done": total})
        if job is not None and job.state in ("failed", "cancelled"):
            if job.state == "cancelled":
                return FitRun(state="stopped", **run)
            return FitRun(state="failed", problem=_job_problem(log, record, job), **run)
        since = _seconds_since(updated or record.get("started"))
        if (progress is not None and progress["state"] == "failed") or (since is not None and since > STALLED_AFTER):
            return FitRun(state="failed", problem=_job_problem(log, record, None), **run)
        return FitRun(state="running", **run)
    if record.get("host") == socket.gethostname():
        try:
            alive = process_running(int(record.get("pid")))
        except (TypeError, ValueError):
            alive = False
        # a fit that ran in a process still running (a notebook's kernel) and failed is over
        if alive and (progress is None or progress["state"] == "running"):
            return FitRun(state="running", **run)
        return FitRun(state="failed", problem=_died(run, record, log, progress), **run)
    since = _seconds_since(updated or record.get("started"))
    if (progress is not None and progress["state"] == "failed") or (since is not None and since > STALLED_AFTER):
        return FitRun(state="failed", problem=_died(run, record, log), **run)
    return FitRun(state="running", **run)


#: What each stage of the syllables' results counts, as its bar says.
_STAGE_UNITS = dict(zip(AFTER_FIT, ("recordings", "syllables", "steps", "recordings")))


def where_it_ended(run: FitRun) -> str:
    """Where ``run`` stopped or ended, as a message says it (Claude's drafts): "at round 3 of 10" while it
    fitted, "while rendering each syllable's crowd movie (12 of 40)" once it computed the syllables' results."""
    if run.stage:
        return f"while {run.stage[0].lower()}{run.stage[1:]} ({run.done or 0} of {run.total})"
    if run.finishing:
        return "before computing the syllables' results"
    return f"at {run.words.unit} {run.done or 0} of {run.total}"


def what_is_kept(run: FitRun) -> str:
    """What a stopped ``run`` leaves, as a message says it (Claude's drafts): the model from before, or, once it
    saved its model, that model and the syllables' results it finished; for labelling, the model as it was."""
    if run.stage or run.finishing:
        return "the model is kept, with the syllables' results finished so far"
    return run.words.kept


def state_line(run: FitRun) -> str:
    """What following a fit says when it reaches ``run``'s state (Claude's drafts)."""
    words = run.words
    if run.state == "queued":
        return f"{words.The} is waiting in the queue as job {run.job_id}."
    if run.state == "running" and (run.stage or run.finishing):
        return f"Computing the syllables' results as {run.runner}."
    if run.state == "running":
        return f"{'Labelling' if run.labelling else 'Fitting'} as {run.runner}."
    if run.state == "stopped":
        return f"{words.The} was stopped {where_it_ended(run)}; {what_is_kept(run)}."
    if run.state == "done":
        return f"{words.The} finished."
    return f"{words.The} failed: {run.problem}"


def follow(project: Project, *, reporter: Reporter | None = None, every: float = 3.0) -> FitRun | None:
    """Follow the project's fit until it ends, checking every ``every`` seconds (``fit_run``): a status line each
    time it changes state, its rounds on the bar ``FIT_BAR``, then each stage of the syllables' results on a bar
    of its name, and W33 once it is done. A fit that failed raises its problem; one that was stopped says so.
    Returns the run as it ended; None when no fit was started."""
    from moseq2_model import steps
    from moseq2_model.train.util import FIT_BAR

    with reporting(reporter) as reporter:
        said = None
        shown = 0
        bar = None
        label = None
        try:
            while True:
                run = fit_run(project)
                if run is None:
                    return None
                line = state_line(run) if run.state in ("queued", "running", "stopped") else None
                if line is not None and line != said:
                    reporter.status(line)
                    said = line
                now = run.stage or (steps.APPLY_BAR if run.labelling else FIT_BAR)
                if run.state == "running" and run.total and not (run.finishing and run.stage is None):
                    if bar is not None and now != label:
                        bar.__exit__(None, None, None)
                        bar, shown = None, 0
                    if bar is None:
                        unit = _STAGE_UNITS[run.stage] if run.stage else f"{run.words.unit}s"
                        bar, label = reporter.progress(now, run.total, unit=unit), now
                        bar.__enter__()
                    done = int(run.done or 0)
                    if done > shown:
                        bar.advance(done - shown)
                        shown = done
                if not run.live:
                    break
                checkpoint()
                time.sleep(every)
        finally:
            if bar is not None:
                bar.__exit__(None, None, None)
        if run.state == "failed":
            raise run.problem
        if run.state == "done" and _path(project, MODEL_FILE).is_file():
            reporter.status(labelled_line(project, int(run.total or 0)) if run.labelling else closing_line(project))
        return run


def stop(project: Project) -> FitRun | None:
    """Stop the project's fit when it is queued or running: cancel its job (``scancel``), or end its process on
    this computer; the submission record notes when. A fit stopped before its model is saved writes nothing, so
    the model from before is kept; one stopped while computing the syllables' results keeps its model and the
    results it finished (``what_is_kept``). Returns the run as it stood when stopped; None when no fit was queued
    or running."""
    run = fit_run(project)
    if run is None or not run.live:
        return None
    record = _submission(project) or {}
    if run.job_id is not None:
        try:
            cancel([run.job_id])
        except SubmitError as error:
            check = "check that this computer can submit jobs (`sbatch --version`), then"
            whose = "The labelling's" if run.labelling else "The fit's"
            raise SubmitError(f"{whose} job {run.job_id} could not be cancelled: {error.answer}",
                              answer=error.answer, fix=f"{check} press Stop again.",
                              command_line_fix=f"{check} run `moseq2 {run.words.command} --stop` again.") from error
        _mark(project, cancelled=_now())
        return run
    if run.host != socket.gethostname():
        raise ExpectedError(f"{run.words.The} runs as process {run.pid} on {run.host}, and this computer can't stop "
                            "it.",
                            fix=f"stop it on {run.host}, where it was started.")
    _mark(project, stopped=_now())
    with contextlib.suppress(ProcessLookupError):
        os.kill(int(run.pid), signal.SIGTERM)
    return run


# ------------------------------------------------------------------------------- whether it is up to date


#: What the status says when the model is up to date (W43), and when it labels recordings it was not fitted to
#: (Claude's draft).
CURRENT = "Up to date: fitted to all {n} included recordings, {when}."
CURRENT_LABELLED = "Up to date: fitted to {n} of the {total} included recordings, {when}; {other} labelled with it {added}."
#: W43 while a fit runs; while its job waits in the cluster's queue (Claude's draft); and until its first round
#: ends (in place of "round 0 of N"). Once the model is saved, while the run computes the syllables' results
#: (Claude's draft).
FITTING = "Fitting: round {done} of {total}, started {when}{where}."
AFTER_FITTING = "Model fitted; {stage}: {done} of {total}, started {when}{where}."
QUEUED = "Waiting in the cluster's queue since {when}."
#: What a fit says until its process says which stage it is at.
STARTING = stages.STARTING
#: The progress while new recordings are labelled with the model, in W43's form.
LABELLING = "Labelling {done} of {total} recordings, started {when}{where}."
#: The wait while an input the step reads is missing, so it refuses (W28) rather than asks (Claude's draft).
WAITING_NO_SCORES = "Waiting for Scores and changepoints: this project has no PC scores yet. Run it first."
#: What a reason adds about an included recording the model doesn't cover (Claude's draft): Apply model is not one of
#: the notebook's cells, so it names the help page that says how to open it.
ADDED_NOTE = (" (Analysis leaves {it} out until Apply model labels {it} or the model is fitted again; the help page "
              f'"{APPLY_PAGE}" says how to open Apply model)')


def started_elsewhere(run: FitRun) -> str:
    """Where ``run`` was started, in a message's words, when that was outside a notebook on this computer ("on the
    command line", "in a Python script"); empty for a notebook's fit, which the notebook shows as its own, and for
    a cluster job."""
    return _STARTED_IN[run.where] if run.where in ("command line", "script") and not run.job_id else ""


def fit_running_text(run: FitRun) -> str:
    """What Fit model's status says while ``run`` is queued or running (W43): for a fit no round of which has
    ended, the stage it is at (``FitRun.starting``: loading the scores, setting up the model, compiling it), or
    ``STARTING`` before its process says; for a fit continued from its save, that it continues, until its first
    round there ends; for labelling no recording of which is done, the stage it is at; once the model is saved, the stage of the syllables' results it is at. A fit on the
    cluster says so, as does one started outside a notebook (``started_elsewhere``)."""
    if run.state == "queued":
        return QUEUED.format(when=time_of_day(run.started))
    where = " on the cluster" if run.job_id else (f" {started_elsewhere(run)}" if started_elsewhere(run) else "")
    if run.state == "running" and run.stage:
        return AFTER_FITTING.format(stage=f"{run.stage[0].lower()}{run.stage[1:]}", done=run.done or 0,
                                    total=run.total if run.total is not None else "?",
                                    when=time_of_day(run.started), where=where)
    if run.state == "running" and not run.labelling and stages.continuing(run.starting) and not run.finishing:
        return run.starting
    if run.state == "running" and not run.labelling and (not run.done or run.finishing):
        return run.starting or STARTING
    if run.state == "running" and run.labelling and not run.done and run.starting:
        return run.starting
    total = run.total if run.total is not None else "?"
    return (LABELLING if run.labelling else FITTING).format(done=run.done or 0, total=total,
                                                            when=time_of_day(run.started), where=where)


def _live(project: Project) -> FitRun | None:
    run = fit_run(project)
    return run if run is not None and run.live else None


def _as_judged(project: Project, record: Mapping) -> Mapping:
    """The model's record as the judgement compares it: when labels were added to the model from scores that are,
    for the recordings it was fitted to, the ones it was fitted to (``fitted_scores``), its scores and changepoints
    entries are those the labels were made from."""
    applied = _applied(record)
    if not _notes(applied).get("fitted_scores"):
        return record
    inputs = []
    for item in record.get("inputs") or []:
        for path in (_scores_file(project), _changepoints_file(project)):
            if isinstance(item, Mapping) and input_entry({"inputs": [item]}, project, path) is not None:
                item = input_entry(applied, project, path) or item
                break
        inputs.append(item)
    return {**record, "inputs": inputs}


def _outputs(project: Project, walk: Walk) -> list[Output]:
    """The project's model as the judgement compares it (``moseq2_common.up_to_date``): against the scores (and the
    changepoints, when the fit aimed for their median), the recordings included, less those labelled with it after
    the fit, their groups when it fitted each group its own transitions, and the ``model`` settings
    (``_as_judged``)."""
    model = _path(project, MODEL_FILE)
    record = walk.record(model)
    try:
        included = _included(project, quiet=True)
    except BookkeepingError:
        included = []
    scores = Input(_scores_file(project), "scores-and-changepoints", "Scores and changepoints ran again",
                   gone="the scores are gone")
    changepoints = Input(_changepoints_file(project), "scores-and-changepoints", "Scores and changepoints ran again",
                         gone="the changepoints are gone", optional=True)
    labelled = set(_applied_keys(record)) if isinstance(record, Mapping) else set()
    if isinstance(record, Mapping):
        record = _as_judged(project, record)
    keys = [item["key"] for item in included if item["key"] not in labelled]
    opts = _resolve(project, FitOptions, {})
    separate = isinstance(record, Mapping) and bool((record.get("options") or {}).get("separate_trans"))
    return [Output(model, "the model", "the model was fitted", record=record, inputs=[scores, changepoints],
                   settings=[Setting(name, setting_named(FitOptions, name), getattr(opts, name))
                             for name in setting_fields(FitOptions)],
                   recordings=keys, added_note=ADDED_NOTE, whose="Fit model's settings",
                   groups={item["key"]: item["group"] for item in included if item["key"] in keys} if separate
                   else None)]


def _waits(project: Project, walk: Walk) -> str | None:
    """Why Fit model has nothing to run on although Scores and changepoints has run: the scores are missing (W28).
    A step that waits asks nothing before it runs, so the step's own check says what is missing."""
    return None if _scores_file(project).is_file() else WAITING_NO_SCORES


def _current(project: Project, judged: Judged) -> str:
    record = judged.outputs[""].record
    notes = record.get("notes") or {}
    n = len(notes.get("sessions") or [])
    when = time_of_day(record["ended"])
    try:
        included = {item["key"] for item in _included(project, quiet=True)}
    except BookkeepingError:
        included = set()
    m = len([key for key in _applied_keys(record) if key in included])
    if not m:
        return CURRENT.format(n=n, when=when)
    other = "the other one was" if m == 1 else f"the other {m} were"
    return CURRENT_LABELLED.format(n=n, total=n + m, when=when, other=other,
                                   added=time_of_day(_applied(record).get("ended"), at=True))


#: Fit model as the judgement of whether each step's output is up to date reads it (``moseq2_common.up_to_date``):
#: running while a fit is queued or running (``fit_run``), whose progress its status says, and the steps after it
#: say a queued fit waits in the cluster's queue.
DECLARED_STEPS = (
    Step("fit-model", ("scores-and-changepoints",), _outputs, running=_live, queued=lambda run: run.state == "queued",
         waits=_waits, current=_current, running_text=fit_running_text),
)


# ------------------------------------------------------------------------------- results and figures


#: The histogram of how long syllables last: 0 to 2 s in tenths.
DURATION_EDGES = np.round(np.arange(0, 2.05, 0.1), 2)
#: How many syllables the usage chart shows, numbered from 0 as the model numbers them.
SHOWN_SYLLABLES = 30


def _runs(labels: np.ndarray) -> list[tuple[int, int]]:
    """Each run of one label in ``labels``, as (label, frames), labels below 0 left out."""
    labels = labels[labels >= 0]
    if labels.size == 0:
        return []
    change = np.flatnonzero(np.diff(labels)) + 1
    return [(int(part[0]), len(part)) for part in np.split(labels, change)]


def fit_results(project: Project) -> dict:
    """What Fit model's GUI shows of the project's model: the most syllables it could use (``max_states``), how
    many make up 99% of the times syllables occur (``used``, counted as Analysis counts, ``steps.used_syllables``),
    the kappa it ended with, how long syllables last (``median`` and a histogram, ``hist`` over ``edges``, in
    seconds) and what it aimed for (``target``, seconds; None with kappa held fixed), each syllable's share of the
    times syllables occur, by its number in the model, which puts the one that occurs most first (``usage``,
    syllables 0 to 29, those that occur), and the frame rate (``fps``); empty when there is no model, or none that
    can be read. All of it is of the recordings the model was fitted to, without the labels added to it since."""
    try:
        return _fit_results(project)
    except (OSError, KeyError, ValueError, TypeError, EOFError, BookkeepingError):
        return {}


def _fit_results(project: Project) -> dict:
    from moseq2_model import steps

    from moseq2_model.util import load_model

    path = _path(project, MODEL_FILE)
    if not path.is_file():
        return {}
    model = load_model(str(path))
    run = model.get("run_parameters") or {}
    fps = float(run.get("fps") or 30.0)
    added = set(_applied_uuids(_model_record(project)))
    fitted = [(str(uuid), item) for uuid, item in zip(model.get("train_list", model["keys"]), model["labels"])
              if str(uuid) not in added]
    labels = [np.asarray(item) for _, item in fitted]
    runs = [run for item in labels for run in _runs(item)]
    counts = occurrences(labels)
    shown = [s for s in range(min(SHOWN_SYLLABLES, counts.size)) if counts[s] > 0]
    durations = np.array([n for _, n in runs]) / fps
    hist, _ = np.histogram(durations, bins=DURATION_EDGES)
    target = run.get("target_frames")
    return {
        "max_states": int(run.get("max_states") or model["model_parameters"].get("max_states") or 100),
        "used": steps.used_syllables(labels),
        "kappa": float(model["model_parameters"]["kappa"]),
        "median": float(np.median(durations)) if durations.size else 0.0,
        "target": None if target is None else float(target) / fps,
        "hist": hist.tolist(), "edges": DURATION_EDGES.tolist(),
        "usage": [{"syllable": int(s), "share": float(counts[s] / counts.sum())} for s in shown],
        "fps": fps,
    }


def _save_figures(project: Project) -> None:
    """Draw the GUI's two charts of the model and save each beside it with its record (``FIGURES``)."""
    from matplotlib.figure import Figure

    from moseq2_common.figures import save_figure

    results = fit_results(project)
    if not results:
        return
    model = _path(project, MODEL_FILE)
    record = read_record(model)
    folder = model.parent

    figure = Figure(figsize=(6, 3))
    axes = figure.add_subplot()
    edges = results["edges"]
    axes.bar(edges[:-1], results["hist"], width=np.diff(edges), align="edge", color="#3987e5")
    axes.axvline(results["median"], color="0.2", linestyle="--", linewidth=1,
                 label=f"median, {results['median']:.2f} s")
    if results.get("target"):
        axes.axvline(results["target"], color="#d95926", linewidth=1, label=f"target, {results['target']:.2f} s")
    axes.set_xlabel("Seconds")
    axes.set_ylabel("Syllables")
    axes.set_title("How long syllables last", fontsize=10)
    axes.legend(fontsize=8, frameon=False)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    figure.tight_layout()
    save_figure(figure, folder / FIGURES[0], record)

    usage = results["usage"]
    figure = Figure(figsize=(8, 3))
    axes = figure.add_subplot()
    axes.bar(range(len(usage)), [u["share"] for u in usage], color="#3987e5")
    axes.set_xticks(range(len(usage)), [str(u["syllable"]) for u in usage], fontsize=7)
    # Claude's drafts: the axis labels and the title.
    axes.set_xlabel("Syllable")
    axes.set_ylabel("Share of occurrences")
    axes.set_title(f"How often each syllable occurs (the first {len(usage)})", fontsize=10)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    figure.tight_layout()
    save_figure(figure, folder / FIGURES[1], record)
