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
   W35. Then, while Scores and changepoints is out of date, ask whether to go
   ahead with the scores as they are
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
   and groups, the target, the cores a fit on this computer may use, the GPUs a
   fit on the cluster asks for, when it was prepared, where it was started from
   (``cluster`` for a job, so the lock it holds says so, W8) and the fit
   settings ``config.yaml`` held before step 2 (``settings_before``).

Then the fit runs from that file (``run_job``): in this process for
``fit_model`` on this computer; in a child process of its own, in a session of
its own, for ``start`` on this computer, so closing the notebook or restarting
its kernel leaves it running; or as one SLURM job on a cluster, asking for
``FIT_JOB_CPUS`` cores, the block's memory, its time (``auto``: three times the
estimate for its frames and rounds) and ``--gres=gpu:N`` when it asks for GPUs,
for both. Where it went is recorded in ``models/fit-submitted.yaml``
(``SUBMITTED_FILE``: the process and its computer, or the job's id, when and
from where), and the fit reports its rounds into ``models/fit-progress.json``
(``PROGRESS_FILE``) through a ``ProgressFileReporter``.

``run_job`` holds the step's lock (``step_lock``), stops when the job asked for a
GPU and JAX finds none (W36), keeps to the cores it may use, and fits the
included recordings' PC scores (``moseq2_model.steps.fit_model``) into
``models/model.p`` (``MODEL_FILE``) with its record, which notes the
recordings, their groups, the target and where it ran. It makes the model the
project's current one in ``moseq2-project.yaml``, saves its three figures beside
it (``FIGURES``: how long syllables last, a few seconds of one recording's
syllables, how often each is used), and ends with W33. A fit that stops (Stop,
Ctrl-C, its parameters going NaN, W39) writes nothing, so the model from before
is kept.

A fit that ends without writing a model (stopped, failed, or refused once step 2
saved its settings) puts the fit settings it saved back as they were
(``settings_before``) when there is a model from before, so that model, which is
kept, stays up to date with ``config.yaml``; with no model from before, the
settings stay as typed for the next try. Where it runs is never put back. The
settings go back from whichever process sees the fit end: the start, for a fit
refused before it runs; ``run_job``, for one that stops or fails in its own
process; and ``fit_run``, once, for one whose process was ended outright (killed
for memory, a failed node) or whose job was cancelled before it began.

Every write a fit makes as it ends belongs to that fit. A newer fit saves its
settings and replaces the submission record while it holds the claim to start,
so ``run_job`` and ``fit_run`` put settings back, and note it in the record,
only under that claim and while the record is still the ended fit's; a fit's
lock is removed only while it names that fit (``step_lock``), and its progress
file is written only while it is its own (``ProgressFileReporter``). A fit that
ends after a newer one has started leaves that one's settings, record, lock and
progress as they are.

When Setup names a model fitted before (``moseq2_common.trained``), the step
labels the included recordings with that model instead of fitting one. It stops
when the model is missing, is this project's own, or can't label recordings
(W55), and when the project's PC scores were not computed with that model's PCA
(Train PCA's copy of it, ``moseq2_pca.project.adopt_pca``). Its first line says
so (W56), its job file's ``model`` section holds the labelling's settings
(``ApplyOptions``) and its ``job:`` block the model (``trained_model``), and the
job runs just as a fit does: ``run_job`` labels the recordings one at a time
(``moseq2_model.steps.apply_model``, on the bar ``APPLY_BAR``) into
``MODEL_FILE``, with a record noting the model, makes it current and saves its
figures. Its messages speak of labelling and recordings where a fit's speak of
fitting and rounds (``FitRun.labelling``).

``fit_run`` says where the fit stands, from the submission record, the progress
file and, for a job, SLURM; ``follow`` reports it until it ends, and ``stop``
ends it. ``status`` says whether the model is up to date with the project, and
why not; ``fit_results`` is what the step's GUI draws of the model, and
``target_duration`` the syllable length a fit would aim for.

The file layer is reached through its module (``steps.fit_model``), never by a
name imported from it.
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
from dataclasses import dataclass, fields, replace
from datetime import datetime
from os.path import abspath
from pathlib import Path

import h5py
import numpy as np

from moseq2_common import capture, records, report
from moseq2_common.bookkeeping import BookkeepingError, load, relative_path, resolve_path, session_index, \
    sessions_folder, update
from moseq2_common.changepoints import read_changepoints
from moseq2_common.clock import time_of_day
from moseq2_common.computing import gigabytes, hours
from moseq2_common.errors import ExpectedError, StepRunning, StepStopped
from moseq2_common.options import Options, check_top_level, read_config, read_settings, save_settings, \
    setting_fields
from moseq2_common.project import LOCK_FOLDER, Project, StepStatus, check_not_old, earlier_out_of_date, going_ahead, \
    process_running, read_exclude, settings_files, started_from, step_lock
from moseq2_common.records import read_record, unchanged
from moseq2_common.report import ProgressFileReporter, Reporter, checkpoint, read_progress, reporting
from moseq2_common.slurm import SubmitError, cancel, job_command, job_settings_file, job_states, sbatch_command, \
    submit
from moseq2_common.syllables import occurrences
from moseq2_common.trained import TrainedModel, missing_model, own_file, project_of, trained
from moseq2_common.timestamps import frame_rate
from moseq2_common.yaml import dump_block_yaml, read_yaml
from moseq2_model import steps
from moseq2_model.options import FIT_JOB_CPUS, MODEL_STAGE, ApplyOptions, FitComputing, FitOptions, check_targets, \
    wall_time_hours
from moseq2_model.train.util import FIT_BAR, FitNaNError

__all__ = ["FIGURES", "FIT_CLASSES", "JOB_FILE", "JOB_LOG", "JOB_NAME", "LOCK_FILE", "MODEL_FILE", "MODELS_FOLDER",
           "PROGRESS_FILE", "STALLED_AFTER", "STARTING_FILE", "SUBMITTED_FILE", "FitRun", "fit_model", "fit_results",
           "fit_run", "follow", "gpu_devices", "labelling_line", "run_job", "start", "status", "stop",
           "target_duration"]

#: The folder in the project holding the model and its figures.
MODELS_FOLDER = "models"
#: The project's model.
MODEL_FILE = "models/model.p"
#: The figures saved beside the model: how long syllables last, a few seconds of one recording's syllables, and
#: how often each syllable is used.
FIGURES = ("syllable_lengths", "syllable_example", "syllable_usage")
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

#: The settings ``fit_model`` and ``start`` take, by the class whose section saves them.
FIT_CLASSES = (FitOptions, FitComputing)
#: The step of the record of labels written with a model fitted before.
APPLY_STEP = "apply-model"


@dataclass(frozen=True)
class _Words:
    """How the step's messages name what it runs: a fit, or labelling with a model fitted before."""

    #: What runs, mid-sentence and as a sentence starts.
    the: str
    The: str
    #: What it is at, and the GUI's button that starts it.
    unit: str
    button: str


_FITTING = _Words(the="the fit", The="The fit", unit="round", button="Fit the model")
_LABELLING = _Words(the="labelling", The="Labelling", unit="recording", button="Label recordings")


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
    #: Whether it labels the recordings with a model fitted before rather than fitting one; ``done`` and
    #: ``total`` then count recordings.
    labelling: bool = False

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


def _check_typed(typed: Mapping) -> None:
    unknown = sorted(set(typed) - set().union(*(_names(cls) for cls in FIT_CLASSES)))
    if unknown:
        raise TypeError(f"Fit model has no setting {', '.join(map(repr, unknown))}.")


def _save(project: Project, typed: Mapping) -> None:
    """Save the settings ``typed`` for a run, each class's into its section."""
    for cls in FIT_CLASSES:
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


def _from_before(project: Project, since) -> bool:
    """Whether the project has a model that a fit prepared at ``since`` (an ISO time) did not write: one whose
    record ended before then, or any model when ``since`` is None."""
    model = _path(project, MODEL_FILE)
    if not model.is_file():
        return False
    started = _when(since) if since is not None else None
    if started is None:
        return True
    try:
        ended = _when(read_record(model).get("ended"))
    except Exception:  # noqa: BLE001 -- a model a person can't tell the making of is not this fit's
        return True
    return ended is None or ended < started


def _put_back(project: Project, before: Mapping | None, since=None) -> bool:
    """Put the fit settings a fit saved back as they were, ``before``, when the project has a model from before
    the fit (prepared at ``since``), so the kept model stays up to date (module docstring). Whether any were."""
    if not before or not _from_before(project, since):
        return False
    try:
        save_settings(project, FitOptions, dict(before))
    except Exception:  # noqa: BLE001 -- what ended the fit is the problem to show; the settings stay as typed
        return False
    return True


def _settle(project: Project, before: Mapping | None, since, mine: Callable[[Mapping], bool], *,
            wait: float | None = None) -> None:
    """``_put_back`` for a fit that was submitted and ended without writing a model, noting in the submission
    record that it was done (``settings_put_back``, whether any settings went back), so it is done once: a
    setting edited by hand afterwards stays.

    Only while the submission record is still that fit's (``mine``), checked holding the claim to start
    (``_starting``, waiting ``wait`` seconds for it, ``STARTING_WAIT`` when None): a newer fit saves its settings
    and replaces the record while it holds that claim, so a record that is still this fit's means no newer fit has
    saved its own settings. A settle that can't take the claim, or write, is left for a later read."""
    if not before:
        return
    with contextlib.suppress(Exception):  # what ended the fit is the problem to show
        with _starting(project, wait=wait):
            record = _submission(project)
            if record is None or not mine(record) or "settings_put_back" in record:
                return
            _write_yaml(_path(project, SUBMITTED_FILE),
                        {**record, "settings_put_back": _put_back(project, before, since)})


def _names_this_process(record: Mapping) -> bool:
    """Whether the submission ``record`` is the one of the fit this process runs: its SLURM job (``SLURM_JOB_ID``)
    for a job, else this process on this computer."""
    if record.get("job_id") is not None:
        return str(record["job_id"]) == os.environ.get("SLURM_JOB_ID")
    return record.get("pid") == os.getpid() and record.get("host") == socket.gethostname()


def _same_submission(record: Mapping) -> Callable[[Mapping], bool]:
    """Whether a submission record read later is still ``record``: the same job or process, submitted at the same
    time."""
    def same(found: Mapping) -> bool:
        return all(found.get(key) == record.get(key) for key in ("job_id", "pid", "host", "started"))

    return same


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_yaml(path: Path, record: Mapping) -> None:
    """Write a small record whole, through a temporary name, so a reader never sees half of one."""
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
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
    says (``_names_this_process``)."""
    record = _submission(project)
    if record is not None and (of is None or of(record)):
        _write_yaml(_path(project, SUBMITTED_FILE), {**record, **values})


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


def _check_groups(project: Project, opts: FitOptions, recordings: Sequence[Mapping]) -> None:
    """W30: stop when ``separate_trans`` is on and every included recording is in one group."""
    found = {item["group"] for item in recordings}
    if opts.separate_trans and len(found) < 2:
        config = project.config_file
        raise ExpectedError(
            f"`separate_trans` is on in {config}, which fits each group its own transitions, and every included "
            f"recording is in group {next(iter(found))}.",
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
    what = "Labelling" if run.labelling else "A fit"
    return StepRunning(
        f"{what} is already running in this project: it was started {time_of_day(run.started, at=True)} {where} "
        f"({run.runner}) and is at {run.words.unit} {run.done or 0} of {run.total}.",
        fix="wait for it (`moseq2 fit-model --wait`), or stop it (`moseq2 fit-model --stop`, or Stop in the "
            "notebook's Fit model step).")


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


#: The claims to start (``STARTING_FILE``) the running thread holds, by path, so a block inside one holds it already.
_held = threading.local()


@contextlib.contextmanager
def _starting(project: Project, *, wait: float | None = None):
    """Hold the project's claim to start a fit (``STARTING_FILE``) for the block, waiting up to ``wait`` seconds
    (``STARTING_WAIT`` when None) for another start to finish with it; one left by a start that has ended is taken
    over. A block run inside one that holds it, in the same thread, holds it already."""
    path = _path(project, STARTING_FILE)
    held = _held.__dict__.setdefault("paths", set())
    if str(path) in held:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    end = time.monotonic() + (STARTING_WAIT if wait is None else wait)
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
    held.add(str(path))
    try:
        yield
    finally:
        held.discard(str(path))
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


@dataclass(frozen=True)
class _Prepared:
    opts: FitOptions | ApplyOptions
    computing: FitComputing
    job_file: Path
    frames: int
    #: The rounds the fit runs, or the recordings labelling labels.
    rounds: int
    labelling: bool = False
    #: The fit settings ``config.yaml`` held before the run saved its own (``_before``).
    before: Mapping | None = None


def _count(scores: Path, uuids: Sequence[str], var_name: str) -> int:
    """How many frames of the recordings ``uuids`` have scores."""
    total = 0
    with contextlib.suppress(OSError, KeyError), h5py.File(scores, "r") as f:
        for uuid in uuids:
            values = f[var_name][uuid][()]
            total += int(np.sum(~np.isnan(values).any(axis=1)))
    return total


def _where_it_runs(computing: FitComputing, where: str) -> dict:
    """The job block's account of where the fit runs: where it was started from (``cluster`` for a job, which the
    lock the job holds then names, W8), the cores a fit on this computer may use and the GPUs a job asks for."""
    on_cluster = computing.cluster_type == "slurm"
    return {"where": "cluster" if on_cluster else where, "cluster_type": computing.cluster_type,
            "cores": None if on_cluster else computing.cores, "gpus": computing.gpus if on_cluster else None}


def _prepare(project: Project, typed: Mapping, where: str, even_if_out_of_date: bool | None) -> _Prepared | None:
    """Steps 1 to 5 of the module docstring: the checks, the settings saved, the target and the job file; None when
    told not to go ahead while Scores and changepoints is out of date. A check that stops after the settings were
    saved puts them back (``_put_back``)."""
    _check_typed(typed)
    check_not_old(project.folder)
    last = _check_not_running(project)
    left = _lock_to_take_over(project, last)
    if not going_ahead(earlier_out_of_date(project, "fit-model"), even_if_out_of_date):
        return None
    if left is not None:
        with contextlib.suppress(FileNotFoundError):
            left.unlink()
    named = trained(project)
    if named is not None:
        return _prepare_labelling(project, named, typed, where)
    before = _before(project, typed)
    _save(project, typed)
    try:
        opts = _resolve(project, FitOptions, {})
        computing = _resolve(project, FitComputing, {})
        check_targets(opts, f"the `model` section of {project.config_file}")
        _check_inputs(project, opts)
        recordings = _included(project)
        _check_groups(project, opts, recordings)
        fps = _frame_rate(project, recordings)
        seconds = None
        if opts.kappa is None:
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
            **_where_it_runs(computing, where), "started": _now(), "settings_before": before})
        frames = _count(_scores_file(project), [item["uuid"] for item in recordings], opts.var_name)
    except BaseException:
        _put_back(project, before)
        raise
    return _Prepared(opts=opts, computing=computing, job_file=job_file, frames=frames, rounds=opts.num_iter,
                     before=before)


def labelling_line(named: TrainedModel) -> str:
    """W56: what the step says first when Setup names a model fitted before."""
    return f"Labelling the included recordings with the model from {named.project}, as Setup says."


#: The keys a model file holds that labelling reads.
_MODEL_KEYS = ("model", "model_parameters", "run_parameters")
#: W55's fix.
MODEL_FIX = ("set Model in Setup to the `models/model.p` of the project it was fitted in (`moseq2 setup "
             "--trained-model PATH`), or refit that project with this version.")


def _check_model(project: Project, model: Path) -> None:
    """Stop when ``model``, the model Setup names, is missing, is this project's own, or can't label recordings
    (W55)."""
    from moseq2_model.util import load_dict

    if not model.is_file():
        raise missing_model(model)
    if model.resolve() == _path(project, MODEL_FILE).resolve():
        raise own_file(model, "model")
    try:
        data = load_dict(str(model))
    except Exception:  # noqa: BLE001 -- a file that does not load as a model is not one, whatever the reason
        data = None
    if not isinstance(data, Mapping):
        raise ExpectedError(f"{model} isn't a MoSeq2 model.", fix=MODEL_FIX)
    missing = [key for key in _MODEL_KEYS if data.get(key) is None]
    if missing:
        raise ExpectedError(f"{model} isn't a MoSeq2 model: it has no {', '.join(f'`{k}`' for k in missing)}.",
                            fix=MODEL_FIX)
    if data.get("whitening_parameters") is None:
        raise ExpectedError(
            f"{model} was fitted by an older MoSeq2, which didn't save what labelling new recordings needs (the "
            "model has no `whitening_parameters`).", fix=MODEL_FIX)


def _components_file(project: Project) -> Path:
    return _recorded(project, "components", "_pca/pca.h5")


#: What labelling says when the scores are not from the model's PCA (Claude's draft, for John).
OTHER_SCORES = ("The PC scores in {scores} weren't computed with the PCA of the model from {project}, so that "
                "model can't label them.")
OTHER_SCORES_FIX = ("press Use it in Train PCA, then run Scores and changepoints, before labelling "
                    "(`moseq2 train-pca`, then `moseq2 scores-and-changepoints`).")


def _check_scores_from(project: Project, named: TrainedModel) -> None:
    """W28 when the project has no PC scores; stop when they were not computed with the project's copy of the
    PCA Setup names (``moseq2_pca.project.adopt_pca``) as it is now."""
    scores = _scores_file(project)
    if not scores.is_file():
        raise ExpectedError(NO_SCORES.format(has="no PC scores yet"), fix=SCORES_FIX)
    components = _components_file(project)
    try:
        copied = read_record(components)
        computed = read_record(scores)
    except Exception:  # noqa: BLE001 -- scores or components a person can't tell the making of are not the model's
        copied = computed = None
    source = ((copied or {}).get("notes") or {}).get("source")
    entry = _input_for(computed, project, components) if computed is not None else None
    if (source is None or abspath(source) != abspath(named.pca) or entry is None
            or not unchanged(entry, components)):
        raise ExpectedError(OTHER_SCORES.format(scores=scores, project=named.project), fix=OTHER_SCORES_FIX)


def _prepare_labelling(project: Project, named: TrainedModel, typed: Mapping, where: str) -> _Prepared:
    """``_prepare`` when Setup names a model fitted before: its checks, the settings saved and the job file that
    labels the included recordings with that model (module docstring)."""
    _check_model(project, Path(named.model))
    _check_scores_from(project, named)
    before = _before(project, typed)
    _save(project, typed)
    try:
        opts = _resolve(project, ApplyOptions, {})
        computing = _resolve(project, FitComputing, {})
        report.current().status(labelling_line(named))
        recordings = _included(project)
        fps = _frame_rate(project, recordings)
        folder = _folder(project)
        folder.mkdir(parents=True, exist_ok=True)
        for earlier in (SUBMITTED_FILE, PROGRESS_FILE):
            _path(project, earlier).unlink(missing_ok=True)
        left_out = [key for key in read_exclude(project) if key in load(project).sessions]
        job_file = opts.to_yaml(job_settings_file(folder, "fit"), job={
            "project": str(Path(project.folder).absolute()), "step": "fit-model",
            "trained_model": str(named.model),
            "sessions": [item["key"] for item in recordings],
            "uuids": {item["key"]: item["uuid"] for item in recordings},
            "groups": {item["key"]: item["group"] for item in recordings},
            "exclude": left_out, "fps": fps,
            **_where_it_runs(computing, where), "started": _now(), "settings_before": before})
        frames = _count(_scores_file(project), [item["uuid"] for item in recordings], opts.var_name)
    except BaseException:
        _put_back(project, before)
        raise
    return _Prepared(opts=opts, computing=computing, job_file=job_file, frames=frames, rounds=len(recordings),
                     labelling=True, before=before)


def _refused(partition: str, answer: str, words: _Words = _FITTING, gpus: int = 0) -> SubmitError:
    """W16 with Fit model's words: sbatch refused the fit's job; for a job asking for GPUs, the check names them
    (Claude's draft)."""
    has = " and has GPUs" if gpus else ""
    check = (f"check that the partition {partition} exists{has} and that this computer can submit jobs "
             "(`sbatch --version`), then")
    whose = "the labelling's" if words is _LABELLING else "the fit's"
    return SubmitError(f"The cluster refused {whose} job. sbatch said: {answer}", answer=answer,
                       fix=f"{check} press {words.button} again.",
                       command_line_fix=f"{check} run `moseq2 fit-model` again.")


def _submitted(prepared: _Prepared) -> dict:
    """What every submission record notes of the run: its job file, how many rounds or recordings, whether it
    labels, and the fit settings ``config.yaml`` held before the run saved its own."""
    noted = {"settings_file": prepared.job_file.name, "rounds": prepared.rounds}
    if prepared.labelling:
        noted["labelling"] = True
    if prepared.before:
        noted["settings_before"] = dict(prepared.before)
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
                     wall_time=wall_time, prefix=computing.prefix, gpus=computing.gpus)
    try:
        job_id = submit(command, name=JOB_NAME, log=log, **resources)
    except BaseException as error:
        _put_back(project, prepared.before)
        if isinstance(error, SubmitError):
            raise _refused(computing.partition, error.answer, _words(prepared.labelling), computing.gpus) from error
        raise
    sbatch = sbatch_command(command, ncpus=FIT_JOB_CPUS, memory=computing.memory, partition=computing.partition,
                            wall_time=wall_time, prefix=computing.prefix, name=JOB_NAME, log=log, parsable=True,
                            gpus=computing.gpus)
    _write_yaml(_path(project, SUBMITTED_FILE), {
        "where": "cluster", "job_id": job_id, "started": _now(), "sbatch": sbatch, "memory": computing.memory,
        "wall_time": wall_time, "log": Path(JOB_LOG).name, **_submitted(prepared)})
    return fit_run(project)


def fit_model(project: Project, *, settings: Mapping | None = None, even_if_out_of_date: bool | None = None,
              reporter: Reporter | None = None) -> FitRun | None:
    """Fit model in ``project`` (module docstring): on this computer, in this process, returning once the fit has
    ended; on a cluster, submitting the job and returning at once. Where the fit stands, as a ``FitRun``.

    While Scores and changepoints is out of date, ``even_if_out_of_date`` decides whether to go ahead with the
    scores as they are (None: raise ``EarlierOutOfDate`` before anything is saved; False: nothing is done, and None
    is returned). Ctrl-C, or a stop the reporter asks for, stops the fit and the model from before is kept, with
    the fit settings it was fitted with; the submission record notes it as stopped.
    """
    typed = dict(settings or {})
    check_not_old(project.folder)  # before the claim, so a 1.5 project is left as it was
    with reporting(reporter):
        with _starting(project):
            prepared = _prepare(project, typed, started_from(), even_if_out_of_date)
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
            run_job(prepared.job_file)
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
    process of its own (``python -m moseq2_app run-job models/fit-job.yaml``, its output in ``JOB_LOG``), in a
    session of its own so it outlives the kernel that started it; on a cluster as the job (module docstring).
    What it says before the fit starts goes to ``reporter``. Where the fit stands, as a ``FitRun``;
    ``even_if_out_of_date`` as for ``fit_model``, None when told not to go ahead."""
    typed = dict(settings or {})
    check_not_old(project.folder)  # before the claim, so a 1.5 project is left as it was
    with _starting(project):
        with reporting(reporter):
            prepared = _prepare(project, typed, started_from(), even_if_out_of_date)
        if prepared is None:
            return None
        if prepared.computing.cluster_type == "slurm":
            return _submit(project, prepared)
        log = _path(project, JOB_LOG)
        own_session = {"start_new_session": True} if os.name != "nt" else \
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        try:
            with open(log, "w") as output:
                child = subprocess.Popen([sys.executable, "-m", "moseq2_app", "run-job", str(prepared.job_file)],
                                         stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                         cwd=str(project.folder), **own_session)
        except BaseException:
            _put_back(project, prepared.before)
            raise
        _write_yaml(_path(project, SUBMITTED_FILE), {
            "where": started_from(), "pid": child.pid, "host": socket.gethostname(), "started": _now(),
            "own_session": True, "log": log.name, **_submitted(prepared)})
    threading.Thread(target=_wait_for, args=(child, project), name="moseq2-fit-waiter", daemon=True).start()
    return fit_run(project)


# ------------------------------------------------------------------------------- the fit itself


def gpu_devices() -> list:
    """The GPUs JAX can fit on in this process; empty when it has none."""
    import jax

    try:
        return list(jax.devices("gpu"))
    except RuntimeError:
        return []


def _check_gpus(job: Mapping) -> None:
    """W36: stop when the fit asked for a GPU and JAX finds none."""
    if int(job.get("gpus") or 0) > 0 and not gpu_devices():
        raise ExpectedError(
            f"This fit asked for a GPU, and {socket.gethostname()} has none that model fitting can use.",
            fix="pick a partition with GPUs and check that this environment has JAX's GPU support "
                "(`python -m pip install \"jax[cuda12]\"`), or set GPUs to 0 to fit on CPUs "
                "(`moseq2 fit-model --gpus 0`).",
            help_page="Fitting on a GPU")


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


@contextlib.contextmanager
def _terminate_as_interrupt():
    """For the block, end on SIGTERM (Stop, ``scancel``) as on Ctrl-C, so the lock and the progress file are left
    as a stopped fit leaves them. Only the main thread can catch a signal; elsewhere nothing changes."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGTERM"):
        yield
        return

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_job(job_file: str | os.PathLike, *,
            reporter: Reporter | None = None) -> steps.FitResult | steps.ApplyResult:
    """Run the fit a job file names (``moseq2 run-job``): the file's ``model`` section is the fit's settings, its
    ``job:`` block the project, the recordings with their uuids and groups, the target and the cores and GPUs.
    A ``job:`` block naming a ``trained_model`` labels the recordings with it instead (module docstring).

    Holding the step's lock, it fits into ``MODEL_FILE``, makes the model current, saves its figures and ends
    with W33. What it does goes to ``reporter`` (the job's log) and, through a ``ProgressFileReporter``, into
    ``PROGRESS_FILE``, its rounds (or recordings) counted and how it ended said. A fit that stops or fails puts
    the fit settings back as the block's ``settings_before`` holds them, when there is a model from before, while
    the submission record is still its own (module docstring).
    """
    data = read_config(job_file)
    check_top_level(job_file, data)
    job = data.get("job") or {}
    project = Project.at(job["project"])
    labelling = bool(job.get("trained_model"))
    cls = ApplyOptions if labelling else FitOptions
    opts = cls.resolve(config=read_settings(job_file, cls, stage_classes=MODEL_STAGE))
    with reporting(reporter) as reporter:
        progress = ProgressFileReporter(_path(project, PROGRESS_FILE), bar=steps.APPLY_BAR if labelling else FIT_BAR,
                                        also=reporter)
        with progress, reporting(progress), _terminate_as_interrupt():
            with step_lock(project, "fit-model", where=job.get("where")):
                try:
                    _check_gpus(job)
                    with _cores(job.get("cores")):
                        return _label(project, opts, job) if labelling else _fit(project, opts, job)
                except BaseException:
                    _settle(project, job.get("settings_before"), job.get("started"), _names_this_process)
                    raise


def _start_record(project: Project, opts: FitOptions, job: Mapping, scores: Path) -> records.Record:
    inputs = [*settings_files(project, session_config=False), scores]
    if job.get("target_duration") is not None and opts.target_duration is None:
        inputs.append(_changepoints_file(project))
    record = records.start_record("fit-model", opts, inputs, project=project)
    record.note("sessions", list(job["sessions"]))
    record.note("exclude", list(job.get("exclude") or []))
    record.note("groups", dict(job.get("groups") or {}))
    record.note("target_duration", job.get("target_duration"))
    record.note("computing", {"cluster_type": job.get("cluster_type"), "cores": job.get("cores"),
                              "gpus": job.get("gpus")})
    return record


def _log_of(project: Project) -> str | None:
    record = _submission(project) or {}
    return str(_path(project, f"{MODELS_FOLDER}/{record['log']}")) if record.get("log") else None


def _fit(project: Project, opts: FitOptions, job: Mapping) -> steps.FitResult:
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
    """``run_job``'s work when the job names a model fitted before: label the recordings with it."""
    keys = list(job["sessions"])
    uuids = [job["uuids"][key] for key in keys]
    groups = {job["uuids"][key]: job["groups"][key] for key in keys}
    scores = _scores_file(project)
    model = Path(job["trained_model"])
    record = records.start_record(APPLY_STEP, opts, [*settings_files(project, session_config=False), scores, model],
                                  project=project)
    record.note("sessions", keys)
    record.note("exclude", list(job.get("exclude") or []))
    record.note("groups", dict(job.get("groups") or {}))
    record.note("trained_model", str(model))
    record.note("computing", {"cluster_type": job.get("cluster_type"), "cores": job.get("cores"),
                              "gpus": job.get("gpus")})
    output = _path(project, MODEL_FILE)
    result = steps.apply_model(model, scores, output, opts, sessions=uuids, groups=groups, record=record)
    _make_current(project, output)
    _save_figures(project)
    report.current().status(closing_line(project))
    return result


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
    """W33: what a finished fit says last; for labels written with a model fitted before, its labelling form
    (Claude's draft)."""
    model = _path(project, MODEL_FILE)
    results = fit_results(project)
    record = read_record(model)
    if record.get("step") == APPLY_STEP:
        source = project_of((record.get("notes") or {}).get("trained_model") or model)
        n = len((record.get("notes") or {}).get("sessions") or [])
        return (f"Labelled {n} recording{'' if n == 1 else 's'} with the model from {source} in "
                f"{_duration(float(record.get('duration_seconds') or 0))}: {results['used']} syllables make "
                f"up 99% of the times syllables occur, and syllables last {results['median']:.2f} s at the "
                f"median. Saved the labels as {model}, with their figures beside them; Assign groups and Analysis "
                f"use them.")
    aiming = f" (aiming for {results['target']:.2f} s)" if results.get("target") else ""
    return (f"Fitted the model in {_duration(float(record.get('duration_seconds') or 0))}: {results['used']} "
            f"syllables make up 99% of the times syllables occur, and syllables last {results['median']:.2f} s "
            f"at the median{aiming}. Saved it as {model}, with its figures beside it; Assign groups and Analysis "
            f"use it.")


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
    button = _words(bool(record.get("labelling"))).button
    if job is not None and job.slurm_state == "OUT_OF_MEMORY":
        with contextlib.suppress(ValueError):
            memory = gigabytes(record.get("memory") or "")
            more = memory + 8
            return ExpectedError(f"The job ran out of its {memory:g} GB of memory.",
                                 fix=f"raise Memory per job to {more:g} GB and press {button} again.",
                                 command_line_fix=f"run `moseq2 fit-model --memory {more:g}GB`.")
    if job is not None and job.slurm_state == "TIMEOUT":
        with contextlib.suppress(ValueError, TypeError):
            allowed = hours(record.get("wall_time") or "")
            if allowed:
                return ExpectedError(f"The job ran out of its {_hours_text(allowed)}.",
                                     fix=f"raise Time per job to {_hours_text(2 * allowed)} and press "
                                         f"{button} again.",
                                     command_line_fix=f"run `moseq2 fit-model --wall-time {_wall_time(2 * allowed)}`.")
    fix = f"read the job's log, {log}, then press {button} again (`moseq2 fit-model` on the command line)."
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
    where = f"{words.unit} {run['done'] or 0} of {run['total']}"
    verb = "label" if words is _LABELLING else "fit"
    code = record.get("exit_code")
    killed = code is None and progress is not None and progress.get("state") == "running" \
        and record.get("host") == socket.gethostname()
    if code in _KILLED or killed:
        return ExpectedError(
            f"{words.The} ended at {where} without finishing: this computer stopped it, which almost always "
            "means it ran out of memory.",
            fix=f"{verb} on the cluster (Where it runs), where a job can ask for more memory, or close other "
                f"notebooks and programs and press {words.button} again.",
            command_line_fix=f"{verb} on the cluster (`moseq2 fit-model --cluster-type slurm`), where a job can ask "
                             "for more memory, or close other programs and run `moseq2 fit-model` again.")
    log_text = log if log is not None else "the output of the command that ran it"
    ended = f" (exit code {code})" if code is not None else ""
    whose = "the labelling's" if words is _LABELLING else "the fit's"
    return ExpectedError(f"{words.The} ended at {where} without finishing{ended}.",
                         fix=f"read {whose} log, {log_text}, then press {words.button} again.",
                         command_line_fix=f"read {whose} log, {log_text}, then run `moseq2 fit-model` again.")


def fit_run(project: Project) -> FitRun | None:
    """Where the project's fit stands; None when no fit was started.

    Read from ``SUBMITTED_FILE``, ``PROGRESS_FILE`` and, for a job, SLURM (``job_states``). A fit Stop or Ctrl-C
    ended is ``stopped``. One whose progress file says it finished is ``done``, and one that failed on a problem
    it names is ``failed`` with that problem, its fixes and its help page. Otherwise a job is as SLURM says (its
    failures as W12 to W14); a process on this computer is ``running`` while it runs and ``failed`` (W46) once it
    has ended; a process on another computer, or a job SLURM no longer knows, is ``running`` while its progress
    file is rewritten and ``failed`` once it has not been for ``STALLED_AFTER`` seconds.

    A fit found failed, or stopped before it began (a job cancelled in the queue), whose own process could not
    put the fit settings back (module docstring) has them put back here, once, unless a start holds its claim
    meanwhile (a later read then sees whether that start replaced the fit).
    """
    record = _submission(project)
    if record is None:
        return None
    progress = read_progress(_path(project, PROGRESS_FILE))
    job_id = str(record["job_id"]) if record.get("job_id") is not None else None
    if job_id is not None and progress is not None and str(progress.get("job")) != job_id:
        progress = None
    run = _fit_run(project, record, progress, job_id)
    if record.get("settings_before") and "settings_put_back" not in record and (
            run.state == "failed" or (run.state == "stopped" and progress is None)):
        _settle(project, record["settings_before"], record.get("started"), _same_submission(record), wait=0)
    return run


def _fit_run(project: Project, record: Mapping, progress: Mapping | None, job_id: str | None) -> FitRun:
    """``fit_run``'s reading of where the fit ``record`` notes stands, from its progress file and its job."""
    log = _path(project, f"{MODELS_FOLDER}/{record['log']}") if record.get("log") else None
    total = progress.get("total") if progress is not None and progress.get("total") else record.get("rounds")
    run = dict(where=str(record.get("where") or "script"), started=record.get("started"), job_id=job_id,
               pid=record.get("pid"), host=record.get("host"),
               done=progress.get("done") if progress is not None else 0, total=total, log=log,
               labelling=bool(record.get("labelling")))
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


def state_line(run: FitRun) -> str:
    """What following a fit says when it reaches ``run``'s state (Claude's drafts)."""
    words = run.words
    if run.state == "queued":
        return f"{words.The} is waiting in the queue as job {run.job_id}."
    if run.state == "running":
        return f"{'Labelling' if run.labelling else 'Fitting'} as {run.runner}."
    if run.state == "stopped":
        return (f"{words.The} was stopped at {words.unit} {run.done or 0} of {run.total}; the model from before is "
                "kept.")
    if run.state == "done":
        return f"{words.The} finished."
    return f"{words.The} failed: {run.problem}"


def follow(project: Project, *, reporter: Reporter | None = None, every: float = 3.0) -> FitRun | None:
    """Follow the project's fit until it ends, checking every ``every`` seconds (``fit_run``): a status line each
    time it changes state, its rounds on the bar ``FIT_BAR``, and W33 once it is done. A fit that failed raises
    its problem; one that was stopped says so. Returns the run as it ended; None when no fit was started."""
    with reporting(reporter) as reporter:
        said = None
        shown = 0
        bar = None
        try:
            while True:
                run = fit_run(project)
                if run is None:
                    return None
                line = state_line(run) if run.state in ("queued", "running", "stopped") else None
                if line is not None and line != said:
                    reporter.status(line)
                    said = line
                if run.state == "running" and run.total:
                    if bar is None:
                        bar = reporter.progress(steps.APPLY_BAR if run.labelling else FIT_BAR, run.total,
                                                unit=f"{run.words.unit}s")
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
            reporter.status(closing_line(project))
        return run


def stop(project: Project) -> FitRun | None:
    """Stop the project's fit when it is queued or running: cancel its job (``scancel``), or end its process on
    this computer; the submission record notes when. The fit writes nothing, so the model from before is kept.
    Returns the run as it stood when stopped; None when no fit was queued or running."""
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
                              command_line_fix=f"{check} run `moseq2 fit-model --stop` again.") from error
        _mark(project, cancelled=_now())
        return run
    if run.host != socket.gethostname():
        raise ExpectedError(f"{run.words.The} runs as process {run.pid} on {run.host}, and this computer can't stop "
                            "it.",
                            fix=f"stop it on {run.host}, where it was started.")
    _mark(project, stopped=_now())
    with contextlib.suppress(ProcessLookupError):
        if record.get("own_session") and hasattr(os, "killpg"):
            os.killpg(int(run.pid), signal.SIGTERM)
        else:
            os.kill(int(run.pid), signal.SIGTERM)
    return run


# ------------------------------------------------------------------------------- status


#: What each status says (W43).
NOT_RUN = "Not run yet."
CURRENT = "Up to date: fitted to all {n} included recordings, {when}."
SCORES_AGAIN = "Out of date: Scores and changepoints ran again since it was fitted."
NO_RECORD = "Out of date: nothing records how it was made."
#: What it says when Setup names a model fitted before, and after it stops naming one (the first two W56, the
#: rest Claude's drafts, for John).
CURRENT_LABELLED = "Up to date: all {n} included recordings labelled with the model from {project}, {when}."
OTHER_MODEL = "Out of date: Setup names a different model."
MODEL_AGAIN = "Out of date: the model from {project} was fitted again since it labelled these recordings."
FITTED_HERE = ("Out of date: it was fitted to these recordings, and Setup now says to label them with a model "
               "fitted before.")
LABELLED_IN_LEARN = ("Out of date: these recordings were labelled with the model from {project}, and Setup now says "
                     "to learn syllables from them.")
SCORES_AGAIN_LABELLED = "Out of date: Scores and changepoints ran again since the recordings were labelled."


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


def _plain(value):
    return list(value) if isinstance(value, tuple) else value


def _labelled_status(project: Project, named: TrainedModel | None, record: Mapping) -> StepStatus | None:
    """Why the project's model is out of date for where Setup says its syllables come from: labels from a model
    fitted before while Setup names none, a fitted model while it names one, labels from another model than the
    one it names, or from that model before it was fitted again; None when none of these is so."""
    labelled = record.get("step") == APPLY_STEP
    source = (record.get("notes") or {}).get("trained_model")
    if named is None:
        return StepStatus("stale", LABELLED_IN_LEARN.format(project=project_of(source or ""))) if labelled else None
    if not labelled:
        return StepStatus("stale", FITTED_HERE)
    if not source or abspath(source) != abspath(named.model):
        return StepStatus("stale", OTHER_MODEL)
    entry = _input_for(record, project, source)
    if Path(source).is_file() and (entry is None or not unchanged(entry, source)):
        return StepStatus("stale", MODEL_AGAIN.format(project=project_of(source)))
    return None


def status(project: Project, *, label: Callable[[str], str] | None = None) -> StepStatus:
    """Whether the project's model is up to date, and why not (W43).

    Not run yet without ``MODEL_FILE``. Out of date when the scores it was fitted to are not the project's scores
    now (Scores and changepoints ran again), when a recording it was fitted to was left out or one left out was
    included again, or when a fit setting in ``config.yaml`` differs from the one it was fitted with. When Setup
    names a model fitted before, it is up to date when it holds the included recordings' labels from that model
    as the model is now, on the project's scores now (W56); labels from a model fitted before are out of date
    while Setup names none. ``label`` names each recording in the text (its key when None).
    """
    label = label or (lambda key: key)
    model = _path(project, MODEL_FILE)
    if not model.is_file():
        return StepStatus("none", NOT_RUN)
    try:
        record = read_record(model)
        notes = record["notes"]
        recorded = list(notes["sessions"])
    except Exception:  # noqa: BLE001 -- a model a person can't tell the making of is out of date
        return StepStatus("stale", NO_RECORD)
    named = trained(project)
    mode = _labelled_status(project, named, record)
    if mode is not None:
        return mode
    since = "the recordings were labelled" if named is not None else "it was fitted"
    scores = _scores_file(project)
    entry = _input_for(record, project, scores)
    if entry is None or not scores.is_file() or not unchanged(entry, scores):
        return StepStatus("stale", SCORES_AGAIN_LABELLED if named is not None else SCORES_AGAIN)
    try:
        keys = [item["key"] for item in _included(project, quiet=True)]
    except BookkeepingError:
        keys = []
    gone = [key for key in recorded if key not in keys]
    if gone:
        return StepStatus("stale", f"Out of date: {_were(gone, label)} left out after {since}.")
    back = [key for key in keys if key not in recorded]
    if back:
        return StepStatus("stale", f"Out of date: {_were(back, label)} included again since {since}.")
    if named is not None:
        return StepStatus("current", CURRENT_LABELLED.format(n=len(recorded), project=project_of(notes["trained_model"]),
                                                             when=time_of_day(record["ended"])))
    now = _resolve(project, FitOptions, {}).as_dict()
    fitted = record.get("options") or {}
    changed = [name for name, value in now.items() if _plain(value) != _plain(fitted.get(name, value))]
    if changed:
        return StepStatus("stale", f"Out of date: its settings changed since it was fitted ({', '.join(changed)}).")
    return StepStatus("current", CURRENT.format(n=len(recorded), when=time_of_day(record["ended"])))


# ------------------------------------------------------------------------------- results and figures


#: The histogram of how long syllables last: 0 to 2 s in tenths.
DURATION_EDGES = np.round(np.arange(0, 2.05, 0.1), 2)
#: How many seconds of one recording the example shows.
EXAMPLE_SECONDS = 8
#: How many syllables the usage chart shows, numbered from 0 as the model numbers them.
SHOWN_SYLLABLES = 30
#: The colors of the example's three most used syllables, as the GUI draws them; the rest are grey.
STRIP_COLORS = ("#2aa654", "#d66919", "#00a0ce")


def _runs(labels: np.ndarray) -> list[tuple[int, int]]:
    """Each run of one label in ``labels``, as (label, frames), labels below 0 left out."""
    labels = labels[labels >= 0]
    if labels.size == 0:
        return []
    change = np.flatnonzero(np.diff(labels)) + 1
    return [(int(part[0]), len(part)) for part in np.split(labels, change)]


def _segments(labels: np.ndarray) -> list[list[int]]:
    found, current, count = [], int(labels[0]), 0
    for value in labels:
        if int(value) == current:
            count += 1
        else:
            found.append([current, count])
            current, count = int(value), 1
    found.append([current, count])
    return found


def fit_results(project: Project) -> dict:
    """What Fit model's GUI shows of the project's model: the most syllables it could use (``max_states``), how
    many make up 99% of the times syllables occur (``used``, counted as Analysis counts, ``steps.used_syllables``),
    the kappa it ended with, how long syllables last (``median`` and a histogram, ``hist`` over ``edges``, in
    seconds) and what it aimed for (``target``, seconds; None with kappa held fixed), each syllable's share of the
    times syllables occur, by its number in the model, which puts the one that occurs most first (``usage``,
    syllables 0 to 29, those that occur), and eight seconds of the first recording's syllables (``strip``: its
    ``session``, its ``segments`` as [syllable, frames] and the three that fill most of it, ``colored``), at ``fps``
    frames a second; empty when there is no model, or none that can be read. Labels written with a model fitted
    before aim for nothing (``target`` None)."""
    try:
        return _fit_results(project)
    except (OSError, KeyError, ValueError, TypeError, EOFError, BookkeepingError):
        return {}


def _fit_results(project: Project) -> dict:
    from moseq2_model.util import load_model

    path = _path(project, MODEL_FILE)
    if not path.is_file():
        return {}
    model = load_model(str(path))
    run = model.get("run_parameters") or {}
    fps = float(run.get("fps") or 30.0)
    labels = [np.asarray(item) for item in model["labels"]]
    runs = [run for item in labels for run in _runs(item)]
    counts = occurrences(labels)
    shown = [s for s in range(min(SHOWN_SYLLABLES, counts.size)) if counts[s] > 0]
    durations = np.array([n for _, n in runs]) / fps
    hist, _ = np.histogram(durations, bins=DURATION_EDGES)
    applied = model.get("pre_trained_model_path")
    target = None if applied else run.get("target_frames")
    keys = {session.uuid: key for key, session in load(project).sessions.items() if session.uuid}
    first = labels[0]
    window = int(min(len(first), round(EXAMPLE_SECONDS * fps)))
    begin = max(0, (len(first) - window) // 2)
    segments = _segments(first[begin:begin + window])
    filling: dict = {}
    for syllable, frames in segments:
        if syllable >= 0:
            filling[syllable] = filling.get(syllable, 0) + frames
    colored = [int(s) for s, _ in sorted(filling.items(), key=lambda item: -item[1])[:3]]
    return {
        "max_states": int(run.get("max_states") or model["model_parameters"].get("max_states") or 100),
        "used": steps.used_syllables(labels),
        "kappa": float(model["model_parameters"]["kappa"]),
        "median": float(np.median(durations)) if durations.size else 0.0,
        "target": None if target is None else float(target) / fps,
        "hist": hist.tolist(), "edges": DURATION_EDGES.tolist(),
        "usage": [{"syllable": int(s), "share": float(counts[s] / counts.sum())} for s in shown],
        "strip": {"session": keys.get(model["keys"][0], str(model["keys"][0])), "segments": segments,
                  "colored": colored},
        "fps": fps,
    }


def _save_figures(project: Project) -> None:
    """Draw the GUI's three charts of the model and save each beside it with its record (``FIGURES``)."""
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

    strip = results["strip"]
    fps = results["fps"]
    figure = Figure(figsize=(8, 1.6))
    axes = figure.add_subplot()
    start = 0
    for syllable, frames in strip["segments"]:
        color = STRIP_COLORS[strip["colored"].index(syllable)] if syllable in strip["colored"] else "#d8d6d0"
        axes.barh(0, frames / fps, left=start / fps, color=color, edgecolor="white", linewidth=0.5)
        start += frames
    for k, syllable in enumerate(strip["colored"]):
        axes.barh(0, 0, color=STRIP_COLORS[k], label=f"syllable {syllable}")
    axes.barh(0, 0, color="#d8d6d0", label="other syllables")
    axes.set_xlim(0, start / fps if start else 1)
    axes.set_yticks([])
    axes.set_xlabel("Seconds")
    axes.set_title(f"{start / fps:.0f} seconds of {strip['session']}, as the model labels it", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.6), ncol=4, fontsize=8, frameon=False)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    figure.tight_layout()
    save_figure(figure, folder / FIGURES[1], record)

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
    save_figure(figure, folder / FIGURES[2], record)
