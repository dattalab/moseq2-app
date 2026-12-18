"""A MoSeq2 project: the folder holding ``config.yaml``.

A command finds its project from ``--config-file``'s folder, or from the folder
it runs in when that holds a ``config.yaml`` (``find_project``). With neither it
runs standalone: its outputs go where its arguments say, and one line says so
(``standalone_note``).

A job settings file, which extraction on a cluster and Fit model write for
each job (``Options.to_yaml``, ``moseq2_common.slurm.job_settings_file``),
is a settings file in ``config.yaml``'s sectioned shape with a ``job:`` block
naming the project folder and what the job works on. It sits in a session's or
the models' folder, so a step run from it takes its project from the block,
never from where the file is.

A session is keyed by its recording's path relative to the project folder,
with ``/`` between folders on every system (``session_key``), so a project moved
or copied elsewhere still finds its sessions.

Groups are a setting: ``config.yaml``'s top-level ``groups`` maps each session
key to its group, and its ``exclude`` lists the sessions every step after
extraction leaves out. ``write_groups`` is their one writer, used by
``moseq2 assign-groups`` and the notebook's Assign groups step. A key in ``groups`` or ``exclude``
that names no session of the project is a warning (``check_session_names``), never an error.

What the project holds and where each step's outputs are is in its bookkeeping
file, ``moseq2-project.yaml`` (``moseq2_common.bookkeeping``).

A project made by MoSeq2 1.5.0 or earlier shows itself by a ``config.yaml``
without sections, or by 1.5.0's ``progress.yaml`` or ``moseq2-index.yaml`` with
no ``moseq2-project.yaml`` beside it. 1.6.0 does not read or convert one:
``check_not_old`` stops on it with ``OldProjectError``, and every command and
setup command call it first. A name a 1.5 notebook
imports that 1.6.0 removed stops the import with ``OutdatedNotebookError``
(``outdated_names``).

One run of a step at a time: a step's project layer holds ``step_lock`` for the
run's local work, a file in the project's ``.moseq2/`` folder naming the process
holding it, so a second start from another notebook or a terminal is refused,
saying where and when the first started (``StepRunning``). A run ending removes
the file only while it still names that run. ``StepStatus`` is
what a step's ``status`` says of its output: not made yet, up to date, out of
date and why, waiting for the step before it, or being made by a run going on.

A step's project layer (``moseq2_<package>.project``) lists the settings files a
step in the project reads as its record's inputs (``settings_files``). Where a
step needs a person's decision (an output that already exists, an earlier step
out of date), neither layer asks: it raises a ``DecisionNeeded``
(``OverwriteNeeded``, ``EarlierOutOfDate``) before doing any work or printing
anything, and the interface asks and calls it again with the answer passed as
the exception's ``keyword`` (``moseq2_common.interface.answered``).

A step that runs on what an earlier step made waits while that earlier step has
never run, and goes ahead anyway when told to while it is out of date or running
(``going_ahead``): ``OutOfDateEarlier`` says which step is out of date and why.
Whether a step's output is up to date, and the chain of steps across the
packages, are judged in one place, ``moseq2_common.up_to_date``, which
``earlier_out_of_date`` asks.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePath
from typing import ClassVar

from moseq2_common.clock import time_of_day
from moseq2_common.errors import LIST_INDENT, ExpectedError, StepRunning, in_sentence, with_list
from moseq2_common.reading import forget
from moseq2_common.yaml import read_yaml, write_config

__all__ = ["CONFIG_NAME", "DecisionNeeded", "EarlierOutOfDate",
           "OldProjectError", "OutOfDateEarlier", "OutdatedNotebookError", "OverwriteNeeded", "Project",
           "check_not_old", "earlier_out_of_date", "find_project", "going_ahead", "is_job_file",
           "old_project_message", "outdated_names", "outdated_notebook_message", "check_session_names",
           "exclude_note", "read_exclude", "read_groups", "session_key", "settings_files", "standalone_note",
           "check_not_running", "lock_holder", "part_of", "step_lock", "where_started", "StepStatus",
           "process_running", "started_from", "write_groups"]

CONFIG_NAME = "config.yaml"


class OldProjectError(ExpectedError):
    """A project made by MoSeq2 1.5.0 or earlier, which 1.6.0 does not read."""


class OutdatedNotebookError(ExpectedError, ImportError):
    """A 1.5 notebook importing a name MoSeq2 1.6.0 removed."""


#: 1.5.0's files that show a project was made by it, when no ``moseq2-project.yaml`` is beside them,
#: and the words the message gives for each.
_OLD_FILES = (("progress.yaml", "it is 1.5.0's progress file"),
              ("moseq2-index.yaml", "it is 1.5.0's index file"))


def old_project_message(file: Path, reason: str) -> str:
    """What to do with the project ``file`` shows is from 1.5.0 or earlier, ``reason`` saying how it shows it."""
    file = Path(file)
    return (
        f"{file} shows that {file.parent} is a project made with MoSeq2 1.5.0 or earlier ({reason}), "
        "and MoSeq2 1.6.0 does not read or convert those projects. To finish this project, install the "
        "version it was started with in a separate environment: "
        '`python -m pip install "moseq2-app==1.5.0"`. To use 1.6.0, make a new project folder holding '
        "(or linking to) the raw recordings and start there with `moseq2 setup` (or the notebook's Setup "
        "step)."
    )


def _has_no_sections(config_file: Path) -> bool:
    """Whether ``config_file`` holds settings outside any section, as 1.5.0's did.

    A file that cannot be read is not judged here; reading its settings names the problem.
    """
    from moseq2_common.options import SECTIONS, TOP_LEVEL_KEYS, read_config

    try:
        data = read_config(config_file)
    except Exception:  # noqa: BLE001 -- read_settings reports an unreadable file, with what to do
        return False
    return (isinstance(data, Mapping) and not any(name in data for name in SECTIONS)
            and any(key not in TOP_LEVEL_KEYS for key in data))


def check_not_old(folder: str | os.PathLike) -> None:
    """Stop with ``OldProjectError`` when ``folder`` holds a project made by MoSeq2 1.5.0 or earlier.

    That is a ``config.yaml`` without sections, or a ``progress.yaml`` or
    ``moseq2-index.yaml`` with no ``moseq2-project.yaml`` beside it. The message
    names the file that showed it. Nothing in the folder is written.
    """
    folder = Path(folder)
    config = folder / CONFIG_NAME
    if config.is_file() and _has_no_sections(config):
        raise OldProjectError(old_project_message(config, "its settings have no sections"))
    if (folder / "moseq2-project.yaml").is_file():
        return
    for name, reason in _OLD_FILES:
        if (folder / name).is_file():
            raise OldProjectError(old_project_message(folder / name, reason))


def outdated_notebook_message(module: str, name: str) -> str:
    """What to do when a 1.5 notebook imports ``module.name``, which 1.6.0 removed."""
    return (
        f"This notebook was written for MoSeq2 1.5 and uses `{module}.{name}`, which MoSeq2 1.6.0 does not "
        "have. Download the 1.6 notebooks from https://github.com/dattalab/moseq2-app/tree/release/notebooks "
        "and start from their first cell. A project the 1.5 notebooks started is finished on 1.5.0: "
        '`python -m pip install "moseq2-app==1.5.0"`.'
    )


def outdated_names(module: str, names: Iterable[str]) -> Callable[[str], object]:
    """A module ``__getattr__`` under which each of ``names`` stops with ``OutdatedNotebookError``.

    ``names`` are what the 1.5 notebooks import from ``module`` that 1.6.0
    removed; any other missing name is the usual ``AttributeError``.
    """
    names = frozenset(names)

    def __getattr__(name: str):
        if name in names:
            raise OutdatedNotebookError(outdated_notebook_message(module, name))
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__


@dataclass(frozen=True)
class Project:
    """A project folder and the files in it that hold its state."""

    folder: Path
    config_file: Path
    bookkeeping_file: Path

    @classmethod
    def at(cls, folder: str | os.PathLike) -> Project:
        """The project in ``folder``: its files' paths only, nothing read."""
        folder = Path(folder)
        return cls(folder=folder, config_file=folder / CONFIG_NAME,
                   bookkeeping_file=folder / "moseq2-project.yaml")


def session_key(project: Project, recording: str | os.PathLike) -> str:
    """The session a recording is: its path relative to ``project``'s folder, ``/`` between folders.

    ``cohort1/saline_example_4/depth.avi`` on every system. A recording outside the
    project folder is keyed by its path from there (``../elsewhere/depth.avi``), or by
    its absolute path where no relative path exists (another drive on Windows).
    """
    folder = os.path.abspath(project.folder)
    path = os.path.abspath(recording)
    try:
        relative = os.path.relpath(path, folder)
    except ValueError:
        relative = path
    return "/".join(PurePath(relative).parts)


def _job_project(config_file: str | os.PathLike):
    """The project folder a job settings file's ``job:`` block names; None for a file without the block.

    A file that cannot be read has no block here; reading its settings names the problem.
    """
    try:
        data = read_yaml(config_file)
    except Exception:  # noqa: BLE001 -- read_settings reports an unreadable file, with what to do
        return None
    if not isinstance(data, Mapping) or not isinstance(data.get("job"), Mapping):
        return None
    return data["job"]


def is_job_file(config_file: str | os.PathLike | None) -> bool:
    """Whether ``config_file`` is a job settings file (it has a ``job:`` block)."""
    return bool(config_file) and _job_project(config_file) is not None


def find_project(config_file: str | os.PathLike | None = None,
                 cwd: str | os.PathLike | None = None) -> Project | None:
    """The project a command runs in.

    With ``config_file``: the project its ``job:`` block names (None when the
    block names none), else the file's folder. Without: ``cwd`` (the working
    folder by default) when it holds a ``config.yaml``, else None.
    """
    if config_file:
        job = _job_project(config_file)
        if job is not None:
            return Project.at(job["project"]) if job.get("project") else None
        return Project.at(Path(config_file).parent)
    folder = Path(cwd) if cwd is not None else Path.cwd()
    if (folder / CONFIG_NAME).is_file():
        return Project.at(folder)
    return None


def standalone_note(cwd: str | os.PathLike) -> str:
    """The line a command prints when it finds no project."""
    return (f"No config.yaml in {cwd} and none given with --config-file, so this runs outside a project: "
            "outputs go where the arguments say and no moseq2-project.yaml is updated.")


def read_groups(project: Project) -> dict[str, str]:
    """``config.yaml``'s ``groups``: each session key's group. Empty without a config.yaml or groups."""
    from moseq2_common.options import ConfigFileError, read_config

    if not Path(project.config_file).is_file():
        return {}
    groups = read_config(project.config_file).get("groups") or {}
    if not isinstance(groups, Mapping):
        raise ConfigFileError(
            f"{project.config_file}'s `groups` holds {type(groups).__name__}, not one `session: group` line per "
            "session. Correct it, or delete it and set the groups again with `moseq2 assign-groups` (or the "
            "notebook's Assign groups step)."
        )
    return {str(key): str(value) for key, value in groups.items()}


def read_exclude(project: Project) -> list[str]:
    """``config.yaml``'s ``exclude``: the session keys every step after extraction leaves out.

    Empty without a config.yaml or an ``exclude``.
    """
    from moseq2_common.options import ConfigFileError, read_config

    if not Path(project.config_file).is_file():
        return []
    exclude = read_config(project.config_file).get("exclude") or []
    if isinstance(exclude, str):
        exclude = [exclude]
    if not isinstance(exclude, list):
        raise ConfigFileError(
            f"{project.config_file}'s `exclude` holds {type(exclude).__name__}, not a list of sessions. Write "
            "it as one `- session` line per session to leave out (each session's recording path in the "
            "project, as `groups` names it), or delete it to leave no session out."
        )
    return [str(key) for key in exclude]


#: How a left-out recording is taken back, by the front end the run was started from (``started_from``): one
#: recording, then several (Claude's drafts, for John).
_TAKE_BACK = {
    "notebook": ("tick it in Setup's recording list, step 1, to take it back",
                 "tick them in Setup's recording list, step 1, to take them back"),
    "command line": ("take it back with `moseq2 setup --include {key}`",
                     "take one back with `moseq2 setup --include RECORDING`"),
}


def exclude_note(keys: Iterable[str]) -> str:
    """The line a step prints when it leaves out the recordings ``keys``, which ``exclude`` lists (left out in
    Setup's recording list or Diagnostics, or with ``moseq2 setup --exclude``), saying how to take them back in the
    words of the front end the run was started from: a notebook's Setup step, or ``moseq2 setup --include`` on the
    command line and in a script."""
    keys = list(keys)
    one, several = _TAKE_BACK.get(started_from(), _TAKE_BACK["command line"])
    back = one.format(key=keys[0]) if len(keys) == 1 else several
    return with_list(f"Leaving out {in_sentence(keys, below='the {n} recordings listed below')}, left out of the "
                     f"project ({back}).", keys)


def check_session_names(project: Project, sessions: Iterable[str] | None = None) -> list[str]:
    """A warning for each key in ``groups`` or ``exclude`` that is not a session.

    ``sessions`` are the keys of the project's sessions; None reads them from its
    bookkeeping file. Before any session is listed there is nothing to compare
    with, and no warning.
    """
    if sessions is None:
        from moseq2_common.bookkeeping import load

        sessions = load(project).sessions
    sessions = set(sessions)
    if not sessions:
        return []  # nothing aggregated yet to compare the names with
    named = [(project.config_file, key) for key in [*read_groups(project), *read_exclude(project)]]
    return [f"{file} names {key}, which is not a recording in this project. It is ignored; correct or delete "
            "the entry if the recording moved."
            for file, key in named if key not in sessions]


def write_groups(project: Project, groups: Mapping[str, str], exclude: Iterable[str] | None = None) -> None:
    """Set ``config.yaml``'s ``groups`` to ``groups``, and its ``exclude`` to ``exclude`` when given.

    The rest of the file stays as it was.
    """
    from moseq2_common.options import read_config

    data = read_config(project.config_file)
    data["groups"] = {str(key): str(value) for key, value in groups.items()}
    if exclude is not None:
        data["exclude"] = [str(key) for key in exclude]
    write_config(data, str(project.config_file))
    forget("config", os.path.abspath(project.config_file))


def settings_files(project: Project) -> list[Path]:
    """The settings files a step in ``project`` reads, for its record's inputs: ``config.yaml``, when it is a
    file."""
    return [path for path in [project.config_file] if Path(path).is_file()]


#: W60: a step's note when the step it runs on is out of date, or running, beside its button in the GUI and first in
#: its question (Claude's drafts, for John). ``why`` is every reason that step is out of date, each said once at its
#: root (``moseq2_common.up_to_date.Reason``); the lists they name end the message (``OutOfDateEarlier.items``).
EARLIER_NOTE = "{earlier} is out of date: {why}."
EARLIER_RUNNING = "{earlier} is running now."
EARLIER_QUEUED = "{earlier} is waiting in the cluster's queue."
#: What going ahead means, after the note: the question the GUI asks with "Go ahead anyway" and "Cancel", and a
#: terminal asks with y and n (Claude's drafts, for John). The second also when a step before ``earlier`` is
#: running, naming that step.
GO_AHEAD_MEANS = ("Going ahead uses its results as they are, and what {step} makes will read out of date, for the same "
                  "reasons, until {earlier} is brought up to date and {step} runs again.")
GO_AHEAD_MEANS_RUNNING = ("Going ahead uses its results from before, and what {step} makes will read out of date until "
                          "{earlier} finishes and {step} runs again.")
#: The status line of a step told not to go ahead (Claude's draft, for John).
DID_NOT_RUN = "{step} didn't run. {note}"


def _step_name(step: str) -> str:
    """A step (``train-pca``) as messages name it (Train PCA)."""
    from moseq2_common.up_to_date import STEPS

    return STEPS.get(step, step)


@dataclass(frozen=True)
class OutOfDateEarlier:
    """The step ``step`` runs on, ``earlier``, when it is out of date or running, so ``step`` can go ahead anyway
    with what ``earlier`` made before (decision 9). Both are steps as ``step_lock`` names them (``fit-model``)."""

    step: str
    earlier: str
    #: Why ``earlier`` is out of date: each reason said once at its root ("Train PCA was trained again since the
    #: scores were computed (2:05 pm)"), joined; empty while it runs.
    why: str = ""
    #: The lines a message saying ``why`` ends with: every list its reasons name ("the 4 recordings listed
    #: below"), one item per line (``moseq2_common.errors.several_lists``); none when they name none.
    items: tuple[str, ...] = ()
    #: Whether ``earlier`` is running now, with its results from before in place.
    running: bool = False
    #: Whether what runs of ``earlier`` is a job still waiting in the cluster's queue.
    queued: bool = False
    #: The steps to run, in order, to bring ``earlier`` up to date: ``earlier`` last, after every step before it
    #: that is not up to date (after ``waiting_for``, when one runs); none while it runs.
    run_first: tuple[str, ...] = ()
    #: A step before ``earlier`` that is running now, the latest in the pipeline, so ``earlier`` can be brought up
    #: to date only once it finishes; "" when none is.
    waiting_for: str = ""

    @property
    def step_name(self) -> str:
        """``step`` as messages name it (Fit model)."""
        return _step_name(self.step)

    @property
    def earlier_name(self) -> str:
        """``earlier`` as messages name it (Scores and changepoints)."""
        return _step_name(self.earlier)

    @property
    def note(self) -> str:
        """What is out of date: the note beside the step's button, and the first sentence of its question."""
        if self.running:
            return (EARLIER_QUEUED if self.queued else EARLIER_RUNNING).format(earlier=self.earlier_name)
        return EARLIER_NOTE.format(earlier=self.earlier_name, why=self.why)

    @property
    def waiting_for_name(self) -> str:
        """``waiting_for`` as messages name it (Train PCA); "" when no step before ``earlier`` is running."""
        return _step_name(self.waiting_for) if self.waiting_for else ""

    @property
    def means(self) -> str:
        """What going ahead means: the question's second sentence."""
        if self.running:
            return GO_AHEAD_MEANS_RUNNING.format(step=self.step_name, earlier=self.earlier_name)
        if self.waiting_for:
            return GO_AHEAD_MEANS_RUNNING.format(step=self.step_name, earlier=self.waiting_for_name)
        return GO_AHEAD_MEANS.format(step=self.step_name, earlier=self.earlier_name)

    def ending(self, text: str) -> str:
        """``text``, a message that says ``note``, then the lists ``note`` names (``items``), one item per line."""
        return "\n".join([text, *(f"{LIST_INDENT}{item}" for item in self.items)])

    @property
    def did_not_run(self) -> str:
        """The status line of the step told not to go ahead, its lists last."""
        return self.ending(DID_NOT_RUN.format(step=self.step_name, note=self.note))


@dataclass(frozen=True)
class StepStatus:
    """Whether a step's output is up to date with the project, and why not, as the judgement says it
    (``moseq2_common.up_to_date``)."""

    #: ``none`` (not run yet), ``current`` (up to date), ``stale`` (out of date), ``blocked`` (waiting: a step it
    #: runs on has never run, or an input it needs is missing or unusable) or ``running`` (a run of the step going
    #: on, such as a fit).
    state: str
    #: What the GUI says about it.
    text: str
    #: While a step it runs on is out of date or running, and the step can run: that step, so the step can go ahead
    #: anyway (``going_ahead``). None otherwise.
    earlier: OutOfDateEarlier | None = None
    #: Whether the step has an output, up to date or not: a run now is a run again.
    has_output: bool = False


class DecisionNeeded(Exception):
    """A question a step cannot answer itself, raised before it does any work or prints anything.

    Call the step again with the answer passed as the keyword argument ``keyword`` names;
    ``moseq2_common.interface.answered`` asks a person and does that.
    """

    #: The keyword argument the answer is passed back as.
    keyword: ClassVar[str]


class OverwriteNeeded(DecisionNeeded):
    """``output`` already exists, and ``step`` replaces it only when told to (its ``option`` is off).

    The answer is ``replace_existing``: True replaces the output, False keeps it.
    """

    keyword = "replace_existing"

    def __init__(self, output: str | os.PathLike, *, step: str, option: str):
        self.output = Path(output)
        self.step = step
        self.option = option
        super().__init__(
            f"{self.output} already exists, and {step} replaces an existing output only when told to. Call it "
            f"again with replace_existing=True to replace it or replace_existing=False to keep it, or pass "
            f"{option}=True in its options to replace it every time.")


class EarlierOutOfDate(DecisionNeeded):
    """The step ``found.step`` runs on, ``found.earlier``, is out of date or running, and ``found.step`` goes ahead
    with what it made before only when told to (``going_ahead``).

    The answer is ``even_if_out_of_date``: True goes ahead, False does nothing.
    """

    keyword = "even_if_out_of_date"

    def __init__(self, found: OutOfDateEarlier):
        self.found = found
        super().__init__(found.ending(
            f"{found.note} {found.step_name} goes ahead only when told to. Call it again with "
            f"even_if_out_of_date=True to go ahead with what {found.earlier_name} made before, or "
            "even_if_out_of_date=False to do nothing."))


def earlier_out_of_date(project: Project, step: str) -> OutOfDateEarlier | None:
    """The step ``step`` runs on in ``project``, when it is out of date or running (``OutOfDateEarlier``); None when
    every step it runs on is up to date, when it waits for one that has never run, and for a step not judged
    (``moseq2_common.up_to_date.earlier_out_of_date``). Each recording is named by its folder, as the GUIs and
    ``moseq2 show-status`` name it (``moseq2_common.bookkeeping.folder_labels``)."""
    from moseq2_common.bookkeeping import folder_labels
    from moseq2_common.up_to_date import earlier_out_of_date as judged

    return judged(project, step, label=folder_labels(project))


def going_ahead(found: OutOfDateEarlier | None, even_if_out_of_date: bool | None) -> bool:
    """Whether a step goes ahead, ``found`` being the earlier step it runs on when that is out of date or running
    (``earlier_out_of_date``), else None.

    True when ``found`` is None or ``even_if_out_of_date`` is True. With ``found`` and no answer
    (``even_if_out_of_date`` None), raises ``EarlierOutOfDate``; a step calls this before any work. False when
    told not to go ahead: a status line says the step didn't run, and the step does nothing.
    """
    if found is None or even_if_out_of_date:
        return True
    if even_if_out_of_date is None:
        raise EarlierOutOfDate(found)
    from moseq2_common import report

    report.current().status(found.did_not_run)
    return False


#: The folder in a project where a running step leaves its lock file.
LOCK_FOLDER = ".moseq2"

#: Where a run was started, as ``step_lock``'s ``where`` gives it, in a message's words.
_STARTED_WHERE = {"notebook": "in a notebook", "command line": "on the command line",
                  "script": "in a Python script", "cluster": "on the cluster"}

#: Where a run was started, as a lock file records it, by the front end ``moseq2_common.records`` detects.
_WHERE = {"cli": "command line", "notebook": "notebook", "script": "script"}


def started_from() -> str:
    """Where this run was started, as a lock file records it: ``command line``, ``notebook`` or ``script``."""
    from moseq2_common.records import _invocation

    return _WHERE.get(_invocation()[0], "script")


def _lock_holder(path: Path) -> dict | None:
    """The holder a lock file names; None when it cannot be read after a few tries (a file left half-written)."""
    for _ in range(10):
        try:
            holder = json.loads(path.read_text())
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            time.sleep(0.05)
            continue
        if isinstance(holder, dict):
            return holder
    return None


def process_running(pid: int) -> bool:
    """Whether process ``pid`` on this computer is running. On Windows, ``os.kill`` would end it, so the
    process is opened and asked instead."""
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED: running, as another user
        try:
            code = ctypes.c_ulong()
            kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


#: How often, in seconds, a run refreshes its step's lock (``step_lock``), and how long after its last refresh a lock
#: from another computer counts as ended. The two minutes allow for the clocks of a cluster's nodes, which share the
#: project's filesystem, being some seconds apart.
LOCK_REFRESH_EVERY = 10.0
LOCK_STALE_AFTER = 120.0


def _lock_age(path: Path) -> float | None:
    """Seconds since the lock ``path`` was last refreshed; None when it can't be read."""
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return None


def _holder_gone(holder: Mapping | None, path: Path | None = None) -> bool:
    """Whether the run a lock file names has ended: its process, on this computer; on another computer, a lock
    ``path`` not refreshed for ``LOCK_STALE_AFTER`` seconds."""
    if holder is None:
        return True
    if holder.get("host") != socket.gethostname():
        age = _lock_age(path) if path is not None else None
        return age is not None and age > LOCK_STALE_AFTER
    try:
        pid = int(holder.get("pid"))
    except (TypeError, ValueError):
        return False
    return not process_running(pid)


def lock_holder(project: Project, step: str) -> dict | None:
    """Who holds ``step``'s lock in ``project`` (``step_lock``), while a run holds it: the holder its lock file
    names (``pid``, ``host``, ``started``, ``where``); None when no run holds it, or the one that did has ended on
    this computer. Nothing is written."""
    path = Path(project.folder) / LOCK_FOLDER / f"{step}.running"
    if not path.is_file():
        return None
    holder = _lock_holder(path)
    if not holder or _holder_gone(holder, path):
        return None
    return holder


def where_started(holder: Mapping) -> str:
    """Where the run a lock file names (``holder``) was started, in a message's words: "on the command line"."""
    return _STARTED_WHERE.get(holder.get("where"), str(holder.get("where") or "elsewhere"))


def _already_running(step: str, holder: Mapping, path: Path) -> StepRunning:
    """The error that says the run ``holder`` names holds ``step``'s lock, ``path``: who, since when and where."""
    started = where_started(holder)
    fix = "wait for it to finish, or stop it where it was started."
    if holder.get("host") != socket.gethostname():
        fix += (f" A run that ended there without saying so counts as ended {LOCK_STALE_AFTER / 60:g} minutes after "
                "it last checked in; start it again then.")
    return StepRunning(
        f"{_step_name(step)} is already running in this project: it was started "
        f"{time_of_day(holder.get('started'), at=True)} {started} "
        f"(process {holder.get('pid')} on {holder.get('host')}).",
        fix=fix)


def check_not_running(project: Project, step: str) -> None:
    """Raise ``StepRunning``, as ``step_lock`` would, while a run holds ``step``'s lock in ``project``
    (``lock_holder``): a step asks this before the work it does ahead of taking its lock, so a run refused for
    another one's lock is refused at once. Nothing is written."""
    holder = lock_holder(project, step)
    if holder:
        raise _already_running(step, holder, Path(project.folder) / LOCK_FOLDER / f"{step}.running")


#: The step a block's runs are part of (``part_of``); None outside one.
_PART_OF: ContextVar[str | None] = ContextVar("moseq2_part_of", default=None)


@contextlib.contextmanager
def part_of(step: str) -> Iterator[None]:
    """A block whose step locks are taken as part of a run of ``step`` (``step_lock``): each lock file names it as
    ``part_of``, so a reader tells Apply model computing the scores first from Scores and changepoints run on its
    own."""
    token = _PART_OF.set(step)
    try:
        yield
    finally:
        _PART_OF.reset(token)


@contextlib.contextmanager
def step_lock(project: Project, step: str, *, where: str | None = None) -> Iterator[None]:
    """Hold ``step``'s lock in ``project`` for the block: ``<project>/.moseq2/<step>.running``.

    The file is created only when it does not exist, and names this process, its host, when it started and
    ``where`` (``notebook``, ``command line``, ``script``, or ``cluster`` for a cluster job; by default the front
    end the run was started from), for a cluster job its SLURM job (``job``, from ``SLURM_JOB_ID``), and inside a
    ``part_of`` block the step the run is part of (``part_of``). When the block ends it is removed if it still
    names this run: a lock taken over meanwhile, by a newer run that found this one ended, is that run's. While
    the block runs, the lock's modification time is refreshed every ``LOCK_REFRESH_EVERY`` seconds. A lock held by
    a process still running on this computer, or refreshed within ``LOCK_STALE_AFTER`` seconds on another, raises
    ``StepRunning`` saying who holds it (W8), and for a holder on another computer, when it will count as ended if
    it ended there without removing it; one left by a process on this computer that has ended, or on another
    computer not refreshed for that long (a notebook on a cluster node whose job ended), is taken over.
    """
    folder = Path(project.folder) / LOCK_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{step}.running"
    mine = {"pid": os.getpid(), "host": socket.gethostname(),
            "started": datetime.now().astimezone().isoformat(timespec="seconds"), "where": where or started_from()}
    if mine["where"] == "cluster" and os.environ.get("SLURM_JOB_ID"):
        mine["job"] = os.environ["SLURM_JOB_ID"]
    if _PART_OF.get() is not None:
        mine["part_of"] = _PART_OF.get()
    for _ in range(3):
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            holder = _lock_holder(path)
            if holder == {}:
                continue  # removed meanwhile
            if _holder_gone(holder, path):
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
                continue
            raise _already_running(step, holder, path) from None
        with os.fdopen(handle, "w") as stream:
            json.dump(mine, stream)
        break
    else:
        raise StepRunning(f"{_step_name(step)} could not take its lock, {path}.",
                          fix=f"delete {path} if no run of it is going, then start it again.")
    ended = threading.Event()
    refresher = threading.Thread(target=_refresh, args=(path, mine, ended), name="moseq2-step-lock", daemon=True)
    refresher.start()
    try:
        yield
    finally:
        ended.set()
        refresher.join()
        if _lock_holder(path) == mine:
            with contextlib.suppress(FileNotFoundError):
                path.unlink()


def _refresh(path: Path, mine: Mapping, ended: threading.Event) -> None:
    """Refresh the lock ``path`` every ``LOCK_REFRESH_EVERY`` seconds while it names ``mine``, until ``ended``."""
    while not ended.wait(LOCK_REFRESH_EVERY):
        if _lock_holder(path) != mine:
            return
        with contextlib.suppress(OSError):
            os.utime(path)
