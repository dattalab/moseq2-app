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

Per-recording settings live in ``session_config.yaml`` (``SESSION_CONFIG_NAME``)
in the project folder, found without a pointer in ``config.yaml``. Its entries
are keyed by session: the recording's path relative to the project folder, with
``/`` between folders on every system (``session_key``), so a project moved or
copied elsewhere still finds them.

Groups are a setting: ``config.yaml``'s top-level ``groups`` maps each session
key to its group, and its ``exclude`` lists the sessions every step after
extraction leaves out. ``write_groups`` is their one writer, used by
``moseq2 assign-groups`` and the notebook's Assign groups step. A key in ``groups``, ``exclude``
or ``session_config.yaml`` that names no session of the project is a warning
(``check_session_names``), never an error.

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
step needs a person's decision (an output that already exists, one of several
things to pick, an earlier step out of date), neither layer asks: it raises a
``DecisionNeeded`` (``OverwriteNeeded``, ``ChoiceNeeded``, ``EarlierOutOfDate``)
before doing any work or printing anything, and the interface asks and calls it
again with the answer passed as the exception's ``keyword``
(``moseq2_common.interface.answered``).

A step that runs on what an earlier step made waits while that earlier step has
never run, and goes ahead anyway when told to while it is out of date or running
(``going_ahead``): ``OutOfDateEarlier`` says which step is out of date and why.
The steps chain across packages (Scores and changepoints on Train PCA, Fit model
on Scores and changepoints, Analysis on Fit model), so the chain is moseq2-app's,
which installs every package (``moseq2_app.status``); ``earlier_out_of_date``
reaches it, finds no earlier step out of date where moseq2-app is not installed,
and stops, naming both versions, where the moseq2-app installed is older than
the chain.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePath
from typing import ClassVar

from moseq2_common.clock import time_of_day
from moseq2_common.errors import ExpectedError, StepRunning
from moseq2_common.yaml import read_yaml, write_config

__all__ = ["CONFIG_NAME", "SESSION_CONFIG_NAME", "ChoiceNeeded", "DecisionNeeded", "EarlierOutOfDate",
           "OldProjectError", "OutOfDateEarlier", "OutdatedNotebookError", "OverwriteNeeded", "Project",
           "check_not_old", "earlier_out_of_date", "find_project", "going_ahead", "is_job_file",
           "old_project_message", "outdated_names", "outdated_notebook_message", "check_session_names",
           "exclude_note", "read_exclude", "read_groups", "session_key", "settings_files", "standalone_note",
           "step_lock", "StepStatus", "process_running", "started_from", "write_groups"]

CONFIG_NAME = "config.yaml"
#: The file holding each recording's arena-tool settings, in the project folder.
SESSION_CONFIG_NAME = "session_config.yaml"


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
    from moseq2_common.options import SECTIONS, TOP_LEVEL_KEYS

    try:
        data = read_yaml(config_file)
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
    session_config_file: Path

    @classmethod
    def at(cls, folder: str | os.PathLike) -> Project:
        """The project in ``folder``: its files' paths only, nothing read."""
        folder = Path(folder)
        return cls(folder=folder, config_file=folder / CONFIG_NAME,
                   bookkeeping_file=folder / "moseq2-project.yaml",
                   session_config_file=folder / SESSION_CONFIG_NAME)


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
    """Whether ``config_file`` is a job settings file (it has a ``job:`` block).

    A job's settings already hold its recording's ``session_config.yaml`` entry,
    so a step run from one does not lay the entry over them again.
    """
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


def exclude_note(keys: Iterable[str]) -> str:
    """The line a step prints when it leaves out the sessions ``keys``, which ``exclude`` lists (Setup's recording
    list)."""
    keys = list(keys)
    return f"Leaving out the {len(keys)} sessions unticked in Setup's recording list: {', '.join(keys)}."


def check_session_names(project: Project, sessions: Iterable[str] | None = None) -> list[str]:
    """A warning for each key in ``groups`` or ``exclude`` that is not a session, and each key in
    ``session_config.yaml`` with no recording at that path in the project.

    ``sessions`` are the keys of the project's sessions; None reads them from its
    bookkeeping file. Before any session is listed there is nothing to compare
    with, and no warning. A ``session_config.yaml`` entry for a recording not
    aggregated yet (not extracted, a SLURM job still queued) is extraction's, and
    not named. A ``session_config.yaml`` that cannot be read is not judged here;
    extraction reads it and names the problem.
    """
    if sessions is None:
        from moseq2_common.bookkeeping import load

        sessions = load(project).sessions
    sessions = set(sessions)
    if not sessions:
        return []  # nothing aggregated yet to compare the names with
    named = [(project.config_file, key) for key in [*read_groups(project), *read_exclude(project)]]
    if Path(project.session_config_file).is_file():
        try:
            entries = read_yaml(str(project.session_config_file))
        except Exception:  # noqa: BLE001 -- extraction reports an unreadable session_config.yaml
            entries = None
        if isinstance(entries, Mapping):
            named += [(project.session_config_file, str(key)) for key in entries
                      if not (Path(project.folder) / str(key)).exists()]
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


def settings_files(project: Project, *, session_config: bool = True) -> list[Path]:
    """The settings files a step in ``project`` reads, for its record's inputs: ``config.yaml``, then
    ``session_config.yaml`` unless ``session_config`` is False, each only when it is a file."""
    files = [project.config_file, project.session_config_file] if session_config else [project.config_file]
    return [path for path in files if Path(path).is_file()]


#: W60: a step's note when the step it runs on is out of date, or running, beside its button in the GUI and first in
#: its question (Claude's drafts, for John). ``why`` is that step's status line in its own words (``_reason``).
EARLIER_NOTE = "{earlier} is out of date: {why}."
EARLIER_RUNNING = "{earlier} is running now."
#: What going ahead means, after the note: the question the GUI asks with "Go ahead anyway" and "Cancel", and a
#: terminal asks with y and n (Claude's drafts, for John).
GO_AHEAD_MEANS = ("Going ahead uses its results as they are, and what {step} makes will be out of date once {earlier} "
                  "runs again.")
GO_AHEAD_MEANS_RUNNING = ("Going ahead uses its results from before, and what {step} makes will be out of date once "
                          "{earlier} finishes.")
#: The status line of a step told not to go ahead (Claude's draft, for John).
DID_NOT_RUN = "{step} didn't run. {note}"

#: How a step's status line starts when it is out of date, and when it waits for the step before it.
_OUT_OF_DATE = "Out of date: "
_WAITING = "Waiting for "


def _step_name(step: str) -> str:
    """A step (``train-pca``) as messages name it (Train PCA)."""
    return _STEP_NAMES.get(step, step)


def _reason(text: str) -> str:
    """A step's status line as the reason another step's note gives (``EARLIER_NOTE``). An out-of-date line is one
    sentence, "Out of date: {reason}.", whose reason is taken whole, so a recording's label or a path holding ". "
    stays in one piece. A waiting line, "Waiting for Train PCA, which is out of date. Run it first.", gives its first
    sentence, which names only steps, as "it waits for Train PCA, which is out of date"."""
    if text.startswith(_OUT_OF_DATE):
        return text[len(_OUT_OF_DATE):].removesuffix(".")
    if text.startswith(_WAITING):
        return "it waits for " + text[len(_WAITING):].split(". ")[0].removesuffix(".")
    return text.removesuffix(".")


@dataclass(frozen=True)
class OutOfDateEarlier:
    """The step ``step`` runs on, ``earlier``, when it is out of date or running, so ``step`` can go ahead anyway
    with what ``earlier`` made before (decision 9). Both are steps as ``step_lock`` names them (``fit-model``)."""

    step: str
    earlier: str
    #: Why ``earlier`` is out of date, as its status says it ("Train PCA ran again since they were computed"); empty
    #: while it runs.
    why: str = ""
    #: Whether ``earlier`` is running now, with its results from before in place.
    running: bool = False
    #: The steps to run, in order, to bring ``earlier`` up to date: ``earlier`` last, after any it waits for itself;
    #: none while it runs.
    run_first: tuple[str, ...] = ()

    @classmethod
    def of(cls, step: str, earlier: str, status: StepStatus,
           run_first: Sequence[str] | None = None) -> OutOfDateEarlier:
        """``step`` waiting for ``earlier``, whose status is ``status``: running, out of date, or waiting for an
        earlier step of its own. ``run_first`` as the field says; by default ``earlier`` after the steps its own
        status says it can go ahead on."""
        if status.state == "running":
            return cls(step, earlier, running=True)
        if run_first is None:
            first = status.earlier.run_first if status.state == "blocked" and status.earlier is not None else ()
            run_first = (*first, earlier)
        return cls(step, earlier, why=_reason(status.text), run_first=tuple(run_first))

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
            return EARLIER_RUNNING.format(earlier=self.earlier_name)
        return EARLIER_NOTE.format(earlier=self.earlier_name, why=self.why)

    @property
    def means(self) -> str:
        """What going ahead means: the question's second sentence."""
        means = GO_AHEAD_MEANS_RUNNING if self.running else GO_AHEAD_MEANS
        return means.format(step=self.step_name, earlier=self.earlier_name)

    @property
    def did_not_run(self) -> str:
        """The status line of the step told not to go ahead."""
        return DID_NOT_RUN.format(step=self.step_name, note=self.note)


@dataclass(frozen=True)
class StepStatus:
    """Whether a step's output is up to date with the project, and why not, as the step's ``status`` says it."""

    #: ``none`` (not run yet), ``current`` (up to date), ``stale`` (out of date), ``blocked`` (waiting for the
    #: step before it) or ``running`` (a run of the step going on, such as a fit).
    state: str
    #: What the GUI says about it.
    text: str
    #: While the step waits (``blocked``) for an earlier step that is out of date or running, rather than one that
    #: has never run: that step, so the step can go ahead anyway (``going_ahead``). None otherwise.
    earlier: OutOfDateEarlier | None = None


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


class ChoiceNeeded(DecisionNeeded):
    """``step`` needs one of ``choices`` (each label and what it names), numbered from 0 in their order.

    The answer is ``selection``: the number of the one to use.
    """

    keyword = "selection"

    def __init__(self, choices: Mapping[str, str], *, what: str, step: str):
        self.choices = dict(choices)
        self.what = what
        self.step = step
        numbered = ", ".join(f"{index} {label}" for index, label in enumerate(self.choices))
        super().__init__(
            f"{step} needs a choice of {what}: {numbered}. Call it again with selection= the number of the one "
            "to use.")


class EarlierOutOfDate(DecisionNeeded):
    """The step ``found.step`` runs on, ``found.earlier``, is out of date or running, and ``found.step`` goes ahead
    with what it made before only when told to (``going_ahead``).

    The answer is ``even_if_out_of_date``: True goes ahead, False does nothing.
    """

    keyword = "even_if_out_of_date"

    def __init__(self, found: OutOfDateEarlier):
        self.found = found
        super().__init__(
            f"{found.note} {found.step_name} goes ahead only when told to. Call it again with "
            f"even_if_out_of_date=True to go ahead with what {found.earlier_name} made before, or "
            "even_if_out_of_date=False to do nothing.")


#: W61: what a step says when the moseq2-app installed is older than the chain of steps it asks about (Claude's drafts,
#: for John): ``expected`` is this package's version, which every MoSeq2 package released with it shares.
OLD_APP = ("{step} checks the steps before it with moseq2-app {expected}, the version it was released with, and the "
           "moseq2-app installed here is {installed}.")
OLD_APP_FIX = ("update moseq2-app, which brings every MoSeq2 package to one version: "
               "`python -m pip install -U moseq2-app`.")


def _installed_app() -> str:
    """The moseq2-app installed, as ``OLD_APP`` names it: "version 1.5.1", or "an older version" when it doesn't say."""
    import importlib.metadata

    try:
        return f"version {importlib.metadata.version('moseq2-app')}"
    except importlib.metadata.PackageNotFoundError:
        pass
    import moseq2_app

    found = getattr(moseq2_app, "__version__", None)
    return f"version {found}" if found else "an older version"


def earlier_out_of_date(project: Project, step: str) -> OutOfDateEarlier | None:
    """The step ``step`` runs on in ``project``, when it is out of date or running (``OutOfDateEarlier``); None when
    it is up to date, when it has never run, when ``step`` runs on no earlier step, and where moseq2-app, whose chain
    across the packages this is (``moseq2_app.status.earlier_out_of_date``), is not installed. A moseq2-app without
    that chain (1.5.1 and earlier, beside newer MoSeq2 packages) stops the step before any work, naming the version
    installed and the one this package belongs with (``OLD_APP``)."""
    import importlib.util

    if importlib.util.find_spec("moseq2_app") is None:
        return None
    if importlib.util.find_spec("moseq2_app.status") is None:
        from moseq2_common import __version__

        raise ExpectedError(OLD_APP.format(step=_step_name(step), expected=__version__, installed=_installed_app()),
                            fix=OLD_APP_FIX)
    from moseq2_app.status import earlier_out_of_date as judged

    return judged(project, step)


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

#: Each step as messages name it.
_STEP_NAMES = {"extract": "Extract", "check-extractions": "Extraction diagnostics", "train-pca": "Train PCA",
               "scores-and-changepoints": "Scores and changepoints", "fit-model": "Fit model",
               "analyze": "Analysis"}

#: Where a run was started, as ``step_lock``'s ``where`` gives it, in a message's words.
_STARTED_WHERE = {"notebook": "in another notebook", "command line": "on the command line",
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


def _holder_gone(holder: Mapping | None) -> bool:
    """Whether the process a lock file names has ended: only known for a process on this computer."""
    if holder is None:
        return True
    if holder.get("host") != socket.gethostname():
        return False
    try:
        pid = int(holder.get("pid"))
    except (TypeError, ValueError):
        return False
    return not process_running(pid)


@contextlib.contextmanager
def step_lock(project: Project, step: str, *, where: str | None = None) -> Iterator[None]:
    """Hold ``step``'s lock in ``project`` for the block: ``<project>/.moseq2/<step>.running``.

    The file is created only when it does not exist, and names this process, its host, when it started and
    ``where`` (``notebook``, ``command line``, ``script``, or ``cluster`` for a cluster job; by default the front
    end the run was started from), and for a cluster job its SLURM job (``job``, from ``SLURM_JOB_ID``). When the
    block ends it is removed if it still names this run: a lock taken over meanwhile, by a newer run that found this
    one ended, is that run's. A lock held by a process still running, or on another computer, raises
    ``StepRunning`` saying who holds it (W8), and for a holder on another computer, which may have ended there
    without removing it, which file to delete then; one left by a process on this computer that has ended is taken
    over.
    """
    folder = Path(project.folder) / LOCK_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{step}.running"
    mine = {"pid": os.getpid(), "host": socket.gethostname(),
            "started": datetime.now().astimezone().isoformat(timespec="seconds"), "where": where or started_from()}
    if mine["where"] == "cluster" and os.environ.get("SLURM_JOB_ID"):
        mine["job"] = os.environ["SLURM_JOB_ID"]
    for _ in range(3):
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            holder = _lock_holder(path)
            if holder == {}:
                continue  # removed meanwhile
            if _holder_gone(holder):
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
                continue
            name = _STEP_NAMES.get(step, step.capitalize())
            started = _STARTED_WHERE.get(holder.get("where"), holder.get("where"))
            fix = "wait for it to finish, or stop it where it was started."
            if holder.get("host") != socket.gethostname():
                fix += f" If that run is no longer going, delete {path} and start it again."
            raise StepRunning(
                f"{name} is already running in this project: it was started "
                f"{time_of_day(holder.get('started'), at=True)} {started} "
                f"(process {holder.get('pid')} on {holder.get('host')}).",
                fix=fix) from None
        with os.fdopen(handle, "w") as stream:
            json.dump(mine, stream)
        break
    else:
        raise StepRunning(f"{_STEP_NAMES.get(step, step)} could not take its lock, {path}.",
                          fix=f"delete {path} if no run of it is going, then start it again.")
    try:
        yield
    finally:
        if _lock_holder(path) == mine:
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
