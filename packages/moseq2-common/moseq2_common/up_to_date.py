"""Whether each step's output is up to date with the project: one rule, in one place.

An output is up to date when three things hold:

1. its inputs are still the ones it was made from: each input its record lists
   is matched by the run that wrote it (``moseq2_common.records.run_of``), or, for
   a file no step writes (a raw recording), by its size and content, never by
   file time;
2. the settings that change it still match its record: the step's own, as
   ``config.yaml`` sets them now,
   against those the record says it ran with, and the recordings it covers
   against Setup's include and exclude lists (and the groups, where they change
   it);
3. everything upstream of it is up to date, by the same rule.

A step's state (``Judged.state``) is ``none`` (not run yet), ``current`` (up to
date), ``stale`` (out of date, with its reasons), ``blocked`` (waiting: a step it
runs on has never run, or an input it needs is missing or unusable, so there is
nothing to run on) or ``running``. A step that runs on a step that is out of date
or running can go ahead anyway with what that step made before
(``Judged.earlier``, decision 9); what it makes then reads out of date, and why,
for as long as the steps before it are not brought up to date. Settings that
change only where or how fast a step runs, or what it writes beside its output,
are never compared: the ``computing`` blocks, the pieces the PCA steps split
their work into, and what happens to a ``.dat`` recording after it is
extracted.

Each reason (``Reason``) names its root cause once, with the recorded and the
current values for a setting, named as its page names it
(``moseq2_common.options.setting_named``), and the recordings for a changed set:
every one a reason could name as all of them, one or two in its sentence, and
more as the list the status line ends with, every one of them, one per line
(``named``, ``moseq2_common.errors``); a reason's settings changes and group
changes are named the same way. A setting two outputs of a step hold is said once. A
reason found upstream reaches every step after it as it was said there, so the
step that sees it from furthest away says the same words as the step it arose
in, and a cause two steps both find (a recording left out) is said once. A step
before that runs reaches them as running, or as waiting in the cluster's queue
while its job waits there (``Step.queued``).

The steps and how they chain are declared here (``STEPS``, ``DECLARED``, ``JOINED``), and
each package declares its own step (``Step``) in its project layer: what it runs
on, where its outputs and their records are, which settings change each, and
whether it is per recording (Extract) or per project. A step's run can write
outputs another package declares (``JOINED``): Fit model's run goes on to the
syllables' results moseq2-viz computes, which are judged as Fit model's own, so
the step is up to date only once they are. ``Walk`` judges a
project's steps, each once, from the first, reading each file once
(``moseq2_common.reading``): the bookkeeping file parsed once, each extraction
opened once, each raw recording fingerprinted once. ``judge``, ``step_status``
and ``earlier_out_of_date`` are what every reader asks: each step's status line
and GUI note, ``moseq2 show-status``, and each project layer before it starts. A
read that asks about several steps at once (``moseq2 show-status``, the pages
one save refreshes) shares one walk (``one_walk``). A step whose package is not
installed is left out of the chain, so a script that installs only one package
gets the same judgement as the notebook and the command line for the steps it
has.

A step can say a note beside its state (``Judged.notes``): a recording Setup
includes that the PCA wasn't trained on leaves Train PCA up to date, since
Scores and changepoints computes that recording's scores with the PCA as it is,
and Train PCA's status line says so. A note is the step's own and never reaches
the steps after it; each of them says for itself whether it covers the
recording.

An output with no record was not made by the project's steps; it is out of date,
and nothing more is read from it. Setup and Assign groups write
settings, not outputs: their settings are what the records are compared against.

Nothing here computes an output or writes to the project.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import importlib
import importlib.util
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path

from moseq2_common import reading
from moseq2_common.clock import time_of_day
from moseq2_common.errors import LIST_INDENT, in_sentence, listed_last, several_lists
from moseq2_common.project import OutOfDateEarlier, Project, StepStatus

__all__ = ["DECLARED", "JOINED", "STEPS", "Input", "Judged", "Output", "OutputState", "Reason", "Setting", "Step",
           "Waits", "Walk", "earlier_out_of_date", "input_entry", "judge", "named", "one_walk", "reasons_text",
           "running_line", "running_where", "shown_value", "step_status", "waiting_for_extractions", "walk_for"]

#: Every step of the pipeline, in the notebook's order, keyed as its GUI and its lock name it, with the name its
#: header gives it.
STEPS = {
    "setup": "Setup",
    "extract": "Extract",
    "check-extractions": "Extraction diagnostics",
    "train-pca": "Train PCA",
    "scores-and-changepoints": "Scores and changepoints",
    "fit-model": "Fit model",
    "syllable-explorer": "Syllable explorer",
    "assign-groups": "Assign groups",
    "analyze": "Analysis",
}

#: The module declaring each step whose output is judged (its ``DECLARED_STEPS``).
DECLARED = {
    "extract": "moseq2_extract.project",
    "check-extractions": "moseq2_app.diagnostics",
    "train-pca": "moseq2_pca.project",
    "scores-and-changepoints": "moseq2_pca.project",
    "fit-model": "moseq2_model.project",
    "syllable-explorer": "moseq2_viz.explorer",
    "analyze": "moseq2_viz.project",
}

#: Modules declaring outputs that another package writes in a step's run, judged as that step's own (their
#: ``DECLARED_STEPS``, each a ``Step`` of the same key whose outputs are added to the step's): the syllables'
#: results Fit model's run goes on to compute once the model is saved (``moseq2_viz.syllable_files``).
JOINED = {
    "fit-model": ("moseq2_viz.syllable_files",),
}

# ------------------------------------------------------------------------------- wording

#: A step's status line in each state the judgement gives it (Claude's drafts, for John).
NOT_RUN = "Not run yet."
OUT_OF_DATE = "Out of date: {reasons}."
WAITING_NONE = "Waiting for {earlier}, which hasn't been run yet. Run it first."
WAITING_RUNNING = "Waiting for {earlier}, which is running now. {step} can run once it finishes."
WAITING_QUEUED = "Waiting for {earlier}, whose job is waiting in the cluster's queue. {step} can run once it finishes."
#: A step that reads the extractions, while an included recording has none (W25's form, both ways on; Claude's
#: draft).
WAITING_EXTRACTIONS = ("Waiting for Extract: {n} {recordings} finished extracting. To go on without {them}, untick "
                       "{them} in Setup's recording list (or `moseq2 setup --exclude`).")
#: A step running from a lock it holds, as a reader elsewhere sees it (Claude's draft).
RUNNING = "Running: started {when}{where}."
_RUNNING_WHERE = {"notebook": " in a notebook", "command line": " on the command line",
                  "script": " in a Python script", "cluster": " on the cluster"}

#: The reasons, each said once at its root (Claude's drafts, for John). ``{since}`` is how the output says when it
#: was made ("the scores were computed").
MADE_AGAIN = "{again} since {since}{when}"
NO_RECORD = "nothing records how {noun} {was} made"
SETTINGS_CHANGED = "{whose} changed since {since}: {changes}"
LEFT_OUT = "{noun} {include} {keys}, which Setup now leaves out"
ADDED = "{noun} {dont} cover {keys}"
GROUPS_CHANGED = "groups changed since {since}: {changes}"
RUNNING_NOW = "{earlier} is running now"
QUEUED_NOW = "{earlier} is waiting in the cluster's queue"
#: Recordings named in a reason (``named``): every one there is, and more than two as the list the message ends
#: with; a reason's settings changes and group changes past two, the same (Claude's drafts).
ALL_RECORDINGS = "all {n} recordings"
RECORDINGS_BELOW = "the {n} recordings listed below"
CHANGES_BELOW = "the {n} changes listed below"


def waiting_for_extractions(keys: Sequence[str]) -> str:
    """``WAITING_EXTRACTIONS`` for the recordings ``keys``."""
    n = len(keys)
    return WAITING_EXTRACTIONS.format(n=n, recordings="recording hasn't" if n == 1 else "recordings haven't",
                                      them="it" if n == 1 else "them")


def named(names: Sequence[str], every: int | None = None) -> tuple[str, tuple[str, ...]]:
    """Recordings as a reason names them, and the list its message ends with: "all N recordings" when they are
    every one of the ``every`` a reason could name (two or more), with no list; ``a`` or ``a and b``; past two,
    "the N recordings listed below", with every one of them as the list (``moseq2_common.errors.in_sentence``)."""
    names = [str(name) for name in names]
    if every is not None and every > 1 and len(names) == every:
        return ALL_RECORDINGS.format(n=every), ()
    return in_sentence(names, below=RECORDINGS_BELOW), tuple(listed_last(names))


def reasons_text(reasons: Iterable) -> tuple[str, list[str]]:
    """Reasons (or notes, anything with ``text`` and ``lists``) as one message says them: their texts joined with
    "; ", and the lines the message ends with, every list they name (``moseq2_common.errors.several_lists``)."""
    texts, lines = several_lists([(reason.text, reason.lists) for reason in reasons])
    return "; ".join(texts), lines


def _ending(text: str, lines: Sequence[str]) -> str:
    """``text`` then ``lines``, each set off by ``LIST_INDENT``, as a status line ends with its lists."""
    return "\n".join([text, *(f"{LIST_INDENT}{line}" for line in lines)])


def shown_value(value) -> str:
    """A setting's value as a reason shows it: lists in brackets, nothing as ``none``."""
    if value is None:
        return "none"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(shown_value(item) for item in value) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _plain(value):
    """``value`` as a record holds it once read back: tuples as lists, paths as text."""
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
    except ImportError:  # pragma: no cover -- numpy is a dependency of every package
        pass
    return value


def _same(a, b) -> bool:
    """Whether a value set now and one a record holds are the same: lists item by item, numbers by value."""
    a, b = _plain(a), _plain(b)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, list) and len(a) == 1 and not isinstance(b, list):
        return _same(a[0], b)
    if isinstance(b, list) and len(b) == 1 and not isinstance(a, list):
        return _same(a, b[0])
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers) and not isinstance(a, bool) and not isinstance(b, bool):
        return float(a) == float(b)
    return a == b


# ------------------------------------------------------------------------------- what a step declares


@dataclass(frozen=True)
class Reason:
    """One reason an output is out of date, said once at its root (module docstring)."""

    #: ``made again``, ``gone``, ``no record``, ``settings``, ``left out``, ``added``, ``groups``, ``running``,
    #: ``unfinished`` (a run that stopped part way, or an output missing a file), or a step's own (``mode``).
    kind: str
    #: What it is about, so the same cause reached by two paths is said once.
    root: tuple
    #: The reason, as every step says it.
    text: str
    #: The step whose output it is about.
    step: str = ""
    #: The recording it is about, for a step judged per recording.
    recording: str | None = None
    #: What changed, for reasons said of several recordings at once (Extract's settings), else "".
    detail: str = ""
    #: The reason as a row says it of its own output ("its networks changed"), for a step per recording.
    short: str = ""
    #: The settings that changed, by name, for a row's tooltip.
    changed: tuple = ()
    #: The lists ``text`` names as "listed below", in the order it names them: every item of each
    #: (``moseq2_common.errors.several_lists``).
    lists: tuple = ()


@dataclass(frozen=True)
class Input:
    """A file an output was made from, as its record lists it."""

    path: Path
    #: The step that writes it (``train-pca``); "" for a file no step of the project writes.
    step: str
    #: How a reason says it was made again ("Train PCA was trained again"; "{keys} {was} extracted again" for a
    #: recording's).
    again: str
    #: How a reason says it is gone ("the PCA is gone").
    gone: str = ""
    #: The recording it belongs to, for a recording's extraction.
    key: str | None = None
    #: Compared only when the record lists it (the changepoints, which a fit reads only for its target).
    optional: bool = False


@dataclass(frozen=True)
class Setting:
    """A setting that changes an output: its name in the record's options, how a reason shows it (```pca.rank```),
    and its value now."""

    name: str
    shown: str
    value: object


#: An output's record not read yet.
_UNREAD = object()


@dataclass
class Output:
    """One output of a step and what it is compared against (module docstring)."""

    #: The output; its record is the one it carries (``read_record``), or ``record_file`` when given.
    path: Path
    #: How a reason names it ("the scores"), whether that is plural, and when it was made ("the scores were
    #: computed").
    noun: str
    since: str
    plural: bool = False
    #: Its recording (a step per recording) or part (Analysis); "" for a step's only output.
    name: str = ""
    #: The file holding its record, read as it is; None to read the record ``path`` carries.
    record_file: Path | None = None
    #: The record, when the declaration read it already.
    record: object = _UNREAD
    #: The files it is made of: one missing makes it unfinished.
    files: Sequence[Path] = ()
    inputs: Sequence[Input] = ()
    #: The settings that change it, or a function of the record's options giving them.
    settings: Sequence[Setting] | Callable[[Mapping], Sequence[Setting]] = ()
    #: Whose settings a reason names ("Scores and changepoints' settings").
    whose: str = ""
    #: The recordings it should cover now, by session key; None when that is not compared.
    recordings: Sequence[str] | None = None
    #: What a reason adds after the recordings it does not cover ("{it}" the recordings).
    added_note: str = ""
    #: A note said in place of that reason, leaving the output up to date ("{keys}" the recordings, "{its}" their
    #: possessive): its own, never reaching the steps after it. "" to say the recordings as a reason.
    added_as_note: str = ""
    #: Each recording's group now, by session key, when the groups change it; None when they don't.
    groups: Mapping[str, str] | None = None
    #: What a reason says when a file it is made of is missing or an input of the same step was made after it.
    unfinished: str = ""
    #: The step's own comparisons, given the record: their reasons, said before the others.
    check: Callable[[Mapping], Sequence[Reason]] | None = None
    #: Whether a run making it is going on (an extraction job in the cluster's queue).
    running: bool = False
    #: Whether the reasons stop at ``check``'s (an output made for another mode than Setup now says).
    only_check: bool = False


@dataclass(frozen=True)
class OutputState:
    """What the judgement found of one output: ``none``, ``current``, ``stale`` or ``running``, and why."""

    state: str
    reasons: tuple[Reason, ...] = ()
    record: Mapping | None = None
    #: What it notes without being out of date for it (``Output.added_as_note``).
    notes: tuple[Reason, ...] = ()


class Waits(Exception):
    """Raised by a declaration when its step has nothing to run on: an input missing or unusable. ``text`` is the
    status line. With ``stale``, the step can still run, and its status says ``text`` as out of date."""

    def __init__(self, text: str, *, stale: bool = False):
        super().__init__(text)
        self.text = text
        self.stale = stale


@dataclass(frozen=True)
class Step:
    """A step as its package declares it (module docstring)."""

    key: str
    #: The steps it runs on, or a function of the project giving them.
    runs_on: tuple[str, ...] | Callable[[Project], tuple[str, ...]]
    #: Its outputs and what each is compared against; may raise ``Waits``.
    outputs: Callable[[Project, Walk], Sequence[Output]]
    #: Whether it is judged per recording.
    per_recording: bool = False
    #: What runs now (a run going on, as the step shows it), or None; by default, a live holder of its lock.
    running: Callable[[Project], object] | None = None
    #: Whether what runs is a job still waiting in the cluster's queue; never, when None.
    queued: Callable[[object], bool] | None = None
    #: Why it has nothing to run on although the steps it runs on have run: its status line, else None.
    waits: Callable[[Project, Walk], str | None] | None = None
    #: The reasons of its outputs, together: by default each output's, each root once, and an output missing while
    #: others are there as unfinished.
    combine: Callable[[Walk, str, Mapping[str, OutputState], Sequence[Output]], list[Reason]] | None = None
    #: Its status line when up to date, and while it runs (None from ``running_text``: the judgement's own line).
    current: Callable[[Project, Judged], str] | None = None
    running_text: Callable[[object], str | None] | None = None
    #: Its status line in every state, in place of the judgement's (Extract's counts), or None for the judgement's.
    text: Callable[[Project, Judged], str | None] | None = None

    @property
    def title(self) -> str:
        return STEPS.get(self.key, self.key)


@dataclass(frozen=True)
class Judged:
    """What the judgement found of a step (module docstring)."""

    step: str
    #: ``none``, ``current``, ``stale``, ``blocked`` or ``running``.
    state: str
    #: Whether it has an output to be up to date or not, that the steps after it can run on.
    has_output: bool
    #: Its outputs' own reasons, and those with every step before it's, each root once.
    own: tuple[Reason, ...]
    reasons: tuple[Reason, ...]
    #: Each output's state, by name (a recording, a part).
    outputs: Mapping[str, OutputState]
    #: Why it waits; "" unless ``blocked``.
    waiting: str = ""
    #: What runs, as the declaration gives it.
    running: object = None
    #: Whether what runs is a job still waiting in the cluster's queue (``Step.queued``).
    queued: bool = False
    #: The step it runs on that is out of date or running, while it can go ahead anyway.
    earlier: OutOfDateEarlier | None = None
    #: Its status line, when it is the declaration's or ``Waits``' own.
    line: str = ""
    #: What its outputs note without being out of date for it, said after its status line, never by the steps
    #: after it (module docstring).
    notes: tuple[Reason, ...] = ()

    @property
    def title(self) -> str:
        return STEPS.get(self.step, self.step)


# ------------------------------------------------------------------------------- reading records


def input_entry(record: Mapping, project: Project, path: str | os.PathLike) -> Mapping | None:
    """The input of ``record`` that is ``path``: by its path relative to the project, else its absolute path."""
    absolute = os.path.abspath(path)
    try:
        relative = Path(os.path.relpath(absolute, Path(project.folder).resolve())).as_posix()
    except ValueError:  # another drive on Windows
        relative = None
    for item in record.get("inputs") or []:
        if not isinstance(item, Mapping):
            continue
        if (relative is not None and item.get("relative_path") == relative) or item.get("path") == absolute:
            return item
    return None


def _declaration(module: str, key: str) -> Step | None:
    """Step ``key`` as ``module`` declares it; None when its package is not installed or it declares none."""
    try:
        if importlib.util.find_spec(module.split(".")[0]) is None:
            return None
    except (ImportError, ValueError):
        return None
    found = importlib.import_module(module)
    return next((step for step in getattr(found, "DECLARED_STEPS", ()) if step.key == key), None)


def _declared(key: str) -> Step | None:
    """The declaration of step ``key``, with the outputs the modules ``JOINED`` names for it add to its own; None
    when its package is not installed or declares none."""
    module = DECLARED.get(key)
    if module is None:
        return None
    step = _declaration(module, key)
    if step is None:
        return None
    joined = [found for found in (_declaration(name, key) for name in JOINED.get(key, ())) if found is not None]
    if not joined:
        return step

    def outputs(project: Project, walk: Walk, own=step.outputs) -> list[Output]:
        found = list(own(project, walk))
        for more in joined:
            found.extend(more.outputs(project, walk))
        return found

    return replace(step, outputs=outputs)


def _ancestors(project: Project, key: str, seen=None) -> list[str]:
    seen = set() if seen is None else seen
    step = _declared(key)
    if step is None:
        return []
    runs_on = step.runs_on(project) if callable(step.runs_on) else step.runs_on
    for earlier in runs_on:
        if earlier not in seen:
            seen.add(earlier)
            _ancestors(project, earlier, seen)
    return [name for name in STEPS if name in seen]


def _reads(method):
    """``method`` of a ``Walk``, reading each file once (``Walk.reading``)."""
    @functools.wraps(method)
    def read(self, *args, **kwargs):
        with self.reading():
            return method(self, *args, **kwargs)

    return read


class Walk:
    """The judgement of a project's steps, each judged once (module docstring). ``label`` names each recording in
    the reasons (its session key when None)."""

    def __init__(self, project: Project, label: Callable[[str], str] | None = None):
        self.project = project
        self.label = label or (lambda key: key)
        self._judged: dict[str, Judged | None] = {}
        self._records: dict[str, object] = {}
        self._prints: dict[str, dict] = {}
        self._found: dict = {}

    # ---- reading, each file once
    def reading(self) -> contextlib.AbstractContextManager:
        """A block in which each file is read once, keeping what it read for the walk's next question
        (``moseq2_common.reading``): what the declarations read through it as well as the walk's own reads."""
        return reading.reading(self._found)

    @_reads
    def record(self, path: str | os.PathLike, record_file: str | os.PathLike | None = None):
        """The record ``path`` carries (or the YAML in ``record_file``); None when there is none that reads as one."""
        key = os.path.abspath(record_file or path)
        if key not in self._records:
            try:
                if record_file is not None:
                    from moseq2_common.reading import kept
                    from moseq2_common.yaml import read_record_yaml

                    found = copy.deepcopy(kept("record", record_file,
                                               lambda: read_record_yaml(Path(record_file).read_text())))
                else:
                    from moseq2_common.records import read_record

                    found = read_record(path)
            except Exception:  # noqa: BLE001 -- a record that can't be read records nothing
                found = None
            self._records[key] = found if isinstance(found, Mapping) else None
        return self._records[key]

    def run_of(self, path: str | os.PathLike) -> dict | None:
        """``moseq2_common.records.run_of``, reading each file once."""
        record = self.record(path)
        if record is None:
            return None
        return {"step": record.get("step"), "started": record.get("started"), "ended": record.get("ended")}

    @_reads
    def unchanged(self, entry: Mapping, path: str | os.PathLike) -> bool:
        """``moseq2_common.records.unchanged``, reading each file once and fingerprinting each once."""
        run = self.run_of(path)
        if run is not None or entry.get("run") is not None:
            return run == entry.get("run")
        recorded = entry.get("fingerprint")
        if not isinstance(recorded, Mapping):
            return False
        key = os.path.abspath(path)
        if key not in self._prints:
            from moseq2_common.records import fingerprint

            self._prints[key] = fingerprint(path)
        now = self._prints[key]
        return (now["size"], now["sha256"]) == (recorded.get("size"), recorded.get("sha256"))

    def forget(self) -> None:
        """Read every file again on the next question (a part just written may be the next one's input)."""
        self._judged.clear()
        self._records.clear()
        self._prints.clear()
        self._found.clear()
        reading.forget()

    # ---- one output
    @_reads
    def output(self, output: Output, step: str, said: dict | None = None) -> OutputState:
        """Whether ``output`` of ``step`` is up to date by its own record and settings (rule 1 and 2). ``said`` holds
        the settings reasons the step's outputs before it gave, by setting: a setting one of them named is given as
        that reason, so the step names each setting once."""
        if output.running:
            return OutputState("running")
        if not Path(output.record_file or output.path).exists():
            return OutputState("none")
        record = output.record if output.record is not _UNREAD else self.record(output.path, output.record_file)
        was = "were" if output.plural else "was"
        if not isinstance(record, Mapping) or not isinstance(record.get("options"), Mapping):
            return OutputState("stale", (Reason("no record", ("no record", step, output.name),
                                                NO_RECORD.format(noun=output.noun, was=was), step,
                                                output.name or None),))
        reasons = list(output.check(record) if output.check is not None else ())
        if output.only_check:
            return OutputState("stale" if reasons else "current", tuple(reasons), record)
        if any(not Path(path).exists() for path in output.files):
            reasons.append(Reason("unfinished", ("unfinished", step), output.unfinished, step, output.name or None))
        notes = []
        added = self._recordings(output, record, step, reasons, notes)
        self._inputs(output, record, step, added, reasons)
        self._settings(output, record, step, reasons, said)
        self._groups(output, record, step, reasons)
        return OutputState("stale" if reasons else "current", tuple(reasons), record, tuple(notes))

    def _recordings(self, output: Output, record: Mapping, step: str, reasons: list, notes: list) -> list[str]:
        if output.recordings is None:
            return []
        recorded = [str(key) for key in (record.get("notes") or {}).get("sessions") or []]
        now = list(output.recordings)
        gone = [key for key in recorded if key not in now]
        added = [key for key in now if key not in recorded]
        if gone:
            keys, listed = named([self.label(key) for key in gone])
            reasons.append(Reason("left out", ("left out", tuple(gone)), LEFT_OUT.format(
                noun=output.noun, include="include" if output.plural else "includes", keys=keys), step,
                lists=(listed,)))
        if added and output.added_as_note:
            keys, listed = named([self.label(key) for key in added], len(now))
            notes.append(Reason("added", ("added", tuple(added)), output.added_as_note.format(
                keys=keys, its="its" if len(added) == 1 else "their"), step, lists=(listed,)))
        elif added:
            keys, listed = named([self.label(key) for key in added], len(now))
            note = output.added_note.format(it="it" if len(added) == 1 else "them",
                                            its="its" if len(added) == 1 else "their")
            reasons.append(Reason("added", ("added", tuple(added)), ADDED.format(
                noun=output.noun, dont="don't" if output.plural else "doesn't", keys=keys) + note, step,
                lists=(listed,)))
        return added

    def _inputs(self, output: Output, record: Mapping, step: str, added: Sequence[str], reasons: list) -> None:
        again: dict[tuple, list] = {}
        for item in output.inputs:
            entry = input_entry(record, self.project, item.path)
            if entry is None:
                if item.optional or (item.key is not None and item.key in added):
                    continue
                changed, when = True, None
            elif not Path(item.path).exists():
                reasons.append(Reason("gone", ("gone", item.step, os.path.abspath(item.path)), item.gone, step))
                continue
            else:
                changed = not self.unchanged(entry, item.path)
                when = (self.run_of(item.path) or {}).get("ended") if changed else None
            if not changed:
                continue
            if item.step == step:
                reasons.append(Reason("unfinished", ("unfinished", step), output.unfinished, step))
                continue
            again.setdefault((item.step, item.again), []).append((item.key, when))
        for (earlier, text), found in again.items():
            keys = [key for key, _ in found if key is not None]
            every = len({item.key for item in output.inputs if item.step == earlier and item.key is not None})
            times = sorted(str(when) for _, when in found if when)
            when = f" ({time_of_day(times[-1])})" if times else ""
            names, listed = named([self.label(key) for key in keys], every)
            again_text = text.format(keys=names, was="was" if len(keys) == 1 else "were")
            reasons.append(Reason("made again", ("made again", earlier, text, tuple(keys)),
                                  MADE_AGAIN.format(again=again_text, since=output.since, when=when), step,
                                  lists=(listed,)))

    def _settings(self, output: Output, record: Mapping, step: str, reasons: list, said: dict | None) -> None:
        recorded = record.get("options") or {}
        settings = output.settings(recorded) if callable(output.settings) else output.settings
        changes = [setting for setting in settings
                   if setting.name in recorded and not _same(setting.value, recorded[setting.name])]
        if said is not None:
            reasons.extend(dict.fromkeys(said[setting.name] for setting in changes if setting.name in said))
            changes = [setting for setting in changes if setting.name not in said]
        if not changes:
            return
        items = [f"{setting.shown} {shown_value(_plain(recorded[setting.name]))} → "
                 f"{shown_value(_plain(setting.value))}" for setting in changes]
        text = in_sentence(items, below=CHANGES_BELOW)
        reason = Reason("settings", ("settings", step, tuple(setting.shown for setting in changes)),
                        SETTINGS_CHANGED.format(whose=output.whose, since=output.since, changes=text), step,
                        detail="\n".join(items), changed=tuple(setting.name for setting in changes),
                        lists=(tuple(listed_last(items)),))
        reasons.append(reason)
        if said is not None:
            said.update((setting.name, reason) for setting in changes)

    def _groups(self, output: Output, record: Mapping, step: str, reasons: list) -> None:
        if output.groups is None:
            return
        then = {str(key): str(value) for key, value in ((record.get("notes") or {}).get("groups") or {}).items()}
        moved = [key for key, group in output.groups.items() if key in then and then[key] != str(group)]
        if moved:
            changes = [f"{self.label(key)} {then[key]} → {output.groups[key]}" for key in moved]
            reasons.append(Reason("groups", ("groups", tuple(moved)), GROUPS_CHANGED.format(
                since=output.since, changes=in_sentence(changes, below=CHANGES_BELOW)), step,
                lists=(tuple(listed_last(changes)),)))

    # ---- one step
    @_reads
    def step(self, key: str) -> Judged | None:
        """The judgement of step ``key``; None when its package is not installed."""
        if key not in self._judged:
            self._judged[key] = None  # a step never runs on itself; a loop reads as not installed
            self._judged[key] = self._judge(key)
        return self._judged[key]

    def _judge(self, key: str) -> Judged | None:
        declared = _declared(key)
        if declared is None:
            return None
        project = self.project
        running = declared.running(project) if declared.running is not None else _lock_holder(project, key)
        queued = bool(running) and declared.queued is not None and bool(declared.queued(running))
        runs_on = declared.runs_on(project) if callable(declared.runs_on) else declared.runs_on
        earlier = [(name, self.step(name)) for name in runs_on]
        earlier = [(name, judged) for name, judged in earlier if judged is not None]
        waiting, line, stale_line = "", "", False
        for name, judged in earlier:
            if not judged.has_output:
                template = (WAITING_NONE if judged.state != "running" else WAITING_QUEUED if judged.queued
                            else WAITING_RUNNING)
                waiting = template.format(earlier=judged.title, step=declared.title)
                break
        try:
            outputs = list(declared.outputs(project, self))
        except Waits as waits:
            outputs = []
            if waits.stale:
                line, stale_line = waits.text, True
            elif not waiting:
                waiting = waits.text
        said = None if declared.per_recording else {}  # a recording's settings are its own
        states = {output.name: self.output(output, key, said) for output in outputs}
        if not waiting and not stale_line and declared.waits is not None:
            waiting = declared.waits(project, self) or ""
        has_output = any(state.state in ("current", "stale")
                         or (state.state == "running" and Path(output.path).exists())
                         for output, state in zip(outputs, states.values()))
        combine = declared.combine or _combine
        own = _once(combine(self, key, states, outputs))
        if stale_line:
            own = _once([*own, Reason("unreadable", ("unreadable", key), line, key)])
        inherited = []
        for name, judged in reversed(earlier):
            if not judged.has_output:
                continue
            if judged.state == "running":
                inherited.append(Reason("running", ("running", name), (QUEUED_NOW if judged.queued else RUNNING_NOW)
                                        .format(earlier=judged.title), name))
            inherited.extend(judged.reasons)
        reasons = _once([*own, *inherited])
        if running:
            state = "running"
        elif waiting:
            state = "blocked"
        elif stale_line:
            state = "stale"
        elif not has_output:
            state = "none"
        else:
            state = "stale" if reasons else "current"
        found = None
        if state in ("none", "stale"):
            found = self._earlier(key, earlier)
        notes = _once(note for output in states.values() for note in output.notes)
        return Judged(step=key, state=state, has_output=has_output, own=own, reasons=reasons, outputs=states,
                      waiting=waiting, running=running, queued=queued, earlier=found, line=line, notes=notes)

    def _earlier(self, key: str, earlier: Sequence[tuple[str, Judged]]) -> OutOfDateEarlier | None:
        """The step ``key`` runs on that is out of date or running, the latest in the pipeline, with every reason
        of those it runs on, and the steps to run first: those after the latest step before it that is running,
        which is waited for; None when every one is up to date."""
        behind = [(name, judged) for name, judged in earlier
                  if judged.has_output and (judged.state == "running" or judged.reasons)]
        if not behind:
            return None
        name, nearest = max(behind, key=lambda item: list(STEPS).index(item[0]))
        if nearest.state == "running":
            return OutOfDateEarlier(key, name, running=True, queued=nearest.queued)
        why = _once([reason for _, judged in reversed(behind) for reason in judged.reasons])
        ancestors = [step for step in _ancestors(self.project, key) if self.step(step) is not None]
        running = [step for step in ancestors if self.step(step).state == "running"]
        after = ancestors[ancestors.index(running[-1]) + 1:] if running else ancestors
        first = [step for step in after if self.step(step).state not in ("current", "running")]
        text, lines = reasons_text(why)
        return OutOfDateEarlier(key, name, why=text, run_first=tuple(first),
                                waiting_for=running[-1] if running else "", items=tuple(lines))

    # ---- what a reader asks
    @_reads
    def status(self, key: str) -> StepStatus:
        """Step ``key``'s ``StepStatus``: its state, its status line and, while it can go ahead anyway, the step
        before it that is out of date or running."""
        judged = self.step(key)
        if judged is None:
            raise ValueError(f"The step {key!r} is not installed here.")
        declared = _declared(key)
        text = declared.text(self.project, judged) if declared.text is not None else None
        if text is None:
            text = self.line(judged, declared)
        return StepStatus(judged.state, text, judged.earlier, judged.has_output)

    def line(self, judged: Judged, declared: Step | None = None) -> str:
        """The judgement's status line for ``judged`` (module docstring)."""
        declared = declared or _declared(judged.step)
        if judged.state == "running":
            text = declared.running_text(judged.running) if declared.running_text is not None else None
            if text is not None:
                return text
            return running_line(judged.running if isinstance(judged.running, Mapping) else {})
        if judged.state == "blocked":
            return judged.waiting
        if judged.line:
            return judged.line
        if judged.state == "none":
            return NOT_RUN
        reasons = judged.reasons if judged.state == "stale" else ()
        texts, lines = several_lists([(reason.text, reason.lists) for reason in (*reasons, *judged.notes)])
        if judged.state == "stale":
            line = OUT_OF_DATE.format(reasons="; ".join(texts[:len(reasons)]))
        else:
            line = declared.current(self.project, judged) if declared.current is not None else "Up to date."
        return _ending(" ".join([line, *texts[len(reasons):]]), lines)


def running_where(holder: Mapping) -> str:
    """Where the run whose lock ``holder`` holds (``moseq2_common.project.lock_holder``) was started, as a status
    line says it after the time: " on the command line"; empty when the lock doesn't say. A cluster job adds its
    job (" on the cluster as job 1234"), a run on another computer that computer (" in a notebook on node-7", " on
    the command line of node-7")."""
    import socket

    where = _RUNNING_WHERE.get(holder.get("where"), "")
    if holder.get("job"):
        return f"{where or ' on the cluster'} as job {holder['job']}"
    if holder.get("host") and holder.get("host") != socket.gethostname():
        if holder.get("where") == "command line":
            return f" on the command line of {holder['host']}"
        return f"{where} on {holder['host']}"
    return where


def running_line(holder: Mapping) -> str:
    """The status line of a step whose lock ``holder`` holds (``moseq2_common.project.lock_holder``): since when it
    runs, and where it was started."""
    return RUNNING.format(when=time_of_day(holder.get("started")) or "earlier", where=running_where(holder))


def _once(reasons: Iterable[Reason]) -> tuple[Reason, ...]:
    """``reasons`` with each root once, the first said kept, and no sentence said twice (with the same lists)."""
    roots, texts, out = set(), set(), []
    for reason in reasons:
        if reason.root not in roots and (reason.text, reason.lists) not in texts:
            roots.add(reason.root)
            texts.add((reason.text, reason.lists))
            out.append(reason)
    return tuple(out)


def _combine(walk: Walk, key: str, states: Mapping[str, OutputState], outputs: Sequence[Output]) -> list[Reason]:
    """A step's own reasons from its outputs': each root once, and an output not made while another was there said
    as unfinished."""
    reasons = [reason for state in states.values() for reason in state.reasons]
    made = [state.state != "none" for state in states.values()]
    if any(made) and not all(made):
        missing = next(output for output, state in zip(outputs, states.values()) if state.state == "none")
        reasons.append(Reason("unfinished", ("unfinished", key), missing.unfinished, key))
    return reasons


def _lock_holder(project: Project, step: str):
    """Who holds ``step``'s lock in ``project`` while a run holds it; None when none does."""
    from moseq2_common.project import lock_holder

    return lock_holder(project, step)


# ------------------------------------------------------------------------------- what a reader asks


#: The walk the reads going on in this thread share (``one_walk``); None outside one.
_SHARED: ContextVar[Walk | None] = ContextVar("moseq2_one_walk", default=None)


def _same_project(project: Project, other: Project) -> bool:
    return os.path.realpath(project.folder) == os.path.realpath(other.folder)


@contextlib.contextmanager
def one_walk(project: Project) -> Iterator[Walk]:
    """A block in which every judgement of ``project`` (``judge``, ``step_status``, ``earlier_out_of_date``, and
    the declarations' own reads through ``walk_for``) shares one walk, naming each recording by its folder
    (``moseq2_common.bookkeeping.folder_labels``): each step judged once and each file read once, for a read that
    asks about several steps (``moseq2 show-status``, the pages one save refreshes). Nothing inside it may write
    to the project. Inside another block on the same project, that one's walk."""
    shared = _SHARED.get()
    if shared is not None and _same_project(shared.project, project):
        yield shared
        return
    from moseq2_common.bookkeeping import folder_labels

    walk = Walk(project, folder_labels(project))
    token = _SHARED.set(walk)
    try:
        with walk.reading():
            yield walk
    finally:
        _SHARED.reset(token)


def walk_for(project: Project, label: Callable[[str], str] | None = None) -> Walk:
    """The walk a reader of ``project`` asks: the one it shares inside ``one_walk`` (whose recordings are named by
    folder, whatever ``label``), else a new one naming each recording by ``label``."""
    shared = _SHARED.get()
    if shared is not None and _same_project(shared.project, project):
        return shared
    return Walk(project, label)


def judge(project: Project, step: str, *, label: Callable[[str], str] | None = None) -> Judged | None:
    """What the judgement finds of ``step`` in ``project`` (``Judged``); None when its package is not installed.
    ``label`` names each recording in the reasons (its session key when None)."""
    return walk_for(project, label).step(step)


def step_status(project: Project, step: str, *, label: Callable[[str], str] | None = None) -> StepStatus:
    """``step``'s ``StepStatus`` in ``project``, as its GUI shows it (``Walk.status``)."""
    return walk_for(project, label).status(step)


def earlier_out_of_date(project: Project, step: str, *,
                        label: Callable[[str], str] | None = None) -> OutOfDateEarlier | None:
    """The step ``step`` runs on, when it is out of date or running and ``step`` can go ahead on what it made
    before; None when every step it runs on is up to date, when it waits (nothing to run on: its own checks then
    say what is missing), and for a step not judged here."""
    judged = walk_for(project, label).step(step)
    return None if judged is None else judged.earlier

