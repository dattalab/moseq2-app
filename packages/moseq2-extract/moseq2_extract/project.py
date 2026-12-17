"""The extraction steps in a project: the project layer.

Each function here is one step run in a project (``moseq2_common.project.Project``).
It resolves what the project decides for the step and calls the file layer
(``moseq2_extract.steps``) with explicit paths, options and a record started
with the project, so the record names the project folder and describes each
input relative to it. The notebook's Extract step (``moseq2_app.notebook``) and
``moseq2 extract`` both call ``extract`` here with the same arguments, so the
two compute the same thing.

``extract(project)`` is the Extract step. Holding the step's lock
(``moseq2_common.project.step_lock``), it:

1. saves the settings it was given (``settings=``) where they belong: the
   ``extract`` section of ``config.yaml`` (``tethered`` at its top level) and
   the ``computing.extract`` block;
2. measures the startup probe of every included recording that has none yet
   (``measure_probes``), each cached in the project folder (``PROBES_FOLDER``),
   so the project's output crop (``project_crop``) is decided from all of them
   before any recording is extracted;
3. decides what the run will do (``plan``): every included recording is new,
   up to date, to be redone and why, or failing, its startup probe having failed;
4. lists every planned recording as a session in ``moseq2-project.yaml``
   before any extraction starts, so no separate step lists them afterwards;
5. extracts what the plan says on this computer, one recording at a time with
   ``threads`` and ``compress_threads`` set to the cores it may use, each with
   its cached probe and the project's crop, a failure recorded and the rest
   extracted; or, on a SLURM cluster, fetches the cable model first when the
   project is cabled (``moseq2_extract.depth.models.model_path``), so no job
   downloads it, then writes each recording's job settings file in its session
   folder and submits one job per recording
   (``moseq2_common.slurm.submit``), each asking for ``JOB_CPUS`` cores and
   running ``moseq2 run-job`` (``run_job``) through the Python that submitted
   it, and records the submission beside the recording's outputs
   (``SUBMITTED_FILE``: the job's id, when, the ``sbatch`` line run, the job's
   settings file and its log, ``JOB_LOG``). It returns once the jobs are
   submitted.

On a cluster, each job reports through a ``ProgressFileReporter`` into its
recording's ``PROGRESS_FILE``. ``cluster_runs`` reads the submission records,
the progress files and one ``squeue`` (then one ``sacct``) into where each
recording's job stands, how far it has got (which of the extraction's two
passes it is in, the frames that pass has done, and when it began and its
latest frames were done), and why one failed; a recording whose
job is queued or running is ``in progress`` in the plan, so a rerun neither
submits it again nor redoes it. ``stop`` cancels the jobs, and ``follow``
reports each job's changes until every one has ended. Nothing depends on the
process that submitted the jobs staying alive: a notebook opened later, or
``moseq2 extract`` run again, reads the same records.

**The startup probe** (``moseq2_extract.depth.probe``) measures a recording's
animal: its size, the segmenter's scale, whether it is a pup, and whether a
cable shows. It runs once per recording and is cached under ``PROBES_FOLDER``
in a file named by the recording's fingerprint (``probe_file``), so a moved or
renamed recording keeps its probe and a changed one is measured again. The file
records the SHA-256 of the segmenter that measured it, so a probe from another
segmenter (a release that ships a retrained one) is measured again too. Setup
and Extract read the cache (``cached_probe``). A probe that fails on the
recording itself is kept beside the probes with its error (``probe_failure``),
so the recording is not measured again until it, the file beside it, the
segmenter or this package changes: Setup lists it with what to do, Extract's
plan shows it as failing with that error, and a run of Extract and the
Extraction preview stop at it with the same error.

**The project's output crop** (``project_crop``) is the largest pixel size any
included recording's probe asks for, at the probe's crop size: every session of
a project is cut at one scale, so its frames are comparable in PCA. A change to
it makes every extracted recording read out of date.

**The cable suggestion** (``suggest_cable``, ``cable_suggestion``) is what
Setup's Animals setting defaults to and the message under it: from every
included recording's probe, whether the animals wear a cable, how sure that is,
and whether the project's ``tethered`` agrees.

``extract_recording`` extracts one recording in the project, as a job does.

``set_up(folder)`` is the Setup step, which ``moseq2 setup`` and the notebook's
Setup step call: it writes the folder's ``config.yaml`` when there is none,
making the folder a project, and saves the project's own settings (``tethered``
and the recordings left out). A new project given no ``tethered`` takes the
cable suggestion's. ``recordings_info`` lists every recording with the
camera it shows and its length, as Setup shows them.

``generate_config`` takes the project's config file rather than a ``Project``,
since writing it is what makes a folder a project and it may have any name. It
stops on a MoSeq2 1.5.0 project (``moseq2_common.project.check_not_old``) before
writing anything.

The file layer is reached through its module (``steps.extract``), never by a
name imported from it. What each step does is reported through
``moseq2_common.report``.
"""

from __future__ import annotations

import math
import os
import shlex
import socket
import statistics
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import datetime
from os.path import abspath, dirname
from pathlib import Path
from uuid import uuid4

import h5py

from moseq2_common.bookkeeping import Session, load, relative_path, resolve_path, session_labels, update
from moseq2_common.clock import time_of_day
from moseq2_common.computing import available_cores, gigabytes, hours
from moseq2_common.errors import INLINE_UP_TO, ExpectedError, StepStopped, in_sentence, listed_last, with_list
from moseq2_common.options import check_top_level, read_config, read_settings, save_settings, setting_fields, \
    setting_named, unknown_names
from moseq2_common.project import LOCK_FOLDER, Project, check_not_old, lock_holder, read_exclude, session_key, \
    settings_files, step_lock, where_started
from moseq2_common.reading import once
from moseq2_common.records import InputError, check_inputs, fingerprint, start_record
from moseq2_common.report import ProgressFileReporter, Reporter, checkpoint, current, read_progress, reporting, \
    working_on
from moseq2_common.slurm import JobState, SubmitError, cancel, job_command, job_settings_file, job_states, \
    sbatch_command, submit, terminate_as_interrupt
from moseq2_common.up_to_date import CHANGES_BELOW, Judged, Output, Reason, Setting, Step, Walk, named, walk_for
from moseq2_common.yaml import dump_block_yaml, read_yaml
from moseq2_extract import steps
from moseq2_extract.options import (
    EXTRACT_STAGE,
    DiagnosticsOptions,
    ExtractComputing,
    ExtractOptions,
    ProjectOptions,
    RecordingsOptions,
)
from moseq2_extract.recordings import find_recordings, project_keys, session_outputs
from moseq2_extract.steps import extraction_summary, failure_lines
from moseq2_extract.util import filter_warnings

__all__ = ["CABLE_CAUTIOUS", "CABLE_HIGH", "CABLE_THRESHOLD", "FAILING_COUNT", "JOB_CPUS", "JOB_LOG", "JOB_NAME",
           "PROBES_FOLDER", "PROBE_FAILED_NOTE", "PROBE_FAILED_TITLE", "PROGRESS_FILE", "STALLED_AFTER",
           "SUBMITTED_FILE", "WALL_TIME_FACTOR", "CableSuggestion", "Crop", "ExtractRun", "PlannedRecording",
           "ProbeFailedError", "RecordingInfo", "RecordingRun", "cable_suggestion", "cached_probe", "cluster_runs",
           "extract", "extract_recording", "follow", "generate_config", "included_recordings", "job_hours",
           "measure_probes", "pass_label", "plan", "probe_failure", "probe_failures", "probe_file", "project_crop",
           "recording_keys", "recording_probe", "recordings_info", "run_job", "set_up", "stop", "suggest_cable"]

#: The CPU cores each extraction job on a cluster asks for; its reading and compressing threads follow.
JOB_CPUS = 4

#: A recording's submission record, in its session folder: its job's id, when and how it was submitted.
SUBMITTED_FILE = "extract-submitted.yaml"

#: A recording's progress file, in its session folder, which its cluster job rewrites as it goes.
PROGRESS_FILE = "extract-progress.json"

#: SLURM's log of a recording's job (the job's output), in its session folder.
JOB_LOG = "extract-job.log"

#: The name extraction jobs have in the cluster's queue.
JOB_NAME = "moseq2-extract"

#: Seconds after which the progress file of a job no longer in the queue, not rewritten since, counts as stopped.
STALLED_AFTER = 600

#: How many times its recording's length a cluster job asks for with ``wall_time: auto``, by ``tethered``: the
#: slowest time per frame measured on ``JOB_CPUS`` cores, end to end on a 30 frames a second recording (93 ms a
#: frame without a cable, 2.8 times real time; 305 ms with one, 9.1 times), with room to spare.
WALL_TIME_FACTOR = {False: 5, True: 15}


# ------------------------------------------------------------------------------- the startup probe


#: Where a project keeps each recording's startup probe, below its folder.
PROBES_FOLDER = Path(LOCK_FOLDER) / "probes"

#: What a step says while it measures a recording's animal, the first time the recording is seen (Claude's draft).
PROBE_LINE = "{key}: measuring the animal (first time only)…"


def probe_file(project: Project, recording: str | os.PathLike) -> Path:
    """Where ``project`` keeps the startup probe of ``recording``: a file named by the recording's fingerprint
    (``moseq2_common.records.fingerprint``: its size and the SHA-256 of its first and last 1 MB)."""
    print_ = fingerprint(recording)
    return Path(project.folder) / PROBES_FOLDER / f"{print_['sha256'][:24]}-{print_['size']}.yaml"


def cached_probe(project: Project, recording: str | os.PathLike):
    """The startup probe ``project`` cached for ``recording``; None when there is none, the recording is gone, or
    the cached file cannot be read or was measured by another segmenter than the one installed
    (``moseq2_extract.depth.probe.read_probe``); it is then measured again."""
    from moseq2_extract.depth.probe import ProbeFileError, read_probe

    try:
        path = probe_file(project, recording)
    except OSError:
        return None
    if not path.is_file():
        return None
    try:
        return read_probe(path)
    except ProbeFileError:
        return None


#: One lock per probe file, so two GUIs measuring the same recording at once (Setup and the Extraction preview)
#: measure it once: the second waits, then reads the first's cache.
_PROBE_LOCKS: dict[str, threading.Lock] = {}
_PROBE_LOCKS_GUARD = threading.Lock()


def recording_probe(project: Project, recording: str | os.PathLike, *, threads: int = 2):
    """The startup probe of ``recording``: the one ``project`` cached, else measured now and cached
    (``moseq2_extract.depth.run.measure_probe``), written through a temporary name of its own renamed into place.
    One thread at a time measures a recording; another asking meanwhile waits and reads the cache.

    Before it is measured, a recording that is empty or cannot be read stops with Extract's input check
    (``moseq2_common.records.check_inputs``), which says so in those words. A probe that fails on the recording
    itself (``moseq2_common.records.InputError``: that check, wrong depth units, a camera whose lens is unknown, an
    animal found in too few frames, a file that cannot be opened as a video) is kept beside the probes with its
    error (``probe_failure``), and asking again raises that error, ``ProbeFailedError``, without measuring the
    recording again."""
    from moseq2_extract.depth.probe import write_probe
    from moseq2_extract.depth.run import measure_probe

    probe = cached_probe(project, recording)
    if probe is not None:
        return probe
    failed = probe_failure(project, recording)
    if failed is not None:
        raise failed
    path = probe_file(project, recording)
    with _PROBE_LOCKS_GUARD:
        lock = _PROBE_LOCKS.setdefault(str(path), threading.Lock())
    with lock:
        probe = cached_probe(project, recording)
        if probe is not None:
            return probe
        failed = probe_failure(project, recording)
        if failed is not None:
            raise failed
        try:
            check_inputs("Extract", {recording: steps.RECORDING_ADVICE})
            probe = measure_probe(recording, threads=threads)
        except InputError as error:
            _write_failure(project, recording, error)
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.name}.{uuid4().hex}.partial")
        write_probe(probe, partial)
        os.replace(partial, path)
        _failure_file(project, recording).unlink(missing_ok=True)
        return probe


#: What Setup says of a recording whose startup probe failed, before the error's message, and after it (Claude's
#: drafts, for John).
PROBE_FAILED_TITLE = "{key}: measuring the animal failed"
PROBE_FAILED_NOTE = "Extract stops at this recording, and the Animals suggestion leaves it out."


class ProbeFailedError(InputError):
    """A recording's startup probe that failed on the recording before, raised again as it was then
    (``probe_failure``)."""


#: The file beside a recording that reading it may need (a ``.dat``'s frame size), so a change to it is a change to
#: what the startup probe reads.
_READ_BESIDE = "metadata.json"


def _failure_file(project: Project, recording: str | os.PathLike) -> Path:
    """Where ``project`` keeps the error a probe of ``recording`` failed with: beside its probe file
    (``probe_file``), named the same with ``.failed.yaml``."""
    path = probe_file(project, recording)
    return path.with_name(f"{path.stem}.failed.yaml")


def _failure_inputs(recording: str | os.PathLike) -> dict:
    """What a probe's failure is kept against, besides the recording's own fingerprint: the version of this
    package, the segmenter the probe runs, and the fingerprint of the file beside the recording that reading it
    may need (``_READ_BESIDE``, None without one)."""
    from moseq2_extract import __version__
    from moseq2_extract.depth.models import MODELS

    beside = Path(recording).parent / _READ_BESIDE
    return {"version": __version__, "segmenter": MODELS["segmenter"].sha256,
            "beside": fingerprint(beside)["sha256"] if beside.is_file() else None}


def _write_failure(project: Project, recording: str | os.PathLike, error: ExpectedError) -> None:
    path = _failure_file(project, recording)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    partial.write_text(dump_block_yaml({
        "message": error.message, "fix": error.fix or "", "command_line_fix": error.command_line_fix or "",
        "help_page": error.help_page or "", "title": error.title or "", "items": list(error.items),
        "error": type(error).__name__, "recording": str(recording), **_failure_inputs(recording)}))
    os.replace(partial, path)


def probe_failure(project: Project, recording: str | os.PathLike) -> ProbeFailedError | None:
    """The error the startup probe of ``recording`` failed with when ``project`` last measured it
    (``recording_probe``), as a ``ProbeFailedError`` saying the same; None when it has not failed, or failed on
    another version of this package, another segmenter or another file beside the recording (``_failure_inputs``),
    which is measured again. The recording's own changes give it another fingerprint, and so no failure.

    The failure is kept by the recording's fingerprint, so a copy of the same file elsewhere (two empty files, say)
    finds it too, and the error then names the copy where it named the file it was measured on."""
    try:
        path = _failure_file(project, recording)
    except OSError:
        return None
    if not path.is_file():
        return None
    try:
        kept = read_yaml(str(path))
    except Exception:  # noqa: BLE001 -- a damaged file is no failure; the recording is measured again
        return None
    if not isinstance(kept, Mapping) or not kept.get("message"):
        return None
    if any(kept.get(name) != value for name, value in _failure_inputs(recording).items()):
        return None
    measured = str(kept.get("recording") or "")

    def here(text):
        text = str(text or "")
        return text.replace(measured, str(recording)) if measured else text

    return ProbeFailedError(here(kept["message"]), fix=here(kept.get("fix")) or None,
                            command_line_fix=here(kept.get("command_line_fix")) or None,
                            help_page=kept.get("help_page") or None, title=here(kept.get("title")) or None,
                            items=[here(item) for item in kept.get("items") or ()], table=True)


def probe_failures(project: Project, *, recordings: Sequence[tuple[str, Path]] | None = None) -> dict:
    """The error each of ``recordings`` (session key, path; every included recording when None) failed its
    startup probe with (``probe_failure``), by key, for those whose file is there and whose probe failed."""
    out = {}
    for key, recording in (included_recordings(project) if recordings is None else recordings):
        if Path(recording).is_file() and cached_probe(project, recording) is None:
            failed = probe_failure(project, recording)
            if failed is not None:
                out[key] = failed
    return out


def measure_probes(project: Project, *, recordings: Sequence[tuple[str, Path]] | None = None,
                   reporter: Reporter | None = None, threads: int | None = None) -> dict:
    """The startup probe of each of ``recordings`` (session key, path; every included recording when None), by
    key: cached ones read, the rest measured and cached, each with a status line. A recording whose probe cannot
    be measured is left out: one whose file is missing, and one whose probe failed, which is measured only the
    first time (``recording_probe``; ``probe_failures`` says why each failed)."""
    with reporting(reporter) as reporter:
        threads = threads or min(JOB_CPUS, available_cores())
        out = {}
        for key, recording in (included_recordings(project) if recordings is None else recordings):
            if not Path(recording).is_file():
                continue
            probe = cached_probe(project, recording)
            if probe is None:
                if probe_failure(project, recording) is not None:
                    continue
                reporter.status(PROBE_LINE.format(key=key))
                try:
                    probe = recording_probe(project, recording, threads=threads)
                except StepStopped:
                    raise
                except Exception:  # noqa: BLE001 -- probe_failures and extracting the recording say what is wrong
                    continue
            out[key] = probe
            checkpoint()
        return out


@dataclass(frozen=True)
class Crop:
    """The output crop a project's frames are cut at: ``crop_size_px`` pixels square at ``pixel_size_mm`` mm a
    pixel."""

    pixel_size_mm: float
    crop_size_px: int


def project_crop(project: Project, probes: Mapping | None = None) -> Crop | None:
    """``project``'s output crop: the largest pixel size the probes of its included recordings ask for, at their
    crop size. ``probes`` (by key) are those probes when given, else the ones cached. An included recording whose
    file is gone (moved to other storage, its extraction kept) asks for what its probe asked for when it was
    extracted (``_kept_crops``), so moving recordings away changes the crop of none of the others. None when no
    included recording has a probe."""
    included = included_recordings(project)
    if probes is None:
        probes = {key: probe for key, recording in included
                  if Path(recording).is_file() and (probe := cached_probe(project, recording)) is not None}
    else:
        keys = {key for key, _ in included}
        probes = {key: probe for key, probe in probes.items() if key in keys}
    crops = [Crop(float(probe.pixel_size_mm), int(probe.crop_size_px)) for probe in probes.values()]
    crops += _kept_crops(project, [(key, recording) for key, recording in included if key not in probes])
    if not crops:
        return None
    return Crop(pixel_size_mm=max(crop.pixel_size_mm for crop in crops),
                crop_size_px=max(crop.crop_size_px for crop in crops))


def _kept_crops(project: Project, recordings: Sequence[tuple[str, Path]]) -> list[Crop]:
    """The crop the startup probe of each of ``recordings`` (session key, path) whose file is gone asked for, as
    its extraction's record holds the probe (its options' ``probe``); none for one whose extraction carries no
    readable record."""
    from moseq2_common.records import read_record

    out = []
    for key, recording in recordings:
        if Path(recording).exists():
            continue
        try:
            probe = (read_record(session_outputs(project, key).h5).get("options") or {}).get("probe")
            out.append(Crop(float(probe["pixel_size_mm"]), int(probe["crop_size_px"])))
        except Exception:  # noqa: BLE001 -- no record, or one without a probe: nothing to keep
            continue
    return out


# ------------------------------------------------------------------------------- the cable suggestion


#: A recording's cable score from which the probe flags a cable, and from which the flag is sure.
CABLE_THRESHOLD = 0.25
CABLE_HIGH = 0.50

#: What Setup says under Animals, by what the probes found (Claude's drafts, for John). ``{rats_show}`` says which
#: recordings show rats (``_rats_show``), ``{they_are}`` refers to the recordings, ``{flagged_of}`` names those
#: with a cable showing ("2 of the 5 recordings", or "the recording" in a project of one) and ``{any_of}`` all of
#: them ("any of the 5 recordings", or "the recording").
CABLE_MESSAGES = {
    "not applicable": "{rats_show}, and the cable repair is for mice, so {they_are} extracted without it.",
    "mixed species": "{rats_show} and the rest mice. The cable repair is for mice only, so the project is extracted "
                     "without it. A project holding rats and mice is cut at the rats' scale, which shows the mice "
                     "in less than half the detail. To keep the mice's detail, extract the rats in a separate "
                     "project.",
    "high": "A cable or implant shows in {flagged_of}.",
    "moderate cable": "A cable or implant shows in {flagged_of}.",
    "mixed": "A cable or implant shows in only {flagged_of}. If some animals wear one and some don't, extract them "
             "in separate projects.",
    "none": "No cable or implant shows in {any_of}. A thin dark cable can go unseen; pick Cable or implant if your "
            "animals wear one.",
}
#: The messages ``moseq2 setup`` says in its own words, where Setup's name the page's choices (Claude's drafts,
#: for John); the rest it says as Setup does.
CABLE_MESSAGES_COMMAND_LINE = {
    "none": "No cable or implant shows in {any_of}. A thin dark cable can go unseen; if your animals wear one, run "
            "`moseq2 setup --cable`.",
}
#: The line after it when the project's setting disagrees with the suggestion, in Setup's words and in
#: ``moseq2 setup``'s (Claude's drafts, for John). ``{flag}`` is ``--cable`` or ``--no-cable``.
CABLE_DISAGREES = "Animals is set to {setting}, so the recordings are extracted as that says."
CABLE_DISAGREES_COMMAND_LINE = "The project is set to {flag}, so the recordings are extracted as that says."
#: What Setup says in place of the message when Animals is Cable or implant and recordings show rats, which the
#: cabled track refuses (``moseq2_extract.depth.cable.refiner.require_mouse_scale``), and what ``moseq2 setup``
#: says (Claude's drafts, for John). ``{who}`` says which recordings (``_rats_show``), ``{them}`` refers to them.
CABLE_REFUSED = ("{who}, and the cable repair was trained on mice and can't be used on a rat's recording, so with "
                 "Animals set to Cable or implant, extracting {them} stops with an error. Set Animals to No cable to "
                 "extract {them} without the cable repair.")
CABLE_REFUSED_COMMAND_LINE = ("{who}, and the cable repair was trained on mice and can't be used on a rat's "
                              "recording, so with the project set to --cable, extracting {them} stops with an "
                              "error. Run `moseq2 setup --no-cable` to extract {them} without the cable repair.")

#: The suggestions whose message is a caution whichever Animals is set to: some recordings show a cable and most
#: don't, or the project holds rats and mice.
CABLE_CAUTIOUS = ("mixed", "mixed species")


def _rats_show(rats: int, n: int) -> str:
    """Which of ``n`` recordings show rats, ``rats`` of them, as the start of a sentence: "The recording shows a
    rat", "The recordings show rats", "1 of the 3 recordings shows a rat", "2 of the 3 recordings show rats"."""
    if rats == n:
        return "The recording shows a rat" if n == 1 else "The recordings show rats"
    return f"{rats} of the {n} recordings {'shows a rat' if rats == 1 else 'show rats'}"


@dataclass(frozen=True)
class CableSuggestion:
    """What the probes say about cables in a project (``suggest_cable``)."""

    #: The suggested ``tethered``.
    tethered: bool
    #: ``high``, ``moderate``, ``mixed``, ``mixed species`` or ``not applicable``.
    confidence: str
    #: The recordings judged, the rat-sized ones among them, and the mouse-sized ones with a cable showing and
    #: with one surely showing.
    n_recordings: int
    n_rats: int
    n_flagged: int
    n_high: int
    #: The median combined cable score of the mouse-sized recordings.
    score: float
    #: What Setup says under the setting (``CABLE_MESSAGES``), and what ``moseq2 setup`` says
    #: (``CABLE_MESSAGES_COMMAND_LINE``, else the same).
    message: str
    command_line_message: str

    def agrees(self, tethered: bool) -> bool:
        """Whether the project's ``tethered`` is the suggested one."""
        return bool(tethered) == self.tethered

    def refuses(self, tethered: bool) -> bool:
        """Whether extracting with ``tethered`` stops at some of the recordings: the cabled track and rat-sized
        recordings."""
        return bool(tethered) and self.n_rats > 0

    def warns(self, tethered: bool) -> bool:
        """Whether what the recordings show is a caution with the project's ``tethered``: it is not the
        suggestion, the cabled track would refuse some of the recordings, or the recordings look mixed
        (``CABLE_CAUTIOUS``). Setup's note is then amber, and ``moseq2 setup`` prints it as a warning."""
        return not self.agrees(tethered) or self.refuses(tethered) or self.confidence in CABLE_CAUTIOUS

    def line(self, tethered: bool, *, command_line: bool = False) -> str:
        """The message, with ``CABLE_DISAGREES`` after it when ``tethered`` is not the suggestion; ``CABLE_REFUSED``
        in its place when the cabled track would refuse some of the recordings. With ``command_line``, each in
        ``moseq2 setup``'s words, which name its flags where Setup's name the page's choices."""
        if self.refuses(tethered):
            refused = CABLE_REFUSED_COMMAND_LINE if command_line else CABLE_REFUSED
            return refused.format(who=_rats_show(self.n_rats, self.n_recordings),
                                  them="it" if self.n_rats == 1 else "them")
        message = self.command_line_message if command_line else self.message
        if self.agrees(tethered):
            return message
        if command_line:
            return f"{message} {CABLE_DISAGREES_COMMAND_LINE.format(flag='--cable' if tethered else '--no-cable')}"
        from moseq2_extract.options import CABLES

        return f"{message} {CABLE_DISAGREES.format(setting=dict(CABLES)[bool(tethered)])}"


def suggest_cable(probes: Sequence) -> CableSuggestion | None:
    """Whether the animals of the recordings whose startup probes are ``probes`` wear a cable, from every one of
    them; None for no probes.

    A rat-sized recording (``Probe.grid_scale`` below 1) is never flagged. Over the mouse-sized ones, a recording
    whose ``Probe.cable_score`` is ``CABLE_THRESHOLD`` or more shows a cable, and ``CABLE_HIGH`` or more surely
    shows one. Every recording rat-sized: no cable (``not applicable``); some: no cable (``mixed species``).
    Otherwise, with half the mouse recordings or more showing a cable (or, with at most two, one surely
    showing): cable, ``high`` when four in five or more show one and the median combined score is 0.40 or more,
    else ``moderate``; with some but fewer than half: cable when two or more surely show one, else no cable
    (``mixed``); with none: no cable (``moderate``).
    """
    from moseq2_extract.depth.model_contract import GRID_SCALE_MOUSE

    probes = list(probes)
    if not probes:
        return None
    n = len(probes)
    mice = [probe for probe in probes if probe.grid_scale >= GRID_SCALE_MOUSE]
    rats = n - len(mice)
    flagged = sum(probe.cable_score >= CABLE_THRESHOLD for probe in mice)
    high = sum(probe.cable_score >= CABLE_HIGH for probe in mice)
    score = float(statistics.median(probe.cable_score_combined for probe in mice)) if mice else 0.0
    if not mice:
        tethered, confidence, key = False, "not applicable", "not applicable"
    elif rats:
        tethered, confidence, key = False, "mixed species", "mixed species"
    elif flagged / len(mice) >= 0.5 or (len(mice) <= 2 and high >= 1):
        tethered = True
        confidence = "high" if flagged / len(mice) >= 0.8 and score >= 0.40 else "moderate"
        key = "high" if confidence == "high" else "moderate cable"
    elif flagged:
        tethered, confidence, key = high >= 2, "mixed", "mixed"
    else:
        tethered, confidence, key = False, "moderate", "none"
    values = dict(rats_show=_rats_show(rats, n), they_are="it is" if n == 1 else "they are",
                  flagged_of="the recording" if n == 1 else f"{flagged} of the {n} recordings",
                  any_of="the recording" if n == 1 else f"any of the {n} recordings")
    return CableSuggestion(tethered=tethered, confidence=confidence, n_recordings=n, n_rats=rats,
                           n_flagged=flagged, n_high=high, score=score,
                           message=CABLE_MESSAGES[key].format(**values),
                           command_line_message=CABLE_MESSAGES_COMMAND_LINE.get(key, CABLE_MESSAGES[key]).format(
                               **values))


def cable_suggestion(project: Project, *, measure: bool = True,
                     reporter: Reporter | None = None) -> CableSuggestion | None:
    """``suggest_cable`` over the probes of every included recording of ``project``, measuring and caching those
    it has none of yet (``measure_probes``); with ``measure`` False, over those cached only. None when no
    included recording has a probe."""
    if measure:
        probes = measure_probes(project, reporter=reporter)
    else:
        probes = {key: probe for key, recording in included_recordings(project)
                  if Path(recording).is_file() and (probe := cached_probe(project, recording)) is not None}
    return suggest_cable(list(probes.values()))


def _project_settings(project: Project) -> ProjectOptions:
    """The project's own settings (``config.yaml``'s top level); their defaults without a ``config.yaml``."""
    return ProjectOptions.resolve(read_settings(project.config_file, ProjectOptions, stage_classes=())
                                  if Path(project.config_file).is_file() else {})


# ------------------------------------------------------------------------------- what a run will do


@dataclass(frozen=True)
class PlannedRecording:
    """What a run will do with one recording."""

    #: The session key: the recording's path in the project.
    key: str
    recording: Path
    #: ``new`` (not extracted), ``redo``, ``failing`` (new or to redo, but its startup probe failed), ``done``
    #: (up to date) or ``in progress``.
    plan: str
    #: Why it is redone, as its row says it ("its networks changed"); empty otherwise.
    reason: str = ""
    #: The settings that changed, when that is the reason, for a row's tooltip and the command line.
    changed: tuple = ()
    #: The error its startup probe failed with (``probe_failure``), when ``failing``.
    failure: Exception | None = None


#: Why an extraction carrying no readable record is redone.
NO_RECORD = "no record of how it was made"


def included_recordings(project: Project) -> list[tuple[str, Path]]:
    """Each recording the project's extraction covers, as (session key, path), by key.

    The recordings found in the project folder (``RecordingsOptions``: their extensions, how deep), and the
    sessions ``moseq2-project.yaml`` lists whose recording is gone but whose extraction is there, less those
    ``config.yaml``'s ``exclude`` leaves out.
    """
    excluded = set(read_exclude(project))
    return [(key, recording) for key, recording in _recordings(project) if key not in excluded]


def _recordings(project: Project, search=None) -> list[tuple[str, Path]]:
    if search is None:
        search = _search(project)
    found = {session_key(project, recording): Path(recording) for recording in search.recordings}
    if Path(project.bookkeeping_file).is_file():
        everything = set(found) | set(load(project).sessions)
        for key in load(project).sessions:
            if key not in found and session_outputs(project, key, keys=everything).h5.is_file():
                found[key] = Path(project.folder) / key
    return sorted(found.items())


def _search(project: Project):
    """The recordings in the project folder, found as ``RecordingsOptions`` says (its defaults before the project
    has a ``config.yaml``); searched once inside a ``moseq2_common.reading.reading`` block."""
    return once("recordings found", abspath(project.folder), lambda: _find(project))


def _find(project: Project):
    config = read_settings(project.config_file, RecordingsOptions, stage_classes=EXTRACT_STAGE) \
        if Path(project.config_file).is_file() else {}
    opts = RecordingsOptions.resolve(config)
    return find_recordings(str(project.folder), extensions=opts.extensions, max_depth=opts.max_depth)


def _extract_options(project: Project) -> ExtractOptions:
    """Extraction's settings in ``project`` now: ``config.yaml``'s, their defaults without one."""
    config = read_settings(project.config_file, ExtractOptions, stage_classes=EXTRACT_STAGE) \
        if Path(project.config_file).is_file() else {}
    return ExtractOptions.resolve(config)


#: Settings never compared with a record: what happens to a ``.dat`` recording afterwards changes no extraction.
_NOT_COMPARED = ("compress", "compress_chunk_size")

#: How a reason shows the project's crop (Claude's drafts, for John).
CROP_SHOWN = {"pixel_size_mm": "the project's crop scale (mm a pixel)",
              "crop_size_px": "the project's crop size (pixels)"}


def _compared(resolved: ExtractOptions, crop: Crop | None) -> list[Setting]:
    """The settings an extraction is compared on (``moseq2_common.up_to_date.Setting``), as ``resolved`` holds them
    now, leaving out the one-run switches and ``_NOT_COMPARED``, and the project's crop when it is decided."""
    values = resolved.as_dict()
    out = [Setting(name, setting_named(ExtractOptions, name), values[name])
           for name in setting_fields(ExtractOptions) if name not in _NOT_COMPARED]
    if crop is not None:
        out += [Setting("pixel_size_mm", CROP_SHOWN["pixel_size_mm"], float(crop.pixel_size_mm)),
                Setting("crop_size_px", CROP_SHOWN["crop_size_px"], int(crop.crop_size_px))]
    return out


def _recorded_input(record: Mapping, path: Path) -> Mapping | None:
    target = os.path.abspath(path)
    for entry in record.get("inputs") or ():
        if isinstance(entry, Mapping) and entry.get("path") == target:
            return entry
    return None


def _networks_changed(record: Mapping) -> bool:
    """Whether the networks the extraction ran on (their SHA-256s, in its record's options) differ from those its
    track runs on now. The track is the record's own ``tethered``: a change of track is a change of setting."""
    from moseq2_extract.depth.models import model_fingerprints

    options = record.get("options") or {}
    return options.get("models") != model_fingerprints(bool(options.get("tethered", False)))


def _recording_changed(record: Mapping, recording: Path, walk: Walk) -> bool:
    if not recording.exists():
        return False  # moved to other storage: its extraction stays as it is (``plan``)
    entry = _recorded_input(record, recording)
    if entry is None or not isinstance(entry.get("fingerprint"), Mapping):
        return False
    return not walk.unchanged(entry, recording)


def _redo_reason(changed: Sequence[str]) -> str:
    if changed and all(name in CROP_SHOWN for name in changed):
        return "the project's crop changed"
    if len(changed) == 1:
        return f"{changed[0]} changed"
    return f"{len(changed)} settings changed"


#: Why a recording is redone, as its row in "What this run will do" says it.
RECORDING_CHANGED = "the recording changed since it was extracted"
#: Why a recording whose file is gone is left as it is, as its row says it (Claude's draft, for John).
RECORDING_GONE = "its recording is no longer in the project folder, so its extraction is kept as it is"
NETWORKS_CHANGED = "the extraction's networks changed"
#: Extract's reasons, each said of the recordings it holds for, as the steps after it say them (Claude's drafts,
#: for John). ``{names}`` are the recordings; ``{was}`` is "was" or "were".
NEW_REASON = "{names} {isnt} extracted yet"
NO_RECORD_REASON = "nothing records how {names} {was} extracted"
RECORDING_REASON = "{names} changed since {it} {was} extracted"
NETWORKS_REASON = "the extraction's networks changed since {names} {was} extracted"
SETTINGS_REASON = "the extraction settings changed since {names} {was} extracted: {changes}"


def _recording_outputs(project: Project, walk: Walk, recordings: Sequence[str] | None = None) -> tuple[dict, list]:
    """Each included recording, with its extraction as the judgement compares it (``moseq2_common.up_to_date``):
    its ``results.h5`` and its record, against the recording itself, the networks the track runs on now, its
    options as resolved now (``config.yaml``) and the project's crop from the probes cached now; in progress while
    its cluster job is queued or running. ``recordings`` (paths or session keys) are listed too when they are not
    included. With where each recording's cluster job stands (``cluster_runs``). Inside the walk's reading block,
    so each file is read once (``Walk.reading``)."""
    with walk.reading():
        return _recording_outputs_read(project, walk, recordings)


def _recording_outputs_read(project: Project, walk: Walk, recordings: Sequence[str] | None) -> tuple[dict, list]:
    runs = _runs(project)
    search = _search(project)
    excluded = set(read_exclude(project))
    listed = {key: path for key, path in _recordings(project, search) if key not in excluded}
    for name in recordings or ():
        key = _key(project, name)
        listed.setdefault(key, Path(project.folder) / key)
    everything = set(listed) | set(once("project keys", abspath(project.folder), lambda: project_keys(project)))
    resolved = _extract_options(project)
    crop = once("project crop", abspath(project.folder), lambda: project_crop(project))
    settings = _compared(resolved, crop)
    outputs = []
    for key, recording in sorted(listed.items()):
        label = walk.label(key)

        def check(record, recording=recording):
            found = []
            if _recording_changed(record, recording, walk):
                found.append(Reason("recording changed", (), RECORDING_CHANGED, "extract", short=RECORDING_CHANGED))
            elif _networks_changed(record):
                found.append(Reason("networks", (), NETWORKS_CHANGED, "extract", short=NETWORKS_CHANGED))
            return found

        outputs.append((recording, Output(
            path=session_outputs(project, key, keys=everything).h5, noun=f"the extraction of {label}",
            since=f"{label} was extracted", name=key, whose="the extraction settings", settings=settings,
            check=check, running=key in runs and runs[key].live, only_check=not recording.exists())))
    return runs, outputs


def _outputs(project: Project, walk: Walk) -> list[Output]:
    """Each included recording's extraction as the judgement compares it (``_recording_outputs``)."""
    return [output for _, output in _recording_outputs(project, walk)[1]]


def _grouped(walk: Walk, key: str, states: Mapping, outputs: Sequence[Output]) -> list[Reason]:
    """Extract's reasons, each said once of every recording it holds for (``NEW_REASON`` and the rest)."""
    included = [output.name for output in outputs]
    found: dict[tuple, list[str]] = {}
    for output, state in zip(outputs, states.values()):
        if state.state == "none":
            found.setdefault(("added", ""), []).append(output.name)
        for reason in state.reasons:
            found.setdefault((reason.kind, reason.detail), []).append(output.name)
    reasons = []
    for (kind, detail), keys in found.items():
        one = len(keys) == 1
        names, listed = named([walk.label(name) for name in keys], len(included))
        changes = detail.split("\n") if detail else []
        words = {"names": names, "was": "was" if one else "were", "isnt": "isn't" if one else "aren't",
                 "it": "it" if one else "they", "changes": in_sentence(changes, below=CHANGES_BELOW)}
        template = {"added": NEW_REASON, "no record": NO_RECORD_REASON, "recording changed": RECORDING_REASON,
                    "networks": NETWORKS_REASON, "settings": SETTINGS_REASON}.get(kind)
        if template is None:
            continue
        reasons.append(Reason(kind, ("extract", kind, detail, tuple(keys)), template.format(**words), "extract",
                              detail=detail, lists=(listed, tuple(listed_last(changes)))))
    return reasons


def _runs(project: Project) -> dict:
    """``cluster_runs``, asked once inside a ``moseq2_common.reading.reading`` block."""
    return once("cluster runs", abspath(project.folder), lambda: cluster_runs(project))


def _running(project: Project):
    """What of Extract runs now: the run holding its lock on this computer, else whether a recording's cluster job
    is queued or running; None when nothing is."""
    holder = lock_holder(project, "extract")
    if holder is not None:
        return holder
    return True if any(run.live for run in _runs(project).values()) else None


#: W57: Extract's line is its counts, each left out at zero; with no recording to plan (Claude's draft).
EXTRACT_NONE = "No recordings to extract."
#: The count of recordings whose startup probe failed, in Extract's line and its GUI's plan (Claude's draft, for
#: John).
FAILING_COUNT = "can't be extracted"


def _counts(project: Project, judged: Judged) -> str:
    """Extract's line (W57): its plan's counts, extracted, new, to redo, failing (``FAILING_COUNT``: not extracted
    or to redo, and its startup probe failed, ``plan``) and in progress, each left out at zero. While a run on this
    computer holds Extract's lock, every other recording not extracted yet or to redo is in progress, as a
    recording whose cluster job is queued or running is."""
    counts = {"current": 0, "none": 0, "stale": 0, "failing": 0, "running": 0}
    here = isinstance(judged.running, Mapping)
    recordings = dict(_recordings(project))
    for name, state in judged.outputs.items():
        if state.state in ("none", "stale") and name in recordings \
                and _kept_failure(project, recordings[name]) is not None:
            counts["failing"] += 1
        else:
            counts["running" if here and state.state in ("none", "stale") else state.state] += 1
    parts = [(counts["current"], "extracted"), (counts["none"], "new"), (counts["stale"], "to redo"),
             (counts["failing"], FAILING_COUNT), (counts["running"], "in progress")]
    text = ", ".join(f"{n} {what}" for n, what in parts if n)
    return f"{text}." if text else EXTRACT_NONE


#: Extract as the judgement of whether each step's output is up to date reads it (``moseq2_common.up_to_date``).
DECLARED_STEPS = (Step("extract", (), _outputs, per_recording=True, running=_running, combine=_grouped,
                       text=_counts),)

#: What a row of "What this run will do" says, by the state the judgement gives the recording.
_PLANS = {"none": "new", "stale": "redo", "current": "done", "running": "in progress"}
#: The reason of a recording in progress in a run of Extract another process started, on this computer or another
#: (Claude's draft, for John).
LOCAL_RUN_REASON = "in the run started {when} {where}"


def run_elsewhere(project: Project) -> dict | None:
    """The run of Extract another process holds its lock for in ``project`` (``lock_holder``): a run on the command
    line, in a script or in another kernel; None when no other process does."""
    holder = lock_holder(project, "extract")
    if not holder or (holder.get("pid") == os.getpid() and holder.get("host") == socket.gethostname()):
        return None
    return holder


def plan(project: Project, *, recordings: Sequence[str] | None = None) -> list[PlannedRecording]:
    """What a run of extraction in ``project`` would do with each included recording, by key, from the judgement
    of each one's extraction (``moseq2_common.up_to_date``).

    ``in progress`` (its reason says how the job stands): its cluster job is queued or running
    (``cluster_runs``); or, not extracted yet or to redo and with no failure kept, a run of Extract another
    process started holds the step (``run_elsewhere``; its reason says when and where; the lock doesn't say which
    recordings that run extracts, so every one still to do is counted in it). ``new``: it has no ``results.h5``.
    ``done`` with ``RECORDING_GONE``: its extraction is kept after its recording's file was moved away, which
    nothing can redo. ``redo`` (with its reason): its extraction carries no readable record (``NO_RECORD``); the
    recording changed since it was extracted; the networks the track runs on differ from those it ran on; or its
    settings as resolved now (``config.yaml``), or the project's crop (``project_crop``), differ from the record's.
    ``failing`` (with its ``failure``) in place of ``new``, ``redo`` or a run elsewhere: its startup probe failed
    and the failure is kept (``probe_failure``), so extracting it stops with that error until the recording is
    fixed. ``done`` otherwise. ``recordings`` (paths or session keys) are listed too when they are not included, as
    recordings to extract. Nothing is written or measured.
    """
    walk = walk_for(project)
    runs, outputs = _recording_outputs(project, walk, recordings)
    holder = run_elsewhere(project)
    elsewhere = None if holder is None else LOCAL_RUN_REASON.format(
        when=time_of_day(holder.get("started"), at=True) or "earlier",
        where=where_started(holder))
    out = []
    for recording, output in outputs:
        state = walk.output(output, "extract")
        if state.state == "running":
            out.append(PlannedRecording(output.name, recording, "in progress", _how_it_stands(runs[output.name])))
            continue
        if state.state != "none" and not recording.exists():
            out.append(PlannedRecording(output.name, recording, "done", RECORDING_GONE))
            continue
        failure = _kept_failure(project, recording) if state.state in ("none", "stale") else None
        if failure is not None:
            out.append(PlannedRecording(output.name, recording, "failing", failure.headline, failure=failure))
            continue
        if elsewhere is not None and state.state in ("none", "stale"):
            out.append(PlannedRecording(output.name, recording, "in progress", elsewhere))
            continue
        if state.state != "stale":
            out.append(PlannedRecording(output.name, recording, _PLANS[state.state]))
            continue
        first = state.reasons[0]
        if first.kind == "no record":
            out.append(PlannedRecording(output.name, recording, "redo", NO_RECORD))
        elif first.kind == "settings":
            out.append(PlannedRecording(output.name, recording, "redo", _redo_reason(first.changed), first.changed))
        else:
            out.append(PlannedRecording(output.name, recording, "redo", first.short))
    return out


def _kept_failure(project: Project, recording: Path):
    """The error ``recording``'s startup probe failed with, kept (``probe_failure``); None when its file is gone,
    it has a cached probe, or its probe has not failed."""
    if not recording.is_file() or cached_probe(project, recording) is not None:
        return None
    return probe_failure(project, recording)


def _key(project: Project, name: str | os.PathLike) -> str:
    """The session key of a recording named by its path (from the working folder) or by its key."""
    path = Path(name)
    if not path.is_absolute() and not path.exists() and (Path(project.folder) / path).exists():
        return Path(name).as_posix()
    return session_key(project, path)


def redo_line(planned: PlannedRecording) -> str:
    """What the command line says about a recording the run extracts again: more than two settings that changed
    are listed last, one per line (``moseq2_common.errors.with_list``)."""
    if planned.reason == NO_RECORD:
        return (f"{planned.key}: extracted again, because nothing records how its extraction was made (an older "
                "MoSeq2, `moseq2 standalone` or a hand copy made it).")
    reason, changed = planned.reason, list(planned.changed)
    if len(changed) > INLINE_UP_TO and reason == f"{len(changed)} settings changed":
        reason = f"the {len(changed)} settings listed below changed"
    elif len(changed) > 1:
        reason += f" ({in_sentence(changed, below='the {n} settings listed below')})"
    return with_list(f"{planned.key}: extracted again, because {reason}.", changed)


# ------------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class ExtractRun:
    """What a run of extraction did."""

    #: The recordings extracted, by session key.
    extracted: list
    #: The recordings whose extraction failed, and the error each raised.
    failed: dict
    #: The recordings the plan left as they were, up to date. One whose cluster job is queued or running is in
    #: none of these lists.
    up_to_date: list
    #: On a cluster: each recording submitted, its job settings file, by session key.
    jobs: dict


#: The settings ``extract``'s ``settings=`` may hold, by the class whose section saves them.
_SAVED_CLASSES = (ExtractOptions, ExtractComputing, RecordingsOptions, DiagnosticsOptions)


def save_extract_settings(project: Project, settings: Mapping) -> None:
    """Save ``settings`` typed for a run of extraction: each where it belongs.

    Extraction's settings go to ``config.yaml``'s ``extract`` section (``tethered`` to its top level), its
    computing settings to ``computing.extract``. One-run switches are not saved. A setting no extraction class
    declares raises ``TypeError``.
    """
    remaining = dict(settings)
    for cls in _SAVED_CLASSES:
        mine = {name: remaining.pop(name) for name in list(remaining) if name in {f.name for f in fields(cls)}}
        if mine:
            save_settings(project, cls, mine)
    if remaining:
        raise unknown_names("Extraction", sorted(remaining))


def _computing(project: Project) -> ExtractComputing:
    return ExtractComputing.resolve(read_settings(project.config_file, ExtractComputing, stage_classes=()))


def _list_sessions(project: Project, planned: Sequence[PlannedRecording]) -> dict:
    """Give every planned recording's session its folder and uuid in ``moseq2-project.yaml``; their uuids.

    A session the file lists keeps its uuid; one extracted already keeps the uuid its ``results.h5`` holds;
    any other gets a new one.
    """
    listed = load(project).sessions
    everything = {p.key for p in planned} | set(listed) | set(project_keys(project))
    sessions = {}
    for item in planned:
        outputs = session_outputs(project, item.key, keys=everything)
        if item.key in listed and listed[item.key].uuid:
            uuid = listed[item.key].uuid
        elif outputs.h5.is_file():
            uuid = _h5_uuid(outputs.h5) or str(uuid4())
        else:
            uuid = str(uuid4())
        sessions[item.key] = Session(key=item.key, recording=item.key, folder=relative_path(project, outputs.folder),
                                     uuid=uuid)

    def add(bookkeeping):
        for session in sessions.values():
            bookkeeping.sessions[session.key] = session

    if sessions:
        update(project, add)
    return {key: session.uuid for key, session in sessions.items()}


def _h5_uuid(h5: Path) -> str | None:
    try:
        with h5py.File(h5, "r") as f:
            value = f["metadata/uuid"][()]
    except (OSError, KeyError):
        return None
    return value.decode() if isinstance(value, bytes) else str(value)


def _options(project: Project, threads: int) -> ExtractOptions:
    """The run's options: ``config.yaml``'s, then the run's own: no skip, and ``threads`` for reading, the networks
    and compressing."""
    return replace(_extract_options(project), skip_completed=False, threads=threads, compress_threads=threads)


class _OneRecording:
    """The run's reporter while one recording is extracted: the bars of the extraction's two passes
    (``moseq2_extract.depth.loop.PASSES``) are the recording's own. A reporter that draws a row per recording
    (a notebook GUI's, through its ``stage_progress``) shows each pass in the recording's row, which reads done
    only once the second pass ends; any other draws each as a bar labelled with the session key and the pass
    (``pass_label``)."""

    def __init__(self, reporter: Reporter, key: str):
        self._reporter = reporter
        self._key = key

    def status(self, text: str) -> None:
        self._reporter.status(text)

    def warning(self, text: str) -> None:
        self._reporter.warning(text)

    def progress(self, label: str, total: int | None = None, *, unit: str = ""):
        from moseq2_extract.depth.loop import PASSES

        if label not in PASSES:
            return self._reporter.progress(label, total, unit=unit)
        stage = getattr(self._reporter, "stage_progress", None)
        if stage is not None:
            return stage(self._key, label, total, unit=unit, last=label == PASSES[-1])
        return self._reporter.progress(pass_label(self._key, label), total, unit=unit)

    def stop_requested(self) -> bool:
        return self._reporter.stop_requested()


def pass_label(key: str, stage: str) -> str:
    """The bar of one pass of extracting the recording ``key`` on a terminal: "saline_example_0/depth.avi, pass 1
    of 2" (Claude's draft, for John)."""
    return f"{key}, {stage[0].lower()}{stage[1:]}"


def extract(project: Project, *, recordings: Sequence[str] | None = None, settings: Mapping | None = None,
            reporter: Reporter | None = None, command_line: bool = False) -> ExtractRun:
    """Run the Extract step in ``project`` (module docstring): save ``settings``, measure the probes not cached
    yet, then extract what the plan says, or every recording in ``recordings`` (paths or session keys) whatever
    its plan.

    A recording whose cluster job is queued or running is left to its job, named or not. A recording whose
    startup probe failed (``probe_failure``; ``failing`` in the plan) is not extracted or submitted: it is
    recorded in the run's ``failed`` with that error. Locally, a recording that fails is recorded in the run's
    ``failed`` and the rest are extracted, and the last status line is the run's summary. Each failure's status
    lines say its fix in the command line's words with ``command_line`` (``failure_lines``), as
    ``moseq2 extract`` asks. A stop the reporter asks for raises ``StepStopped`` at the next frame or slab,
    leaving the recording being extracted as it was. On a cluster, each recording's job is submitted and
    recorded, and the run returns; a job ``sbatch`` refuses raises ``SubmitError`` (W16), the jobs submitted
    before it staying submitted.
    """
    with reporting(reporter) as reporter:
        check_not_old(project.folder)
        with step_lock(project, "extract"):
            if settings:
                save_extract_settings(project, settings)
            search = _search(project)
            for line in search.report().splitlines():
                if line in search.warnings():
                    reporter.warning(line.removeprefix("Warning: "))
                else:
                    reporter.status(line)
            computing = _computing(project)
            named_paths = [(_key(project, name), Path(_full_path(project, name))) for name in recordings or ()]
            probes = measure_probes(project, recordings=[*included_recordings(project), *named_paths],
                                    threads=computing.cores or None)
            crop = project_crop(project, probes)
            planned = plan(project, recordings=recordings)
            named = {_key(project, name) for name in recordings} if recordings is not None else None
            targets = [p for p in planned if p.plan != "in progress"
                       and (p.key in named if named is not None else p.plan in ("new", "redo", "failing"))]
            up_to_date = [p.key for p in planned if p not in targets and p.plan != "in progress"]
            for item in planned:
                if item.plan == "in progress":
                    reporter.status(f"{item.key}: in progress on the cluster, {item.reason}.")
            for item in targets:
                if item.plan == "redo":
                    reporter.status(redo_line(item))
            if not targets:
                reporter.status(extraction_summary(len(up_to_date), len(up_to_date), []))
                return ExtractRun(extracted=[], failed={}, up_to_date=up_to_date, jobs={})
            uuids = _list_sessions(project, planned)
            failed = {}
            for item in targets:
                failure = _probe_failed(project, item, probes)
                if failure is not None:
                    _failed(reporter, item, failure, failed, command_line=command_line)
            if computing.cluster_type == "slurm":
                return _submit(project, targets, probes, crop, computing, uuids, up_to_date, reporter, failed)
            return _extract_here(project, targets, probes, crop, computing, up_to_date, reporter, failed,
                                 command_line)


def _probe_failed(project: Project, item: PlannedRecording, probes: Mapping):
    """The error ``item``'s startup probe failed with (``probe_failure``), which extracting it would raise again;
    None when it has a probe, or its probe has not failed."""
    if item.key in probes or not Path(item.recording).is_file():
        return None
    return probe_failure(project, item.recording)


def _extract_here(project, targets, probes, crop, computing, up_to_date, reporter, failed,
                  command_line) -> ExtractRun:
    cores = computing.cores or available_cores()
    opts = _options(project, cores)
    extracted = []
    todo = [item for item in targets if item.key not in failed]
    names = session_labels([item.key for item in targets] + list(up_to_date))
    for k, item in enumerate(todo, 1):
        reporter.status(steps.EXTRACTING.format(k=k, n=len(todo), name=names[item.key]))
        try:
            with working_on(item.key), reporting(_OneRecording(reporter, item.key)):
                _extract_recording(project, str(item.recording), opts, probes.get(item.key), crop)
        except StepStopped:
            raise
        except Exception as error:  # noqa: BLE001 -- recorded, and the rest are extracted
            _failed(reporter, item, error, failed, command_line=command_line)
        else:
            extracted.append(item.key)
    reporter.status(extraction_summary(len(targets) + len(up_to_date), len(up_to_date),
                                       [(str(p.recording), failed[p.key]) for p in targets if p.key in failed]))
    return ExtractRun(extracted=extracted, failed=failed, up_to_date=up_to_date, jobs={})


def _failed(reporter, item, error, failed, *, command_line=False):
    """Record that ``item`` failed with ``error`` and say so (``failure_lines``)."""
    for line in failure_lines(item.key, error, item.recording, command_line=command_line):
        reporter.status(line)
    failed[item.key] = error


@filter_warnings
def _extract_recording(project, recording, opts, probe, crop):
    """``extract_recording`` with the warning filters a project's extraction runs under."""
    return extract_recording(project, recording, opts, probe=probe, crop=crop)


def job_hours(recording: str | os.PathLike, tethered: bool = False) -> int:
    """The time a cluster job asks for to extract ``recording``, in whole hours: ``WALL_TIME_FACTOR`` times the
    recording's length for its track, rounded up, at least one. A recording whose length cannot be read gets the
    one hour, and its job stops early on the problem extraction finds."""
    try:
        seconds = recording_seconds(recording)
    except Exception:  # noqa: BLE001 -- the job reports what is wrong with the recording
        seconds = 0
    return max(1, math.ceil(WALL_TIME_FACTOR[bool(tethered)] * seconds / 3600))


#: A Kinect v2 depth frame's size in a ``.dat``, and the frame rate it is recorded at.
_KINECT_FRAME_BYTES = 512 * 424 * 2
_KINECT_FPS = 30


def recording_seconds(recording: str | os.PathLike) -> float:
    """About how long ``recording`` is, in seconds, read cheaply: a ``.dat`` from its size, an ``.avi`` or
    ``.mkv`` from its frame count or duration, a ``.tar.gz`` from its size as three times compressed."""
    path = str(recording)
    if path.endswith((".tar.gz", ".tgz")):
        return 3 * os.stat(path).st_size / _KINECT_FRAME_BYTES / _KINECT_FPS
    if path.endswith(".dat"):
        return os.stat(path).st_size / _KINECT_FRAME_BYTES / _KINECT_FPS
    import av

    with av.open(path) as container:
        if container.duration:
            return container.duration / 1_000_000
        stream = container.streams.video[0]
        return (stream.frames or 0) / float(stream.base_rate or _KINECT_FPS)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_submission(path: Path, record: Mapping) -> None:
    """Write a submission record whole, one ``name: value`` line each, through a temporary name, so a reader never
    sees half of one."""
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(dump_block_yaml(dict(record)))
    os.replace(partial, path)


def _refused(key: str, partition: str, answer: str) -> SubmitError:
    """W16: sbatch refused ``key``'s job."""
    check = (f"check that the partition {partition} exists and that this computer can submit jobs "
             "(`sbatch --version`), then")
    return SubmitError(f"The cluster refused the job for {key}. sbatch said: {answer}", answer=answer,
                       fix=f"{check} press Extract again.", command_line_fix=f"{check} run `moseq2 extract` again.")


def _submit(project, targets, probes, crop, computing, uuids, up_to_date, reporter, failed) -> ExtractRun:
    """Submit one job per target and record it beside the recording's outputs (module docstring, step 5), except
    those ``failed`` already holds, whose startup probe failed. A cabled project's cable model is fetched here
    first, so the jobs find it cached; one that can't be fetched raises
    ``moseq2_extract.depth.models.ModelDownloadError`` before any job is submitted."""
    opts = _options(project, JOB_CPUS)
    if opts.tethered:
        from moseq2_extract.depth import models

        models.model_path("cable_refiner")
    folder = str(Path(project.folder).absolute())
    jobs = {}
    everything = {p.key for p in targets} | set(load(project).sessions)
    submitted = _now()
    for item in targets:
        if item.key in failed:
            continue
        session_folder = session_outputs(project, item.key, keys=everything).folder
        session_folder.mkdir(parents=True, exist_ok=True)
        # what an earlier job of this recording left would otherwise speak for the new one
        for earlier in (PROGRESS_FILE, SUBMITTED_FILE):
            (session_folder / earlier).unlink(missing_ok=True)
        job = {"project": folder, "session": item.key, "uuid": uuids[item.key], "recording": item.key,
               "cpus": JOB_CPUS}
        if crop is not None:
            job.update(pixel_size_mm=float(crop.pixel_size_mm), crop_size_px=int(crop.crop_size_px))
        job_file = opts.to_yaml(job_settings_file(session_folder, "extract"), job=job)
        wall_time = computing.wall_time
        if wall_time == "auto":
            wall_time = f"{job_hours(item.recording, opts.tethered)}:00:00"
        command = job_command("run-job", job_file) + "; "
        log = session_folder / JOB_LOG
        resources = dict(memory=computing.memory, partition=computing.partition, wall_time=wall_time,
                         prefix=computing.prefix)
        try:
            job_id = submit(command, cpus=JOB_CPUS, name=JOB_NAME, log=log, **resources)
        except SubmitError as error:
            raise _refused(item.key, computing.partition, error.answer) from error
        _write_submission(session_folder / SUBMITTED_FILE, {
            "job_id": job_id, "submitted": submitted,
            "sbatch": sbatch_command(command, ncpus=JOB_CPUS, name=JOB_NAME, log=log, parsable=True, **resources),
            "settings_file": Path(job_file).name, "log": JOB_LOG})
        jobs[item.key] = job_file
        reporter.status(f"{item.key}: submitted as job {job_id}.")
    return ExtractRun(extracted=[], failed=failed, up_to_date=up_to_date, jobs=jobs)


# ------------------------------------------------------------------------------- jobs on a cluster


@dataclass(frozen=True)
class RecordingRun:
    """Where one recording's cluster job stands (``cluster_runs``)."""

    key: str
    job_id: str
    #: ``queued``, ``running``, ``done``, ``failed`` or ``cancelled``.
    state: str
    #: The frames the pass it is in has done, and the recording's frames, as its progress file last said; None
    #: before it says.
    done: int | None = None
    total: int | None = None
    #: Whether its progress file says the first pass has begun; False while the job sets up (the background, the
    #: arena) or has written no progress file yet.
    counting: bool = False
    #: When the pass it is in began and when its latest frames were done, as its progress file last said:
    #: ``(seconds, done)`` pairs (``moseq2_common.report.mark_step``).
    step_times: tuple = ()
    #: The pass it is in (``moseq2_extract.depth.loop.PASSES``), as its progress file last said; None before it
    #: says.
    stage: str | None = None
    #: Why it failed: what happened and what to do, as an expected error.
    problem: ExpectedError | None = None
    #: When the progress file behind ``done`` was written.
    updated: str | None = None
    #: When the job was submitted, the same for every job one run submitted.
    submitted: str | None = None

    @property
    def live(self) -> bool:
        """Whether the job is queued or running."""
        return self.state in ("queued", "running")


def _submissions(project: Project) -> dict:
    """Each listed session's folder and submission record, by session key, for those that have one."""
    if not Path(project.bookkeeping_file).is_file():
        return {}
    listed = load(project).sessions
    found = {}
    for key in sorted(listed):
        folder = listed[key].folder
        path = (resolve_path(project, folder) if folder else session_outputs(project, key, keys=set(listed)).folder) \
            / SUBMITTED_FILE
        try:
            record = read_yaml(str(path)) if path.is_file() else None
        except Exception:  # noqa: BLE001 -- a record half written by hand is no record
            record = None
        if isinstance(record, Mapping) and record.get("job_id") is not None:
            found[key] = (path.parent, dict(record))
    return found


def _when(text) -> datetime | None:
    try:
        when = datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return None
    return when if when.tzinfo is not None else when.astimezone()


def _seconds_since(text) -> float | None:
    when = _when(text)
    return None if when is None else (datetime.now().astimezone() - when).total_seconds()


def _sbatch_value(record: Mapping, flag: str) -> str | None:
    """The value ``flag`` (``--mem``, ``-t``) has in the record's ``sbatch`` line."""
    try:
        words = shlex.split(str(record.get("sbatch") or ""))
    except ValueError:
        return None
    words = words[:words.index("--wrap")] if "--wrap" in words else words
    for number, word in enumerate(words):
        if word.startswith(f"{flag}="):
            return word.split("=", 1)[1]
        if word == flag and number + 1 < len(words):
            return words[number + 1]
    return None


def _hours_text(value: float) -> str:
    return f"{value:g} hour" + ("" if value == 1 else "s")


def _wall_time(value: float) -> str:
    seconds = round(value * 3600)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _job_problem(folder: Path, record: Mapping, job: JobState | None) -> ExpectedError:
    """Why a job failed, from SLURM's state for it: out of memory (W12), out of time (W13), anything else (W14)."""
    if job is not None and job.slurm_state == "OUT_OF_MEMORY":
        try:
            memory = gigabytes(_sbatch_value(record, "--mem") or "")
        except ValueError:
            memory = None
        if memory:
            more = memory + 8
            return ExpectedError(f"The job ran out of its {memory:g} GB of memory.",
                                 fix=f"raise Memory per job to {more:g} GB and press Extract again.",
                                 command_line_fix=f"run `moseq2 extract --memory {more:g}GB`.")
    if job is not None and job.slurm_state == "TIMEOUT":
        try:
            allowed = hours(_sbatch_value(record, "-t") or "")
        except ValueError:
            allowed = None
        if allowed:
            return ExpectedError(f"The job ran out of its {_hours_text(allowed)}.",
                                 fix=f"raise Time per job to {_hours_text(2 * allowed)} and press Extract again.",
                                 command_line_fix=f"run `moseq2 extract --wall-time {_wall_time(2 * allowed)}`.")
    log = folder / str(record.get("log") or JOB_LOG)
    fix = f"read the job's log, {log}, then press Extract again (`moseq2 extract` on the command line)."
    if job is not None and job.slurm_state:
        reason = f" ({job.reason})" if job.reason else ""
        return ExpectedError(f"The job stopped with SLURM state {job.slurm_state}{reason}.", fix=fix)
    return ExpectedError("The job left the queue without finishing, and the cluster keeps no record of why.",
                         fix=fix)


def _own_problem(progress: Mapping) -> ExpectedError:
    """The problem a job stopped on, as its progress file names it: its message, its fix in the notebook's and
    the command line's words, and its help page."""
    return ExpectedError(str(progress["message"]), fix=progress.get("fix") or None,
                         command_line_fix=progress.get("command_line_fix") or None,
                         help_page=progress.get("help_page") or None)


def _step_times(value) -> tuple:
    """A progress file's ``step_times`` as ``(seconds, done)`` pairs; none when it holds anything else."""
    try:
        return tuple((float(when), int(done)) for when, done in value)
    except (TypeError, ValueError):
        return ()


def _job_counts(progress: Mapping | None, before: RecordingRun | None, job_id: str) -> dict:
    """How far the job has got (``done``, ``total``, ``counting``, ``step_times``, the pass it is in as ``stage``)
    and when that was written (``updated``), from ``progress``, unless the run seen before, of the same job, was
    read from a newer file: a progress file read through a cache may be older than the last one seen, or missing.
    A progress file without ``counting`` has begun counting once it has a total."""
    from moseq2_extract.depth.loop import PASSES

    same = before is not None and before.job_id == job_id
    kept = dict(done=before.done, total=before.total, updated=before.updated, counting=before.counting,
                step_times=before.step_times, stage=before.stage) if same else None
    if progress is None:
        return kept or dict(done=None, total=None, updated=None, counting=False, step_times=(), stage=None)
    if same and before.updated:
        newer, older = _when(before.updated), _when(progress.get("updated"))
        if newer is not None and (older is None or older < newer):
            return kept
    return dict(done=progress.get("done"), total=progress.get("total"), updated=progress.get("updated"),
                counting=bool(progress.get("counting", progress.get("total") is not None)),
                step_times=_step_times(progress.get("step_times") or ()),
                stage=progress.get("stage") if progress.get("stage") in PASSES else None)


def _has_ended(progress: Mapping | None) -> bool:
    """Whether a job's progress file says how it ended: finished, or failed on a problem it names."""
    return progress is not None and (progress["state"] == "finished"
                                     or (progress["state"] == "failed" and bool(progress.get("message"))))


def cluster_runs(project: Project, *, previous: Mapping[str, RecordingRun] | None = None) -> dict:
    """Where each of ``project``'s submitted recordings stands, by session key (``RecordingRun``).

    Read from each recording's submission record and progress file, and from one ``squeue`` and one ``sacct``
    (``moseq2_common.slurm.job_states``). A job ``squeue`` lists is queued or running, even when its progress
    file says how it ended: its process is still exiting. Once the queue no longer lists it, a progress file that
    says the job finished, or failed on a problem it names, decides; else SLURM's accounting (``sacct``, asked only
    about these jobs) does, out of memory and out of time becoming problems that say what to raise (W12, W13), any
    other failure one that names SLURM's state and the job's log (W14). Where SLURM no longer knows the job (no
    accounting), a job whose progress file has not been rewritten for ``STALLED_AFTER`` seconds has stopped
    (W14), and one still writing runs. ``previous``, the runs a call before returned, keeps every count from
    moving backwards when a progress file reads older than one seen before, or not at all; a run that had ended
    stays as it ended, and its job is not asked about again. No SLURM command runs when no recording has a
    submission record.
    """
    previous = previous or {}
    submissions = _submissions(project)
    progress, ask, account = {}, [], []
    for key, (folder, record) in submissions.items():
        read = read_progress(folder / PROGRESS_FILE)
        progress[key] = read if read is not None and str(read.get("job")) == str(record["job_id"]) else None
        before = previous.get(key)
        settled = before is not None and before.job_id == str(record["job_id"]) and not before.live
        if not (settled or record.get("cancelled")):
            ask.append(str(record["job_id"]))
            if not _has_ended(progress[key]):
                account.append(str(record["job_id"]))
    states = job_states(ask, accounting=account) if ask else {}
    runs = {}
    for key, (folder, record) in submissions.items():
        job_id = str(record["job_id"])
        before = previous.get(key)
        if before is not None and before.job_id == job_id and not before.live:
            runs[key] = before
            continue
        read = progress[key]
        counts = _job_counts(read, before, job_id)
        done, total, updated = counts["done"], counts["total"], counts["updated"]
        stamp = dict(key=key, job_id=job_id, submitted=record.get("submitted"), **counts)
        job = states.get(job_id)
        if _has_ended(read) and job is not None and job.state in ("queued", "running"):
            runs[key] = RecordingRun(state=job.state, **stamp)
        elif read is not None and read["state"] == "finished":
            runs[key] = RecordingRun(state="done", **{**stamp, "done": total if total is not None else done})
        elif read is not None and read["state"] == "failed" and read.get("message"):
            runs[key] = RecordingRun(state="failed", problem=_own_problem(read), **stamp)
        elif record.get("cancelled"):
            runs[key] = RecordingRun(state="cancelled", **stamp)
        elif job is None or job.state == "unknown":
            since = _seconds_since(updated or record.get("submitted"))
            if (read is not None and read["state"] == "failed") or (since is not None and since > STALLED_AFTER):
                runs[key] = RecordingRun(state="failed", problem=_job_problem(folder, record, None), **stamp)
            else:
                runs[key] = RecordingRun(state="running", **stamp)
        elif job.state == "failed" or (read is not None and read["state"] == "failed"):
            runs[key] = RecordingRun(state="failed", problem=_job_problem(folder, record, job), **stamp)
        elif job.state == "done":
            runs[key] = RecordingRun(state="done", **{**stamp, "done": total if total is not None else done})
        else:
            runs[key] = RecordingRun(state=job.state, **stamp)
    return runs


def _how_it_stands(run: RecordingRun) -> str:
    """A queued or running job, as the plan's reason says it."""
    if run.state == "queued":
        return f"waiting in the queue as job {run.job_id}"
    if run.total:
        done = f"{round(100 * (run.done or 0) / run.total)}% done"
        return f"running as job {run.job_id} ({f'{run.stage.lower()}, ' if run.stage else ''}{done})"
    return f"running as job {run.job_id}"


def stop(project: Project, keys: Sequence[str] | None = None) -> list[str]:
    """Cancel ``project``'s cluster jobs that are queued or running (of the recordings ``keys`` only, when given)
    with one ``scancel``; the ids of the jobs cancelled. Each cancelled recording's submission record notes when
    (``cancelled``), so the next run extracts it again."""
    runs = cluster_runs(project)
    live = [run for key, run in sorted(runs.items()) if run.live and (keys is None or key in keys)]
    ids = sorted((run.job_id for run in live), key=lambda job_id: (len(job_id), job_id))
    if not ids:
        return []
    try:
        cancel(ids)
    except SubmitError as error:
        check = "check that this computer can submit jobs (`sbatch --version`), then"
        raise SubmitError(f"The jobs could not be cancelled: {error.answer}", answer=error.answer,
                          fix=f"{check} press Stop again.",
                          command_line_fix=f"{check} run `moseq2 extract --stop` again.") from error
    when = _now()
    submissions = _submissions(project)
    for run in live:
        folder, record = submissions[run.key]
        _write_submission(folder / SUBMITTED_FILE, {**record, "cancelled": when})
    return ids


def state_line(run: RecordingRun) -> str:
    """What the command line says when a recording's job reaches ``run``'s state."""
    if run.state == "queued":
        return f"{run.key}: waiting in the queue as job {run.job_id}."
    if run.state == "running":
        return f"{run.key}: running as job {run.job_id}."
    if run.state == "done":
        return f"{run.key}: extracted."
    if run.state == "cancelled":
        return f"{run.key}: its job was cancelled."
    return f"{run.key}: {run.problem}"


#: What a run says of a recording whose job was cancelled.
CANCELLED = "Its job was cancelled before it finished."


def follow(project: Project, keys: Sequence[str], *, reporter: Reporter | None = None,
           every: float = 3.0) -> ExtractRun:
    """Follow the cluster jobs of the recordings ``keys`` until every one has ended, checking every ``every``
    seconds (``cluster_runs``), with a status line each time one changes state and the run's summary last.

    What the jobs did, as a run: those done in ``extracted``, those that failed or were cancelled in ``failed``
    with their problem. A recording with no submission record is left out.
    """
    with reporting(reporter) as reporter:
        runs: dict = {}
        said: dict = {}
        while True:
            runs = cluster_runs(project, previous=runs)
            mine = {key: runs[key] for key in keys if key in runs}
            for key, run in mine.items():
                line = state_line(run)
                if said.get(key) != line:
                    reporter.status(line)
                    if run.problem is not None and (run.problem.command_line_fix or run.problem.fix):
                        reporter.status(f"  To fix it: {run.problem.command_line_fix or run.problem.fix}")
                    said[key] = line
            if not any(run.live for run in mine.values()):
                break
            checkpoint()
            time.sleep(every)
        failed = {key: run.problem or ExpectedError(CANCELLED) for key, run in mine.items()
                  if run.state in ("failed", "cancelled")}
        reporter.status(extraction_summary(len(mine), 0, [(key, failed[key]) for key in sorted(failed)]))
        return ExtractRun(extracted=[key for key, run in mine.items() if run.state == "done"], failed=failed,
                          up_to_date=[], jobs={})


def run_job(job_file: str | os.PathLike, *, reporter: Reporter | None = None) -> steps.ExtractResult:
    """Extract the recording a cluster job's settings file names, as the job does (``moseq2 run-job``).

    The file's ``extract`` section and ``tethered`` are the recording's settings; its ``job:`` block names the
    project, the recording (relative to the project), the cores the job asked for, which reading, the networks
    and compressing use, and the project's crop. The recording's probe is the one the project cached. The
    outputs go into the recording's session folder with the uuid ``moseq2-project.yaml`` lists for it. What it
    does is reported to ``reporter`` (the job's log) and, through a ``ProgressFileReporter``, into
    ``PROGRESS_FILE`` beside the settings file, the frames of each pass counted and how it ended said, an
    expected error's message and fix included. A job SLURM ends (Stop, ``scancel``, its time limit) ends as Ctrl-C does
    (``moseq2_common.slurm.terminate_as_interrupt``): the pass-one cache and the outputs it had begun are deleted
    and the recording's previous outputs are left as they were.
    """
    from moseq2_extract.depth.loop import PASSES

    with reporting(reporter) as reporter:
        progress = ProgressFileReporter(Path(job_file).parent / PROGRESS_FILE, bar=PASSES, also=reporter)
        with progress, reporting(progress), terminate_as_interrupt():
            return _run_job(job_file)


def _run_job(job_file):
    data = read_config(job_file)
    check_top_level(job_file, data)
    job = data.get("job") or {}
    project = Project.at(job["project"])
    cpus = int(job.get("cpus") or JOB_CPUS)
    opts = ExtractOptions.resolve(config=read_settings(job_file, ExtractOptions, stage_classes=EXTRACT_STAGE),
                                  explicit={"threads": cpus, "compress_threads": cpus})
    recording = str(Path(job["project"]) / job["recording"])
    crop = Crop(float(job["pixel_size_mm"]), int(job["crop_size_px"])) if job.get("pixel_size_mm") else None
    current().status(steps.EXTRACTING_ONE.format(name=job["recording"]))
    return extract_recording(project, recording, opts, probe=cached_probe(project, recording), crop=crop)


# ------------------------------------------------------------------------------- one recording


def _full_path(project: Project, name: str | os.PathLike) -> str:
    """The full path of a recording named by its path from the working folder or by its path in the project (its
    session key), as ``extract`` reads the recordings named to it: a relative ``name`` that is no file from the
    working folder but is one in the project folder is the project's."""
    path = Path(name)
    if not path.is_absolute() and not path.exists() and (Path(project.folder) / path).exists():
        return abspath(Path(project.folder) / path)
    return abspath(path)


def _session_uuid(project, input_file):
    """The uuid moseq2-project.yaml gave the recording's session; None before it lists the session."""
    listed = load(project).sessions.get(session_key(project, input_file))
    return listed.uuid if listed is not None else None


def extract_recording(project: Project, input_file: str, opts: ExtractOptions, *, output_dir: str | None = None,
                      reporter: Reporter | None = None, probe=None, crop: Crop | None = None) -> steps.ExtractResult:
    """Extract ``input_file`` in ``project`` with ``opts``, as given.

    Its outputs go into ``output_dir`` when given (relative to the recording's folder), else into its
    session's folder in the project's ``aggregate_results/`` (``session_outputs``). A session
    ``moseq2-project.yaml`` lists keeps its uuid. ``probe`` is the recording's startup probe (``cached_probe``;
    measured by the extraction when None) and ``crop`` the project's output crop (``project_crop``; the
    recording's own when None). The record lists the project's ``config.yaml``, then what the extraction reads.
    """
    record = start_record("extract", opts, settings_files(project), project=project)
    if output_dir is None:
        output_dir = str(session_outputs(project, session_key(project, input_file)).folder)
    return steps.extract(input_file, output_dir, opts, uuid=_session_uuid(project, input_file), record=record,
                         reporter=reporter, probe=probe,
                         pixel_size_mm=crop.pixel_size_mm if crop is not None else None,
                         crop_size_px=crop.crop_size_px if crop is not None else None)


# ------------------------------------------------------------------------------- Setup


@dataclass(frozen=True)
class RecordingInfo:
    """One recording of a project, as Setup lists it."""

    #: The session key: the recording's path in the project.
    key: str
    #: The camera the recording shows (``kinect`` or ``azure``); None when it cannot be told.
    camera: str | None
    #: About how long the recording is, in minutes; None when it cannot be measured.
    minutes: float | None


def recordings_info(project: Project) -> list[RecordingInfo]:
    """Every recording of ``project``, included or left out, by key, with its camera and length.

    The recordings are those extraction covers (``included_recordings``) and those ``exclude`` leaves out; a
    recording whose extraction is kept after the recording was deleted has neither camera nor length. Nothing is
    written, and ``config.yaml`` is not needed.
    """
    out = []
    for key, recording in _recordings(project):
        if not recording.exists():
            out.append(RecordingInfo(key, None, None))
            continue
        try:
            minutes = recording_seconds(recording) / 60
        except Exception:  # noqa: BLE001 -- a recording that cannot be measured shows no length
            minutes = None
        out.append(RecordingInfo(key, _recording_camera(recording), minutes))
    return out


def _recording_camera(recording: Path) -> str | None:
    """The camera ``recording`` shows: a ``.dat`` or ``.tar.gz`` is a Kinect v2's, an ``.mkv`` an Azure Kinect's
    or Orbbec Femto's, and an ``.avi`` the camera its frame size belongs to
    (``moseq2_extract.depth.intrinsics.KNOWN_CAMERAS``)."""
    name = str(recording)
    if name.endswith((".tar.gz", ".tgz", ".dat")):
        return "kinect"
    if name.endswith(".mkv"):
        return "azure"
    from moseq2_extract.depth.intrinsics import KNOWN_CAMERAS
    from moseq2_extract.depth.reader import open_recording

    try:
        opened = open_recording(recording)
    except Exception:  # noqa: BLE001 -- a recording that cannot be read shows no camera
        return None
    camera = KNOWN_CAMERAS.get((opened.width, opened.height), (None, ""))[1]
    if camera == "kinect_v2":
        return "kinect"
    return "azure" if camera.startswith("azure") else None


def recording_keys(project: Project, names: Sequence[str]) -> list[str]:
    """The session keys of the recordings ``names`` (each a key, or a recording's path from the working folder).

    A name that is no recording of ``project`` raises ``ExpectedError`` saying which recordings the project has
    (W26).
    """
    known = [key for key, _ in _recordings(project)]
    keys = []
    for name in names:
        key = str(name) if str(name) in known else _key(project, name)
        if key not in known:
            raise ExpectedError(f"{name} is not a recording in this project. Its recordings are "
                                f"{in_sentence(known) or 'none'}.", items=known)
        keys.append(key)
    return keys


def set_up(folder: str | os.PathLike, *, settings: Mapping | None = None,
           reporter: Reporter | None = None) -> Project:
    """Start or update the project in ``folder`` (the Setup step): write its ``config.yaml`` when it has none,
    then save ``settings``, ``ProjectOptions`` settings, at its top level.

    A new ``config.yaml`` is written by ``generate_config``. A new project given no ``tethered`` takes what its
    included recordings show (``suggest_cable``), as Setup's Animals setting defaults to it: their startup probes
    are measured first, those not cached yet each with a status line (``measure_probes``).
    ``settings["exclude"]`` is the whole list of recordings left out, by session key; one that is no recording
    of the project, unless it was left out already, stops the step before anything is written
    (``recording_keys``). A folder holding a 1.5.0 project stops with ``OldProjectError``. Nothing else is
    written or measured.
    """
    project = Project.at(Path(folder))
    check_not_old(project.folder)
    settings = dict(settings or {})
    ProjectOptions.resolve(explicit=settings)
    if "exclude" in settings:
        before = set(read_exclude(project))
        named = [str(name) for name in settings["exclude"]]
        new = [name for name in named if name not in before]
        keys = dict(zip(new, recording_keys(project, new)))
        settings["exclude"] = list(dict.fromkeys(keys.get(name, name) for name in named))
    if not Path(project.config_file).is_file():
        if "tethered" not in settings:
            left_out = set(settings.get("exclude", ()))
            probes = measure_probes(project, reporter=reporter,
                                    recordings=[(key, path) for key, path in included_recordings(project)
                                                if key not in left_out])
            suggestion = suggest_cable(list(probes.values()))
            if suggestion is not None:
                settings["tethered"] = suggestion.tethered
        generate_config(str(project.config_file), overwrite=False)
    save_settings(project, ProjectOptions, settings)
    return project


# ------------------------------------------------------------------------------- the config file


def generate_config(output_file: str, *, overwrite: bool) -> Path:
    """Write the project config file ``output_file`` (``moseq2_extract.steps.generate_config``).

    A folder holding a 1.5.0 project stops with ``OldProjectError`` before anything is written.
    """
    check_not_old(dirname(abspath(output_file)))
    return steps.generate_config(output_file, overwrite=overwrite)
