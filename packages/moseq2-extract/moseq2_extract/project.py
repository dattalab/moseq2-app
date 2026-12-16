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
   ``extract`` section of ``config.yaml``, the ``computing.extract`` block, and,
   for an arena setting given with recordings named, those recordings' entries
   in ``session_config.yaml``. A setting saved to ``config.yaml`` reaches every
   recording whose entry holds no value of its own for it;
2. makes sure the project's head/tail detection is at hand
   (``ensure_head_tail_detection``), downloading the published classifier into
   the project folder the first time it is needed;
3. decides what the run will do (``plan``): every included recording is new,
   up to date, or to be redone and why. A recording whose entry holds a crop
   size other than ``config.yaml``'s is warned about (``crop_size_warning``):
   the crop size is the same for every recording, so it is extracted at the
   project's;
4. lists every planned recording as a session in ``moseq2-project.yaml``
   before any extraction starts, so no separate step lists them afterwards;
5. extracts what the plan says on this computer, one recording at a time with
   ``threads`` and ``compress_threads`` set to the cores it may use, a failure
   recorded and the rest extracted; or, on a SLURM cluster, writes each
   recording's job settings file in its session folder and submits one job per
   recording (``moseq2_common.slurm.submit``), each asking for ``JOB_CPUS``
   cores and running ``moseq2 run-job`` (``run_job``) through the Python that
   submitted it, and records the submission beside the recording's outputs
   (``SUBMITTED_FILE``: the job's id, when, the ``sbatch`` line run, the job's
   settings file and its log, ``JOB_LOG``). It returns once the jobs are
   submitted.

On a cluster, each job reports through a ``ProgressFileReporter`` into its
recording's ``PROGRESS_FILE``. ``cluster_runs`` reads the submission records,
the progress files and one ``squeue`` (then one ``sacct``) into where each
recording's job stands, how far it has got (whether its batches have begun,
and when its latest batches were done), and why one failed; a recording whose
job is queued or running is ``in progress`` in the plan, so a rerun neither
submits it again nor redoes it. ``stop`` cancels the jobs, and ``follow``
reports each job's changes until every one has ended. Nothing depends on the
process that submitted the jobs staying alive: a notebook opened later, or
``moseq2 extract`` run again, reads the same records.

Head/tail detection (``head_tail_detection``) is, in order: the classifier
``extract.flip_classifier`` names; the one trained in the project
(``TRAINED_FLIP_CLASSIFIER``); the published one for the project's ``animals``
and camera. ``extract_recording`` extracts one recording in the project, as a
job does, and ``find_roi`` finds one recording's arena.

``set_up(folder)`` is the Setup step, which ``moseq2 setup`` and the notebook's
Setup step call: it writes the folder's ``config.yaml`` when there is none,
making the folder a project, and saves the project's own settings (the camera,
the animals and the recordings left out). ``recordings_info`` lists every
recording with its camera and length, and ``head_tail_line`` says which
head/tail detection extraction will use, as Setup shows them.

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
import time
import urllib.request
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import datetime
from os.path import abspath, basename, dirname
from pathlib import Path
from uuid import uuid4

import h5py

from moseq2_common.bookkeeping import Session, load, relative_path, resolve_path, update
from moseq2_common.computing import available_cores, gigabytes, hours
from moseq2_common.errors import ExpectedError, StepStopped
from moseq2_common.options import arena_fields, check_top_level, read_config, read_settings, save_settings, \
    setting_fields, setting_named
from moseq2_common.project import Project, check_not_old, lock_holder, read_exclude, session_key, settings_files, \
    step_lock
from moseq2_common.reading import once
from moseq2_common.records import start_record
from moseq2_common.report import ProgressFileReporter, Reporter, checkpoint, read_progress, reporting, working_on
from moseq2_common.slurm import JobState, SubmitError, cancel, job_command, job_settings_file, job_states, \
    sbatch_command, submit
from moseq2_common.trained import TRAINED_MODEL, restore_learned_settings, trained
from moseq2_common.up_to_date import Judged, Output, Reason, Setting, Step, Walk, named, walk_for
from moseq2_common.yaml import dump_block_yaml, read_yaml
from moseq2_extract import steps
from moseq2_extract.helpers.extract import EXTRACTION_BAR, extraction_summary, failure_lines
from moseq2_extract.options import (
    EXTRACT_STAGE,
    DiagnosticsOptions,
    ExtractComputing,
    ExtractOptions,
    ProjectOptions,
    RecordingsOptions,
    RoiOptions,
)
from moseq2_extract.recordings import find_recordings, project_keys, session_outputs
from moseq2_extract.session_config import PROJECT_WIDE, extract_settings, own_values, read_entries, \
    recording_entry, recording_options, save_entry
from moseq2_extract.setup import CAMERA_PRESETS, project_camera
from moseq2_extract.util import camera_for, filter_warnings

__all__ = ["AZURE_NOTE", "DOWNLOAD_LINE", "IMPLANTS", "JOB_CPUS", "JOB_LOG", "JOB_NAME", "PROGRESS_FILE",
           "SETTING_LINE", "STALLED_AFTER", "SUBMITTED_FILE", "TRAINED_FLIP_CLASSIFIER", "TRAINED_LINE", "ExtractRun",
           "HeadTail", "HeadTailDownloadError", "PlannedRecording", "RecordingInfo", "RecordingRun", "cluster_runs",
           "crop_size_warning", "detection_line", "ensure_head_tail_detection", "extract", "extract_recording",
           "find_roi", "follow", "generate_config", "head_tail_detection", "head_tail_line", "included_recordings",
           "plan", "published_classifier", "recording_keys", "recordings_info", "run_job", "set_up", "stop"]

#: The head/tail classifier trained in a project (the flip-classifier notebook), in the project folder.
TRAINED_FLIP_CLASSIFIER = "flip_classifier_trained.pkl"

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


# ------------------------------------------------------------------------------- head/tail detection


@dataclass(frozen=True)
class HeadTail:
    """The head/tail detection a project's extractions use."""

    #: ``setting`` (``extract.flip_classifier``), ``trained`` (``TRAINED_FLIP_CLASSIFIER``) or ``published``.
    source: str
    #: The classifier file; a published one may not be downloaded yet.
    path: Path
    #: What it detects, as messages name it: ``adult C57 mice``, ``your trained classifier``.
    label: str
    #: Where a published classifier downloads from; None for the others.
    url: str | None = None


#: The published classifier for each camera and ``animals``. Other animals get adult C57 detection, and an
#: Azure camera gets its one classifier for every choice.
_PUBLISHED = {
    ("kinect", "c57"): "adult male c57s (K2)",
    ("kinect", "other"): "adult male c57s (K2)",
    ("kinect", "fiber"): "large mice with fibers (K2)",
    ("kinect", "inscopix"): "mice with Inscopix cables (K2)",
    ("azure", "c57"): "adult male c57s (Azure)",
    ("azure", "other"): "adult male c57s (Azure)",
    ("azure", "fiber"): "adult male c57s (Azure)",
    ("azure", "inscopix"): "adult male c57s (Azure)",
}

#: The animals each ``animals`` choice detects, as messages name them.
_DETECTS = {"c57": "adult C57 mice", "other": "adult C57 mice", "fiber": "large mice with fiber implants",
            "inscopix": "mice with Inscopix cables"}


#: The published head/tail classifier could not be downloaded (W18), as the file layer's download raises it too.
HeadTailDownloadError = steps.HeadTailDownloadError

#: What a step says while it downloads the published head/tail classifier, the first time one is needed.
DOWNLOAD_LINE = "Getting head/tail detection for {label} (first time only)…"


def head_tail_detection(project: Project) -> HeadTail:
    """The head/tail detection ``project``'s extractions use; nothing is downloaded.

    ``extract.flip_classifier`` when set (a relative path is relative to the project folder); else the
    project's trained classifier, ``TRAINED_FLIP_CLASSIFIER``, when it exists; else the published classifier
    for the project's ``animals`` and camera (``camera_type``, or the camera its recordings show when that is
    ``auto``), in the project folder under its published name.
    """
    config = extract_settings(project.config_file) if Path(project.config_file).is_file() else {}
    given = config.get("flip_classifier")
    if given:
        path = Path(given)
        if not path.is_absolute() and (Path(project.folder) / path).exists():
            path = Path(project.folder) / path
        return HeadTail("setting", path, path.name)
    trained = Path(project.folder) / TRAINED_FLIP_CLASSIFIER
    if trained.is_file():
        return HeadTail("trained", trained, "your trained classifier")
    camera, animals = _camera_and_animals(project)
    url = steps.FLIP_CLASSIFIERS[published_classifier(camera, animals)]
    return HeadTail("published", Path(project.folder) / basename(url), _DETECTS[animals], url)


def published_classifier(camera: str, animals: str) -> str:
    """The published head/tail classifier for ``camera`` (``kinect`` or ``azure``; ``k2`` and ``realsense`` count
    as ``kinect``) and ``animals``: its name in ``moseq2_extract.steps.FLIP_CLASSIFIERS``."""
    return _PUBLISHED[({"k2": "kinect", "realsense": "kinect"}.get(camera, camera), animals)]


def _project_settings(project: Project) -> ProjectOptions:
    """The project's own settings (``config.yaml``'s top level); their defaults without a ``config.yaml``."""
    return ProjectOptions.resolve(read_settings(project.config_file, ProjectOptions, stage_classes=())
                                  if Path(project.config_file).is_file() else {})


def _camera_and_animals(project: Project) -> tuple[str, str]:
    """The camera head/tail detection is picked for (``kinect`` or ``azure``: ``camera_type``, or the camera the
    recordings show when that is ``auto``) and the project's ``animals``."""
    settings = _project_settings(project)
    camera = {"k2": "kinect", "realsense": "kinect"}.get(settings.camera_type, settings.camera_type)
    if camera == "auto":
        camera = project_camera(project.folder)
    return camera, settings.animals


#: The animals with implants, which have no head/tail detection of their own for an Azure camera.
IMPLANTS = ("fiber", "inscopix")

#: Head/tail detection's line when the project's trained classifier is used in place of the Animals choice (W19).
TRAINED_LINE = "Head/tail detection: your trained classifier, used in place of the Animals choice."

#: Head/tail detection's line when ``extract.flip_classifier`` names the classifier.
SETTING_LINE = ("Head/tail detection: the classifier the extraction settings name, used in place of the Animals "
                "choice.")

#: What Setup says of implant animals on an Azure camera, for which no classifier of their own is published.
AZURE_NOTE = ("There's no version of this for Azure Kinect or Orbbec Femto cameras yet, so MoSeq2 would use the "
              "one for adult C57 mice.")


def detection_line(animals: str) -> str:
    """Head/tail detection's line for the published classifier of ``animals``."""
    return f"Head/tail detection: {_DETECTS[animals]}."


def head_tail_line(project: Project) -> str:
    """What Setup says about ``project``'s head/tail detection: the trained classifier or the setting used in place
    of the Animals choice; for implant animals on an Azure camera, that there is no version for that camera
    (``AZURE_NOTE``); else the animals the published classifier detects."""
    detection = head_tail_detection(project)
    if detection.source == "trained":
        return TRAINED_LINE
    if detection.source == "setting":
        return SETTING_LINE
    camera, animals = _camera_and_animals(project)
    if camera == "azure" and animals in IMPLANTS:
        return AZURE_NOTE
    return detection_line(animals)


def ensure_head_tail_detection(project: Project, *, reporter: Reporter | None = None) -> HeadTail:
    """``head_tail_detection(project)``, downloading a published classifier into the project folder when it is
    not there yet. A download that fails raises ``HeadTailDownloadError`` and leaves nothing behind."""
    with reporting(reporter) as reporter:
        detection = head_tail_detection(project)
        if detection.source != "published" or detection.path.is_file():
            return detection
        reporter.status(DOWNLOAD_LINE.format(label=detection.label))
        partial = detection.path.with_name(f".{detection.path.name}.partial")
        try:
            urllib.request.urlretrieve(detection.url, partial)
            os.replace(partial, detection.path)
        except Exception as error:  # noqa: BLE001 -- every failed download is the same problem to the person
            if partial.exists():
                partial.unlink()
            raise HeadTailDownloadError(
                f"The download didn't finish ({error}). The arena tool's previews and extraction can't run "
                "without it.",
                title=f"Couldn't get head/tail detection for {detection.label}",
                fix="check this computer's internet connection, then run this cell again.",
                command_line_fix="check this computer's internet connection and run the command again.",
                help_page="Why do you need to know what my animals are?") from error
        return detection


# ------------------------------------------------------------------------------- what a run will do


@dataclass(frozen=True)
class PlannedRecording:
    """What a run will do with one recording."""

    #: The session key: the recording's path in the project.
    key: str
    recording: Path
    #: ``new`` (not extracted), ``redo``, ``done`` (up to date) or ``in progress``.
    plan: str
    #: Why it is redone, as its row says it ("its arena was adjusted"); empty otherwise.
    reason: str = ""
    #: The settings that changed, when that is the reason, for a row's tooltip and the command line.
    changed: tuple = ()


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


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool):
        return float(a) == float(b)
    return a == b


def _plain(value):
    return [_plain(v) for v in value] if isinstance(value, (list, tuple)) else value


#: The settings the camera sets when ``camera_type`` is ``auto`` (``moseq2_extract.util.CAMERA_DEFAULTS``).
_CAMERA_SET = ("camera_type", "bg_roi_weights", "pixel_format", "movie_dtype")

#: Settings never compared with a record: those a run sets itself (the head/tail classifier, compared as
#: detection, and the skip a project's extraction always turns off), and those that change no extraction (the
#: check movie written beside it, and what happens to a ``.dat`` recording afterwards). ``chunk_size`` is
#: compared: extraction filters each chunk on its own, so another size can change the frames at chunk edges.
_NOT_COMPARED = ("flip_classifier", "skip_completed", "write_movie", "compress", "compress_chunk_size", "delete")


def _compared(resolved: ExtractOptions, recorded: Mapping, entry: Mapping) -> list[Setting]:
    """The settings an extraction is compared on (``moseq2_common.up_to_date.Setting``), as ``resolved`` holds them
    now, leaving out the one-run switches and what extraction detects: the floor's depth range unless it is set by
    hand, and the camera's settings when the camera is told from the recording (``auto``, or a recording that
    showed another camera than the one stated). A setting the recording's arena entry holds is shown as the
    arena's."""
    names = [name for name in setting_fields(ExtractOptions) if name not in _NOT_COMPARED]
    if not resolved.manual_set_depth_range:
        names.remove("bg_roi_depth_range")
    if resolved.camera_type == "auto" or recorded.get("camera_type") not in (None, resolved.camera_type):
        names = [name for name in names if name not in _CAMERA_SET]
    values = resolved.as_dict()
    return [Setting(name, ARENA_SHOWN.format(name=name) if name in entry else setting_named(ExtractOptions, name),
                    values[name])
            for name in names]


def _recorded_input(record: Mapping, path: Path) -> Mapping | None:
    target = os.path.abspath(path)
    for entry in record.get("inputs") or ():
        if isinstance(entry, Mapping) and entry.get("path") == target:
            return entry
    return None


def _detection_changed(record: Mapping, detection: HeadTail, walk: Walk) -> bool:
    used = (record.get("options") or {}).get("flip_classifier")
    if not used or Path(str(used)).name != detection.path.name:
        return True
    entry = _recorded_input(record, Path(str(used)))
    if entry is None or not detection.path.is_file() or not isinstance(entry.get("fingerprint"), Mapping):
        return False
    return not walk.unchanged(entry, detection.path)


def _recording_changed(record: Mapping, recording: Path, walk: Walk) -> bool:
    if not recording.exists():
        return False  # moved to cold storage: its extraction stays as it is
    entry = _recorded_input(record, recording)
    if entry is None or not isinstance(entry.get("fingerprint"), Mapping):
        return False
    return not walk.unchanged(entry, recording)


def _redo_reason(changed: Sequence[str], entry: Mapping) -> str:
    if changed and all(name in entry for name in changed):
        return "its arena was adjusted"
    if len(changed) == 1:
        return f"{changed[0]} changed"
    return f"{len(changed)} settings changed"


#: How a reason shows a setting the recording's arena entry holds (Claude's draft).
ARENA_SHOWN = "the arena's `{name}`"
#: Why a recording is redone, as its row in "What this run will do" says it.
RECORDING_CHANGED = "the recording changed since it was extracted"
DETECTION_CHANGED = "its head/tail detection changed"
#: Extract's reasons, each said of the recordings it holds for, as the steps after it say them (Claude's drafts,
#: for John). ``{names}`` are the recordings; ``{was}`` is "was" or "were".
NEW_REASON = "{names} {isnt} extracted yet"
NO_RECORD_REASON = "nothing records how {names} {was} extracted"
RECORDING_REASON = "{names} changed since {it} {was} extracted"
DETECTION_REASON = "the head/tail detection changed since {names} {was} extracted"
SETTINGS_REASON = "the extraction settings changed since {names} {was} extracted: {changes}"


def _recording_outputs(project: Project, walk: Walk, recordings: Sequence[str] | None = None) -> tuple[dict, list]:
    """Each included recording, with its extraction as the judgement compares it (``moseq2_common.up_to_date``):
    its ``results.h5`` and its record, against the recording itself, the head/tail detection resolved now and its
    options as resolved now (``config.yaml``, its entry in ``session_config.yaml``); in progress while its cluster
    job is queued or running. ``recordings`` (paths or session keys) are listed too when they are not included.
    With where each recording's cluster job stands (``cluster_runs``). Inside the walk's reading block, so each
    file is read once (``Walk.reading``)."""
    with walk.reading():
        return _recording_outputs_read(project, walk, recordings)


def _recording_outputs_read(project: Project, walk: Walk, recordings: Sequence[str] | None) -> tuple[dict, list]:
    runs = _runs(project)
    detection = head_tail_detection(project)
    search = _search(project)
    excluded = set(read_exclude(project))
    listed = {key: path for key, path in _recordings(project, search) if key not in excluded}
    for name in recordings or ():
        key = _key(project, name)
        listed.setdefault(key, Path(project.folder) / key)
    everything = set(listed) | set(once("project keys", abspath(project.folder), lambda: project_keys(project)))
    config = extract_settings(project.config_file)
    entries = read_entries(project)
    outputs = []
    for key, recording in sorted(listed.items()):
        entry = recording_entry(project, recording, entries, quiet=True)  # the run says what it ignores, once
        resolved = recording_options(config, entry)
        label = walk.label(key)

        def check(record, recording=recording):
            found = []
            if _recording_changed(record, recording, walk):
                found.append(Reason("recording changed", (), RECORDING_CHANGED, "extract", short=RECORDING_CHANGED))
            elif _detection_changed(record, detection, walk):
                found.append(Reason("detection", (), DETECTION_CHANGED, "extract", short=DETECTION_CHANGED))
            return found

        outputs.append((recording, Output(
            path=session_outputs(project, key, keys=everything).h5, noun=f"the extraction of {label}",
            since=f"{label} was extracted", name=key, whose="the extraction settings",
            settings=lambda recorded, resolved=resolved, entry=entry: _compared(resolved, recorded, entry),
            check=check, running=key in runs and runs[key].live)))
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
        names = named([walk.label(name) for name in keys], len(included))
        words = {"names": names, "was": "was" if one else "were", "isnt": "isn't" if one else "aren't",
                 "it": "it" if one else "they", "changes": detail}
        template = {"added": NEW_REASON, "no record": NO_RECORD_REASON, "recording changed": RECORDING_REASON,
                    "detection": DETECTION_REASON, "settings": SETTINGS_REASON}.get(kind)
        if template is None:
            continue
        reasons.append(Reason(kind, ("extract", kind, detail, tuple(keys)), template.format(**words), "extract",
                              detail=detail))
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


def _counts(project: Project, judged: Judged) -> str:
    """Extract's line (W57): its plan's counts, extracted, new, to redo and in progress, each left out at zero. While
    a run on this computer holds Extract's lock, every recording not extracted yet or to redo is in progress, as a
    recording whose cluster job is queued or running is."""
    counts = {"current": 0, "none": 0, "stale": 0, "running": 0}
    here = isinstance(judged.running, Mapping)
    for state in judged.outputs.values():
        counts["running" if here and state.state in ("none", "stale") else state.state] += 1
    parts = [(counts["current"], "extracted"), (counts["none"], "new"), (counts["stale"], "to redo"),
             (counts["running"], "in progress")]
    text = ", ".join(f"{n} {what}" for n, what in parts if n)
    return f"{text}." if text else EXTRACT_NONE


#: Extract as the judgement of whether each step's output is up to date reads it (``moseq2_common.up_to_date``).
DECLARED_STEPS = (Step("extract", (), _outputs, per_recording=True, running=_running, combine=_grouped,
                       text=_counts),)

#: What a row of "What this run will do" says, by the state the judgement gives the recording.
_PLANS = {"none": "new", "stale": "redo", "current": "done", "running": "in progress"}


def plan(project: Project, *, recordings: Sequence[str] | None = None) -> list[PlannedRecording]:
    """What a run of extraction in ``project`` would do with each included recording, by key, from the judgement
    of each one's extraction (``moseq2_common.up_to_date``).

    ``in progress`` (its reason says how the job stands): its cluster job is queued or running
    (``cluster_runs``). ``new``: it has no ``results.h5``. ``redo`` (with its reason): its extraction carries
    no readable record (``NO_RECORD``); the recording changed since it was extracted (a recording that is gone
    is not a change); the head/tail detection now resolved differs from the one it used; or its options as
    resolved now (``config.yaml``, its entry in ``session_config.yaml``) differ from the record's in a setting
    that is not detected or a one-run switch. ``done`` otherwise. ``recordings`` (paths or session keys) are
    listed too when they are not included, as recordings to extract. Nothing is written or downloaded.
    """
    walk = walk_for(project)
    runs, outputs = _recording_outputs(project, walk, recordings)
    entries = read_entries(project)
    out = []
    for recording, output in outputs:
        state = walk.output(output, "extract")
        if state.state == "running":
            out.append(PlannedRecording(output.name, recording, "in progress", _how_it_stands(runs[output.name])))
            continue
        if state.state != "stale":
            out.append(PlannedRecording(output.name, recording, _PLANS[state.state]))
            continue
        first = state.reasons[0]
        if first.kind == "no record":
            out.append(PlannedRecording(output.name, recording, "redo", NO_RECORD))
        elif first.kind == "settings":
            entry = recording_entry(project, recording, entries, quiet=True)
            out.append(PlannedRecording(output.name, recording, "redo", _redo_reason(first.changed, entry),
                                        first.changed))
        else:
            out.append(PlannedRecording(output.name, recording, "redo", first.short))
    return out


def _key(project: Project, name: str | os.PathLike) -> str:
    """The session key of a recording named by its path (from the working folder) or by its key."""
    path = Path(name)
    if not path.is_absolute() and not path.exists() and (Path(project.folder) / path).exists():
        return Path(name).as_posix()
    return session_key(project, path)


def redo_line(planned: PlannedRecording) -> str:
    """What the command line says about a recording the run extracts again."""
    if planned.reason == NO_RECORD:
        return (f"{planned.key}: extracted again, because nothing records how its extraction was made (an older "
                "MoSeq2, `moseq2 standalone` or a hand copy made it).")
    reason = planned.reason
    if len(planned.changed) > 1:
        reason += f" ({', '.join(planned.changed)})"
    return f"{planned.key}: extracted again, because {reason}."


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


def save_extract_settings(project: Project, settings: Mapping, recordings: Sequence[str] | None = None) -> None:
    """Save ``settings`` typed for a run of extraction: each where it belongs.

    Extraction's settings go to ``config.yaml``'s ``extract`` section (``camera_type`` to its top level), its
    computing settings to ``computing.extract``. With ``recordings`` named, an arena setting goes instead to
    each named recording's entry in ``session_config.yaml``, kept with the entry's other settings, and left out
    of the entry when it equals ``config.yaml``'s (``save_entry``), so the recording follows the project. A typed
    ``bg_roi_depth_range`` is saved with ``manual_set_depth_range`` on, unless that is typed too, so the range
    is used as given. One-run switches are not saved. A setting no extraction class declares raises
    ``TypeError``.
    """
    remaining = dict(settings)
    if "bg_roi_depth_range" in remaining:
        # a range typed is used as given (moseq2_extract.options, RoiOptions.resolve)
        remaining.setdefault("manual_set_depth_range", True)
    if recordings:
        arena = {name: remaining.pop(name) for name in list(remaining) if name in arena_fields(ExtractOptions)}
        if arena:
            entries = read_entries(project)
            for name in recordings:
                key = _key(project, name)
                save_entry(project, key, {**entries.get(key, {}), **_yaml_values(arena)})
    for cls in _SAVED_CLASSES:
        mine = {name: remaining.pop(name) for name in list(remaining) if name in {f.name for f in fields(cls)}}
        if mine:
            save_settings(project, cls, mine)
    if remaining:
        raise TypeError(f"Extraction has no setting {', '.join(map(repr, sorted(remaining)))}.")


def _yaml_values(values: Mapping) -> dict:
    return {name: list(value) if isinstance(value, tuple) else value for name, value in values.items()}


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


def _options(project: Project, targets: Sequence[PlannedRecording], detection: HeadTail, threads: int) -> dict:
    """Each target's options: ``config.yaml``, its entry, then the run's own: its head/tail detection, no
    skip, and ``threads`` for reading and compressing."""
    config = extract_settings(project.config_file)
    entries = read_entries(project)
    return {item.key: replace(recording_options(config, recording_entry(project, item.recording, entries)),
                              flip_classifier=str(detection.path), skip_completed=False, threads=threads,
                              compress_threads=threads)
            for item in targets}


class _OneRecording:
    """The run's reporter while one recording is extracted: its chunk bar is the recording's own, labelled
    with its session key, so a GUI draws it in that recording's row."""

    def __init__(self, reporter: Reporter, key: str):
        self._reporter = reporter
        self._key = key

    def status(self, text: str) -> None:
        self._reporter.status(text)

    def warning(self, text: str) -> None:
        self._reporter.warning(text)

    def progress(self, label: str, total: int | None = None, *, unit: str = ""):
        return self._reporter.progress(self._key if label == EXTRACTION_BAR else label, total, unit=unit)

    def stop_requested(self) -> bool:
        return self._reporter.stop_requested()


def extract(project: Project, *, recordings: Sequence[str] | None = None, settings: Mapping | None = None,
            reporter: Reporter | None = None) -> ExtractRun:
    """Run the Extract step in ``project`` (module docstring): save ``settings``, then extract what the plan
    says, or every recording in ``recordings`` (paths or session keys) whatever its plan.

    A recording whose cluster job is queued or running is left to its job, named or not. Locally, a recording
    that fails is recorded in the run's ``failed`` and the rest are extracted, and the last status line is the
    run's summary. A stop the reporter asks for raises ``StepStopped`` at the next chunk, leaving the recording
    being extracted as it was. On a cluster, each recording's job is submitted and recorded, and the run
    returns; a job ``sbatch`` refuses raises ``SubmitError`` (W16), the jobs submitted before it staying
    submitted.
    """
    with reporting(reporter) as reporter:
        check_not_old(project.folder)
        with step_lock(project, "extract"):
            if settings:
                save_extract_settings(project, settings, recordings)
            detection = ensure_head_tail_detection(project)
            search = _search(project)
            for line in search.report().splitlines():
                if line in search.warnings():
                    reporter.warning(line.removeprefix("Warning: "))
                else:
                    reporter.status(line)
            planned = plan(project, recordings=recordings)
            for line in _project_wide_warnings(project, planned):
                reporter.warning(line)
            named = {_key(project, name) for name in recordings} if recordings is not None else None
            targets = [p for p in planned if p.plan != "in progress"
                       and (p.key in named if named is not None else p.plan in ("new", "redo"))]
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
            computing = _computing(project)
            if computing.cluster_type == "slurm":
                return _submit(project, targets, detection, computing, uuids, up_to_date, reporter)
            return _extract_here(project, targets, detection, computing, up_to_date, reporter)


def _by(size) -> str:
    return " × ".join(str(n) for n in size) if isinstance(size, (list, tuple)) else str(size)


def crop_size_warning(project: Project, key: str, held, crop_size) -> str:
    """What Extract says about recording ``key``, whose entry in ``session_config.yaml`` holds the crop size
    ``held`` while ``config.yaml``'s, which it is extracted at, is ``crop_size``."""
    return (f"{key}'s entry in {project.session_config_file} holds a crop size of {_by(held)}, but the crop size is "
            f"the same for every recording, so it is extracted at the project's {_by(crop_size)}. To fix it, save its "
            "arena again in the Arena tool, or delete crop_size from that entry.")


def _project_wide_warnings(project: Project, planned: Sequence[PlannedRecording]) -> list[str]:
    """``crop_size_warning`` for each planned recording whose entry holds a crop size other than
    ``config.yaml``'s."""
    crop_size = recording_options(extract_settings(project.config_file), None).crop_size
    held = own_values(read_entries(project), [p.key for p in planned], PROJECT_WIDE).get("crop_size", {})
    return [crop_size_warning(project, key, value, crop_size) for key, value in held.items()
            if not _same(_plain(value), _plain(crop_size))]


def _extract_here(project, targets, detection, computing, up_to_date, reporter) -> ExtractRun:
    cores = computing.cores or available_cores()
    options = _options(project, targets, detection, cores)
    extracted, failed = [], {}
    for item in targets:
        try:
            with working_on(item.key), reporting(_OneRecording(reporter, item.key)):
                _extract_recording(project, str(item.recording), options[item.key])
        except StepStopped:
            raise
        except Exception as error:  # noqa: BLE001 -- recorded, and the rest are extracted
            _failed(reporter, item, error, failed)
        else:
            extracted.append(item.key)
    reporter.status(extraction_summary(len(targets) + len(up_to_date), len(up_to_date),
                                       [(str(p.recording), failed[p.key]) for p in targets if p.key in failed]))
    return ExtractRun(extracted=extracted, failed=failed, up_to_date=up_to_date, jobs={})


def _failed(reporter, item, error, failed):
    """Record that ``item`` failed with ``error`` and say so (``failure_lines``)."""
    for line in failure_lines(item.key, error, item.recording):
        reporter.status(line)
    failed[item.key] = error


@filter_warnings
def _extract_recording(project, recording, opts):
    """``extract_recording`` with the warning filters a project's extraction runs under."""
    return extract_recording(project, recording, opts)


def job_hours(recording: str | os.PathLike) -> int:
    """The time a cluster job asks for to extract ``recording``, in whole hours: three times the recording's
    length, rounded up, at least one. A recording whose length cannot be read gets the one hour, and its job
    stops early on the problem extraction finds."""
    try:
        seconds = recording_seconds(recording)
    except Exception:  # noqa: BLE001 -- the job reports what is wrong with the recording
        seconds = 0
    return max(1, math.ceil(3 * seconds / 3600))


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


def _submit(project, targets, detection, computing, uuids, up_to_date, reporter) -> ExtractRun:
    """Submit one job per target and record it beside the recording's outputs (module docstring, step 5)."""
    options = _options(project, targets, detection, JOB_CPUS)
    folder = str(Path(project.folder).absolute())
    jobs = {}
    everything = {p.key for p in targets} | set(load(project).sessions)
    submitted = _now()
    for item in targets:
        session_folder = session_outputs(project, item.key, keys=everything).folder
        session_folder.mkdir(parents=True, exist_ok=True)
        # what an earlier job of this recording left would otherwise speak for the new one
        for earlier in (PROGRESS_FILE, SUBMITTED_FILE):
            (session_folder / earlier).unlink(missing_ok=True)
        job_file = options[item.key].to_yaml(job_settings_file(session_folder, "extract"), job={
            "project": folder, "session": item.key, "uuid": uuids[item.key], "recording": item.key,
            "cpus": JOB_CPUS})
        wall_time = computing.wall_time
        if wall_time == "auto":
            wall_time = f"{job_hours(item.recording)}:00:00"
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
    return ExtractRun(extracted=[], failed={}, up_to_date=up_to_date, jobs=jobs)


# ------------------------------------------------------------------------------- jobs on a cluster


@dataclass(frozen=True)
class RecordingRun:
    """Where one recording's cluster job stands (``cluster_runs``)."""

    key: str
    job_id: str
    #: ``queued``, ``running``, ``done``, ``failed`` or ``cancelled``.
    state: str
    #: Chunks extracted, and the recording's chunks, as its progress file last said; None before it says.
    done: int | None = None
    total: int | None = None
    #: Whether its progress file says the chunks have begun; False while the job sets up (the background, the
    #: arena) or has written no progress file yet.
    counting: bool = False
    #: When the chunks began and when the latest were done, as its progress file last said: ``(seconds, done)``
    #: pairs (``moseq2_common.report.mark_step``).
    step_times: tuple = ()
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


def _counts(progress: Mapping | None, before: RecordingRun | None, job_id: str) -> dict:
    """How far the job has got (``done``, ``total``, ``counting``, ``step_times``) and when that was written
    (``updated``), from ``progress``, unless the run seen before, of the same job, was read from a newer file: a
    progress file read through a cache may be older than the last one seen, or missing. A progress file without
    ``counting`` has begun counting once it has a total."""
    same = before is not None and before.job_id == job_id
    kept = dict(done=before.done, total=before.total, updated=before.updated, counting=before.counting,
                step_times=before.step_times) if same else None
    if progress is None:
        return kept or dict(done=None, total=None, updated=None, counting=False, step_times=())
    if same and before.updated:
        newer, older = _when(before.updated), _when(progress.get("updated"))
        if newer is not None and (older is None or older < newer):
            return kept
    return dict(done=progress.get("done"), total=progress.get("total"), updated=progress.get("updated"),
                counting=bool(progress.get("counting", progress.get("total") is not None)),
                step_times=_step_times(progress.get("step_times") or ()))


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
        counts = _counts(read, before, job_id)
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
        return f"running as job {run.job_id} ({round(100 * (run.done or 0) / run.total)}% done)"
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

    The file's ``extract`` section and ``camera_type`` are the recording's settings; its ``job:`` block names
    the project, the recording (relative to the project) and the cores the job asked for, which reading and
    compressing use. The outputs go into the recording's session folder with the uuid
    ``moseq2-project.yaml`` lists for it. What it does is reported to ``reporter`` (the job's log) and, through
    a ``ProgressFileReporter``, into ``PROGRESS_FILE`` beside the settings file, its chunks counted and how it
    ended said, an expected error's message and fix included.
    """
    with reporting(reporter) as reporter:
        progress = ProgressFileReporter(Path(job_file).parent / PROGRESS_FILE, bar=EXTRACTION_BAR, also=reporter)
        with progress, reporting(progress):
            return _run_job(job_file)


def _run_job(job_file):
    data = read_config(job_file)
    check_top_level(job_file, data)
    job = data.get("job") or {}
    project = Project.at(job["project"])
    cpus = int(job.get("cpus") or JOB_CPUS)
    opts = ExtractOptions.resolve(config=read_settings(job_file, ExtractOptions, stage_classes=EXTRACT_STAGE),
                                  explicit={"threads": cpus, "compress_threads": cpus})
    return extract_recording(project, str(Path(job["project"]) / job["recording"]), opts)


# ------------------------------------------------------------------------------- one recording


def _full_path(project: Project, name: str | os.PathLike) -> str:
    """The full path of a recording named by its path from the working folder or by its path in the project (its
    session key), as ``extract`` reads the recordings named to it: a relative ``name`` that is no file from the
    working folder but is one in the project folder is the project's."""
    path = Path(name)
    if not path.is_absolute() and not path.exists() and (Path(project.folder) / path).exists():
        return abspath(Path(project.folder) / path)
    return abspath(path)


def find_roi(project: Project, input_file: str, opts: RoiOptions, *,
             output_dir: str | None = None, reporter: Reporter | None = None) -> steps.FindRoiResult:
    """Find the arena and background of ``input_file`` in ``project``; write the background and arena images.

    ``input_file`` is the recording's path from the working folder, or its path in the project (its session
    key); the file layer is given its full path. The images go into ``output_dir`` when given, else into the
    recording's session folder in the project's ``aggregate_results/``, where ``extract`` writes its outputs.
    The record lists the recording, then the project's ``config.yaml`` and ``session_config.yaml``. A MoSeq2
    1.5.0 project stops with ``OldProjectError`` before anything is written.
    """
    check_not_old(project.folder)
    input_file = _full_path(project, input_file)
    record = start_record("find-roi", opts, [input_file, *settings_files(project)], project=project)
    if output_dir is None:
        output_dir = str(session_outputs(project, session_key(project, input_file)).folder)
    return steps.find_roi(input_file, output_dir, opts, record=record, reporter=reporter)


def _session_uuid(project, input_file):
    """The uuid moseq2-project.yaml gave the recording's session; None before it lists the session."""
    listed = load(project).sessions.get(session_key(project, input_file))
    return listed.uuid if listed is not None else None


def extract_recording(project: Project, input_file: str, opts: ExtractOptions, *,
                      output_dir: str | None = None, reporter: Reporter | None = None) -> steps.ExtractResult:
    """Extract ``input_file`` in ``project`` with ``opts``, as given.

    Its outputs go into ``output_dir`` when given (relative to the recording's folder), else into its
    session's folder in the project's ``aggregate_results/`` (``session_outputs``). A session
    ``moseq2-project.yaml`` lists keeps its uuid. The record lists the project's ``config.yaml`` and
    ``session_config.yaml``, then what the extraction reads.
    """
    record = start_record("extract", opts, settings_files(project), project=project)
    if output_dir is None:
        output_dir = str(session_outputs(project, session_key(project, input_file)).folder)
    return steps.extract(input_file, output_dir, opts, uuid=_session_uuid(project, input_file), record=record,
                         reporter=reporter)


# ------------------------------------------------------------------------------- Setup


@dataclass(frozen=True)
class RecordingInfo:
    """One recording of a project, as Setup lists it."""

    #: The session key: the recording's path in the project.
    key: str
    #: The camera the recording shows (``kinect``, ``azure`` or ``realsense``); None when it cannot be told.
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
    """The camera ``recording`` shows, as extraction tells it with ``camera_type: auto``."""
    if str(recording).endswith((".tar.gz", ".tgz")):
        return "kinect"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return camera_for({"camera_type": "auto"}, str(recording))
    except Exception:  # noqa: BLE001 -- a recording that cannot be read shows no camera
        return None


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
            raise ExpectedError(f"{name} is not a recording in this project. Its recordings are: "
                                f"{', '.join(known) or 'none'}.")
        keys.append(key)
    return keys


def set_up(folder: str | os.PathLike, *, settings: Mapping | None = None) -> Project:
    """Start or update the project in ``folder`` (the Setup step): write its ``config.yaml`` when it has none,
    then save ``settings``, ``ProjectOptions`` settings, at its top level.

    A new ``config.yaml`` is written by ``generate_config`` for the camera ``settings`` names (``auto`` when it
    names none, or one with no preset), so it holds that camera's preset settings. ``settings["exclude"]`` is the
    whole list of recordings left out, by session key; one that is no recording of the project, unless it was
    left out already, stops the step before anything is written (``recording_keys``). When ``settings`` go back to
    learning the syllables (``trained_model`` None where a model was named), the settings a PCA copied from that
    model wrote into the ``pca`` section are put back (``moseq2_common.trained.restore_learned_settings``). A
    folder holding a 1.5.0 project stops with ``OldProjectError``. Nothing else is written, and nothing is
    downloaded.
    """
    project = Project.at(Path(folder))
    check_not_old(project.folder)
    settings = dict(settings or {})
    ProjectOptions.resolve(explicit=settings)
    back_to_learning = TRAINED_MODEL in settings and not settings[TRAINED_MODEL] and \
        Path(project.config_file).is_file() and trained(project) is not None
    if "exclude" in settings:
        before = set(read_exclude(project))
        named = [str(name) for name in settings["exclude"]]
        new = [name for name in named if name not in before]
        keys = dict(zip(new, recording_keys(project, new)))
        settings["exclude"] = list(dict.fromkeys(keys.get(name, name) for name in named))
    if not Path(project.config_file).is_file():
        camera = settings.get("camera_type", "auto")
        generate_config(str(project.config_file), camera if camera in CAMERA_PRESETS else "auto", overwrite=False)
    save_settings(project, ProjectOptions, settings)
    if back_to_learning:
        restore_learned_settings(project)
    return project


# ------------------------------------------------------------------------------- the config file


def generate_config(output_file: str, camera_type: str = "auto", *, overwrite: bool) -> Path:
    """Write the project config file ``output_file`` (``moseq2_extract.steps.generate_config``).

    A folder holding a 1.5.0 project stops with ``OldProjectError`` before anything is written.
    """
    check_not_old(dirname(abspath(output_file)))
    return steps.generate_config(output_file, camera_type, overwrite=overwrite)
