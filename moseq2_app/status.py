"""Each step's status across the packages: what its GUI shows and ``moseq2 show-status`` prints.

``step_status(project, step)`` is a step's ``StepStatus``: ``none`` (not run
yet), ``current`` (up to date), ``stale`` (out of date, and why), ``blocked``
(waiting for the step before it) or ``running`` (a run of it in progress). The
steps are the nine of the pipeline notebook, keyed as their GUIs name themselves
(``STEPS``). ``project_status(project)`` is every step's, in the notebook's
order, as ``moseq2 show-status`` prints them (W57).

Train PCA, Scores and changepoints, Fit model and Analysis judge their own output
in their package's project layer (``moseq2_pca.project.status``,
``moseq2_model.project.status``, ``moseq2_viz.project.status``); this module
adds the chain across packages, which no single package can see: Fit model waits
while Scores and changepoints is not up to date (W43), since a model fitted to
scores that are about to change describes nothing the later steps can use, and
Analysis waits while Fit model is not up to date (W51), for the same reason one
step on. While a fit is queued or running, Fit model's status says how far it
has got instead (W43's running line; for labelling with a model fitted before,
W56's progress), whatever the steps before it say, and Analysis waits for it.
``analysis_status`` gives Analysis's status with each of its parts' own, which
its GUI lists.

The other five steps' GUIs show no status line of their own, so their status
says what the GUI shows, in a line (W57): Setup the camera, the animals and how
many recordings are included and left out; the Arena tool how many recordings
have arena settings of their own (``session_config.yaml``); Extract how many
recordings are extracted, new, to redo and in progress
(``moseq2_extract.project.plan``, the GUI's "What this run will do"); Assign
groups the groups and how many recordings each holds. Extraction diagnostics'
status is what its last run saved (``moseq2_app.diagnostics``) while that is up
to date with the extractions: how many recordings it flagged. Reading it compares
nothing and writes nothing; opening the step's GUI compares the recordings again
when what was saved is out of date.

Nothing here writes to the project or computes a step's output.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from moseq2_common.project import Project, StepStatus, check_not_old

__all__ = ["STEPS", "analysis_status", "fit_running_text", "gui_labels", "project_status", "step_status"]

#: Every step of the pipeline, in the notebook's order, keyed as its GUI names itself (``StepWidget.STEP``), with
#: the name its header gives it.
STEPS = {
    "setup": "Setup",
    "arena": "Arena tool",
    "extract": "Extract",
    "check-extractions": "Extraction diagnostics",
    "train-pca": "Train PCA",
    "scores-and-changepoints": "Scores and changepoints",
    "fit-model": "Fit model",
    "assign-groups": "Assign groups",
    "analyze": "Analysis",
}

#: A step that has not run, as every step's GUI says it.
NOT_RUN = "Not run yet."
#: W43: Fit model waiting for Scores and changepoints.
WAITING_NONE = "Waiting for Scores and changepoints, which hasn't been run yet. Run it first."
WAITING_STALE = "Waiting for Scores and changepoints, which is out of date. Run it first."
#: W43 while a fit runs; and while its job waits in the cluster's queue (Claude's draft).
FITTING = "Fitting: round {done} of {total}, started {when}{where}."
#: W56's progress while the step labels the recordings with a model fitted before, in W43's form.
LABELLING = "Labelling {done} of {total} recordings, started {when}{where}."
QUEUED = "Waiting in the cluster's queue since {when}."
#: W51: Analysis waiting for Fit model; and while a fit or labelling runs (Claude's draft).
ANALYSIS_WAITING_NONE = "Waiting for Fit model, which hasn't been run yet. Run it first."
ANALYSIS_WAITING_STALE = "Waiting for Fit model, which is out of date. Run it first."
ANALYSIS_WAITING_RUNNING = "Waiting for Fit model, which is running now. Analysis can run once it finishes."

#: W57: Setup's line ("Kinect v2 (detected), adult C57 mice; 20 recordings included, none left out.").
SETUP = "{camera}, {animals}; {included} included, {left_out} left out."
#: Setup's camera when ``camera_type`` is ``auto``: the camera the recordings show, or none found (Claude's drafts).
DETECTED = "{cameras} (detected)"
NOT_DETECTED = "camera detected from each recording"
#: W57: the Arena tool's line.
ARENA_NONE = "every recording uses the project's arena settings."
ARENA_ONE = "1 recording with its own arena settings."
ARENA_SOME = "{n} recordings with their own arena settings."
#: W57: Extract's line is its counts, each left out at zero; with no recording to plan (Claude's draft).
EXTRACT_NONE = "No recordings to extract."
#: Extraction diagnostics: the GUI's lead once it compared the recordings, and the lines a read of what it saved
#: gives otherwise (Claude's drafts, in W43's form).
DIAGNOSTICS_FLAGGED = "{n} of {total} recordings extracted unusually."
DIAGNOSTICS_FINE = "Every recording extracted as expected."
DIAGNOSTICS_WAITING_NONE = "Waiting for Extract, which hasn't been run yet. Run it first."
DIAGNOSTICS_WAITING = "Waiting for Extract: {n} {recordings} finished extracting."
DIAGNOSTICS_THRESHOLD = "Out of date: its mouse threshold changed since it ran."
DIAGNOSTICS_STALE = "Out of date: the extractions changed since it ran."
#: W57: Assign groups' line; with no recording included (Claude's draft).
GROUPS_DEFAULT = "every recording is in group default."
GROUPS = "{n} in {k} ({counts})."
GROUPS_NONE = "No recordings to put in groups."


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _clock(text) -> str:
    """An ISO time as a status says it: ``14:05`` today, ``2026-12-06 at 14:05`` on another day."""
    try:
        when = datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return str(text)
    if when.tzinfo is not None:
        when = when.astimezone()
    return f"{when:%H:%M}" if when.date() == datetime.now().date() else f"{when:%Y-%m-%d} at {when:%H:%M}"


def fit_running_text(run) -> str:
    """What Fit model's status says while ``run`` (a live ``moseq2_model.project.FitRun``) is queued or running
    (W43)."""
    if run.state == "queued":
        return QUEUED.format(when=_clock(run.started))
    where = " on the cluster" if run.job_id else ""
    total = run.total if run.total is not None else "?"
    return (LABELLING if getattr(run, "labelling", False) else FITTING).format(done=run.done or 0, total=total, when=_clock(run.started), where=where)


# ------------------------------------------------------------------------------- the steps with a status line


def _scores_exist(project: Project) -> bool:
    from moseq2_pca.project import PCA_FOLDER, SCORES, recorded_paths

    try:
        stored = recorded_paths(project).get("pca_file_scores")
    except Exception:  # noqa: BLE001 -- a project whose bookkeeping can't be read has no scores to speak of
        stored = None
    return Path(stored or Path(project.folder) / PCA_FOLDER / SCORES).is_file()


def _fit_status(project: Project, label: Callable[[str], str] | None) -> StepStatus:
    from moseq2_model import project as model

    run = model.fit_run(project)
    if run is not None and run.live:
        return StepStatus("running", fit_running_text(run))
    scores = step_status(project, "scores-and-changepoints", label=label)
    if scores.state == "none":
        return StepStatus("blocked", WAITING_NONE)
    if scores.state != "current":
        # waiting on Train PCA counts as out of date once there are scores to be out of date
        return StepStatus("blocked", WAITING_STALE if _scores_exist(project) else WAITING_NONE)
    return model.status(project, label=label)


def analysis_status(project: Project, *, label: Callable[[str], str] | None = None):
    """Analysis's status as its GUI shows it, with each part's own state beside it
    (``moseq2_viz.project.AnalysisStatus``). While Fit model is not up to date, Analysis waits (W51), and no part is
    judged: "hasn't been run yet" while there is no model, "is out of date" when there is one, and while a fit or
    labelling runs, that it is running. ``label`` names each recording in the text (its session key when None)."""
    from moseq2_viz import project as analysis

    fit = step_status(project, "fit-model", label=label)
    if fit.state == "running":
        return analysis.AnalysisStatus(StepStatus("blocked", ANALYSIS_WAITING_RUNNING), {})
    if fit.state != "current":
        model = fit.state != "none" and analysis.model_file(project) is not None
        return analysis.AnalysisStatus(StepStatus("blocked", ANALYSIS_WAITING_STALE if model else
                                                  ANALYSIS_WAITING_NONE), {})
    return analysis.status_by_part(project, label=label)


# ------------------------------------------------------------------------------- the steps without one


def _camera(camera_type: str, cameras) -> str:
    """Setup's camera as a person reads it: the one chosen, or with ``auto`` the cameras the recordings show."""
    from moseq2_extract.options import CAMERAS

    # Setup's names (``moseq2_app.notebook.setup.CAMERA_NAMES``); importing that module here would bind it in
    # ``moseq2_app.notebook`` in place of the ``setup()`` its notebook cell imports
    names = {**dict(CAMERAS), "realsense": "RealSense"}
    camera_type = {"k2": "kinect"}.get(camera_type, camera_type)
    if camera_type != "auto":
        return names.get(camera_type, camera_type)
    found = [names.get(camera, camera) for camera in dict.fromkeys(c for c in cameras if c)]
    return DETECTED.format(cameras=" and ".join(found)) if found else NOT_DETECTED


def _animals(animals: str) -> str:
    """Setup's Animals choice, as a sentence names it ("adult C57 mice")."""
    from moseq2_extract.options import ANIMALS

    name = dict(ANIMALS).get(animals, animals)
    return "other animals" if animals == "other" else name[:1].lower() + name[1:]


def _setup_status(project: Project, label) -> StepStatus:
    """Setup's line (W57): the camera, the animals, and the recordings found included and left out, as its GUI lists
    them (``moseq2_extract.project.recordings_info``)."""
    from moseq2_common.options import read_settings
    from moseq2_common.project import read_exclude
    from moseq2_extract import project as extraction
    from moseq2_extract.options import ProjectOptions

    if not Path(project.config_file).is_file():
        return StepStatus("none", NOT_RUN)
    opts = ProjectOptions.resolve(read_settings(project.config_file, ProjectOptions, stage_classes=()))
    recordings = extraction.recordings_info(project)
    excluded = set(read_exclude(project))
    left_out = sum(1 for info in recordings if info.key in excluded)
    text = SETUP.format(camera=_camera(opts.camera_type, [info.camera for info in recordings]),
                        animals=_animals(opts.animals),
                        included=_plural(len(recordings) - left_out, "recording", "recordings"),
                        left_out=left_out or "none")
    return StepStatus("current", text)


def _arena_status(project: Project, label) -> StepStatus:
    """The Arena tool's line (W57): how many included recordings have an entry in ``session_config.yaml`` holding
    an arena setting of their own."""
    from moseq2_extract.project import included_recordings
    from moseq2_extract.session_config import ARENA_TOOL_SETTINGS, read_entries

    entries = read_entries(project)
    n = sum(1 for key, _ in included_recordings(project)
            if any(setting in ARENA_TOOL_SETTINGS for setting in entries.get(key, {})))
    return StepStatus("current", ARENA_NONE if n == 0 else ARENA_ONE if n == 1 else ARENA_SOME.format(n=n))


def _extract_status(project: Project, label) -> StepStatus:
    """Extract's line (W57): its plan's counts, extracted, new, to redo and in progress, each left out at zero.
    ``running`` while any is in progress; ``none`` while none is extracted or to redo; ``current`` when every one is
    extracted; ``stale`` otherwise."""
    from moseq2_extract import project as extraction

    counts = Counter(item.plan for item in extraction.plan(project))
    parts = [(counts["done"], "extracted"), (counts["new"], "new"), (counts["redo"], "to redo"),
             (counts["in progress"], "in progress")]
    text = ", ".join(f"{n} {what}" for n, what in parts if n)
    if not text:
        return StepStatus("none", EXTRACT_NONE)
    if counts["in progress"]:
        state = "running"
    elif not counts["done"] and not counts["redo"]:
        state = "none"
    elif counts["new"] or counts["redo"]:
        state = "stale"
    else:
        state = "current"
    return StepStatus(state, f"{text}.")


def _diagnostics_status(project: Project, label) -> StepStatus:
    """Extraction diagnostics' status, from what its last run saved (module docstring): the GUI's lead while that is
    up to date; waiting for Extract while a session it would compare has no extraction; otherwise not run yet, or
    out of date and why."""
    from moseq2_app import diagnostics
    from moseq2_common.bookkeeping import load
    from moseq2_common.records import read_record

    if not load(project).sessions:
        return StepStatus("blocked", DIAGNOSTICS_WAITING_NONE)
    opts = diagnostics._options(project)
    try:
        _, extracted = diagnostics._extractions(project)
    except diagnostics.UnfinishedExtractionsError as unfinished:
        n = len(unfinished.keys)
        return StepStatus("blocked", DIAGNOSTICS_WAITING.format(
            n=n, recordings="recording hasn't" if n == 1 else "recordings haven't"))
    found = diagnostics._saved(project, opts, extracted)
    if found is not None:
        n = len(found.flagged)
        return StepStatus("current", DIAGNOSTICS_FLAGGED.format(n=n, total=len(found.values)) if n else
                          DIAGNOSTICS_FINE)
    listed = Path(project.folder) / diagnostics.FOLDER / diagnostics.FLAGGED_FILE
    if not listed.is_file():
        return StepStatus("none", NOT_RUN)
    try:
        threshold = (read_record(listed).get("options") or {}).get("mouse_threshold")
    except Exception:  # noqa: BLE001 -- a list without a readable record is out of date for whatever reason
        threshold = opts.mouse_threshold
    return StepStatus("stale", DIAGNOSTICS_THRESHOLD if threshold != opts.mouse_threshold else DIAGNOSTICS_STALE)


def _groups_status(project: Project, label) -> StepStatus:
    """Assign groups' line (W57): how many included recordings are in how many groups, and how many in each
    (``moseq2_app.groups``). ``none`` while every recording is in group default."""
    from moseq2_app.groups import DEFAULT_GROUP, group_counts, recording_groups

    groups = recording_groups(project)
    counts = group_counts(groups)
    if not counts:
        return StepStatus("none", GROUPS_NONE)
    if [group for group, _ in counts] == [DEFAULT_GROUP]:
        return StepStatus("none", GROUPS_DEFAULT)
    return StepStatus("current", GROUPS.format(n=_plural(len(groups), "recording", "recordings"),
                                               k=_plural(len(counts), "group", "groups"),
                                               counts=", ".join(f"{group} {count}" for group, count in counts)))


# ------------------------------------------------------------------------------- every step


def _pca_status(step: str) -> Callable:
    def judged(project: Project, label) -> StepStatus:
        from moseq2_pca import project as pca

        return pca.status(project, step, label=label)

    return judged


#: How each step's status is judged, by step.
_JUDGED = {
    "setup": _setup_status,
    "arena": _arena_status,
    "extract": _extract_status,
    "check-extractions": _diagnostics_status,
    "train-pca": _pca_status("train-pca"),
    "scores-and-changepoints": _pca_status("scores-and-changepoints"),
    "fit-model": lambda project, label: _fit_status(project, label),
    "assign-groups": _groups_status,
    "analyze": lambda project, label: analysis_status(project, label=label).status,
}


def step_status(project: Project, step: str, *, label: Callable[[str], str] | None = None) -> StepStatus:
    """Whether ``step`` (a key of ``STEPS``) is up to date with ``project``, and why not, as the step's GUI shows it
    (module docstring). ``label`` names each recording in the text (its session key when None)."""
    if step not in _JUDGED:
        raise ValueError(f"No step {step!r} has a status here: the steps are {', '.join(STEPS)}.")
    return _JUDGED[step](project, label)


def gui_labels(project: Project) -> Callable[[str], str]:
    """How the GUIs name each recording in a status: by its folder (``session_labels``) among the sessions
    ``moseq2-project.yaml`` lists, its session key when it lists none."""
    from moseq2_app.notebook._widget import session_labels
    from moseq2_common.bookkeeping import load

    try:
        keys = list(load(project).sessions)
    except Exception:  # noqa: BLE001 -- a project that lists no sessions yet names none, as its GUIs do
        keys = []
    labels = session_labels(keys)
    return lambda key: labels.get(key, key)


def project_status(project: Project) -> list[dict]:
    """Every step's status, in the notebook's order: ``{"step", "state", "text"}``, ``step`` a key of ``STEPS``
    and ``state`` and ``text`` its ``StepStatus``, each recording named as the GUIs name it (``gui_labels``).
    Nothing is written or computed. A project made by MoSeq2 1.5.0 or earlier stops with ``OldProjectError``."""
    check_not_old(project.folder)
    label = gui_labels(project)
    out = []
    for step in STEPS:
        found = step_status(project, step, label=label)
        out.append({"step": step, "state": found.state, "text": found.text})
    return out
