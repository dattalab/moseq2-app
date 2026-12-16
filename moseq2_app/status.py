"""Each step's status across the packages: what its GUI shows and ``moseq2 show-status`` prints.

``step_status(project, step)`` is a step's ``StepStatus``: ``none`` (not run
yet), ``current`` (up to date), ``stale`` (out of date, and why), ``blocked``
(waiting: nothing to run on yet) or ``running`` (a run of it in progress). The
steps are the ten of the pipeline notebook, keyed as their GUIs name themselves
(``STEPS``). ``project_status(project)`` is every step's, in the notebook's
order, as ``moseq2 show-status`` prints them (W57).

Whether a step's output is up to date is judged in one place,
``moseq2_common.up_to_date``, for Extract, Extraction diagnostics, Train PCA,
Scores and changepoints, Fit model, Name syllables and Analysis, each as its
package declares it; this module asks it. A step that can go ahead while a step
before it is out of date or running carries that step (``StepStatus.earlier``),
which its GUI names beside its button. ``analysis_status`` gives Analysis's status with each
of its parts' own, which its GUI lists.

Setup, the Arena tool and Assign groups write settings, not outputs, and their
GUIs show no status line of their own, so their status says what the GUI shows,
in a line (W57): Setup the camera, the animals and how many recordings are
included and left out; the Arena tool how many recordings have arena settings
of their own (``session_config.yaml``); Assign groups the groups and how many
recordings each holds.

Nothing here computes a step's output or writes to the project.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from moseq2_common.errors import INLINE_UP_TO, in_sentence, with_list
from moseq2_common.project import Project, StepStatus, check_not_old
from moseq2_common.up_to_date import NOT_RUN, STEPS, one_walk, step_status as judged_status

__all__ = ["STEPS", "analysis_status", "gui_labels", "project_status", "step_status"]

#: W57: Setup's line ("Kinect v2 (detected), adult C57 mice; 20 recordings included, none left out.").
SETUP = "{camera}, {animals}; {included} included, {left_out} left out."
#: Setup's camera when ``camera_type`` is ``auto``: the camera the recordings show, or none found (Claude's drafts).
DETECTED = "{cameras} (detected)"
NOT_DETECTED = "camera detected from each recording"
#: W57: the Arena tool's line.
ARENA_NONE = "every recording uses the project's arena settings."
ARENA_ONE = "1 recording with its own arena settings."
ARENA_SOME = "{n} recordings with their own arena settings."
#: W57: Assign groups' line; with no recording included (Claude's draft).
GROUPS_DEFAULT = "every recording is in group default."
GROUPS = "{n} in {k} ({counts})."
GROUPS_LISTED = "{n} in the {k} groups listed below."
GROUPS_NONE = "No recordings to put in groups."


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def analysis_status(project: Project, *, label: Callable[[str], str] | None = None):
    """Analysis's status as its GUI shows it, with each part's own state beside it
    (``moseq2_viz.project.status_by_part``). ``label`` names each recording in the text (its session key when
    None)."""
    from moseq2_viz import project as analysis

    return analysis.status_by_part(project, label=label)


# ------------------------------------------------------------------------------- the steps that write settings


def _camera(camera_type: str, cameras) -> tuple[str, list[str]]:
    """Setup's camera as a person reads it: the one chosen, or with ``auto`` the cameras the recordings show; with
    the list the line ends with when they show more than two (``moseq2_common.errors``)."""
    from moseq2_app.notebook.setup import CAMERA_NAMES as names

    camera_type = {"k2": "kinect"}.get(camera_type, camera_type)
    if camera_type != "auto":
        return names.get(camera_type, camera_type), []
    found = [names.get(camera, camera) for camera in dict.fromkeys(c for c in cameras if c)]
    if not found:
        return NOT_DETECTED, []
    return DETECTED.format(cameras=in_sentence(found, below="the {n} cameras listed below")), found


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
    camera, cameras = _camera(opts.camera_type, [info.camera for info in recordings])
    text = SETUP.format(camera=camera, animals=_animals(opts.animals),
                        included=_plural(len(recordings) - left_out, "recording", "recordings"),
                        left_out=left_out or "none")
    return StepStatus("current", with_list(text, cameras))


def _arena_status(project: Project, label) -> StepStatus:
    """The Arena tool's line (W57): how many included recordings have an entry in ``session_config.yaml`` holding
    an arena setting of their own."""
    from moseq2_extract.project import included_recordings
    from moseq2_extract.session_config import ARENA_TOOL_SETTINGS, read_entries

    entries = read_entries(project)
    n = sum(1 for key, _ in included_recordings(project)
            if any(setting in ARENA_TOOL_SETTINGS for setting in entries.get(key, {})))
    return StepStatus("current", ARENA_NONE if n == 0 else ARENA_ONE if n == 1 else ARENA_SOME.format(n=n))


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
    n = _plural(len(groups), "recording", "recordings")
    if len(counts) > INLINE_UP_TO:
        return StepStatus("current", with_list(GROUPS_LISTED.format(n=n, k=len(counts)),
                                               [f"{group}: {count}" for group, count in counts]))
    return StepStatus("current", GROUPS.format(n=n, k=_plural(len(counts), "group", "groups"),
                                               counts=in_sentence(f"{group} {count}" for group, count in counts)))


# ------------------------------------------------------------------------------- every step


#: The status of each step that writes settings, by step; every other step's is the judgement's.
_SETTINGS_STEPS = {
    "setup": _setup_status,
    "arena": _arena_status,
    "assign-groups": _groups_status,
}


def step_status(project: Project, step: str, *, label: Callable[[str], str] | None = None) -> StepStatus:
    """Whether ``step`` (a key of ``STEPS``) is up to date with ``project``, and why not, as the step's GUI shows it
    (module docstring). ``label`` names each recording in the text (its session key when None)."""
    if step not in STEPS:
        raise ValueError(with_list(f"No step {step!r} has a status here: the steps are {in_sentence(STEPS)}.",
                                   list(STEPS)))
    if step in _SETTINGS_STEPS:
        return _SETTINGS_STEPS[step](project, label)
    return judged_status(project, step, label=label)


def gui_labels(project: Project) -> Callable[[str], str]:
    """How the GUIs name each recording in a status: by its folder among the sessions ``moseq2-project.yaml``
    lists, its session key when it lists none (``moseq2_common.bookkeeping.folder_labels``)."""
    from moseq2_common.bookkeeping import folder_labels

    return folder_labels(project)


def project_status(project: Project) -> list[dict]:
    """Every step's status, in the notebook's order: ``{"step", "state", "text"}``, ``step`` a key of ``STEPS``
    and ``state`` and ``text`` its ``StepStatus``, each recording named as the GUIs name it (``gui_labels``), all
    from one judgement (``moseq2_common.up_to_date.one_walk``). Nothing is computed or written. A project made by
    MoSeq2 1.5.0 or earlier stops with ``OldProjectError``."""
    check_not_old(project.folder)
    label = gui_labels(project)
    out = []
    with one_walk(project):
        for step in STEPS:
            found = step_status(project, step, label=label)
            out.append({"step": step, "state": found.state, "text": found.text})
    return out
