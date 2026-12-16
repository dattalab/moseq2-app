"""Label files, the step that saves them, and what each one labels.

Syllable labels (``syll_info.yaml``) are keyed by usage-sorted syllable number, so
they describe one fit of one model; the Flip-Classifier-Training notebook's saved
frame ranges (``flip-training-frame-ranges.p``) describe one state of each
session's frames. A label file holds the labels only.

Saving labels is a step with its own record (``save_record``), written beside the
labels file (``moseq2_common.records.sidecar_path``: ``syll_info.record.yaml``,
``flip-training-frame-ranges.yaml``). It carries the save time and, as its inputs,
what the labels label with the run that wrote it (``moseq2_common.records.run_of``):
the model for syllable labels, each labelled session's extraction for the frame
ranges.

Labels are stale when the file they label now carries the record of another run:
a model fit again, a session extracted again or flipped by a flip classifier, or
another model altogether (``stale``). A tool opening stale labels does not attach
them: it says so (``stale_labels_message``) and offers two choices, to wipe the
labels and continue, or to stop so the person can copy the labels somewhere
first. The pipeline keeps no old label file. Labels with no record beside them
have nothing to check against and are opened as they are. Nothing here reads a
file's modification time.

The names of the project's model's syllables (``syllable_names``) are one file,
``syll_info.yaml`` in the model's analysis folder (``names_file``:
``models/model/syll_info.yaml`` for ``models/model.p``), keyed by syllable number
in the model's numbering, each entry ``{"label": name}`` (other keys an entry
holds are kept), with its record beside it naming the model. Name syllables
saves through ``save_syllable_names``, as each name is typed in the notebook and
from an edited spreadsheet on the command line; every later step reads them
through ``syllable_names``, which gives only names saved for the model as it is
now. Names saved for an earlier fit of the model, or for another model, are
reported (``SyllableNames.earlier``) and never shown as this model's: saving a
name while they are kept is refused (``EarlierNames``), so they are never
attached to the new model's numbers, until they are cleared
(``clear_earlier_names``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from moseq2_common.clock import time_of_day
from moseq2_common.errors import ExpectedError
from moseq2_common.project import Project
from moseq2_common.records import read_record, run_of, sidecar_path, start_record, unchanged, write_record
from moseq2_common.yaml import read_yaml

__all__ = ["FLIP_LABELS_STEP", "SYLLABLE_LABELS_STEP", "WIPE", "STOP", "EarlierNames", "SyllableNames",
           "clear_earlier_names", "earlier_error", "index_project", "labelled_in", "names_file", "read_syllable_labels",
           "remove_labels", "save_record", "save_syllable_names", "stale", "stale_labels_message", "stopped_message",
           "syllable_names"]

#: The steps that save labels, as their records name them.
SYLLABLE_LABELS_STEP = "save-syllable-labels"
FLIP_LABELS_STEP = "save-flip-labels"

#: The two choices offered for stale labels, as their buttons read.
WIPE = "Wipe labels and continue"
STOP = "Stop"


def index_project(index) -> Project | None:
    """The project a session index (``moseq2_common.bookkeeping.session_index``) was read from, or None."""
    if isinstance(index, Mapping) and index.get("bookkeeping_file"):
        return Project.at(Path(index["bookkeeping_file"]).parent)
    return None


def save_record(labels_file: str | os.PathLike, step: str, labelled: Sequence, project: Project | None = None) -> Path:
    """Write the record of saving ``labels_file`` beside it: ``labelled``, the files the labels label (paths,
    or mappings holding ``path`` and facts such as ``session``), as its inputs. Returns the record's file."""
    record = start_record(step, {}, labelled, project=project)
    return write_record(labels_file, record.finish({"files": [str(labels_file)]}))


def labelled_in(labels_file: str | os.PathLike) -> list[dict]:
    """The files the record beside ``labels_file`` names as labelled; empty when it has no record."""
    try:
        record = read_record(labels_file)
    except FileNotFoundError:
        return []
    return [entry for entry in record.get("inputs") or [] if isinstance(entry, Mapping)]


def remove_labels(labels_file: str | os.PathLike) -> None:
    """Delete ``labels_file`` and its record."""
    record = sidecar_path(labels_file)  # before the file goes: a missing file's sidecar is named otherwise
    Path(labels_file).unlink(missing_ok=True)
    record.unlink(missing_ok=True)


def read_syllable_labels(path: str | os.PathLike) -> dict:
    """The syllable labels in ``path`` (``syll_info.yaml``), by syllable number."""
    return dict(read_yaml(str(path)) or {})


def stale(entry: Mapping, path: str | os.PathLike, verb: str, different: str | None = None) -> str | None:
    """Why labels saved for ``entry`` (an input of their record) do not fit ``path`` now, as a clause of
    ``stale_labels_message``; None when they do.

    ``verb`` says how the labelled file was written (``fit``, ``extracted``). ``different`` is the reason to
    give instead when ``path`` is not the file ``entry`` names (``is a different model``).
    """
    if different is None and unchanged(entry, path):
        return None
    then = entry.get("run") or {}
    labelled = entry.get("path", "another file")
    made = f"{labelled} as {verb} {time_of_day(then['ended'], at=True)}" if then.get("ended") else str(labelled)
    if different is not None:
        return f"{made}, and {path} {different}"
    now = run_of(path)
    if now is None or not now.get("ended"):
        reason = "has changed since, and carries no record of the run that wrote it"
    elif (now.get("flip_corrected") and now.get("flip_corrected") != then.get("flip_corrected")
          and (now.get("started"), now.get("ended")) == (then.get("started"), then.get("ended"))):
        reason = f"was flipped by a flip classifier {time_of_day(now['flip_corrected'], at=True)}"
    else:
        reason = f"was {verb} again {time_of_day(now['ended'], at=True)}"
    return f"{made}, and {path} {reason}"


def stale_labels_message(labels: str | os.PathLike, found: list[str]) -> str:
    """The message for labels in ``labels`` that do not fit what they label (``stale`` results)."""
    return (f"The labels in {labels} were made for {'; for '.join(found)}. Wipe the labels and continue, or stop "
            f"and copy {labels} somewhere safe first.")


def stopped_message(labels: str | os.PathLike) -> str:
    """What a tool says when the person chooses to stop."""
    return (f"Stopped. {labels} is unchanged. Copy it somewhere safe, then run this cell again and choose "
            f"{WIPE}.")


# ------------------------------------------------------------------------------- the model's syllable names

#: The syllable names when there is no model to name the syllables of (Claude's drafts, for John).
NO_MODEL = "There are no syllables to name: this project has no model yet."
NO_MODEL_FIX = "fit one with `moseq2 fit-model` (or the notebook's Fit model step) first."
#: Names saved for an earlier fit, or for another model, kept while a new name is saved (Claude's drafts).
EARLIER = ("The syllable names in {file} were given for the model fitted {when}, and the model was fitted again "
           "since, so each number may now be a different movement; new names aren't saved beside them.")
OTHER = ("The syllable names in {file} were given for another model, so each number may be a different movement; "
         "new names aren't saved beside them.")
EARLIER_FIX = ("press Clear the old names in Name syllables, after copying {file} somewhere safe if you want to keep "
               "them.")
EARLIER_COMMAND_FIX = ("run `moseq2 name-syllables --clear-old-names`, after copying {file} somewhere safe if you want "
                       "to keep them.")


class EarlierNames(ExpectedError):
    """A name saved while the names file holds names given for another fit (``save_syllable_names``)."""


@dataclass(frozen=True)
class SyllableNames:
    """The syllable names saved for the project's model (``syllable_names``)."""

    #: Each named syllable's name, by its number in the model's numbering; only names saved for the model as it is
    #: now, and none while ``earlier`` holds.
    names: dict[int, str] = field(default_factory=dict)
    #: Where they are saved (``names_file``).
    file: Path | None = None
    #: Names saved for an earlier fit, or another model: ``{"count", "fitted"}``, how many syllables they name and
    #: when that model was fitted (ISO, None when its record says no time); None when there are none.
    earlier: dict | None = None


def names_file(project: Project) -> Path:
    """Where the names of the project's model's syllables are saved: ``syll_info.yaml`` in its analysis folder
    (``moseq2_viz.project.analysis_folder``)."""
    from moseq2_viz.project import NAMES_FILE, analysis_folder

    return analysis_folder(project) / NAMES_FILE


def syllable_names(project: Project) -> SyllableNames:
    """The syllable names saved for the project's model as it is now (module docstring); none without a model."""
    from moseq2_viz.project import _names, analysis_folder, model_file

    path = names_file(project)
    model = model_file(project)
    if model is None:
        return SyllableNames(file=path)
    names, _, _, earlier = _names(analysis_folder(project), model, project)
    # names for another fit that name nothing (every box emptied) are no names to keep
    return SyllableNames(names=dict(names), file=path, earlier=earlier if earlier and earlier.get("count") else None)


def earlier_error(path: Path, earlier: Mapping) -> EarlierNames:
    """What saving a name says while ``earlier`` (``SyllableNames.earlier``) names are kept in ``path``."""
    fitted = earlier.get("fitted")
    text = EARLIER.format(file=path, when=time_of_day(fitted, at=True)) if fitted else OTHER.format(file=path)
    return EarlierNames(text, fix=EARLIER_FIX.format(file=path),
                        command_line_fix=EARLIER_COMMAND_FIX.format(file=path))


def save_syllable_names(project: Project, names: Mapping[int, str]) -> dict[int, str]:
    """Save ``names`` (syllable number to name, as typed; an empty name clears it) as the names of the project's
    model's syllables, keeping every other syllable's, with the record of saving them naming the model; the names
    saved now, by syllable. Nothing is written when no name changes, and the file and its record are deleted once
    every name is cleared and its entries hold nothing else. Without a model, or while names given for another fit
    are kept (``EarlierNames``), nothing is saved and the error says what to do."""
    from moseq2_common.records import atomic_output
    from moseq2_common.yaml import write_yaml
    from moseq2_viz.project import model_file

    model = model_file(project)
    if model is None:
        raise ExpectedError(NO_MODEL, fix=NO_MODEL_FIX)
    found = syllable_names(project)
    if found.earlier:
        raise earlier_error(found.file, found.earlier)
    path = found.file
    entries: dict = {}
    if path.is_file():
        for key, value in read_syllable_labels(path).items():
            try:
                entries[int(key)] = value
            except (TypeError, ValueError):
                entries[key] = value
    now = dict(found.names)
    changed = False
    for syllable, name in names.items():
        syllable, name = int(syllable), str(name or "").strip()
        if now.get(syllable, "") == name:
            continue
        entry = entries.get(syllable)
        entries[syllable] = {**(entry if isinstance(entry, Mapping) else {}), "label": name}
        if name:
            now[syllable] = name
        else:
            now.pop(syllable, None)
        changed = True
    if changed and not now and all(isinstance(entry, Mapping) and set(entry) <= {"label"}
                                   for entry in entries.values()):
        remove_labels(path)  # every name cleared: no names, as before any was given
    elif changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(path) as temporary:
            write_yaml(entries, str(temporary))
        save_record(path, SYLLABLE_LABELS_STEP, [model], project=project)
    return dict(sorted(now.items()))


def clear_earlier_names(project: Project) -> int:
    """Delete the names saved for an earlier fit, or another model, with their record; how many syllables they
    named. Names saved for the model as it is now are left as they are, and 0 returned."""
    found = syllable_names(project)
    if not found.earlier:
        return 0
    remove_labels(found.file)
    return int(found.earlier.get("count") or 0)
