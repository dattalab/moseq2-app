"""Copies of the analysis bundle's project, and its files, for the tests of Analysis.

``light_copy`` copies a project folder, linking every file of a megabyte or more
to the original instead of copying it: the extractions, the PC scores, the model
and the large analysis tables. Analysis only reads those, or replaces one whole
(each output is written under a temporary name and moved into place), so a link
stands in for a copy at no cost and the original stays as it was. Records find their inputs by
their path in the project, so a copy's outputs are up to date as the original's
were.

``analysis_files`` gives what the file layer (``moseq2_viz.steps``) takes for a
project: its model, its extractions, its scores file and each recording's group
by uuid.

``only_parts`` makes ``moseq2_viz.project.analyze`` run only the parts named,
each with its step replaced by a recorder, so a test of what a run decides costs
nothing to compute.

``name_syllables`` names syllables as the Name syllables step saves them: in the
analysis folder's names file (``moseq2_viz.project.NAMES_FILE``), with the
record that names the model they were given for (``moseq2_viz.labels``).
"""

from __future__ import annotations

import dataclasses
import os
import shutil
from pathlib import Path
from typing import Any

from moseq2_common.project import Project

#: Files this size or larger are linked rather than copied.
LINKED = 1 << 20


@dataclasses.dataclass(frozen=True)
class Analyzed:
    """A project ``moseq2 analyze`` ran in (``conftest.analyzed``)."""

    project: Project
    model: Path
    #: The model's analysis folder, which the run wrote into.
    folder: Path
    #: The command's result: its output and exit code.
    result: Any


@dataclasses.dataclass(frozen=True)
class ModelAnalysis:
    """A project's model and the folder its analysis goes in (``conftest.analysis``)."""

    project: Project
    model: Path
    #: The model's analysis folder (``moseq2_viz.project.analysis_folder``).
    folder: Path

    @property
    def plots(self) -> Path:
        """Where the analysis saves its figures (``moseq2_viz.project.PLOTS``)."""
        return self.folder / "plots"


def light_copy(folder, dest) -> Project:
    """A copy of the project in ``folder`` at ``dest``, its large files linked to the original's (module
    docstring)."""

    def copy(source, target):
        if os.path.getsize(source) >= LINKED:
            os.symlink(os.path.realpath(source), target)
        else:
            shutil.copy2(source, target)

    shutil.copytree(folder, dest, copy_function=copy)
    return Project.at(dest)


def analysis_files(folder) -> tuple[Path, list[str], str, dict[str, str]]:
    """The project in ``folder``'s current model, its included recordings' extractions, its scores file and each
    recording's group by uuid."""
    from moseq2_common.bookkeeping import session_index
    from moseq2_viz.project import model_file

    project = Project.at(folder)
    index = session_index(project, exclude=None)
    files = index["files"]
    return (model_file(project), [entry["path"][0] for entry in files], index["pca_path"],
            {entry["uuid"]: entry["group"] for entry in files})


def only_parts(monkeypatch, keys=None) -> list[str]:
    """Make ``moseq2_viz.project.analyze`` run the parts ``keys`` (every part when None), each recording its key
    in the list returned instead of computing; the others are left out of the run."""
    from moseq2_viz import project as analysis

    ran = []
    real = analysis._parts

    def parts(ctx):
        return [dataclasses.replace(part, run=lambda record, key=part.key: ran.append(key))
                for part in real(ctx) if keys is None or part.key in keys]

    monkeypatch.setattr(analysis, "_parts", parts)
    return ran


def name_syllables(project: Project, names: dict[int, str]) -> Path:
    """Save ``names`` (by syllable; an empty name clears one) in ``project``'s names file, keeping every other
    entry, with the record naming the current model, as the Name syllables step saves them; the file."""
    from moseq2_common.records import atomic_output
    from moseq2_common.yaml import write_yaml
    from moseq2_viz.labels import SYLLABLE_LABELS_STEP, read_syllable_labels, save_record
    from moseq2_viz.project import NAMES_FILE, analysis_folder, model_file

    path = analysis_folder(project) / NAMES_FILE
    saved: dict[Any, Any] = {}
    if path.is_file():
        for key, value in read_syllable_labels(path).items():
            saved[int(key)] = value
    for syllable, name in names.items():
        entry = saved.get(syllable)
        saved[syllable] = {**(entry if isinstance(entry, dict) else {}), "label": name}
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as temporary:
        write_yaml(saved, str(temporary))
    save_record(path, SYLLABLE_LABELS_STEP, [model_file(project)], project=project)
    return path
