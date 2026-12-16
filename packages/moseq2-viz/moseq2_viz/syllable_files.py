"""Where the syllables' results are, and whether Fit model's judgement counts them up to date.

The syllables' results (``moseq2_viz.syllable_results``, whose docstring says
what each file holds) sit in the model's syllables folder
(``results_folder``: ``models/model/syllables/`` for ``models/model.p``), one
record per stage beside its file or folder (``stage_record``). Fit model's
judgement reads them as Fit model's own outputs (``DECLARED_STEPS``, joined by
``moseq2_common.up_to_date.JOINED``). This module holds only that, so judging
the project imports nothing the computing needs.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from moseq2_common.project import Project
from moseq2_common.syllables import AFTER_FIT
from moseq2_common.up_to_date import Input, Output, Step, Walk

__all__ = ["BOUTS", "CROWD_MOVIES", "DECLARED_STEPS", "FOLDER", "GROUPING", "GROUP_MOVIES", "STAGES", "STATISTICS",
           "SUMMARY", "TRANSITION_COUNTS", "TRANSITION_ORDER", "UNFINISHED", "UNGROUPED", "results_folder",
           "stage_output", "stage_record", "tiled_inputs"]

#: The folder in the model's analysis folder holding the syllables' results.
FOLDER = "syllables"
#: The stages, in order, by key, each with the label of its progress bar.
STAGES = dict(zip(("statistics", "crowd_movies", "grouping", "group_movies"), AFTER_FIT))

STATISTICS = "statistics.csv"
SUMMARY = "summary.csv"
BOUTS = "bouts.csv"
TRANSITION_COUNTS = "transition_counts.csv"
TRANSITION_ORDER = "transition_order.csv"
CROWD_MOVIES = "crowd_movies"
GROUPING = "grouping"
GROUP_MOVIES = "group_movies"
UNGROUPED = "ungrouped"

#: What a reason says while the results are unfinished (Claude's draft).
UNFINISHED = "the syllables' results are unfinished"


def results_folder(project: Project) -> Path:
    """The folder of the syllables' results for the project's current model: ``FOLDER`` in its analysis folder
    (``moseq2_viz.project.analysis_folder``, ``models/model/syllables/`` for ``models/model.p``)."""
    from moseq2_viz.project import analysis_folder

    return analysis_folder(project) / FOLDER


def stage_record(folder: Path, stage: str) -> Path:
    """The record of ``stage``: beside its file (``statistics.yaml``) or its folder (``crowd_movies.yaml``)."""
    return folder / f"{stage}.yaml"


def tiled_inputs(folder: Path) -> list[Path]:
    """What each group's movie is made from, besides the model: the groups (``grouping/groups.csv``) and which bouts
    each crowd movie shows (``crowd_movies.csv``)."""
    return [folder / GROUPING / "groups.csv", folder / f"{CROWD_MOVIES}.csv"]


def stage_output(folder: Path, model: Path, stage: str, walk: Walk) -> Output:
    """``stage``'s outputs as the judgement compares them: against the model (a model fitted since leaves them
    unfinished), with every file its record lists (paths in the syllables folder). Each group's movie is also
    compared against the groups and the crowd movies it tiles (``tiled_inputs``)."""
    record_file = stage_record(folder, stage)
    record = walk.record(record_file, record_file) if record_file.is_file() else None
    listed = ((record or {}).get("outputs") or {}).get("files") or []
    inputs = [Input(model, "fit-model", "Fit model ran again", gone="the model is gone")]
    if stage == GROUP_MOVIES:
        inputs += [Input(path, "fit-model", "Fit model ran again", gone="the syllables' results are incomplete")
                   for path in tiled_inputs(folder)]
    return Output(record_file, "the syllables' results", "the syllables' results were computed", plural=True,
                  name=stage, record_file=record_file, files=[folder / str(name) for name in listed],
                  inputs=inputs, unfinished=UNFINISHED)


def _outputs(project: Project, walk: Walk) -> list[Output]:
    """The syllables' results as part of Fit model's judgement: each stage an output, once a run has started
    computing them for the project's model (its syllables folder is there), when Fit model fitted that model."""
    from moseq2_viz.project import model_file

    model = model_file(project)
    if model is None:
        return []
    folder = results_folder(project)
    record = walk.record(model)
    if not folder.is_dir() or not isinstance(record, Mapping) or record.get("step") != "fit-model":
        return []
    return [stage_output(folder, model, stage, walk) for stage in STAGES]


#: The syllables' results as Fit model's judgement reads them (``moseq2_common.up_to_date.JOINED``): outputs of Fit
#: model, added to its own.
DECLARED_STEPS = (Step("fit-model", (), _outputs),)
