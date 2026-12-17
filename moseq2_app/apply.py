"""Apply model: labelling new recordings with the project's own model, the project layer of the notebook's Apply
model step and ``moseq2 apply-model``.

The model is the project's, ``models/model.p``, and its PCA the project's,
``_pca/pca.h5``, each at its fixed place; nothing is picked. ``apply_model``
and ``start`` each first stop when labelling can't start
(``moseq2_model.project.check_can_label``: a fit or labelling already running,
no model, or a PCA other than the one the model's scores were computed with),
so nothing is computed for a model that can't label it. Then, when Scores and
changepoints is not up to date (a recording extracted since the scores were
computed has none), they compute the scores and changepoints again with the
project's PCA as it is (``moseq2_pca.project.scores_and_changepoints``), saying
so first; where Scores and changepoints runs on a cluster, that is its job,
which they follow to its end (``moseq2_pca.project.follow``), so labelling never
starts without the scores. Then they label every included recording the model labels nothing of
(``moseq2_model.project.recordings_to_label``) and add the labels to the model:
``apply_model`` through ``label_recordings``, in this process on this computer
or as one cluster job; ``start`` through ``start_labelling``, apart from the
notebook. Where labelling runs is ``config.yaml``'s ``computing.apply-model``
block, and ``settings`` typed for the run (``moseq2_model.project.APPLY_CLASSES``)
are saved there first.

``status`` is the step's status as its GUI shows it: waiting while there is no
model, unable to label while the model can't label the project's recordings,
running while recordings wait for labels and Scores and changepoints runs
(computing the scores first for labelling, which its lock names as
``part_of`` Apply model, or a run of that step on its own), the recordings to
label, or up to date once the model labels every included recording.
Labelling new recordings with a model from another project is ``moseq2
standalone apply-model``, on files named.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from moseq2_common.clock import time_of_day
from moseq2_common.errors import ExpectedError, StepRunning
from moseq2_common.project import Project, StepStatus
from moseq2_common.report import Reporter, reporting

__all__ = ["apply_model", "start", "status"]

#: What labelling says before it computes the scores again (Claude's draft).
SCORES_FIRST = ("Computing the PC scores and changepoints first, with the project's PCA as it is, so every recording "
                "to label has scores.")

#: What labelling says when the scores' cluster job ended without computing them (Claude's draft).
SCORES_STOPPED = ("Scores and changepoints' job {job} was stopped before it computed the scores, so the recordings to "
                  "label have none.")
SCORES_STOPPED_FIX = "compute them (Compute in the Scores and changepoints step), then label again."
SCORES_STOPPED_COMMAND = "run `moseq2 scores-and-changepoints`, then `moseq2 apply-model` again."

#: The step's status lines (Claude's drafts).
WAITING = "Waiting for Fit model: this project has no model yet."
SCORES_FIRST_RUNNING = ("Labelling new recordings: computing the PC scores and changepoints first, started "
                        "{when}{where}.")
SCORES_RUNNING = ("Waiting for Scores and changepoints, which is running now (started {when}{where}). New recordings "
                  "can be labelled once it finishes.")
CANT_LABEL = "Can't label new recordings. {problem}"
TO_LABEL_ONE = "1 included recording has no labels from the model yet."
TO_LABEL = "{n} included recordings have no labels from the model yet."
CURRENT_FITTED = "Up to date: the model was fitted to all {n} included recordings, so there is nothing new to label."
CURRENT_ADDED = ("Up to date: the model labels all {n} included recordings: it was fitted to {fitted}, and labelled "
                 "{added} more {when}.")


def _scores_first(project: Project) -> None:
    """Compute the scores and changepoints again, with the project's PCA as it is, when Scores and changepoints is
    not up to date; on a cluster, as its job, returning once the job has computed them."""
    from moseq2_common.up_to_date import step_status
    from moseq2_pca.project import SCORES_STEP, PCARun, follow, scores_and_changepoints

    if step_status(project, "scores-and-changepoints").state == "current":
        return
    from moseq2_common import report
    from moseq2_common.project import part_of

    report.current().status(SCORES_FIRST)
    with part_of("apply-model"):
        run = scores_and_changepoints(project, replace_existing=True, even_if_out_of_date=True)
    if isinstance(run, PCARun):  # submitted: labelling waits for the job, which raises its problem if it fails
        ended = follow(project, SCORES_STEP)
        if ended is None or ended.state != "done":
            raise ExpectedError(SCORES_STOPPED.format(job=run.job_id), fix=SCORES_STOPPED_FIX,
                                command_line_fix=SCORES_STOPPED_COMMAND)


def _label(project: Project, settings: Mapping | None, reporter: Reporter | None, run: Callable):
    with reporting(reporter) as reporter:
        from moseq2_model import project as model

        model.check_can_label(project)
        _scores_first(project)
        return run(project, settings=settings, reporter=reporter)


def apply_model(project: Project, *, settings: Mapping | None = None, reporter: Reporter | None = None):
    """Label the included recordings the project's model labels nothing of, with it (module docstring): on this
    computer, in this process, returning once labelling has ended; on a cluster, submitting the job and returning
    at once. Where labelling stands, as a ``moseq2_model.project.FitRun``; None, saying so, when there is nothing
    to label."""
    from moseq2_model import project as model

    return _label(project, settings, reporter, model.label_recordings)


def start(project: Project, *, settings: Mapping | None = None, reporter: Reporter | None = None):
    """``apply_model`` for the notebook: the scores, when they are computed again, in this process or as Scores and
    changepoints' cluster job followed to its end, then labelling started apart from the kernel, returning at once.
    Where labelling stands, as a ``FitRun``; None when there is nothing to label."""
    from moseq2_model import project as model

    return _label(project, settings, reporter, model.start_labelling)


def _scores_running(project: Project) -> str | None:
    """The status line while Scores and changepoints runs: holding its lock, for labelling (``SCORES_FIRST_RUNNING``)
    or on its own, or as a cluster job queued or running (``SCORES_RUNNING``); None while it doesn't."""
    from moseq2_common.project import lock_holder
    from moseq2_common.up_to_date import running_where

    holder = lock_holder(project, "scores-and-changepoints")
    if holder is None:
        from moseq2_pca.project import SCORES_STEP, pca_run

        job = pca_run(project, SCORES_STEP)
        if job is None or not job.live:
            return None
        holder = {"started": job.started, "where": "cluster"}
    line = SCORES_FIRST_RUNNING if holder.get("part_of") == "apply-model" else SCORES_RUNNING
    return line.format(when=time_of_day(holder.get("started")) or "earlier",
                       where=running_where(holder))


def status(project: Project) -> StepStatus:
    """The step's status as its GUI shows it (module docstring): ``blocked`` while there is no model or the model
    can't label the project's recordings, ``running`` while some included recordings have no labels from it and
    Scores and changepoints runs, ``none`` while some have none, ``current`` once it labels them all. A fit or
    labelling running is the GUI's to say."""
    from moseq2_model import project as model

    labelled = model.labels_added(project)
    if not labelled:
        return StepStatus("blocked", WAITING)
    try:
        model.check_can_label(project)
    except StepRunning:
        pass
    except ExpectedError as error:
        fix = f" To fix it: {error.fix}" if error.fix else ""
        return StepStatus("blocked", CANT_LABEL.format(problem=f"{error}{fix}"))
    waiting = model.recordings_to_label(project)
    if waiting:
        running = _scores_running(project)
        if running is not None:
            return StepStatus("running", running)
        n = len(waiting)
        return StepStatus("none", TO_LABEL_ONE if n == 1 else TO_LABEL.format(n=n))
    fitted, added = labelled["fitted"], labelled["added"]
    if not added:
        return StepStatus("current", CURRENT_FITTED.format(n=len(fitted)))
    return StepStatus("current", CURRENT_ADDED.format(n=len(fitted) + len(added), fitted=len(fitted),
                                                      added=len(added), when=time_of_day(labelled["when"], at=True)))
