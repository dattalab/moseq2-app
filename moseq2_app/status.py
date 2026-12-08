"""Each step's status across the packages: what its GUI shows and ``moseq2 show-status`` prints.

``step_status(project, step)`` is a step's ``StepStatus``: ``none`` (not run
yet), ``current`` (up to date), ``stale`` (out of date, and why), ``blocked``
(waiting for the step before it) or ``running`` (a fit in progress). Each
package's project layer judges its own output (``moseq2_pca.project.status``,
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

The steps are named as their commands and ``step_lock`` name them: ``train-pca``,
``scores-and-changepoints``, ``fit-model`` and ``analyze``.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from moseq2_common.project import Project, StepStatus

__all__ = ["STEPS", "analysis_status", "fit_running_text", "step_status"]

#: The steps ``step_status`` knows, in pipeline order.
STEPS = ("train-pca", "scores-and-changepoints", "fit-model", "analyze")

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


def step_status(project: Project, step: str, *, label: Callable[[str], str] | None = None) -> StepStatus:
    """Whether ``step``'s output is up to date with ``project``, and why not, as the step's GUI shows it
    (module docstring). ``label`` names each recording in the text (its session key when None)."""
    if step in ("train-pca", "scores-and-changepoints"):
        from moseq2_pca import project as pca

        return pca.status(project, step, label=label)
    if step == "fit-model":
        return _fit_status(project, label)
    if step == "analyze":
        return analysis_status(project, label=label).status
    raise ValueError(f"No step {step!r} has a status here: the steps are {', '.join(STEPS)}.")
