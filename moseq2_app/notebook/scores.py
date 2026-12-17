"""Step 6, Scores and changepoints, as a GUI: whether they are up to date, their results, and where they run.

``scores_and_changepoints()`` opens it on the project in the notebook's folder.
Opening it reads the project and writes nothing: "Status" is the step's status
(``moseq2_app.status.step_status``: waiting while Train PCA has never run, not
run yet, up to date, or out of date and why), "Results" what the
project's changepoints and scores show (``moseq2_pca.project.scores_results``):
how long the animal holds a movement before switching, and a few seconds of one
recording's first three components with the switches found; "Where it runs" and
"More settings" show the project's saved settings. Pressing the button runs
``moseq2_pca.project.scores_and_changepoints``, the scores then the
changepoints, with the settings changed on the page, which it saves first, as
``moseq2 scores-and-changepoints`` saves the options typed; the button is the
answer to replacing the scores computed before. While Train PCA is out of date
or running, including when it was trained with other settings than
``config.yaml`` sets now, the button stays live with a note saying so, and asks
first whether to go ahead with the components as they are
(``moseq2_app.notebook._widget``, decision 9); going ahead computes the scores
with the PCA as it was trained.

It runs as Train PCA does (``moseq2_app.notebook.pca``): on this computer in
the background of the notebook's own Python, on a cluster as one SLURM job the
page follows, with how far along it is through both in percent and the time
left. Stop ends it: an output it hasn't finished keeps what was there before,
and the problem panel says when it stopped and which were kept (the scores are
written before the changepoints are found). A run that finishes writes the
numbers behind "Results" to the step's exports
(``moseq2_pca.project.scores_exports``), which the Export button downloads.
"""

from __future__ import annotations

from datetime import datetime

from moseq2_app.notebook._widget import static_text
from moseq2_app.notebook.pca import PCAStep
from moseq2_common.errors import ExpectedError
from moseq2_common.records import run_of
from moseq2_pca.options import ApplyPCAOptions, ChangepointsOptions, ScoresComputing

__all__ = ["ScoresWidget", "scores_and_changepoints"]

#: What the problem panel says once Stop has ended the run: before the scores were written, then after (Claude's
#: drafts).
STOPPED = "Stopped at {when}. The scores and changepoints from before are kept."
STOPPED_FIRST = "Stopped at {when}. There were no scores or changepoints before."
STOPPED_AFTER_SCORES = "Stopped at {when}, after the scores were computed. The changepoints from before are kept."
STOPPED_AFTER_SCORES_FIRST = "Stopped at {when}, after the scores were computed. There were no changepoints before."
COMPUTE_AGAIN = "press Compute to start again."


def _at_or_after(when, since) -> bool:
    """Whether the time ``when`` is at or after ``since`` (both as records write them, with their UTC offsets)."""
    try:
        first, then = datetime.fromisoformat(str(since)), datetime.fromisoformat(str(when))
    except (TypeError, ValueError):
        return False
    first = first if first.tzinfo is not None else first.astimezone()
    then = then if then.tzinfo is not None else then.astimezone()
    return then >= first


class ScoresWidget(PCAStep):
    """The Scores and changepoints step's GUI (module docstring)."""

    STEP = "scores-and-changepoints"
    COMPUTING = ScoresComputing
    OPTIONS = (ChangepointsOptions, ApplyPCAOptions)
    MORE_SETTINGS = ("threshold", "sigma", "dims")
    _esm = static_text("kit.js", "steps.js", "scores.js")

    def _results(self, name) -> dict:
        from moseq2_pca import project as pca

        results = pca.scores_results(self.project)
        if "session" in results:
            results["session"] = name(results["session"])
        return results

    def _run_step(self, typed: dict, reporter):
        from moseq2_pca import project as pca

        return pca.scores_and_changepoints(self.project, settings=typed, replace_existing=True,
                                           even_if_out_of_date=self._answer(), reporter=reporter)

    def _stopped(self, when: str, since: str | None) -> ExpectedError:
        """A stopped run never writes the changepoints, so those there now are the ones from before; the scores are
        the run's when their record started at or after it did."""
        from moseq2_pca import project as pca

        try:
            scores, changepoints = pca.scores_path(self.project), pca.changepoints_path(self.project)
        except Exception:  # noqa: BLE001 -- a project whose bookkeeping can't be read has no outputs to speak of
            return ExpectedError(STOPPED_FIRST.format(when=when), fix=COMPUTE_AGAIN)
        written = run_of(scores) if scores.is_file() else None
        if written is not None and _at_or_after(written.get("started"), since):
            text = STOPPED_AFTER_SCORES if changepoints.is_file() else STOPPED_AFTER_SCORES_FIRST
        else:
            text = STOPPED if scores.is_file() else STOPPED_FIRST
        return ExpectedError(text.format(when=when), fix=COMPUTE_AGAIN)


def scores_and_changepoints() -> ScoresWidget:
    """Open Scores and changepoints: whether they're up to date, their results, and where they run."""
    return ScoresWidget()
