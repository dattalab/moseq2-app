"""Step 6, Scores and changepoints, as a GUI: whether they are up to date, their results, and where they run.

``scores_and_changepoints()`` opens it on the project in the notebook's folder.
Opening it reads the project and writes nothing: "Status" is
``moseq2_pca.project.status`` (waiting for Train PCA while that is not up to
date, not run yet, up to date, or out of date and why), "Results" what the
project's changepoints and scores show (``moseq2_pca.project.scores_results``):
how long the mouse holds a movement before switching, and a few seconds of one
recording's first three components with the switches found; "Where it runs" and
"More settings" show the project's saved settings. Pressing the button runs
``moseq2_pca.project.scores_and_changepoints`` in the background, the scores
then the changepoints, with the settings changed on the page, which it saves
first, as ``moseq2 scores-and-changepoints`` saves the options typed; the button
is the answer to replacing the scores computed before. While it runs, a line
follows its progress through both.

Like Train PCA (``moseq2_app.notebook.pca``), the work runs in the notebook's
own Python, and "Where it runs" says so (W20).
"""

from __future__ import annotations

from moseq2_app.notebook._widget import static_text
from moseq2_app.notebook.pca import PCAStep
from moseq2_pca.options import ApplyPCAOptions, ChangepointsOptions, ScoresComputing
from moseq2_pca.pca.util import CHANGEPOINTS_BAR, SCORES_BAR

__all__ = ["ScoresWidget", "scores_and_changepoints"]


class ScoresWidget(PCAStep):
    """The Scores and changepoints step's GUI (module docstring)."""

    STEP = "scores-and-changepoints"
    COMPUTING = ScoresComputing
    OPTIONS = (ChangepointsOptions, ApplyPCAOptions)
    MORE_SETTINGS = ("threshold", "sigma", "dims")
    PHASES = (SCORES_BAR, CHANGEPOINTS_BAR)
    _esm = static_text("kit.js", "steps.js", "scores.js")

    def _results(self, name) -> dict:
        from moseq2_pca import project as pca

        results = pca.scores_results(self.project)
        if "session" in results:
            results["session"] = name(results["session"])
        return results

    def _run_step(self, typed: dict, reporter):
        from moseq2_pca import project as pca

        return pca.scores_and_changepoints(self.project, settings=typed, replace_existing=True, reporter=reporter)


def scores_and_changepoints() -> ScoresWidget:
    """Open Scores and changepoints: whether they're up to date, their results, and where they run."""
    return ScoresWidget()
