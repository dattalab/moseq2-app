"""Apply model, as a GUI: labelling new recordings with the project's own model.

``apply_model()`` opens it on the project in the notebook's folder. It is not
one of the notebook's cells: the help page ``APPLY_PAGE`` ("Applying a model to
new recordings") has a person add a cell with those two lines once they have
extracted new recordings into the project, and the band under the sections links
that page.
Opening it reads the project and writes nothing. "Status" is
``moseq2_app.apply.status`` (waiting for Fit model, can't label and why, how
many included recordings have no labels from the model yet, or up to date, when
the button rests; while Scores and changepoints runs, computing the scores
first for labelling started elsewhere or on its own, that, with the button held
and the page asking after it until it ends), or,
while labelling is queued or running, how far it has got
(``moseq2_model.project.fit_running_text``); while a fit runs, it waits for it.
"New recordings" lists the included recordings the model labels nothing of yet,
one per line (``moseq2_model.project.recordings_to_label``), and "Where it runs"
shows the project's saved ``computing.apply-model`` settings, each declared
once, with its control, in ``moseq2_model.options.ApplyComputing``. Nothing is
picked: the model and its PCA are the project's, at their fixed places.

Pressing the button runs ``moseq2_app.apply.start`` in the background with the
settings changed on the page, which it saves first: the PC scores computed again
first when they are not up to date, then labelling started apart from the
notebook, in a child process of its own on this computer, which ends when the
kernel closes or restarts, or as a SLURM job, which keeps running. The page
follows it as the Fit model step follows a fit (``FitWidget``): its recordings
with a bar and the time left, "Last updated" with the time of the latest check,
Stop, and how it ended, with a failure's fix in the problem panel.
When it ends, every GUI open on the project reads it again, so Fit model's and
Analysis's status follow. A GUI opened while labelling is queued or running
follows it, wherever it was started.
"""

from __future__ import annotations

from collections.abc import Mapping

import traitlets

from moseq2_app.notebook._widget import static_text
from moseq2_app.notebook.fit import FitWidget, _time_choices
from moseq2_common.computing import available_cores
from moseq2_common.help_pages import APPLY_PAGE, wiki_link
from moseq2_common.options import from_gui, gui_fields, read_settings, to_gui
from moseq2_model.options import ApplyComputing

__all__ = ["ApplyWidget", "apply_model"]

#: The settings "Where it runs" shows.
WHERE_IT_RUNS = ("cluster_type", "cores", "partition", "memory", "wall_time")

#: What "Where it runs" says under its title (Claude's draft, in W44's form).
RUNS_APART = ("On this computer you can keep using the notebook. Stop or closing the notebook ends the labelling; "
              "run this cell again to start it again. On the cluster labelling keeps running when the notebook "
              "closes, and this step picks it up again when you run the cell.")
#: The status while a fit runs (Claude's draft).
FIT_RUNNING = "Waiting for Fit model: a fit is running. Run this cell again once it has finished."


class ApplyWidget(FitWidget):
    """The Apply model step's GUI (module docstring)."""

    STEP = "apply-model"
    NAME = "Apply model"
    PHASE = "modeling"
    _esm = static_text("kit.js", "steps.js", "apply.js")
    #: The help page the band under the sections links: its name and address.
    help_page = traitlets.Dict(default_value={"page": APPLY_PAGE, "link": wiki_link(APPLY_PAGE)}).tag(sync=True)

    # ---- reading the project
    def _read_settings(self) -> tuple[dict, list]:
        """The saved settings of where labelling runs as the controls show them, and the section showing them."""
        config = self.project.config_file
        computing = ApplyComputing.resolve(read_settings(config, ApplyComputing, stage_classes=()))
        if computing.cores is None:
            computing = ApplyComputing.resolve(explicit={**computing.as_dict(), "cores": available_cores()})
        saved = to_gui(computing, WHERE_IT_RUNS)
        where = gui_fields(ApplyComputing, WHERE_IT_RUNS, {k: v for k, v in saved.items() if k != "wall_time"})
        cores = available_cores()
        for field in where:
            if field["key"] == "cores":
                field.update(max=cores, unit=f"of {cores}")
            if field["key"] == "wall_time":
                field["choices"] = _time_choices(saved.get("wall_time"))
        return saved, [{"title": "Where it runs", "note": RUNS_APART, "fields": where}]

    def _read(self) -> None:
        from moseq2_app.apply import status
        from moseq2_model import project as model

        fit = model.fit_run(self.project)
        labels = self._labels()
        if fit is not None and fit.live and fit.labelling:
            self.status = {"state": "running", "text": model.fit_running_text(fit), "blocked": False}
        elif fit is not None and fit.live:
            self.status = {"state": "blocked", "text": FIT_RUNNING, "blocked": True}
        else:
            # up to date leaves nothing to label, so the button rests as it does while waiting
            found = status(self.project)
            self.status = {"state": found.state, "text": found.text, "blocked": found.state in ("blocked", "current")}
        saved, sections = self._read_settings()
        self.sections = sections
        self.saved = saved
        self.results = {"to_label": [labels.get(item["key"], item["key"])
                                     for item in model.recordings_to_label(self.project)]}
        self._pick_up(fit)

    def _shows(self, fit) -> bool:
        """Labelling only: a fit is Fit model's to show."""
        return fit.labelling

    # ---- starting
    def _typed(self, settings: Mapping) -> dict:
        """The settings the page changed from the saved ones, in their own form; a dropdown's choice is matched
        back to its own value first, as ``FitWidget._typed`` does."""
        choices = {field["key"]: field["choices"] for section in self.sections for field in section["fields"]
                   if field["type"] == "choice"}

        def own(key, value):
            return next((choice["value"] for choice in choices.get(key, ()) if str(choice["value"]) == str(value)),
                        value)

        changed = {key: own(key, value) for key, value in settings.items()
                   if key in self.saved and self.saved[key] != own(key, value)}
        return from_gui(ApplyComputing, {k: v for k, v in changed.items() if k in WHERE_IT_RUNS})

    def _work(self, settings: Mapping, reporter):
        from moseq2_app import apply

        return apply.start(self.project, settings=self._typed(settings), reporter=reporter)


def apply_model() -> ApplyWidget:
    """Open Apply model: label new recordings with the project's model."""
    return ApplyWidget()
