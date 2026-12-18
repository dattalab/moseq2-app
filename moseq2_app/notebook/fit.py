"""Step 7, Fit model, as a GUI: whether the model is up to date, its results, the target syllable length, and
where fitting runs.

``fit_model()`` opens it on the project in the notebook's folder. Opening it
reads the project and writes nothing. "Status" is
``moseq2_app.status.step_status`` (not run yet, up to date, out of date and why,
waiting for Scores and changepoints while that has never run, or how far a
running fit has got, W43, or the stage it is at until its first round ends,
``moseq2_model.project.fit_running_text``; while the scores are out of date or
being computed the button stays live with a note saying so, and asks first
whether to go ahead with them, decision 9); "Results",
once there is a model, what ``moseq2_model.project.fit_results`` gives: how
many syllables make up 99% of the times syllables occur (as Analysis counts), how long syllables last and how
often each syllable occurs, each by its number in the model. "The model" holds the target syllable length: the
changepoints' median (``median``, saved as no target), or a length set on the
page, which starts at that median; "Where it runs" and "More settings" show the
project's saved settings, each declared once, with its control, in
``moseq2_model.options``.

Pressing the button starts ``moseq2_model.project.start`` with the settings
changed on the page, which it saves first, as ``moseq2 fit-model`` saves the
options typed; a target set back to the changepoints' median is saved as
``--target-duration median`` saves it, so the fit aims for whatever their
median is when it runs. The fit runs outside the notebook's kernel, in a child
process of its own on this computer, which ends when the kernel closes or
restarts, or as a SLURM job, which keeps running (W44). While the page shows a fit
running, it asks every few seconds (``poll``) where the fit stands
(``moseq2_model.project.fit_run``): its round, with a bar and the time the
rounds have left (``FitRun.step_times``), and the fit's latest line about
syllable length; once the model is saved, the stage of the syllables' results
the run is at, with a bar and the time that stage has left (``FitRun.stage``);
and "Last updated" with the time of the latest check. Stop ends it
(``moseq2_model.project.stop``) and the model from before is kept (W45), or,
stopped during those stages, the model it fitted and the stages it finished;
the settings the fit saved stay saved, so
the fields keep what was typed, and the model from before reads out of date
once they differ from those it was fitted with. A start refused before the fit
runs (W28, W30, the cluster refusing the job) puts the fit settings back when
there is a model from before, and the fields still keep what was typed, as
changes not yet saved. When the fit ends, every GUI open on the project reads
it again, so the results, the settings and the later steps' status follow.

A GUI opened while a fit is queued or running follows it, wherever it was
started; one opened after the latest fit died (killed for memory, a cluster
job that failed) shows why in its problem panel, with the fix (W46, W12 to
W14). Labelling new recordings with the model (``moseq2_app.notebook.apply``)
runs as a fit does: a GUI opened while it is queued or running follows it in
its words, and leaves how it failed to the Apply model step.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from moseq2_app.notebook._widget import RunningStep, checked_now, session_labels, static_text
from moseq2_common import capture
from moseq2_common.clock import time_of_day
from moseq2_common.computing import available_cores
from moseq2_common.errors import ExpectedError
from moseq2_common.options import from_gui, gui_fields, read_settings, to_gui
from moseq2_common.project import Project
from moseq2_model.options import MEDIAN, MODEL_STAGE, FitComputing, FitOptions

__all__ = ["FitWidget", "fit_model"]

#: The settings each section shows: the model's, where it runs, then the folded ones.
THE_MODEL = ("target_duration",)
WHERE_IT_RUNS = ("cluster_type", "cores", "partition", "memory", "wall_time")
MORE_SETTINGS = ("num_iter", "robust")

#: What "Where it runs" says under its title (W44; Claude's draft, for John).
RUNS_APART = ("On this computer you can keep using the notebook. Stop or closing the notebook ends the fit; run "
              "this cell again to continue it from its last save. On the cluster the fit keeps running when the "
              "notebook closes, and this step picks it up again when you run the cell.")

#: The target syllable length's two choices: the changepoints' median, or a length set on the page (Claude's
#: drafts).
TARGET_CHOICES = ((MEDIAN, "The changepoints' median"), ("own", "A length you set"))

#: The choices of a cluster fit's time per job: from the frames and rounds (``auto``), or hours (Claude's drafts).
WALL_TIMES = (("auto", "From the recordings and rounds"), (2, "2 hours"), (6, "6 hours"), (12, "12 hours"),
              (24, "24 hours"), (48, "48 hours"))

#: What the panel says of the model once labelling is stopped (Claude's draft).
STOPPED_LABELLING = "The model is kept as it was, with no labels added."

#: Where a run happens, as the ``run`` trait says it.
CLUSTER = "the cluster"
HERE = "this computer"

#: How often, in seconds, ``wait`` asks where the fit stands.
WAIT_POLL = 0.5


def _time_choices(current) -> list[dict]:
    """The time per job's choices (``WALL_TIMES``), with ``current`` (as the control shows it) added when they
    lack it."""
    choices = [{"value": value, "label": label} for value, label in WALL_TIMES]
    if current is not None and all(choice["value"] != current for choice in choices):
        if not isinstance(current, (int, float)):
            label = str(current)
        else:
            label = "1 hour" if current == 1 else f"{current:g} hours"
        choices.append({"value": current, "label": label})
    return choices


def _hint(median: float | None) -> str:
    """The note under the target syllable length: where its starting value comes from (the prototype's)."""
    if median is None:
        return ""
    return f"From Scores and changepoints: the animal switches movement about every {median:.1f} s."


def _changepoints_median(project: Project) -> float | None:
    """The median time between the project's changepoints, in seconds; None when it has none that can be read."""
    from moseq2_common.bookkeeping import BookkeepingError, load, resolve_path
    from moseq2_common.changepoints import read_changepoints

    try:
        stored = load(project).pca.get("changepoints")
    except BookkeepingError:
        stored = None
    path = Path(resolve_path(project, stored)) if stored else Path(project.folder) / "_pca" / "changepoints.h5"
    try:
        return read_changepoints(path).median() if path.is_file() else None
    except (OSError, KeyError, ValueError):
        return None


class FitWidget(RunningStep):
    """The Fit model step's GUI (module docstring)."""

    STEP = "fit-model"
    PHASE = "modeling"
    _esm = static_text("kit.js", "steps.js", "fit.js")

    def __init__(self, project: Project | None = None):
        #: Whether the latest start has shown its fit and taken its last look at Stop; from then on Stop stops the
        #: fit itself rather than asking the start to.
        self._handed_over = False
        super().__init__(project)
        self.refresh()

    # ---- reading the project
    def _labels(self) -> dict:
        from moseq2_common.bookkeeping import load

        try:
            keys = list(load(self.project).sessions)
        except Exception:  # noqa: BLE001 -- a project that lists no sessions yet names none
            keys = []
        return session_labels(keys)

    def _read_settings(self) -> tuple[dict, list]:
        """The saved settings as the controls show them, and the sections showing them."""
        from moseq2_model import project as model

        config = self.project.config_file
        computing = FitComputing.resolve(read_settings(config, FitComputing, stage_classes=()))
        if computing.cores is None:
            computing = FitComputing.resolve(explicit={**computing.as_dict(), "cores": available_cores()})
        opts = FitOptions.resolve(read_settings(config, FitOptions, stage_classes=MODEL_STAGE))
        median = _changepoints_median(self.project)
        saved = {**to_gui(computing, WHERE_IT_RUNS), **to_gui(opts, THE_MODEL + MORE_SETTINGS)}
        if saved["target_duration"] is None:
            saved["target_duration"] = MEDIAN

        # the target's control (``target`` in fit.js) chooses the median or a length, which starts at the median
        target, = gui_fields(FitOptions, THE_MODEL, saved)
        target["choices"] = [{"value": value, "label": label} for value, label in TARGET_CHOICES]
        target["median"] = None if median is None else round(median, 2)
        hint = _hint(median)
        if hint:
            target["hint"] = hint
        if opts.kappa is not None:
            target.update(note=model.kappa_line(self.project, opts.kappa), note_warn=True)

        # the time per job's choices are this step's (WALL_TIMES), with the saved time added when they lack it
        where = gui_fields(FitComputing, WHERE_IT_RUNS, {k: v for k, v in saved.items() if k != "wall_time"})
        cores = available_cores()
        for field in where:
            if field["key"] == "cores":
                field.update(max=cores, unit=f"of {cores}")
            if field["key"] == "wall_time":
                field["choices"] = _time_choices(saved.get("wall_time"))
        more = gui_fields(FitOptions, MORE_SETTINGS, saved)
        sections = [
            {"title": "The model", "fields": [target]},
            {"title": "Where it runs", "note": RUNS_APART, "fields": where},
            {"title": "More settings", "fold": True, "fields": more},
        ]
        return saved, sections

    def _read(self) -> None:
        from moseq2_app.status import step_status
        from moseq2_model import project as model

        fit = model.fit_run(self.project)
        labels = self._labels()
        name = lambda key: labels.get(key, key)  # noqa: E731
        if fit is not None and fit.live:
            self.status = {"state": "running", "text": model.fit_running_text(fit), "blocked": False}
        else:
            self.status = self._status_of(step_status(self.project, self.STEP, label=name))
        saved, sections = self._read_settings()
        self.sections = sections
        self.saved = saved
        self.results = model.fit_results(self.project)
        self._pick_up(fit)

    def _shows(self, fit) -> bool:
        """Whether this GUI picks up ``fit`` when it opens (``_pick_up``): a fit, or labelling while it is queued or
        running."""
        return not fit.labelling or fit.live

    def _pick_up(self, fit) -> None:
        """When nothing has run in this GUI yet, show the project's latest fit, ``fit``: while it is queued or
        running, as a run going on; when it died, as a run that failed, with why in the problem panel."""
        with self._lock:
            if self.run.get("state") != "idle" or not self._finished.is_set():
                return
        if fit is None or not (fit.live or fit.state == "failed") or not self._shows(fit):
            return
        with self._lock:
            if self.run.get("state") != "idle":
                return
            if fit.live:
                self._show(fit)
            else:
                self.run = {"state": "failed", "where": self._place(fit), "items": {}, "finished_at": ""}
        if not fit.live and fit.problem is not None:
            self.report_problem(fit.problem)

    # ---- following a fit
    @staticmethod
    def _place(fit) -> str:
        return CLUSTER if fit.job_id else HERE

    def _stage(self) -> str:
        """The fit's latest line about how long syllables last, from its progress file; empty before the first and
        once the run computes the syllables' results, whose stage the status says."""
        from moseq2_common.report import read_progress
        from moseq2_common.syllables import AFTER_FIT
        from moseq2_model import project as model
        from moseq2_model.steps import APPLY_BAR
        from moseq2_model.train.util import FIT_BAR

        progress = read_progress(Path(self.project.folder) / model.PROGRESS_FILE) or {}
        stage = str(progress.get("stage") or "")
        return "" if stage in (FIT_BAR, APPLY_BAR, *AFTER_FIT) else stage

    def _show(self, fit) -> None:
        """Show the live fit ``fit``: the run going on, when the page last heard from it (``checked``), how far it
        has got with the latest steps of what it counts (``step_times``, from which the page estimates the time
        left), and, once the model is saved, which stage of the syllables' results it is at (``stage_number`` of
        ``stages``); and the status saying how far it has got."""
        from moseq2_common.syllables import AFTER_FIT

        number = AFTER_FIT.index(fit.stage) + 1 if fit.stage in AFTER_FIT else None
        from moseq2_model.project import started_elsewhere

        self.run = {"state": "running", "where": self._place(fit), "started_in": started_elsewhere(fit),
                    "queued": fit.state == "queued",
                    "done": int(fit.done or 0), "total": fit.total, "stage": self._stage(), "items": {},
                    "labelling": fit.labelling, "after_fit": fit.stage, "checked": checked_now(),
                    "step_times": [list(mark) for mark in fit.step_times or []], "stage_number": number,
                    "stages": len(AFTER_FIT)}
        from moseq2_model.project import fit_running_text

        self.status = {"state": "running", "text": fit_running_text(fit), "blocked": False}

    def _following(self) -> bool:
        """Whether this GUI shows a fit going on that its start has handed over (nothing is still starting)."""
        with self._lock:
            return self.run.get("state") == "running" and self._finished.is_set()

    def poll(self) -> None:
        """Read where the fit shown stands and show it; the page asks every few seconds while it shows one running.
        When the fit has ended, every GUI open on the project reads it again. While a run that is not this GUI's
        holds the step, read the project again instead (``poll_elsewhere``)."""
        if not self._following():
            self.poll_elsewhere()
            return
        from moseq2_model import project as model

        fit = model.fit_run(self.project)
        if fit is not None and fit.live:
            with self._lock:
                self._show(fit)
            return
        self._show_end(fit)

    def _on_poll(self, _content: Mapping) -> None:
        self.poll()

    def _show_end(self, fit) -> None:
        """Show the fit ``fit`` as it ended: finished, stopped (W45) or failed (its problem), then have every GUI
        open on the project read it again."""
        with self._lock:
            run = {"state": "finished", "where": self.run.get("where", HERE), "items": {},
                   "finished_at": time_of_day(datetime.now())}
            if fit is None:
                run["state"] = "idle"
            elif fit.state == "stopped":
                run["state"] = "stopped"
            elif fit.state == "failed":
                run["state"] = "failed"
            self.run = run
        if fit is not None and fit.state == "stopped":
            self.report_problem(self._stopped(fit))
        elif fit is not None and fit.state == "failed" and fit.problem is not None:
            self.report_problem(fit.problem)
        from moseq2_app.notebook import _state

        _state.changed(self.project)

    def _stopped(self, fit) -> ExpectedError:
        """W45: what the panel says once the fit ``fit``, or labelling, is stopped; stopped while computing the
        syllables' results, that the model is kept with the results finished (Claude's draft)."""
        from moseq2_model import project as model

        words = fit.words
        if fit.stage or fit.finishing:
            return ExpectedError(f"Stopped at {time_of_day(datetime.now())}, {model.where_it_ended(fit)}. "
                                 f"{model.what_is_kept(fit).capitalize()}.",
                                 fix=f"press {words.button} to finish the syllables' results.")
        if fit.labelling:
            kept = STOPPED_LABELLING
        elif (Path(self.project.folder) / model.MODEL_FILE).is_file():
            kept = "The model from before is kept."
        else:
            kept = "There was no model before."
        return ExpectedError(f"Stopped at {time_of_day(datetime.now())}, at {words.unit} {fit.done or 0} of "
                             f"{fit.total}. {kept}", fix=f"press {words.button} to start again.")

    def stop(self) -> None:
        """Stop the fit: one going on, at once (``moseq2_model.project.stop``); one still starting, as soon as it
        has started. A start that has shown its fit no longer looks at Stop while it tells the other GUIs, so the
        fit it handed over is stopped here, once that start has finished."""
        with self._lock:
            if not (self._following() or self._handed_over):
                super().stop()
                return
        self._finished.wait()
        self._stop_fit()

    def _stop_fit(self) -> None:
        from moseq2_model import project as model

        fit = model.stop(self.project)
        if fit is None:  # it ended before the stop reached it
            self._show_end(model.fit_run(self.project))
            return
        self._show_end(fit if fit.state == "stopped" else _as_stopped(fit))

    def wait(self, timeout: float | None = None) -> dict:
        """Wait for the fit to end (or ``timeout`` seconds), following it as the page does; the ``run`` dict."""
        end = None if timeout is None else time.monotonic() + timeout
        self._finished.wait(timeout)
        while self._following() and (end is None or time.monotonic() < end):
            self.poll()
            if self._following():
                time.sleep(WAIT_POLL)
        with self._lock:
            return dict(self.run)

    # ---- starting
    def start(self, settings: Mapping | None = None, *, even_if_out_of_date: bool | None = None) -> None:
        """Start a fit with ``settings`` (as the button sends them); ignored while this GUI shows one going on.
        While Scores and changepoints is out of date or running it asks first, unless ``even_if_out_of_date``
        says to go ahead (``RunningStep.start``)."""
        with self._lock:
            if self.run.get("state") == "running":
                return
            if self._finished.is_set():
                self._handed_over = False
            super().start(settings, even_if_out_of_date=even_if_out_of_date)

    def _where(self, settings: Mapping) -> str:
        cluster_type = settings.get("cluster_type", self.saved.get("cluster_type"))
        return CLUSTER if cluster_type == "slurm" else HERE

    def _typed(self, settings: Mapping) -> dict:
        """The settings the page changed from the saved ones, in their own form. A dropdown sends its choice as
        text ("6"), so each is first matched back to the choice's own value (6 hours, not "6", which SLURM would
        read as minutes)."""
        choices = {field["key"]: field["choices"] for section in self.sections for field in section["fields"]
                   if field["type"] == "choice"}

        def own(key, value):
            return next((choice["value"] for choice in choices.get(key, ()) if str(choice["value"]) == str(value)),
                        value)

        settings = {key: own(key, value) for key, value in settings.items()}
        changed = {key: value for key, value in settings.items() if key in self.saved and self.saved[key] != value}
        if "target_duration" in changed:
            # the changepoints' median is no target, as `--target-duration median` gives; a length is seconds
            target = changed["target_duration"]
            changed["target_duration"] = None if target in (MEDIAN, None, "") else float(target)
        return {**from_gui(FitComputing, {k: v for k, v in changed.items() if k in WHERE_IT_RUNS}),
                **from_gui(FitOptions, {k: v for k, v in changed.items() if k in THE_MODEL + MORE_SETTINGS})}

    def _work(self, settings: Mapping, reporter):
        from moseq2_model import project as model

        return model.start(self.project, settings=self._typed(settings), even_if_out_of_date=self._answer(),
                           reporter=reporter)

    def _finish(self, outcome: capture.Outcome) -> dict:
        run = super()._finish(outcome)
        fit = outcome.value
        if outcome.error is not None or fit is None:
            return run
        if fit.live:
            # Showing the fit and taking the last look at Stop happen together, under the lock ``stop`` takes, so a
            # Stop is either seen here or stops the handed-over fit itself.
            with self._lock:
                self._show(fit)
                run = dict(self.run)
                self._handed_over = True
                stopping = self._stopping.is_set()
            if stopping:  # Stop was pressed while the fit was starting
                self._stop_fit()
                with self._lock:
                    return dict(self.run)
            return run
        self._show_end(fit)
        with self._lock:
            return dict(self.run)


def _as_stopped(fit):
    """``fit`` (as ``stop`` found it, queued or running) as the stop leaves it."""
    from dataclasses import replace

    return replace(fit, state="stopped")


def fit_model() -> FitWidget:
    """Open Fit model: whether it's up to date, its results, the target syllable length, and where it runs."""
    return FitWidget()
