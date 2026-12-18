"""Step 5, Train PCA, as a GUI: whether the trained PCA is up to date, its results, and where training runs.

``train_pca()`` opens it on the project in the notebook's folder. Opening it
reads the project and writes nothing: "Status" is the step's status
(``moseq2_app.status.step_status``: not run yet, up to date, out of date and
why, waiting while an included recording has no extraction), "Results" what the project's
components show (``moseq2_pca.project.train_pca_results``): how much of the
animal's shape change the first components capture, and the first ten
components; "Where it runs" (on this computer, its cores; on a SLURM cluster,
the job's partition, memory and time) and "More settings" show the project's
saved settings. Pressing the button runs ``moseq2_pca.project.train_pca`` with
the settings changed on the page, which it saves first, as ``moseq2 train-pca``
saves the options typed; the button is the answer to replacing the components
trained before ("Train again"). While Extract is out of date or running, the
button stays live with a note saying so, and asks first whether to go ahead with
the extractions as they are (``moseq2_app.notebook._widget``, decision 9).

On this computer the step runs in a process of its own that ends with the kernel
(``moseq2_app.notebook._widget``).
On a cluster it is submitted as one SLURM job, which runs the whole step on its
node, apart from the notebook: closing the notebook or restarting its kernel
leaves it running, and the page asks every few seconds (``poll``) where it
stands (``moseq2_pca.project.pca_run``). A GUI opened while the step's job is
queued or running follows it, wherever it was started; one opened after the job
failed shows why in its problem panel, with the fix (W12 to W14). While a run
on a computer that is not this GUI's holds the step (``moseq2 train-pca``, a
script, another GUI), "Status" says since when and where it was started, the
button is held, and the page asks after it every few seconds until it ends
(``RunningStep.poll_elsewhere``); then every GUI open on the project reads it
again.

While it runs, "Status" says how far along it is in percent
(``moseq2_pca.project.PROGRESS_BAR``), with a bar, when it started, and the time
left once a few percent have gone by. Stop ends it: here at the step's next
checkpoint, on the cluster by cancelling its job
(``moseq2_pca.project.stop``). The PCA from before is kept, the settings the
run saved stay saved, as the page shows them, and the problem panel says when
it stopped and what was kept. When it ends, every GUI open on the project reads
it again, so Scores and changepoints' status follows. A run that finishes
writes the numbers behind "Results" to the step's exports
(``moseq2_pca.project.train_pca_exports``), which the Export button beside
"Results" downloads.

``PCAStep`` is what this step and Scores and changepoints share
(``moseq2_app.notebook.scores``). Each setting shown is declared once, with its
control, in ``moseq2_pca.options``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from typing import ClassVar

from moseq2_app.notebook._widget import RunningStep, session_labels, static_text
from moseq2_common import capture
from moseq2_common.clock import time_of_day
from moseq2_common.computing import available_cores
from moseq2_common.errors import ExpectedError
from moseq2_common.options import from_gui, gui_fields, read_settings, to_gui
from moseq2_common.project import Project
from moseq2_pca.options import PCA_STAGE, TrainPCAComputing, TrainPCAOptions
from moseq2_pca.project import PROGRESS_BAR, RUNNING_TEXTS

__all__ = ["PCAStep", "TrainPCAWidget", "train_pca"]

#: What the problem panel says once Stop has ended training (Claude's drafts).
TRAIN_STOPPED = "Stopped at {when}. The PCA from before is kept."
TRAIN_STOPPED_FIRST = "Stopped at {when}. There was no PCA before."
TRAIN_AGAIN = "press Train PCA to start again."

#: Where a run happens, as the ``run`` trait says it.
CLUSTER = "the cluster"
HERE = "this computer"

#: How often, in seconds, ``wait`` asks where a job stands.
WAIT_POLL = 0.5


class PCAStep(RunningStep):
    """A PCA step's GUI: its status, its results, where it runs and more settings, and its button."""

    PHASE = "pca"
    #: The step's computing class, and the settings "Where it runs" shows from it: the cores on this computer;
    #: on the cluster, the partition and the job's memory and time.
    COMPUTING: ClassVar[type]
    WHERE_IT_RUNS: ClassVar[tuple] = ("cluster_type", "cores", "partition", "memory", "wall_time")
    #: The step's options classes, and the settings "More settings" shows (each from the first class declaring it).
    OPTIONS: ClassVar[tuple] = ()
    MORE_SETTINGS: ClassVar[tuple] = ()

    def __init__(self, project: Project | None = None):
        #: Whether the latest start has shown its job and taken its last look at Stop; from then on Stop cancels the
        #: job itself rather than asking the start to.
        self._handed_over = False
        super().__init__(project)
        self.refresh()

    # ---- reading the project
    def _options_class(self, name: str):
        return next(cls for cls in self.OPTIONS if name in cls.__dataclass_fields__)

    def _read_settings(self) -> dict:
        computing = self.COMPUTING.resolve(read_settings(self.project.config_file, self.COMPUTING, stage_classes=()))
        if computing.cores is None:
            computing = self.COMPUTING.resolve(explicit={**computing.as_dict(), "cores": available_cores()})
        saved = to_gui(computing, self.WHERE_IT_RUNS)
        if isinstance(saved.get("wall_time"), str):  # "auto": the step's own default time
            saved["wall_time"] = to_gui(self.COMPUTING(), ("wall_time",))["wall_time"]
        for cls in self.OPTIONS:
            names = [name for name in self.MORE_SETTINGS if self._options_class(name) is cls]
            if names:
                opts = cls.resolve(read_settings(self.project.config_file, cls, stage_classes=PCA_STAGE))
                saved.update(to_gui(opts, names))
        return saved

    def _read(self) -> None:
        from moseq2_app.status import step_status
        from moseq2_common.bookkeeping import load
        from moseq2_pca import project as pca

        saved = self._read_settings()
        where = gui_fields(self.COMPUTING, self.WHERE_IT_RUNS, saved)
        cores = available_cores()
        for field in where:
            if field["key"] == "cores":
                field.update(max=cores, unit=f"of {cores}")
        more = [field for name in self.MORE_SETTINGS
                for field in gui_fields(self._options_class(name), (name,), saved)]
        self.sections = [
            {"title": "Where it runs", "fields": where},
            {"title": "More settings", "fold": True, "fields": more},
        ]
        self.saved = saved
        try:
            keys = list(load(self.project).sessions)
        except Exception:  # noqa: BLE001 -- a project that lists no sessions yet names none
            keys = []
        labels = session_labels(keys)
        name = lambda key: labels.get(key, key)  # noqa: E731
        job = pca.pca_run(self.project, self.STEP)
        state = step_status(self.project, self.STEP, label=name)
        with self._lock:
            here = self.run.get("state") == "running" and self.run.get("where") == HERE and "started" in self.run
            if job is not None and job.live:
                self.status = self._job_status(job)
            elif here:
                self.status = self._running_status()
            else:
                self.status = self._status_of(state)
        self.results = self._results(name)
        self._pick_up(job)

    def _results(self, name) -> dict:
        """What the step's "Results" show."""
        return {}

    # ---- running here
    def _items(self) -> list[str]:
        return [PROGRESS_BAR]

    def _where(self, settings: Mapping) -> str:
        cluster_type = settings.get("cluster_type", self.saved.get("cluster_type"))
        return CLUSTER if cluster_type == "slurm" else HERE

    def _typed(self, settings: Mapping) -> dict:
        """The settings the page changed from the saved ones, in their own form."""
        changed = {key: value for key, value in settings.items() if key in self.saved and self.saved[key] != value}
        typed = from_gui(self.COMPUTING, {k: v for k, v in changed.items() if k in self.WHERE_IT_RUNS})
        for name in self.MORE_SETTINGS:
            if name in changed:
                typed.update(from_gui(self._options_class(name), {name: changed[name]}))
        return typed

    def _work(self, settings: Mapping, reporter):
        from moseq2_pca.project import PercentReporter

        with self._lock:
            self.run = {**self.run, "started": datetime.now().astimezone().isoformat(timespec="seconds")}
            self.status = self._running_status()
        with PercentReporter(self.STEP, reporter) as percent:
            return self._run_step(self._typed(settings), percent)

    def _run_step(self, typed: dict, reporter):
        raise NotImplementedError

    def _running_status(self) -> dict:
        """The status while a run goes on in this GUI: what it is doing, how far along (``progress``, the bar, in
        percent, with the ``step_times`` the time left is estimated from; None for none) and when it started."""
        run = self.run
        item = run.get("items", {}).get(PROGRESS_BAR) or {}
        percent = int(item.get("done") or 0)
        return {"state": "running", "blocked": False, "progress": percent,
                "step_times": list(item.get("step_times") or []),
                "text": RUNNING_TEXTS[self.STEP].format(percent=percent, when=time_of_day(run.get("started")),
                                                        where="")}

    def _update_item(self, key: str, values: Mapping, *, only_from: str | None = None) -> None:
        """Update the run's row, and the status with it (``_running_status``)."""
        with self._lock:
            super()._update_item(key, values, only_from=only_from)
            if key == PROGRESS_BAR and self.run.get("state") == "running" and "started" in self.run:
                self.status = self._running_status()

    # ---- following a job
    def _job_status(self, job) -> dict:
        """The status while the step's job ``job`` is queued or running: what it is doing, with its percent and
        ``step_times`` once it runs."""
        from moseq2_pca.project import pca_running_text

        running = job.state == "running"
        return {"state": "running", "blocked": False, "text": pca_running_text(job),
                "progress": int(job.done or 0) if running else None,
                "step_times": [list(mark) for mark in job.step_times] if running else []}

    def _show(self, job) -> None:
        """Show the live job ``job``: the run going on, and the status saying how far it has got."""
        self.run = {"state": "running", "where": CLUSTER, "queued": job.state == "queued", "items": {},
                    "started": job.started, "job": job.job_id}
        self.status = self._job_status(job)

    def _pick_up(self, job) -> None:
        """When nothing has run in this GUI yet, show the step's latest job, ``job``: while it is queued or running,
        as a run going on; when it failed, as a run that failed, with why in the problem panel."""
        with self._lock:
            if self.run.get("state") != "idle" or not self._finished.is_set():
                return
            if job is None or not (job.live or job.state == "failed"):
                return
            if job.live:
                self._show(job)
            else:
                self.run = {"state": "failed", "where": CLUSTER, "items": {}, "finished_at": ""}
        if not job.live and job.problem is not None:
            self.report_problem(job.problem)

    def _following(self) -> bool:
        """Whether this GUI shows a job going on that its start has handed over (nothing is still starting)."""
        with self._lock:
            return self.run.get("state") == "running" and self.run.get("where") == CLUSTER and \
                self._finished.is_set()

    def poll(self) -> None:
        """Read where the job shown stands and show it; the page asks every few seconds while it shows one running.
        When the job has ended, every GUI open on the project reads it again. While a run that is not this GUI's
        holds the step, read the project again instead (``poll_elsewhere``)."""
        if not self._following():
            self.poll_elsewhere()
            return
        from moseq2_pca import project as pca

        job = pca.pca_run(self.project, self.STEP)
        if job is not None and job.live:
            with self._lock:
                self._show(job)
            return
        self._show_end(job)

    def _on_poll(self, _content: Mapping) -> None:
        self.poll()

    def _show_end(self, job) -> None:
        """Show the job ``job`` as it ended: finished, stopped or failed (its problem), then have every GUI open on
        the project read it again."""
        with self._lock:
            run = {"state": "finished", "where": CLUSTER, "items": {}, "finished_at": time_of_day(datetime.now())}
            if job is None:
                run["state"] = "idle"
            elif job.state == "stopped":
                run["state"] = "stopped"
            elif job.state == "failed":
                run["state"] = "failed"
            self.run = run
        if job is not None and job.state == "stopped":
            self.report_problem(self._stopped(run["finished_at"], job.started))
        elif job is not None and job.state == "failed" and job.problem is not None:
            self.report_problem(job.problem)
        from moseq2_app.notebook import _state

        _state.changed(self.project)

    # ---- stopping
    def _stopped(self, when: str, since: str | None) -> ExpectedError:
        """What the problem panel says once Stop has ended the run that started at ``since``, at ``when``."""
        raise NotImplementedError

    def stop(self) -> None:
        """Stop the run: one here, at its next checkpoint; the step's job, by cancelling it, at once, or as soon as
        its start has submitted it. A start that has shown its job no longer looks at Stop while it tells the other
        GUIs, so the job it handed over is cancelled here, once that start has finished."""
        with self._lock:
            if not (self._following() or self._handed_over):
                super().stop()
                return
        self._finished.wait()
        self._stop_job()

    def _stop_job(self) -> None:
        from moseq2_pca import project as pca

        job = pca.stop(self.project, self.STEP)
        if job is None:  # it ended before the stop reached it
            self._show_end(pca.pca_run(self.project, self.STEP))
            return
        self._show_end(job if job.state == "stopped" else replace(job, state="stopped"))

    def wait(self, timeout: float | None = None) -> dict:
        """Wait for the run to end (or ``timeout`` seconds), following a job as the page does; the ``run`` dict."""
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
        """Start a run with ``settings`` (as the button sends them); ignored while this GUI shows one going on.
        While the step before is out of date or running it asks first, unless ``even_if_out_of_date`` says to go
        ahead (``RunningStep.start``)."""
        with self._lock:
            if self.run.get("state") == "running":
                return
            if self._finished.is_set():
                self._handed_over = False
            super().start(settings, even_if_out_of_date=even_if_out_of_date)

    def _finish(self, outcome: capture.Outcome) -> dict:
        from moseq2_pca.project import PCARun

        run = super()._finish(outcome)
        job = outcome.value
        if outcome.error is None and isinstance(job, PCARun):
            if job.live:
                # Showing the job and taking the last look at Stop happen together, under the lock ``stop`` takes,
                # so a Stop is either seen here or cancels the handed-over job itself.
                with self._lock:
                    self._show(job)
                    run = dict(self.run)
                    self._handed_over = True
                    stopping = self._stopping.is_set()
                if stopping:  # Stop was pressed while the job was being submitted
                    self._stop_job()
                    with self._lock:
                        return dict(self.run)
                return run
            self._show_end(job)
            with self._lock:
                return dict(self.run)
        if run["state"] == "stopped":
            self.report_problem(self._stopped(run["finished_at"], run.get("started")))
        return run


class TrainPCAWidget(PCAStep):
    """The Train PCA step's GUI (module docstring)."""

    STEP = "train-pca"
    COMPUTING = TrainPCAComputing
    OPTIONS = (TrainPCAOptions,)
    MORE_SETTINGS = ("rank", "train_on_subset")
    _esm = static_text("kit.js", "steps.js", "pca.js")

    def _results(self, name) -> dict:
        from moseq2_pca import project as pca

        return pca.train_pca_results(self.project)

    def _stopped(self, when: str, since: str | None) -> ExpectedError:
        """A stopped training writes nothing, so the PCA there now is the one from before."""
        from moseq2_pca import project as pca

        try:
            kept = pca.components_path(self.project).is_file()
        except Exception:  # noqa: BLE001 -- a project whose bookkeeping can't be read has no PCA to speak of
            kept = False
        return ExpectedError((TRAIN_STOPPED if kept else TRAIN_STOPPED_FIRST).format(when=when), fix=TRAIN_AGAIN)

    def _run_step(self, typed: dict, reporter):
        from moseq2_pca import project as pca

        return self._apart(pca.train_pca, reporter, project=self.project, settings=typed, replace_existing=True,
                           even_if_out_of_date=self._answer())


def train_pca() -> TrainPCAWidget:
    """Open Train PCA: whether it's up to date, its results, and where it runs."""
    return TrainPCAWidget()
