"""Step 5, Train PCA, as a GUI: whether the trained PCA is up to date, its results, and where training runs.

``train_pca()`` opens it on the project in the notebook's folder. Opening it
reads the project and writes nothing: "Status" is the step's status
(``moseq2_app.status.step_status``: not run yet, up to date, out of date and
why, waiting while an included recording has no extraction), "Results" what the project's
components show (``moseq2_pca.project.train_pca_results``): how much of the
mouse's shape change the first components capture, and the first ten
components; "Where it runs" and "More settings" show the project's saved
settings. Pressing the button runs ``moseq2_pca.project.train_pca`` in the
background with the settings changed on the page, which it saves first, as
``moseq2 train-pca`` saves the options typed; the button is the answer to
replacing the components trained before ("Train again"). While Extract is out
of date or running, the button stays live with a note saying so, and asks first
whether to go ahead with the extractions as they are
(``moseq2_app.notebook._widget``, decision 9). While it runs, "Status"
says so, with how far along it is and when it started, and Stop ends it at the
step's next checkpoint: the PCA from before is kept, the settings the run saved
stay saved, as the page shows them, and the problem panel says when it stopped
and what was kept. When it ends, every GUI open on the project reads it again,
so Scores and changepoints' status follows.

The work runs in the notebook's own Python, even when its dask workers are
cluster jobs, so closing the notebook stops it; "Where it runs" says so (W20).

When Setup names a model fitted before (``moseq2_common.trained``), the step
uses that model's PCA rather than training one (``mode`` ``trained``): "The
PCA" names it in place of the settings, and the button, "Use it", copies it
into the project (``moseq2_pca.project.adopt_pca``, through ``train_pca``). The
copy takes about a second and has no Stop.

``PCAStep`` is what this step and Scores and changepoints share
(``moseq2_app.notebook.scores``). Each setting shown is declared once, with its
control, in ``moseq2_pca.options``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import ClassVar

import traitlets

from moseq2_app.notebook._widget import RunningStep, session_labels, static_text
from moseq2_common.clock import time_of_day
from moseq2_common.computing import available_cores
from moseq2_common.errors import ExpectedError
from moseq2_common.options import from_gui, gui_fields, read_settings, to_gui
from moseq2_common.project import Project
from moseq2_common.trained import trained
from moseq2_pca.options import PCA_STAGE, TrainPCAComputing, TrainPCAOptions
from moseq2_pca.pca.util import TRAINING_BAR

__all__ = ["PCAStep", "TrainPCAWidget", "train_pca"]

#: What both PCA steps say beside "Where it runs" (W20).
RUNS_IN_THE_NOTEBOOK = ("This runs inside this notebook, even on the cluster: closing the notebook or restarting its "
                        "kernel stops it.")
#: What Train PCA says in place of its settings when Setup names a model fitted before (Claude's draft).
USES_PCA = ("Setup names a model fitted before, so this project uses its PCA, {pca}, from {project}. Use it copies "
            "the PCA into this project with the settings it was trained with.")
#: What Train PCA's status says while it trains, or copies the PCA of a model fitted before (Claude's drafts).
TRAINING = "Training: {percent}% done, started {when}{where}."
COPYING = "Copying the PCA into this project, started {when}."
#: What the problem panel says once Stop has ended training (Claude's drafts).
TRAIN_STOPPED = "Stopped at {when}. The PCA from before is kept."
TRAIN_STOPPED_FIRST = "Stopped at {when}. There was no PCA before."
TRAIN_AGAIN = "press Train PCA to start again."


class _Phase:
    """A bar of one of a step's phases: moves the run's progress through that phase's share of the whole."""

    def __init__(self, widget: PCAStep, index: int, total: int | None):
        self._widget, self._index, self._total = widget, index, total
        self._done = 0
        widget._phase(index, 0.0)

    def advance(self, n: int = 1) -> None:
        self._done += n
        if self._total:
            self._widget._phase(self._index, min(1.0, self._done / self._total))

    def __enter__(self) -> _Phase:
        return self

    def __exit__(self, kind, error, _traceback) -> None:
        if error is None:
            self._widget._phase(self._index, 1.0)


class _NoBar:
    def advance(self, n: int = 1) -> None:
        pass

    def __enter__(self) -> _NoBar:
        return self

    def __exit__(self, *exc) -> None:
        pass


class _PhaseReporter:
    """The reporter a PCA step runs with in its GUI: the bars of the step's phases (``PCAStep.PHASES``) move the
    run's one progress line; status lines, warnings and Stop are the GUI's reporter's."""

    def __init__(self, widget: PCAStep, reporter):
        self._widget, self._reporter = widget, reporter

    def status(self, text: str) -> None:
        self._reporter.status(text)

    def warning(self, text: str) -> None:
        self._reporter.warning(text)

    def progress(self, label: str, total: int | None = None, *, unit: str = ""):
        if label in self._widget.PHASES:
            return _Phase(self._widget, self._widget.PHASES.index(label), total)
        return _NoBar()

    def stop_requested(self) -> bool:
        return self._reporter.stop_requested()


class PCAStep(RunningStep):
    """A PCA step's GUI: its status, its results, where it runs and more settings, and its button."""

    PHASE = "pca"
    #: The step's computing class, and the settings "Where it runs" shows from it: the cores on this computer;
    #: on the cluster, the partition, the jobs at once, each job's memory and time, and the commands each job
    #: runs first.
    COMPUTING: ClassVar[type]
    WHERE_IT_RUNS: ClassVar[tuple] = ("cluster_type", "cores", "partition", "nworkers", "memory", "wall_time",
                                      "prefix")
    #: The step's options classes, and the settings "More settings" shows (each from the first class declaring it).
    OPTIONS: ClassVar[tuple] = ()
    MORE_SETTINGS: ClassVar[tuple] = ()
    #: The labels of the bars that are the step's phases, in order; the run's progress moves through them.
    PHASES: ClassVar[tuple] = ()
    #: What the status says while the step runs: how far along (``{percent}``), when it started (``{when}``) and
    #: `` on the cluster`` there (``{where}``).
    RUNNING: ClassVar[str] = ""

    def __init__(self, project: Project | None = None):
        #: What the step's outputs were before the run going on or last run (``_kept``).
        self._before = None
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

        saved = self._read_settings()
        where = gui_fields(self.COMPUTING, self.WHERE_IT_RUNS, saved)
        cores = available_cores()
        for field in where:
            if field["key"] == "cores":
                field.update(max=cores, unit=f"of {cores}")
        more = [field for name in self.MORE_SETTINGS
                for field in gui_fields(self._options_class(name), (name,), saved)]
        self.sections = [
            {"title": "Where it runs", "note": RUNS_IN_THE_NOTEBOOK, "fields": where},
            {"title": "More settings", "fold": True, "fields": more},
        ]
        self.saved = saved
        try:
            keys = list(load(self.project).sessions)
        except Exception:  # noqa: BLE001 -- a project that lists no sessions yet names none
            keys = []
        labels = session_labels(keys)
        name = lambda key: labels.get(key, key)  # noqa: E731
        state = step_status(self.project, self.STEP, label=name)
        with self._lock:
            running = self.run.get("state") == "running" and "started" in self.run
            self.status = self._running_status() if running else self._status_of(state)
        self.results = self._results(name)

    def _results(self, name) -> dict:
        """What the step's "Results" show."""
        return {}

    # ---- running
    def _where(self, settings: Mapping) -> str:
        cluster_type = settings.get("cluster_type", self.saved.get("cluster_type"))
        return "the cluster" if cluster_type == "slurm" else "this computer"

    def _typed(self, settings: Mapping) -> dict:
        """The settings the page changed from the saved ones, in their own form."""
        changed = {key: value for key, value in settings.items() if key in self.saved and self.saved[key] != value}
        typed = from_gui(self.COMPUTING, {k: v for k, v in changed.items() if k in self.WHERE_IT_RUNS})
        for name in self.MORE_SETTINGS:
            if name in changed:
                typed.update(from_gui(self._options_class(name), {name: changed[name]}))
        return typed

    def _work(self, settings: Mapping, reporter):
        kept = self._kept()
        with self._lock:
            self._before = kept
            self.run = {**self.run, "progress": 0, "started": datetime.now().astimezone().isoformat(timespec="seconds")}
            self.status = self._running_status()
        return self._run_step(self._typed(settings), _PhaseReporter(self, reporter))

    def _run_step(self, typed: dict, reporter):
        raise NotImplementedError

    def _running_text(self) -> str:
        return self.RUNNING

    def _running_status(self) -> dict:
        """The status while a run goes on: what it is doing, how far along (``progress``, the bar; None for none)
        and when it started."""
        run = self.run
        text = self._running_text()
        where = " on the cluster" if run.get("where") == "the cluster" else ""
        percent = run.get("progress", 0)
        return {"state": "running", "blocked": False, "progress": percent if "{percent}" in text else None,
                "text": text.format(percent=percent, when=time_of_day(run.get("started")), where=where)}

    def _phase(self, index: int, fraction: float) -> None:
        """Move the run's progress to ``fraction`` of phase ``index``; it never moves back."""
        percent = int(100 * (index + fraction) / max(1, len(self.PHASES)))
        with self._lock:
            if percent > self.run.get("progress", 0):
                self.run = {**self.run, "progress": percent}
                self.status = self._running_status()

    # ---- stopping
    def _kept(self):
        """What the step's outputs were before a run: what ``_stopped`` compares with after a stop."""
        return None

    def _stopped(self, when: str) -> ExpectedError:
        """What the problem panel says once Stop has ended the run, at ``when``."""
        raise NotImplementedError

    def _finish(self, outcome) -> dict:
        run = super()._finish(outcome)
        if run["state"] == "stopped":
            self.report_problem(self._stopped(run["finished_at"]))
        return run


class TrainPCAWidget(PCAStep):
    """The Train PCA step's GUI (module docstring)."""

    STEP = "train-pca"
    COMPUTING = TrainPCAComputing
    OPTIONS = (TrainPCAOptions,)
    MORE_SETTINGS = ("rank", "missing_data", "train_on_subset")
    PHASES = (TRAINING_BAR,)
    RUNNING = TRAINING
    #: ``trained`` when Setup names a model fitted before, whose PCA the step uses; else ``learn``.
    mode = traitlets.Unicode("learn").tag(sync=True)
    _esm = static_text("kit.js", "steps.js", "pca.js")

    def _read(self) -> None:
        super()._read()
        named = trained(self.project)
        self.mode = "learn" if named is None else "trained"
        if named is not None:
            self.sections = [{"title": "The PCA", "note": USES_PCA.format(pca=named.pca, project=named.project),
                              "fields": []}]
            self.saved = {}

    def _results(self, name) -> dict:
        from moseq2_pca import project as pca

        return pca.train_pca_results(self.project)

    def _running_text(self) -> str:
        return COPYING if self.mode == "trained" else TRAINING

    def _kept(self) -> bool:
        from moseq2_pca import project as pca

        try:
            return pca.components_path(self.project).is_file()
        except Exception:  # noqa: BLE001 -- a project whose bookkeeping can't be read has no PCA to speak of
            return False

    def _stopped(self, when: str) -> ExpectedError:
        return ExpectedError((TRAIN_STOPPED if self._before else TRAIN_STOPPED_FIRST).format(when=when),
                             fix=TRAIN_AGAIN)

    def _run_step(self, typed: dict, reporter):
        from moseq2_pca import project as pca

        return pca.train_pca(self.project, settings=typed, replace_existing=True, even_if_out_of_date=self._answer(),
                             reporter=reporter)


def train_pca() -> TrainPCAWidget:
    """Open Train PCA: whether it's up to date, its results, and where it runs."""
    return TrainPCAWidget()
