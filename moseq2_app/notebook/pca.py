"""Step 5, Train PCA, as a GUI: whether the trained PCA is up to date, its results, and where training runs.

``train_pca()`` opens it on the project in the notebook's folder. Opening it
reads the project and writes nothing: "Status" is ``moseq2_pca.project.status``
(not run yet, up to date, or out of date and why), "Results" what the project's
components show (``moseq2_pca.project.train_pca_results``): how much of the
mouse's shape change the first components capture, and the first ten
components; "Where it runs" and "More settings" show the project's saved
settings. Pressing the button runs ``moseq2_pca.project.train_pca`` in the
background with the settings changed on the page, which it saves first, as
``moseq2 train-pca`` saves the options typed; the button is the answer to
replacing the components trained before ("Train again"). While it runs, a line
follows its progress. When it ends, every GUI open on the project reads it
again, so Scores and changepoints' status follows.

The work runs in the notebook's own Python, even when its dask workers are
cluster jobs, so closing the notebook stops it; "Where it runs" says so (W20).

When Setup names a model fitted before (``moseq2_common.trained``), the step
uses that model's PCA rather than training one (``mode`` ``trained``): "The
PCA" names it in place of the settings, and the button, "Use it", copies it
into the project (``moseq2_pca.project.adopt_pca``, through ``train_pca``).

``PCAStep`` is what this step and Scores and changepoints share
(``moseq2_app.notebook.scores``). Each setting shown is declared once, with its
control, in ``moseq2_pca.options``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import traitlets

from moseq2_app.notebook._widget import RunningStep, session_labels, static_text
from moseq2_common.computing import available_cores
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
    #: The labels of the bars that are the step's phases, in order; the progress line moves through them.
    PHASES: ClassVar[tuple] = ()

    def __init__(self, project: Project | None = None):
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
        state = pca.status(self.project, self.STEP, label=name)
        self.status = {"state": state.state, "text": state.text, "blocked": state.state == "blocked"}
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
        with self._lock:
            self.run = {**self.run, "progress": 0}
        return self._run_step(self._typed(settings), _PhaseReporter(self, reporter))

    def _run_step(self, typed: dict, reporter):
        raise NotImplementedError

    def _phase(self, index: int, fraction: float) -> None:
        """Move the progress line to ``fraction`` of phase ``index``; it never moves back."""
        percent = int(100 * (index + fraction) / max(1, len(self.PHASES)))
        with self._lock:
            if percent > self.run.get("progress", 0):
                self.run = {**self.run, "progress": percent}


class TrainPCAWidget(PCAStep):
    """The Train PCA step's GUI (module docstring)."""

    STEP = "train-pca"
    COMPUTING = TrainPCAComputing
    OPTIONS = (TrainPCAOptions,)
    MORE_SETTINGS = ("rank", "missing_data", "train_on_subset")
    PHASES = (TRAINING_BAR,)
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

    def _run_step(self, typed: dict, reporter):
        from moseq2_pca import project as pca

        return pca.train_pca(self.project, settings=typed, replace_existing=True, reporter=reporter)


def train_pca() -> TrainPCAWidget:
    """Open Train PCA: whether it's up to date, its results, and where it runs."""
    return TrainPCAWidget()
