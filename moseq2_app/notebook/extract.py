"""Step 3, Extract, as a GUI: what this run will do, where it runs, and its progress.

``extract()`` opens it on the project in the notebook's folder. Opening it reads
the project and writes nothing: "What this run will do" is
``moseq2_extract.project.plan`` (new, to redo and why, up to date, or failing:
its startup probe failed, shown in its row with the error and the fix, and left
out of the button's count), "Where it runs" and "More settings" show the
project's saved settings. Pressing the
button runs ``moseq2_extract.project.extract`` in a process of its own that ends
with the kernel (``moseq2_app.notebook._widget``), with the
settings changed on the page, which it saves first, as ``moseq2 extract`` saves
the options typed. It first measures each recording not measured yet, one at a
time: the recording's row shows it being measured (the stage
``moseq2_extract.project.MEASURING``, its sample frames read of how many, then
its background, arena and animal), and the list's summary how many recordings
are measured of how many. Then each recording's row follows its extraction:
waiting, initializing (from when its extraction starts until its first pass
does), extracting, with the pass it is in (``moseq2_extract.depth.loop.PASSES``),
that pass's percentage of the frames and the time it has left, then extracted;
a recording that fails shows what happened and the fix in its row, and the rest
are extracted.

On a SLURM cluster the button submits one job per recording and the rows follow
the jobs: while the page shows them, it asks every few seconds (``poll``), and
each row reads its job's state and progress from
``moseq2_extract.project.cluster_runs``: in the queue, initializing (its job
running, its first pass not yet begun), extracting with its pass, percentage and
time left, extracted, failed with what happened and the fix, or
cancelled. Stop cancels the jobs (``moseq2_extract.project.stop``). The jobs do
not depend on the notebook: a GUI opened while any job of the latest submission
is queued or running, or after one failed, shows that submission's rows again.

"This project" shows, as facts rather than settings, what the included
recordings' cached startup probes decide for every extraction
(``moseq2_app.preview.project_facts``): the output crop, the same for every
recording, and the animals' size ("Mouse-sized"), which sets how far
extraction zooms, with how many recordings are measured so far and how many
failed to be. Before any recording has a probe it says they are measured when
extraction starts.

Above the rows, a run going on shows when the page last heard how it stands
(``run["checked"]``): the page asks every few seconds while it shows a run going
on, on this computer as on the cluster. Beside each recording's bar, its length
reads "Recording length: 20 min", so it is not taken for a time left.

While a run of Extract that is not this GUI's holds the step (on the command
line, in a script, or in another GUI), the status says since when and where it
was started (``status``, marked ``elsewhere``), its recordings to extract are in
progress in the list (``moseq2_extract.project.plan``), the button is held, and
the page asks after it every few seconds until it ends, when every GUI open on
the project reads it again.

Each setting shown is declared once, with its control, in the options classes
(``moseq2_extract.options``): the computing block's ``cluster_type``, ``cores``,
``partition``, ``memory`` and ``wall_time``. Each recording is named by its
session's folder (``session_labels``), the way a person knows it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Mapping
from datetime import datetime

import traitlets

from moseq2_app.notebook._widget import RunningStep, checked_now, problem_of, session_labels, static_text
from moseq2_common import capture
from moseq2_common.clock import time_of_day
from moseq2_common.computing import available_cores
from moseq2_common.options import from_gui, gui_fields, read_settings, to_gui
from moseq2_common.project import Project, lock_holder
from moseq2_common.up_to_date import running_line

__all__ = ["ExtractWidget", "extract"]

#: The settings the page shows: the computing block's.
WHERE_IT_RUNS = ("cluster_type", "cores", "partition", "memory", "wall_time")


def _length(seconds: float) -> str:
    """A recording's length beside its bar, labelled so it is not read as a time left."""
    length = f"{round(seconds / 60)} min" if seconds >= 60 else f"{round(seconds)} s"
    return f"Recording length: {length}"


#: The animals' size classes as "This project" names them (Claude's drafts, for John).
SCALE_NAMES = {"mice": "mouse-sized", "rats": "rat-sized", "pups": "pup-sized"}

#: What "This project" says about each fact (Claude's drafts, for John).
CROP_HELP = ("The square each frame of the animal is cut to: the same for every recording, set by the largest "
             "animal the recordings show.")
ANIMALS_HELP = ("How big the animals are in each recording. Extraction zooms in or out to match, so a mouse, a rat "
                "or a pup fills the frame the same way.")
NOT_MEASURED = "Measured when extraction starts."
#: The title of a failing recording's panel in its row, above the error and its fix (Claude's draft, for John).
FAILING_TITLE = "Measuring the animal failed, so it can't be extracted"


def project_facts(facts: Mapping) -> list[dict]:
    """"This project"'s rows, each a label, its help and its value, from ``moseq2_app.preview.project_facts``."""
    crop = facts["crop"]
    if crop is None:
        crop_text = animals_text = NOT_MEASURED
    else:
        side = crop["crop_size_px"] * crop["pixel_size_mm"]
        crop_text = (f"{crop['crop_size_px']} by {crop['crop_size_px']} pixels at {crop['pixel_size_mm']:.2f} mm a "
                     f"pixel, {side:.0f} mm across")
        scales = facts["scales"]
        if len(scales) == 1:
            ((scale, n),) = scales.items()
            animals_text = (f"{SCALE_NAMES[scale].capitalize()}, in "
                            + ("the one recording" if n == 1 else f"all {n} recordings"))
        else:
            parts = [f"{SCALE_NAMES[scale]} in {n} {'recording' if n == 1 else 'recordings'}"
                     for scale, n in sorted(scales.items(), key=lambda item: -item[1])]
            animals_text = ", ".join(parts)
            animals_text = animals_text[0].upper() + animals_text[1:]
        measured, failed, n = facts["measured"], facts.get("failed", 0), facts["recordings"]
        if measured < n:
            so_far = f"{measured} of {n} recordings measured" + (" so far" if measured + failed < n else "")
            so_far = f" ({so_far}; measuring {failed} failed)" if failed else f" ({so_far})"
            crop_text += so_far
            animals_text += so_far
    return [{"label": "Crop", "help": CROP_HELP, "value": crop_text},
            {"label": "Animal size", "help": ANIMALS_HELP, "value": animals_text}]


#: Where a cluster run happens, as the ``run`` trait says it.
CLUSTER = "the cluster"


def _item(run) -> dict:
    """A recording's row, from where its job stands (``moseq2_extract.project.RecordingRun``): a job running whose
    first pass has not begun is ``starting``, and one counting a pass says which (``stage``)."""
    done = run.total if run.state == "done" and run.total is not None else run.done
    state = "starting" if run.state == "running" and not run.counting else run.state
    staged = {"stage": run.stage} if run.stage is not None else {}
    return {"state": state, **staged, "done": done or 0, "total": run.total,
            "step_times": [list(m) for m in run.step_times],
            "problem": problem_of(run.problem) if run.problem is not None else {}}


def _failing(error) -> dict:
    """A failing recording's panel in its row (``FAILING_TITLE``): the error its startup probe failed with, and its
    fix."""
    return {**problem_of(error), "title": FAILING_TITLE, "text": error.headline}


def _last(stamps: Iterable[str | None]) -> str:
    """The latest of ``stamps`` (ISO times) as the GUI shows a time (``time_of_day``); empty when none is one."""
    times = []
    for text in stamps:
        with contextlib.suppress(TypeError, ValueError):
            times.append(datetime.fromisoformat(str(text)).astimezone())
    return time_of_day(max(times)) if times else ""


class ExtractWidget(RunningStep):
    """The Extract step's GUI (module docstring)."""

    STEP = "extract"
    PHASE = "extraction"

    recordings = traitlets.List().tag(sync=True)
    #: "This project"'s rows (``project_facts``).
    facts = traitlets.List().tag(sync=True)
    _esm = static_text("kit.js", "steps.js", "extract.js")

    def __init__(self, project: Project | None = None):
        #: Where each recorded job stood when last read, so a progress file read from a cache never moves a row back.
        self._runs: dict = {}
        super().__init__(project)
        self.refresh()

    # ---- reading the project
    def _settings(self):
        from moseq2_extract.options import EXTRACT_STAGE, ExtractComputing, ExtractOptions

        computing = ExtractComputing.resolve(read_settings(self.project.config_file, ExtractComputing,
                                                           stage_classes=()))
        if computing.cores is None:
            computing = ExtractComputing.resolve(explicit={**computing.as_dict(), "cores": available_cores()})
        extraction = ExtractOptions.resolve(read_settings(self.project.config_file, ExtractOptions,
                                                          stage_classes=EXTRACT_STAGE))
        return computing, extraction

    def _read(self) -> None:
        from moseq2_extract import project as extraction_steps
        from moseq2_extract.options import ExtractComputing

        planned = extraction_steps.plan(self.project)
        seconds = {}
        for item in planned:
            try:
                seconds[item.key] = extraction_steps.recording_seconds(item.recording)
            except Exception:  # noqa: BLE001 -- a recording that cannot be measured shows no length
                pass
        labels = session_labels([p.key for p in planned])
        # a recording with neither a probe nor a kept failure is measured when extraction starts
        unmeasured = {p.key for p in planned if p.plan in ("new", "redo")
                      and extraction_steps.cached_probe(self.project, p.recording) is None
                      and extraction_steps.probe_failure(self.project, p.recording) is None}
        self.recordings = [{"id": p.key, "label": labels[p.key], "plan": p.plan, "reason": p.reason,
                            "unmeasured": p.key in unmeasured,
                            "changed": list(p.changed), "problem": _failing(p.failure) if p.failure else {},
                            "meta": _length(seconds[p.key]) if p.key in seconds else ""} for p in planned]
        computing, extraction = self._settings()
        saved = to_gui(computing, WHERE_IT_RUNS)
        where = gui_fields(ExtractComputing, WHERE_IT_RUNS, saved)
        cores = available_cores()
        for field in where:
            if field["key"] == "cores":
                field.update(max=cores, unit=f"of {cores}")
            if field["key"] == "wall_time":
                to_extract = [seconds[p.key] for p in planned if p.plan in ("new", "redo") and p.key in seconds]
                if to_extract:
                    factor = extraction_steps.WALL_TIME_FACTOR[bool(extraction.tethered)]
                    hours = max(1, -(-int(factor * max(to_extract)) // 3600))
                    field["hint"] = f"About {hours} {'hour' if hours == 1 else 'hours'} for these recordings."
        self.sections = [{"title": "Where it runs", "fields": where}]
        self.saved = saved
        from moseq2_app import preview

        self.facts = project_facts(preview.project_facts(self.project))
        holder = lock_holder(self.project, "extract")
        with self._lock:
            mine = self.run.get("state") == "running"
            self.status = {"state": "running", "text": running_line(holder), "blocked": False} \
                if holder and not mine else {}
        self._pick_up(planned)

    def _pick_up(self, planned) -> None:
        """When nothing has run in this GUI yet, show the latest cluster submission's rows: while any of its jobs is
        queued or running, as a run going on; when one failed and its recording is still to extract, as a run
        that finished."""
        from moseq2_extract import project as extraction_steps

        with self._lock:
            if self.run.get("state") != "idle" or not self._finished.is_set():
                return
        if not any(p.plan in ("in progress", "new", "redo") for p in planned):
            return
        runs = extraction_steps.cluster_runs(self.project, previous=self._runs)
        if not runs:
            return
        self._runs = runs
        latest = max((run.submitted or "" for run in runs.values()), default="")
        batch = {key: run for key, run in runs.items() if run.submitted == latest or run.live}
        to_extract = {p.key for p in planned if p.plan in ("new", "redo")}
        live = any(run.live for run in batch.values())
        if not live and not any(run.state == "failed" and key in to_extract for key, run in batch.items()):
            return
        run = {"state": "running" if live else "finished", "where": CLUSTER,
               "items": {key: _item(job) for key, job in sorted(batch.items())}}
        if live:
            run["checked"] = checked_now()
        else:
            run["finished_at"] = _last(job.updated or job.submitted for job in batch.values())
        with self._lock:
            if self.run.get("state") == "idle":
                self.run = run

    # ---- following a cluster run
    def _cluster_running(self) -> bool:
        with self._lock:
            return self.run.get("where") == CLUSTER and self.run.get("state") == "running"

    def poll(self) -> None:
        """Read where the cluster jobs of the run shown stand, and update their rows; the page asks every few
        seconds while it shows a run going on. A run on this computer reports its rows itself, as do jobs being
        submitted, so for those the poll only notes that the page heard from the run (``checked``). While another
        run holds the step (``status["elsewhere"]``), the poll reads the project again (``poll_elsewhere``)."""
        if self.poll_elsewhere():
            return
        if not self._cluster_running() or not self._finished.is_set():
            self._checked()
            return
        from moseq2_extract import project as extraction_steps

        runs = extraction_steps.cluster_runs(self.project, previous=self._runs)
        self._runs = runs
        with self._lock:
            items = {key: dict(item) for key, item in self.run.get("items", {}).items()}
            for key in items:
                if key in runs:
                    items[key] = _item(runs[key])
            ended = not any(key in runs and runs[key].live for key in items)
            run = {**self.run, "items": items, "checked": checked_now()}
            if ended:
                run.update(state="finished", finished_at=time_of_day(datetime.now()))
            self.run = run
        if ended:
            from moseq2_app.notebook import _state

            _state.changed(self.project)

    def _on_poll(self, _content: Mapping) -> None:
        self.poll()

    def stop(self) -> None:
        """Stop the run: on this computer, at the extraction's next checkpoint (before its next frame in the first
        pass, or its next slab of frames in the second: ``moseq2_extract.depth.run``, "Progress and Stop"); on a
        cluster, by cancelling its jobs that are queued or running (W15). Jobs still being submitted are cancelled
        as soon as they are."""
        if not self._cluster_running() or not self._finished.is_set():
            super().stop()
            return
        self._cancel()

    def _cancel(self) -> None:
        from moseq2_common.errors import ExpectedError
        from moseq2_extract import project as extraction_steps

        with self._lock:
            keys = list(self.run.get("items", {}))
        ids = extraction_steps.stop(self.project, keys)
        runs = extraction_steps.cluster_runs(self.project, previous=self._runs)
        self._runs = runs
        with self._lock:
            items = {key: (_item(runs[key]) if key in runs else dict(item))
                     for key, item in self.run.get("items", {}).items()}
            self.run = {**self.run, "items": items, "state": "stopped", "finished_at": time_of_day(datetime.now())}
        if ids:
            n = len(ids)
            self.report_problem(ExpectedError(
                f"Cancelled {n} cluster job{'' if n == 1 else 's'} at {time_of_day(datetime.now())}.",
                fix="press Extract to submit the recordings that hadn't finished."))
        from moseq2_app.notebook import _state

        _state.changed(self.project)

    # ---- running
    def _items(self) -> list[str]:
        return [r["id"] for r in self.recordings if r["plan"] in ("new", "redo")]

    def _where(self, settings: Mapping) -> str:
        cluster_type = settings.get("cluster_type", self.saved.get("cluster_type"))
        return "the cluster" if cluster_type == "slurm" else "this computer"

    def _typed(self, settings: Mapping) -> dict:
        """The settings the page changed from the saved ones, in their own form."""
        from moseq2_extract.options import ExtractComputing

        changed = {key: value for key, value in settings.items() if self.saved.get(key) != value}
        return from_gui(ExtractComputing, {k: v for k, v in changed.items() if k in WHERE_IT_RUNS})

    def _work(self, settings: Mapping, reporter):
        from moseq2_extract import project as extraction_steps

        return self._apart(extraction_steps.extract, reporter, project=self.project, settings=self._typed(settings))

    def _finish(self, outcome: capture.Outcome) -> dict:
        from moseq2_common.errors import ExpectedError, StepStopped

        run = super()._finish(outcome)
        items = {key: dict(item) for key, item in run.get("items", {}).items()}
        if isinstance(outcome.error, StepStopped):
            self.report_problem(ExpectedError(
                f"Stopped at {time_of_day(datetime.now())}. Recordings that hadn't finished keep what they had before.",
                fix="press Extract to finish them."))
        result = outcome.value
        if result is not None:
            for key in result.extracted:
                items.setdefault(key, {}).update(state="done", problem={})
            for key, error in result.failed.items():
                items.setdefault(key, {}).update(state="failed", problem=problem_of(error))
        run["items"] = items
        if result is not None and result.jobs:
            return self._submitted(run, result)
        return run

    def _submitted(self, run: dict, result) -> dict:
        """The run once its jobs are submitted: going on, on the cluster, each row from its job. A Stop pressed
        while they were being submitted cancels them now."""
        from moseq2_extract import project as extraction_steps

        runs = extraction_steps.cluster_runs(self.project, previous=self._runs)
        self._runs = runs
        items = {key: _item(runs[key]) if key in runs else item for key, item in run["items"].items()}
        for key in result.jobs:
            if key in runs:
                items[key] = _item(runs[key])
        run = {key: value for key, value in run.items() if key != "finished_at"}
        run.update(state="running", where=CLUSTER, items=items, checked=checked_now())
        if self._stopping.is_set():
            with self._lock:
                self.run = run
            self._cancel()
            with self._lock:
                return dict(self.run)
        return run


def extract() -> ExtractWidget:
    """Open the Extract step: what this run will do, where it runs, then its progress."""
    return ExtractWidget()
