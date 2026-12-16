"""Step 3, Extract, as a GUI: what this run will do, where it runs, and its progress.

``extract()`` opens it on the project in the notebook's folder. Opening it reads
the project and writes nothing: "What this run will do" is
``moseq2_extract.project.plan`` (new, to redo and why, up to date), "Where it
runs" and "More settings" show the project's saved settings. Pressing the
button runs ``moseq2_extract.project.extract`` in the background with the
settings changed on the page, which it saves first, as ``moseq2 extract`` saves
the options typed. While it runs, each recording's row follows its extraction:
waiting, initializing (from when its extraction starts until its first batch
does), extracting with its percentage and the time it has left, then extracted;
a recording that fails shows what happened and the fix in its row, and the rest
are extracted.

On a SLURM cluster the button submits one job per recording and the rows follow
the jobs: while the page shows them, it asks every few seconds (``poll``), and
each row reads its job's state and progress from
``moseq2_extract.project.cluster_runs``: in the queue, initializing (its job
running, its batches not yet begun), extracting with its percentage and the
time it has left, extracted, failed with what happened and the fix, or
cancelled. Stop cancels the jobs (``moseq2_extract.project.stop``). The jobs do
not depend on the notebook: a GUI opened while any job of the latest submission
is queued or running, or after one failed, shows that submission's rows again.

Above the rows, a run going on shows when the page last heard how it stands
(``run["checked"]``): the page asks every few seconds while it shows a run going
on, on this computer as on the cluster. Beside each recording's bar, its length
reads "Recording length: 20 min", so it is not taken for a time left.

Each setting shown is declared once, with its control, in the options classes
(``moseq2_extract.options``): the computing block's ``cluster_type``, ``cores``,
``partition``, ``memory`` and ``wall_time``, and extraction's ``crop_size``,
``max_height`` and ``use_tracking_model``. Each recording is named by its session's
folder (``session_labels``), the way a person knows it.

A "More settings" value saved here reaches every recording without a value of its
own for it. Beside a setting some recordings keep their own value for (set in the
Arena tool, ``session_config.yaml``), a note names them with their values; beside
Crop size, which is the same for every recording, a warning names any recording
whose entry holds another one, which extraction does not use. The folded
section's title says when any note is there.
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
from moseq2_common.errors import in_sentence, with_list
from moseq2_common.options import from_gui, gui_fields, read_settings, to_gui
from moseq2_common.project import Project

__all__ = ["ExtractWidget", "extract", "own_value_note", "unused_crop_note"]

#: The settings each section shows: the computing block's, then extraction's.
WHERE_IT_RUNS = ("cluster_type", "cores", "partition", "memory", "wall_time")
MORE_SETTINGS = ("crop_size", "max_height", "use_tracking_model")

#: The folded "More settings" title's hint when a note is shown beside any of its settings.
OWN_VALUES_HINT = "Some recordings have their own values"


def own_value_note(held) -> str:
    """The note beside a setting that the recordings ``held`` ((label, value shown) pairs) keep their own value
    for."""
    if len(held) == 1:
        (label, value), = held
        return (f"{label} keeps its own value, {value}, set in the Arena tool, so this setting doesn't change it. "
                "To have it follow this setting, give it the same value in the Arena tool and save.")
    listed = [f"{label} ({value})" for label, value in held]
    return with_list(f"{in_sentence(listed, below='The {n} recordings listed below')} keep their own value, set in "
                     "the Arena tool, so this setting doesn't change them. To have one follow this setting, give it "
                     "the same value in the Arena tool and save.", listed)


def unused_crop_note(held) -> str:
    """The warning beside Crop size when the recordings ``held`` ((label, value shown) pairs) hold another crop
    size in their entries, which extraction does not use."""
    if len(held) == 1:
        (label, value), = held
        return (f"{label} holds its own crop size, {value}, which isn't used: every recording is cropped to this "
                "setting. Open it in the Arena tool and save to clear it.")
    listed = [f"{label} ({value})" for label, value in held]
    return with_list(f"{in_sentence(listed, below='The {n} recordings listed below')} hold their own crop size, "
                     "which isn't used, since every recording is cropped to this setting. Open each in the Arena "
                     "tool and save to clear it.", listed)


def _shown(field: Mapping, value) -> str:
    """A setting's value as its control shows it, with its unit."""
    if field["type"] == "toggle":
        return "on" if value else "off"
    return f"{value} {field['unit']}" if field.get("unit") else str(value)


def _length(seconds: float) -> str:
    """A recording's length beside its bar, labelled so it is not read as a time left."""
    length = f"{round(seconds / 60)} min" if seconds >= 60 else f"{round(seconds)} s"
    return f"Recording length: {length}"


#: Where a cluster run happens, as the ``run`` trait says it.
CLUSTER = "the cluster"


def _item(run) -> dict:
    """A recording's row, from where its job stands (``moseq2_extract.project.RecordingRun``): a job running whose
    batches have not begun is ``starting``."""
    done = run.total if run.state == "done" and run.total is not None else run.done
    state = "starting" if run.state == "running" and not run.counting else run.state
    return {"state": state, "done": done or 0, "total": run.total, "step_times": [list(m) for m in run.step_times],
            "problem": problem_of(run.problem) if run.problem is not None else {}}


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
        from moseq2_extract.options import ExtractComputing, ExtractOptions

        planned = extraction_steps.plan(self.project)
        seconds = {}
        for item in planned:
            try:
                seconds[item.key] = extraction_steps.recording_seconds(item.recording)
            except Exception:  # noqa: BLE001 -- a recording that cannot be measured shows no length
                pass
        labels = session_labels([p.key for p in planned])
        self.recordings = [{"id": p.key, "label": labels[p.key], "plan": p.plan, "reason": p.reason,
                            "changed": list(p.changed),
                            "meta": _length(seconds[p.key]) if p.key in seconds else ""} for p in planned]
        computing, extraction = self._settings()
        saved = {**to_gui(computing, WHERE_IT_RUNS), **to_gui(extraction, MORE_SETTINGS)}
        where = gui_fields(ExtractComputing, WHERE_IT_RUNS, saved)
        cores = available_cores()
        for field in where:
            if field["key"] == "cores":
                field.update(max=cores, unit=f"of {cores}")
            if field["key"] == "wall_time":
                to_extract = [seconds[p.key] for p in planned if p.plan in ("new", "redo") and p.key in seconds]
                if to_extract:
                    hours = max(1, -(-int(3 * max(to_extract)) // 3600))
                    field["hint"] = f"About {hours} {'hour' if hours == 1 else 'hours'} for these recordings."
        more = self._noted(gui_fields(ExtractOptions, MORE_SETTINGS, saved), extraction, planned, labels)
        self.sections = [
            {"title": "Where it runs", "fields": where},
            {"title": "More settings", "fold": True, "fields": more,
             **({"fold_hint": OWN_VALUES_HINT} if any("note" in field for field in more) else {})},
        ]
        self.saved = saved
        self._pick_up(planned)

    def _noted(self, fields, extraction, planned, labels) -> list:
        """``fields`` with a note beside each setting some planned recording keeps its own value for, and a
        warning beside Crop size when an entry holds another one (module docstring)."""
        from moseq2_extract.options import ExtractOptions
        from moseq2_extract.session_config import PROJECT_WIDE, own_values, read_entries

        held = own_values(read_entries(self.project), [p.key for p in planned], MORE_SETTINGS)
        out = []
        for field in fields:
            name = field["key"]
            values = {key: ExtractOptions.resolve(entry={name: value}) for key, value in held.get(name, {}).items()}
            if name in PROJECT_WIDE:
                values = {key: opts for key, opts in values.items() if getattr(opts, name) != getattr(extraction, name)}
            shown = [(labels[key], _shown(field, to_gui(opts, [name])[name])) for key, opts in values.items()]
            if shown and name in PROJECT_WIDE:
                field = {**field, "note": unused_crop_note(shown), "note_warn": True}
            elif shown:
                field = {**field, "note": own_value_note(shown)}
            out.append(field)
        return out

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
        submitted, so for those the poll only notes that the page heard from the run (``checked``)."""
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
        """Stop the run: on this computer, at its next chunk; on a cluster, by cancelling its jobs that are queued
        or running (W15). Jobs still being submitted are cancelled as soon as they are."""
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
        from moseq2_extract.options import ExtractComputing, ExtractOptions

        changed = {key: value for key, value in settings.items() if self.saved.get(key) != value}
        return {**from_gui(ExtractComputing, {k: v for k, v in changed.items() if k in WHERE_IT_RUNS}),
                **from_gui(ExtractOptions, {k: v for k, v in changed.items() if k in MORE_SETTINGS})}

    def _work(self, settings: Mapping, reporter):
        from moseq2_extract import project as extraction_steps

        return extraction_steps.extract(self.project, settings=self._typed(settings), reporter=reporter)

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
