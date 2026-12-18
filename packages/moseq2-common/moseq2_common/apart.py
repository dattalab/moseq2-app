"""Running a step's work in a process of its own, which reports through a log and ends with what started it.

A notebook step run on this computer does its computing in a child process
(``run_apart``), so everything the work held is given back when it ends: the
kernel keeps only what the step's window shows. Freeing arrays inside the
kernel would not do that, since Python's allocator keeps memory it has freed.
A child the system kills for memory ends the step, not the notebook: the kernel
survives and the step fails with ``OutOfMemory``.

The child reports through a ``StepLog``: every status line, warning, bar, bar
step, item's work (``moseq2_common.report.working_on``) and stage bar
(``stage_progress``) is appended to the step's log, one JSON object a line
(``{"t": <seconds since the epoch>, "e": <event>, ...}``), as it happens. Bar
steps are added up and written at most every ``StepLog.every`` seconds, so a
step that counts a hundred frames a second writes four lines a second; every
other event is written at once. A ``LogFollower`` reads the lines added since
it last read, and ``Replay`` drives any reporter with them as if the work had
reported to it directly, so a window following the log draws what it would
have drawn from the work itself, and a window that opens later replays the log
from its start.

The child exits when its parent does (``end_with``): it watches the parent's
process, and on Linux the system also sends it SIGTERM when the thread that
started it ends. Stop writes the run's stop file, which the child's
``StepLog.stop_requested`` sees at its next ``checkpoint``. The work's return
value, or the error it raised, comes back pickled through the run's outcome
file; what it printed comes back with it, for a bug report.

``python -m moseq2_common.apart <spec>`` is the child's entry point: ``spec``
is the pickled ``_Spec`` ``run_apart`` wrote.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from moseq2_common.errors import ExpectedError, StepStopped

__all__ = ["LOG_FOLDER", "IN_PROCESS", "LogFollower", "OutOfMemory", "ProcessEnded", "Replay", "StepLog",
           "end_with", "run_apart", "step_logs"]

#: The folder in a project holding its steps' logs, under the project's lock folder.
LOG_FOLDER = ".moseq2/logs"
#: How many logs of each step a project keeps: the newest.
KEPT_LOGS = 5
#: How often, in seconds, the run's follower reads the log, and a child checks that its parent is running.
FOLLOW_EVERY = 0.25
PARENT_CHECK_EVERY = 1.0
#: The environment variable that, set to 1, has ``run_apart`` run the work in a thread of this process instead,
#: still reporting through the log, for tests that change a function the work calls.
IN_PROCESS = "MOSEQ2_STEPS_IN_PROCESS"
#: The exit codes of a process the system killed (SIGKILL), as Python and a shell report them.
_KILLED = (-9, 137)
#: What a child that ran out of memory says (Claude's draft, for John).
OUT_OF_MEMORY = ("{step} ran out of memory: this computer stopped its process at {when}{free}. The notebook and its "
                 "other steps are fine.")
OUT_OF_MEMORY_FIX = ("close notebooks and programs you don't need and start {step} again, or run it on the cluster "
                     "(Where it runs), where a job can ask for more memory.")
#: What a child that ended any other way without finishing says (Claude's draft, for John).
ENDED = "{step}'s process ended without finishing (exit code {code})."
ENDED_FIX = "read its output, {output}, then start {step} again."


class OutOfMemory(ExpectedError):
    """The step's process was killed by the system, which almost always means it ran out of memory."""


class ProcessEnded(ExpectedError):
    """The step's process ended without saying how its work ended."""


# ------------------------------------------------------------------------------- the log's writer


def _problem(error: BaseException) -> dict:
    """``error`` as a log line carries it: an expected error's words, a stop, or a bug's type, text and
    traceback."""
    if isinstance(error, StepStopped):
        return {"kind": "stopped", "message": str(error)}
    if isinstance(error, ExpectedError):
        return {"kind": "expected", "message": error.message, "fix": error.fix, "help_page": error.help_page,
                "title": error.title, "command_line_fix": error.command_line_fix, "items": list(error.items)}
    import traceback

    return {"kind": "bug", "type": type(error).__name__, "message": str(error),
            "details": "".join(traceback.format_exception(type(error), error, error.__traceback__))}


def _ending(error: BaseException | None) -> dict | None:
    """How a block ended, as a log line carries it: None when it finished; Ctrl-C or SIGTERM as a stop."""
    if error is None or isinstance(error, GeneratorExit):
        return None
    if not isinstance(error, Exception):
        return {"kind": "stopped", "message": "Stopped."}
    return _problem(error)


class ReportedBug(Exception):
    """A bug the step's process reported through its log: its traceback there is ``details``."""

    def __init__(self, text: str = "", details: str = ""):
        super().__init__(text)
        self.details = details


def _error(problem: Mapping | None) -> BaseException | None:
    """The error a log line's ``problem`` (``_problem``) stands for, for a reporter that draws it."""
    if not problem:
        return None
    if problem.get("kind") == "stopped":
        return StepStopped(problem.get("message") or "Stopped.")
    if problem.get("kind") == "expected":
        return ExpectedError(problem.get("message") or "", fix=problem.get("fix"), help_page=problem.get("help_page"),
                             title=problem.get("title"), command_line_fix=problem.get("command_line_fix"),
                             items=problem.get("items") or (), table=True)
    return ReportedBug(f"{problem.get('type')}: {problem.get('message')}", problem.get("details") or "")


class _LogBar:
    """A bar of a ``StepLog``: its steps added up until the log next writes them."""

    def __init__(self, log: StepLog, number: int):
        self._log, self._number = log, number

    def advance(self, n: int = 1) -> None:
        self._log._advance(self._number, n)

    def start_clock(self) -> None:
        self._log._write("clock", id=self._number)

    def __enter__(self) -> _LogBar:
        return self

    def __exit__(self, kind, error, _traceback) -> None:
        self._log._write("close", id=self._number, problem=_ending(error))


class StepLog:
    """The reporter a step's process reports through: every call appended to the log ``path`` (module docstring).

    Used as a context manager around the work: entering starts the log afresh (``begin``, naming the process and
    its computer); leaving writes the bar steps not yet written and ``end``, with the error the block raised when
    it raised one. ``stop_file``, when given, is the file whose appearance asks the work to stop.
    """

    def __init__(self, path: str | os.PathLike, *, stop_file: str | os.PathLike | None = None, every: float = 0.25):
        self.path = Path(path)
        self.every = every
        self._stop_file = Path(stop_file) if stop_file is not None else None
        self._lock = threading.Lock()
        self._bars = 0
        self._pending: dict[int, int] = {}
        self._stream = None
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        self._stop_seen = False
        self._stop_checked = 0.0

    # ---- the reporter
    def status(self, text: str) -> None:
        self._write("status", text=text)

    def warning(self, text: str) -> None:
        self._write("warning", text=text)

    def progress(self, label: str, total: int | None = None, *, unit: str = "") -> _LogBar:
        return self._bar(label=label, total=total, unit=unit)

    def stage_progress(self, key: str, stage: str, total: int | None = None, *, unit: str = "",
                       last: bool = True) -> _LogBar:
        """One stage of the work on the item ``key`` (``moseq2_app.notebook._widget.GuiReporter.stage_progress``)."""
        return self._bar(label=stage, total=total, unit=unit, key=key, stage=stage, last=last)

    @contextlib.contextmanager
    def working_on(self, key: str) -> Iterator[None]:
        self._write("work", key=key)
        try:
            yield
        except BaseException as error:
            self._write("work_end", key=key, problem=_ending(error))
            raise
        self._write("work_end", key=key, problem=None)

    def stop_requested(self) -> bool:
        if self._stop_seen or self._stop_file is None:
            return self._stop_seen
        now = time.monotonic()
        if now - self._stop_checked >= self.every:
            self._stop_checked = now
            self._stop_seen = self._stop_file.exists()
        return self._stop_seen

    # ---- the file
    def _bar(self, **values) -> _LogBar:
        with self._lock:
            self._bars += 1
            number = self._bars
        self._write("bar", id=number, **values)
        return _LogBar(self, number)

    def _advance(self, number: int, n: int) -> None:
        with self._lock:
            self._pending[number] = self._pending.get(number, 0) + n

    def _lines(self, pending: Mapping[int, int], when: float) -> list[str]:
        return [json.dumps({"t": when, "e": "advance", "id": number, "n": n}) for number, n in pending.items()]

    def _write(self, event: str, **values) -> None:
        with self._lock:
            when = round(time.time(), 3)
            lines = self._lines(self._pending, when)
            self._pending = {}
            lines.append(json.dumps({"t": when, "e": event, **values}))
            self._append(lines)

    def _append(self, lines: list[str]) -> None:
        if self._stream is None or not lines:
            return
        try:
            self._stream.write("".join(line + "\n" for line in lines))
            self._stream.flush()
        except OSError:
            pass  # a step never fails for its log

    def flush(self) -> None:
        """Write the bar steps not yet written."""
        with self._lock:
            pending, self._pending = self._pending, {}
            self._append(self._lines(pending, round(time.time(), 3)))

    def _beat(self) -> None:
        while not self._stopped.wait(self.every):
            self.flush()

    def __enter__(self) -> StepLog:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = open(self.path, "w", encoding="utf-8")  # noqa: SIM115 -- closed on leaving
        import socket

        self._write("begin", pid=os.getpid(), host=socket.gethostname())
        self._stopped.clear()
        self._thread = threading.Thread(target=self._beat, name="moseq2-step-log", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, kind, error, _traceback) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join()
        self._write("end", state="finished" if error is None else "failed", problem=_ending(error))
        stream, self._stream = self._stream, None
        with contextlib.suppress(OSError):
            stream.close()


# ------------------------------------------------------------------------------- the log's readers


class LogFollower:
    """Reads the lines a ``StepLog`` has added to ``path`` since it last read (``read``); a line still being
    written is left for the next read."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self._offset = 0
        self._partial = b""

    def read(self) -> list[dict]:
        try:
            with open(self.path, "rb") as stream:
                stream.seek(self._offset)
                data = stream.read()
        except OSError:
            return []
        self._offset += len(data)
        data = self._partial + data
        lines = data.split(b"\n")
        self._partial = lines.pop()
        events = []
        for line in lines:
            with contextlib.suppress(ValueError):
                event = json.loads(line)
                if isinstance(event, dict):
                    events.append(event)
        return events


class Replay:
    """Drives ``reporter`` with a log's events, in order, as if the work had reported to it (module docstring): a
    bar's steps advance the bar ``reporter`` gave for it, an item's work enters and leaves ``reporter``'s
    ``working_on`` for it, a stage bar is ``reporter``'s ``stage_progress`` when it has one. ``end`` leaves
    everything still open, as failed when ``failed``."""

    def __init__(self, reporter):
        self._reporter = reporter
        self._bars: dict[int, object] = {}
        self._work: dict[str, contextlib.ExitStack] = {}
        #: The last ``end`` event replayed, once the log has one.
        self.ended: dict | None = None

    def __call__(self, events) -> None:
        for event in events:
            with contextlib.suppress(Exception):  # a window never fails for a line it can't draw
                self._one(event)

    def _one(self, event: Mapping) -> None:
        kind = event.get("e")
        reporter = self._reporter
        if kind == "status":
            reporter.status(event["text"])
        elif kind == "warning":
            reporter.warning(event["text"])
        elif kind == "bar":
            stage = getattr(reporter, "stage_progress", None)
            if event.get("key") is not None and stage is not None:
                bar = stage(event["key"], event["stage"], event.get("total"), unit=event.get("unit") or "",
                            last=bool(event.get("last", True)))
            elif event.get("key") is not None:
                bar = reporter.progress(f"{event['key']}, {event['stage']}", event.get("total"),
                                        unit=event.get("unit") or "")
            else:
                bar = reporter.progress(event["label"], event.get("total"), unit=event.get("unit") or "")
            bar.__enter__()
            self._bars[event["id"]] = bar
        elif kind == "advance":
            bar = self._bars.get(event["id"])
            if bar is not None:
                bar.advance(int(event.get("n") or 1))
        elif kind == "clock":
            bar = self._bars.get(event["id"])
            start = getattr(bar, "start_clock", None)
            if start is not None:
                start()
        elif kind == "close":
            bar = self._bars.pop(event["id"], None)
            if bar is not None:
                self._exit(bar, _error(event.get("problem")))
        elif kind == "work":
            mark = getattr(reporter, "working_on", None)
            if mark is not None:
                stack = contextlib.ExitStack()
                stack.enter_context(mark(event["key"]))
                self._work[event["key"]] = stack
        elif kind == "work_end":
            stack = self._work.pop(event["key"], None)
            if stack is not None:
                self._exit(stack, _error(event.get("problem")))
        elif kind == "end":
            self.ended = dict(event)
            self.close(_error(event.get("problem")))

    @staticmethod
    def _exit(context, error: BaseException | None) -> None:
        with contextlib.suppress(BaseException):
            if error is None:
                context.__exit__(None, None, None)
            else:
                context.__exit__(type(error), error, None)

    def close(self, error: BaseException | None = None) -> None:
        """Leave every bar and item's work still open, the latest first, with ``error`` (None: as finished)."""
        for bar in reversed(list(self._bars.values())):
            self._exit(bar, error)
        self._bars.clear()
        for stack in reversed(list(self._work.values())):
            self._exit(stack, error)
        self._work.clear()


def step_logs(project_folder: str | os.PathLike, step: str) -> list[Path]:
    """The logs of ``step``'s runs in the project, oldest first."""
    folder = Path(project_folder) / LOG_FOLDER
    return sorted(folder.glob(f"{step}-*.jsonl")) if folder.is_dir() else []


# ------------------------------------------------------------------------------- running in a child


@dataclass(frozen=True)
class _Spec:
    """What ``run_apart`` hands its child: the work, and the files of the run."""

    function: Callable
    kwargs: dict
    log: str
    stop: str
    outcome: str
    parent: int
    front_end: str


def _memory_free() -> str:
    """About how much memory this computer has free, as ``OUT_OF_MEMORY`` says it (", when it had about 3.2 GB
    free"); empty where it can't be read."""
    try:
        with open("/proc/meminfo") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return f", when it had about {int(line.split()[1]) / 1024 ** 2:.1f} GB free"
    except (OSError, ValueError, IndexError):
        pass
    return ""


def _files(project_folder: str | os.PathLike, step: str) -> dict[str, Path]:
    """The files of a new run of ``step``: its log, stop file, outcome, spec and output, named by when it started;
    the oldest logs past ``KEPT_LOGS`` are deleted."""
    folder = Path(project_folder) / LOG_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for old in step_logs(project_folder, step)[:-(KEPT_LOGS - 1) or None]:
        for path in (old, old.with_suffix(".output")):
            path.unlink(missing_ok=True)
    stem = f"{step}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{threading.get_ident() % 10000}"
    return {name: folder / f"{stem}.{suffix}" for name, suffix in
            (("log", "jsonl"), ("stop", "stop"), ("outcome", "outcome"), ("spec", "spec"), ("output", "output"))}


def run_apart(function: Callable, *, project_folder: str | os.PathLike, step: str, name: str, reporter,
              **kwargs):
    """``function(**kwargs, reporter=...)``, run in a child process of its own that ends with this one (module
    docstring), reporting through its log in the project (``LOG_FOLDER``), which this follows and replays into
    ``reporter`` every ``FOLLOW_EVERY`` seconds. ``reporter.stop_requested()`` asks the child to stop. Returns
    what ``function`` returned, or raises what it raised; a child killed by the system raises ``OutOfMemory``, one
    that ended any other way without an outcome ``ProcessEnded``, both naming the step as ``name``. ``function``
    must be importable by name (a module's own function), and ``kwargs`` picklable."""
    from moseq2_common.records import front_end

    files = _files(project_folder, step)
    spec = _Spec(function=function, kwargs=dict(kwargs), log=str(files["log"]), stop=str(files["stop"]),
                 outcome=str(files["outcome"]), parent=os.getpid(), front_end=front_end())
    replay = Replay(reporter)
    follower = LogFollower(files["log"])
    try:
        if os.environ.get(IN_PROCESS) == "1":
            thread = threading.Thread(target=_work, args=(spec,), name="moseq2-step-apart", daemon=True)
            thread.start()
            alive, code = thread.is_alive, (lambda: 0)
        else:
            with open(files["spec"], "wb") as stream:
                pickle.dump(spec, stream)
            with open(files["output"], "w") as output:
                child = subprocess.Popen([sys.executable, "-m", "moseq2_common.apart", str(files["spec"])],
                                         stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                         cwd=str(project_folder))
            alive, code = (lambda: child.poll() is None), (lambda: child.returncode)
        while alive():
            replay(follower.read())
            if not files["stop"].exists() and reporter.stop_requested():
                files["stop"].touch()
            time.sleep(FOLLOW_EVERY)
        replay(follower.read())
        outcome = _read_outcome(files["outcome"])
        if outcome is None:
            exit_code = code()
            if exit_code in _KILLED:
                error = OutOfMemory(OUT_OF_MEMORY.format(step=name, when=_clock_now(), free=_memory_free()),
                                    fix=OUT_OF_MEMORY_FIX.format(step=name))
            else:
                error = ProcessEnded(ENDED.format(step=name, code=exit_code),
                                     fix=ENDED_FIX.format(step=name, output=files["output"]))
            replay.close(error)
            raise error
        replay.close(outcome.get("error"))
        if outcome.get("details"):
            sys.stdout.write(outcome["details"])  # kept by the capture around the run, for a bug report
        if outcome.get("error") is not None:
            raise outcome["error"]
        return outcome.get("value")
    finally:
        for key in ("stop", "outcome", "spec"):
            files[key].unlink(missing_ok=True)


def _clock_now() -> str:
    from moseq2_common.clock import time_of_day

    return time_of_day(datetime.now())


def _read_outcome(path: Path) -> dict | None:
    try:
        with open(path, "rb") as stream:
            return pickle.load(stream)
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError, TypeError):
        return None


def _picklable(error: BaseException) -> BaseException:
    """``error``, or, when it does not survive pickling, an error that says the same: an expected error's words,
    or a bug's traceback."""
    try:
        pickle.loads(pickle.dumps(error))
        return error
    except Exception:  # noqa: BLE001 -- any error pickling raises
        stand_in = _error(_problem(error))
        return stand_in if stand_in is not None else ReportedBug(str(error))


def _work(spec: _Spec) -> None:
    """Run the work ``spec`` names under its ``StepLog``, and write its outcome."""
    from moseq2_common import capture
    from moseq2_common.report import reporting
    from moseq2_common.slurm import terminate_as_interrupt

    capture.install()
    log = StepLog(spec.log, stop_file=spec.stop)
    details = io.StringIO()
    value, error = None, None
    with contextlib.suppress(BaseException), log, reporting(log), capture.captured(log, details), \
            terminate_as_interrupt():
        try:
            value = spec.function(**spec.kwargs, reporter=log)
        except BaseException as raised:  # noqa: BLE001 -- handed back to the parent
            error = raised
            raise
    if error is not None:
        error = _picklable(error)
        if not isinstance(error, ExpectedError):
            details.write("".join(__import__("traceback").format_exception(type(error), error,
                                                                           error.__traceback__)))
    outcome = {"value": value, "error": error, "details": details.getvalue()}
    try:
        data = pickle.dumps(outcome)
    except Exception as unpicklable:  # noqa: BLE001 -- a value that can't be pickled is a bug to report
        data = pickle.dumps({"value": None, "error": ReportedBug(f"The step's result could not be handed back: "
                                                                 f"{unpicklable}"), "details": details.getvalue()})
    partial = Path(f"{spec.outcome}.partial")
    partial.write_bytes(data)
    os.replace(partial, spec.outcome)


def end_with(parent: int, *, death_signal: bool = True) -> None:
    """End this process when the process ``parent`` ends: a thread checks every ``PARENT_CHECK_EVERY`` seconds,
    and, with ``death_signal`` on Linux, the system sends SIGTERM when the thread that started this process ends.
    SIGTERM ends the work as Ctrl-C does (``moseq2_common.slurm.terminate_as_interrupt``), so its cleanup runs;
    a process still running ten seconds later is ended outright."""
    if death_signal and sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            import ctypes

            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG

    def gone() -> bool:
        if os.name == "nt":
            from moseq2_common.project import process_running

            return not process_running(parent)
        return os.getppid() != parent

    def watch() -> None:
        while not gone():
            time.sleep(PARENT_CHECK_EVERY)
        with contextlib.suppress(Exception):
            os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(10)
        os._exit(1)

    threading.Thread(target=watch, name="moseq2-end-with-parent", daemon=True).start()


def _main(spec_path: str) -> None:
    with open(spec_path, "rb") as stream:
        spec: _Spec = pickle.load(stream)
    end_with(spec.parent)
    os.environ["MOSEQ2_FRONT_END"] = spec.front_end
    _work(spec)


if __name__ == "__main__":
    _main(sys.argv[1])
