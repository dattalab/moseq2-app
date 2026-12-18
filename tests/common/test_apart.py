"""A step's work run in a process of its own, reporting through its log (``moseq2_common.apart``).

The work's status lines, warnings, bars, items' work and stage bars reach the
reporter following the log as the work made them, with bar steps written a few
times a second however fast they come; its value or its error comes back; the
memory it used is given back to the process that started it; a process killed
by the system ends the step with an out-of-memory problem, not the process that
started it; Stop ends the work at its next checkpoint; and the work ends when
the process that started it is killed.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import apart_work
from moseq2_common import apart
from moseq2_common.errors import ExpectedError, StepStopped
from reporting import CollectingReporter

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the tests signal processes as Linux does")

HERE = Path(__file__).parent


@pytest.fixture(autouse=True)
def importable(monkeypatch):
    """The child process imports the work by name from this folder."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(HERE), str(HERE.parent), os.environ.get("PYTHONPATH", "")]))


class RowReporter(CollectingReporter):
    """A ``CollectingReporter`` that also keeps the items' work and stage bars, as a GUI's reporter draws them."""

    def __init__(self):
        super().__init__()
        self.work = []
        self.stages = []

    def stage_progress(self, key, stage, total=None, *, unit="", last=True):
        bar = self.progress(stage, total, unit=unit)
        self.stages.append((key, stage, total, last))
        return bar

    def working_on(self, key):
        import contextlib

        @contextlib.contextmanager
        def mark():
            self.work.append(("begin", key))
            try:
                yield
            except BaseException as error:
                self.work.append(("failed", key, str(error)))
                raise
            self.work.append(("done", key))

        return mark()


def _run(function, tmp_path, reporter=None, **kwargs):
    reporter = reporter if reporter is not None else RowReporter()
    value = apart.run_apart(function, project_folder=tmp_path, step="extract", name="Extract", reporter=reporter,
                            **kwargs)
    return value, reporter


def _events(tmp_path):
    log, = apart.step_logs(tmp_path, "extract")
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_the_window_gets_what_the_work_reported_and_its_value(tmp_path):
    value, reporter = _run(apart_work.counts, tmp_path)

    assert value["pid"] != os.getpid() and value["steps"] == apart_work.STEPS
    assert reporter.statuses == ["Starting.", "Done."]
    assert reporter.warnings == ["the timestamps are short"]
    frames, first, second = reporter.bars
    assert (frames.label, frames.total, frames.done, frames.closed) == ("frames", apart_work.STEPS, apart_work.STEPS,
                                                                        True)
    assert [(bar.label, bar.done, bar.closed) for bar in (first, second)] == [("Pass 1 of 2", 3, True),
                                                                              ("Pass 2 of 2", 4, True)]
    assert reporter.stages == [("a", "Pass 1 of 2", 3, False), ("a", "Pass 2 of 2", 4, True)]
    assert reporter.work == [("begin", "a"), ("done", "a")]


def test_bar_steps_are_written_a_few_times_a_second(tmp_path):
    started = time.monotonic()
    _run(apart_work.counts, tmp_path)
    seconds = time.monotonic() - started

    advances = [event for event in _events(tmp_path) if event["e"] == "advance"]
    assert sum(event["n"] for event in advances) == apart_work.STEPS + 7
    # thousands of steps, written at most about four times a second (and once more as each bar ends)
    assert len(advances) <= 4 * seconds + 10 < apart_work.STEPS / 10


def test_an_expected_error_comes_back_with_its_fix_and_ends_the_item(tmp_path):
    reporter = RowReporter()
    with pytest.raises(ExpectedError) as raised:
        _run(apart_work.fails, tmp_path, reporter)

    assert (raised.value.message, raised.value.fix, raised.value.help_page) == (
        "The recording has no timestamps.", "copy them beside it.", "Timestamps")
    assert reporter.work == [("begin", "a"), ("failed", "a", "The recording has no timestamps.")]
    assert _events(tmp_path)[-1]["state"] == "failed"


def test_the_memory_the_work_used_is_given_back(tmp_path):
    def resident() -> int:
        with open("/proc/self/statm") as stream:
            return int(stream.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")

    before = resident()
    value, _ = _run(apart_work.holds_memory, tmp_path, megabytes=400)

    assert value == 400 * 1024 * 1024
    assert resident() - before < 50 * 1024 * 1024


def test_a_process_the_system_kills_ends_the_step_not_its_starter(tmp_path):
    reporter = RowReporter()
    with pytest.raises(apart.OutOfMemory) as raised:
        _run(apart_work.killed, tmp_path, reporter)

    assert raised.value.message.startswith("Extract ran out of memory: this computer stopped its process at ")
    assert "start Extract again" in raised.value.fix
    assert reporter.statuses == ["About to be killed."]


def test_stop_ends_the_work_at_its_next_checkpoint(tmp_path):
    reporter = RowReporter()
    reporter.request_stop()
    started = time.monotonic()
    with pytest.raises(StepStopped):
        _run(apart_work.waits, tmp_path, reporter, seconds=60.0)
    assert time.monotonic() - started < 30


def test_the_work_ends_when_the_process_that_started_it_is_killed(tmp_path):
    starter = subprocess.Popen([sys.executable, "-c", textwrap.dedent(f"""
        import apart_work
        from moseq2_common import apart
        from reporting import CollectingReporter
        apart.run_apart(apart_work.waits, project_folder={str(tmp_path)!r}, step="extract", name="Extract",
                        reporter=CollectingReporter(), seconds=300.0)
        """)])
    try:
        deadline = time.monotonic() + 60
        child = None
        while child is None and time.monotonic() < deadline:
            logs = apart.step_logs(tmp_path, "extract")
            if logs and logs[-1].read_text():
                child = json.loads(logs[-1].read_text().splitlines()[0])["pid"]
            time.sleep(0.2)
        assert child is not None, "the work never started"
        os.kill(starter.pid, signal.SIGKILL)
        starter.wait()

        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and _running(child):
            time.sleep(0.2)
        assert not _running(child)
    finally:
        starter.kill()


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a process that has ended but not been waited for is a zombie: ended
    with open(f"/proc/{pid}/stat") as stream:
        return stream.read().split(") ")[-1].split()[0] != "Z"
