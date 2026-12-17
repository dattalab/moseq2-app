"""A step reports what it is doing through a reporter; without one, the default prints on stderr.

``moseq2_common.report``: status lines, warnings and progress bars go to the
reporter current in the thread (``reporting``); outside any, a
``TerminalReporter`` on ``sys.stderr``, so a script's own standard output stays
its own. ``checkpoint`` stops a step when its reporter says the person asked to.
A ``ProgressFileReporter`` writes its progress file only while the file is still
its own: once a newer run of the step has replaced or removed it, the run
writes nothing more there, how it ended included. The file says whether the
bar it counts has begun (``counting``) and when the latest steps of that bar
were done (``step_times``, when it began and its latest steps), which a time
left is estimated from; a file told the bars of several stages counts the one
begun last, from zero. ``working_on`` marks a run's work on one of its items
for a reporter that draws a row per item. ``checkpoint`` also raises a SIGTERM
whose interrupt was lost again (``tests/common/test_slurm.py``).
"""

from __future__ import annotations

import io
import json
import threading
from types import SimpleNamespace

import pytest

from moseq2_common import report
from moseq2_common.errors import StepStopped
from reporting import CollectingReporter


def test_default_reporter_prints_lines_and_bars_on_stderr(capsys):
    reporter = report.current()
    reporter.status("Processing: depth.avi")
    reporter.warning("the timestamps are short")
    with reporter.progress("Processing batches", total=3) as bar:
        for _ in range(3):
            bar.advance()

    out, err = capsys.readouterr()
    assert out == ""
    assert "Processing: depth.avi\n" in err
    assert "Warning: the timestamps are short\n" in err
    assert "Processing batches" in err and "3/3" in err


def test_quiet_keeps_warnings_only():
    stream = io.StringIO()
    reporter = report.TerminalReporter(stream, quiet=True)
    reporter.status("Processing: depth.avi")
    reporter.warning("the timestamps are short")
    with reporter.progress("Processing batches", total=2) as bar:
        bar.advance(2)

    assert stream.getvalue() == "Warning: the timestamps are short\n"


def test_reporting_is_per_thread():
    first, second = CollectingReporter(), CollectingReporter()
    ready = threading.Barrier(2)

    def step(reporter, name):
        with report.reporting(reporter):
            ready.wait()
            for i in range(50):
                report.current().status(f"{name} {i}")

    threads = [threading.Thread(target=step, args=(first, "first")),
               threading.Thread(target=step, args=(second, "second"))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert first.statuses == [f"first {i}" for i in range(50)]
    assert second.statuses == [f"second {i}" for i in range(50)]
    assert report.current() is report.default_reporter()


def test_reporting_none_keeps_the_callers_reporter():
    outer = CollectingReporter()
    with report.reporting(outer), report.reporting(None) as inner:
        report.current().status("from the inner step")

    assert inner is outer
    assert outer.statuses == ["from the inner step"]


def test_checkpoint_stops_when_asked():
    reporter = CollectingReporter()
    with report.reporting(reporter):
        report.checkpoint()
        reporter.request_stop()
        with pytest.raises(StepStopped):
            report.checkpoint()


@pytest.mark.parametrize("newer", ["replaced", "removed"])
def test_a_progress_file_a_newer_run_took_is_left_to_it(tmp_path, newer):
    """A stopped run still ending while a newer run of its step starts: the newer run removes the file, then writes
    its own; the older run writes nothing there, neither its progress nor how it ended."""
    path = tmp_path / "fit-progress.json"
    older = report.ProgressFileReporter(path, every=3600)
    with pytest.raises(KeyboardInterrupt):
        with older:
            older.status("Fitting")
            older.write()
            assert json.loads(path.read_text())["stage"] == "Fitting"
            path.unlink()
            if newer == "replaced":
                path.write_text(json.dumps({"state": "running", "stage": "the newer run", "done": 3}))
            held = path.read_text() if path.exists() else None
            older.status("Round 2")
            older.write()
            assert (path.read_text() if path.exists() else None) == held
            raise KeyboardInterrupt

    assert (path.read_text() if path.exists() else None) == held


def test_a_run_entering_takes_the_progress_file_it_finds(tmp_path):
    """A run starting takes the file, whatever an earlier run left there, and keeps writing it to the end."""
    path = tmp_path / "fit-progress.json"
    path.write_text(json.dumps({"state": "failed", "stage": "the earlier run"}))
    run = report.ProgressFileReporter(path, every=3600)

    with run:
        run.status("Fitting")
        run.write()
        assert json.loads(path.read_text())["stage"] == "Fitting"

    assert json.loads(path.read_text())["state"] == "finished"


def test_a_progress_file_says_when_its_counted_bar_began_and_its_latest_steps_were_done(tmp_path, monkeypatch):
    """Before the counted bar begins the file says it is not counting yet, with no step times; once it begins, it
    keeps when it began and when its latest three steps were done, so the steps done since it began and the time
    they took. A bar it does not count changes neither."""
    clock = iter(range(100, 200))
    monkeypatch.setattr(report, "time", SimpleNamespace(time=lambda: float(next(clock))))
    path = tmp_path / "extract-progress.json"
    run = report.ProgressFileReporter(path, every=3600, bar="Processing batches")

    with run, report.reporting(run):
        run.write()
        before = json.loads(path.read_text())
        with report.progress("Loading the arena", 2) as other:
            other.advance(2)
        run.write()
        still = json.loads(path.read_text())
        with report.progress("Processing batches", 6) as bar:
            run.write()
            begun = json.loads(path.read_text())
            for _ in range(6):
                bar.advance()
            run.write()
            counted = json.loads(path.read_text())

    assert (before["counting"], before["step_times"], before["total"]) == (False, [], None)
    assert (still["counting"], still["step_times"], still["done"]) == (False, [], 0)
    assert (begun["counting"], begun["step_times"], begun["done"], begun["total"]) == (True, [[100.0, 0]], 0, 6)
    assert counted["step_times"] == [[100.0, 0], [104.0, 4], [105.0, 5], [106.0, 6]]
    assert len(counted["step_times"]) == report.KEPT_STEP_TIMES
    assert json.loads(path.read_text())["state"] == "finished"


def test_a_progress_file_told_several_stages_counts_the_one_begun_last_from_zero(tmp_path, monkeypatch):
    """An extraction's two passes: the file counts the first pass's frames, then the second's from zero, with the
    second's own step times, and ``stage`` names the pass counted."""
    clock = iter(range(100, 200))
    monkeypatch.setattr(report, "time", SimpleNamespace(time=lambda: float(next(clock))))
    path = tmp_path / "extract-progress.json"
    run = report.ProgressFileReporter(path, every=3600, bar=("Pass 1 of 2", "Pass 2 of 2"))

    with run, report.reporting(run):
        with report.progress("Pass 1 of 2", 4) as bar:
            bar.advance(4)
        run.write()
        first = json.loads(path.read_text())
        with report.progress("Loading the cable model", 1) as other:
            other.advance()
        with report.progress("Pass 2 of 2", 4) as bar:
            run.write()
            begun = json.loads(path.read_text())
            bar.advance(2)
            run.write()
            second = json.loads(path.read_text())

    assert (first["stage"], first["counting"], first["done"], first["total"]) == ("Pass 1 of 2", True, 4, 4)
    assert (begun["stage"], begun["done"], begun["total"], begun["step_times"]) == ("Pass 2 of 2", 0, 4, [[102.0, 0]])
    assert (second["done"], second["step_times"]) == (2, [[102.0, 0], [103.0, 2]])
    assert json.loads(path.read_text())["done"] == 4


def test_a_progress_file_bar_whose_clock_is_started_keeps_its_steps_from_then(tmp_path, monkeypatch):
    """``start_clock``: the counted bar's step times begin again at the steps done when it is started, so time spent
    before (an extraction's second pass fitting its models) is not counted as its steps' time. A bar that keeps
    no clock is left as it is."""
    clock = iter(range(100, 200))
    monkeypatch.setattr(report, "time", SimpleNamespace(time=lambda: float(next(clock))))
    path = tmp_path / "extract-progress.json"
    run = report.ProgressFileReporter(path, every=3600, bar="Pass 2 of 2")

    with run, report.reporting(run):
        with report.progress("Pass 2 of 2", 6) as bar:
            bar.advance()
            report.start_clock(bar)
            bar.advance(2)
            run.write()
            counted = json.loads(path.read_text())
        report.start_clock(report.progress("Not drawn", 2, show=False))

    assert counted["step_times"] == [[102.0, 1], [103.0, 3]]
    assert counted["done"] == 3


def test_a_step_advanced_several_at_once_is_one_mark():
    marks = report.mark_step([], 0, when=10.0)
    marks = report.mark_step(marks, 5, when=20.0)
    marks = report.mark_step(marks, 6, when=21.5)

    assert marks == [[10.0, 0], [20.0, 5], [21.5, 6]]
    assert report.mark_step([[1, 0], [2, 2], [3, 3], [4, 4]], 5, when=5.0) == [[1, 0], [3, 3], [4, 4], [5.0, 5]], \
        "the first mark, when the counting began, is kept"
    assert report.mark_step([[1, 0]], 1, when=2.0) == [[1, 0], [2.0, 1]]


def test_working_on_marks_an_item_for_a_reporter_that_draws_rows_and_nothing_for_others():
    import contextlib

    class Rows(CollectingReporter):
        def __init__(self):
            super().__init__()
            self.marked = []

        @contextlib.contextmanager
        def working_on(self, key):
            self.marked.append(("begin", key))
            yield
            self.marked.append(("end", key))

    rows, plain = Rows(), CollectingReporter()
    with report.reporting(rows), report.working_on("a/depth.avi"):
        report.current().status("estimating the background")
    with report.reporting(plain), report.working_on("a/depth.avi"):
        report.current().status("estimating the background")

    assert rows.marked == [("begin", "a/depth.avi"), ("end", "a/depth.avi")]
    assert rows.statuses == plain.statuses == ["estimating the background"]
