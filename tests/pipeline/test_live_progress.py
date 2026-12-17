"""A run followed live in a step's GUI says how it stands.

Each row of a run (``moseq2_app.notebook._widget.RunningStep``) reads
``waiting`` until the work on its item begins (``moseq2_common.report.working_on``),
``starting`` until its bar begins, then ``running`` with the times of its latest
steps (``step_times``), which the page turns into a time left. Work in stages
(``GuiReporter.stage_progress``, an extraction's two passes) says the stage it
is counting, counts each from zero, and is ``done`` once the last stage ends
(``timeLeft`` in ``static/kit.js``: the steps left at the pace of the steps
done since the bar began, none until three steps are done). The run
carries ``checked``, when the page last heard how it stands, which its "Last
updated" shows; every row change and every poll of a run going on moves it.
A change to that time alone rewrites only the "Last updated" text, without
rebuilding the page (``onRunChange``). A list the page rebuilds keeps where it
was scrolled to (``scrollKeeper``).

The ``kit.js`` functions run under Node.js when it is installed, and are
skipped otherwise.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from moseq2_common.errors import ExpectedError
from moseq2_common.project import Project
from moseq2_common.report import working_on

KIT = Path(__file__).resolve().parents[2] / "moseq2_app" / "notebook" / "static" / "kit.js"


# ------------------------------------------------------------------------------- the rows, in Python


def _step(tmp_path, work, keys=("a", "b")):
    """A step GUI whose run has rows ``keys`` and does ``work(reporter)``, in a project folder of its own."""
    from moseq2_app.notebook._widget import RunningStep

    class Counting(RunningStep):
        def _items(self):
            return list(keys)

        def _work(self, settings, reporter):
            return work(reporter)

    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "config.yaml").write_text("{}\n")
    return Counting(Project.at(folder))


def _watch(widget, key):
    seen = []
    widget.observe(lambda change: seen.append(dict(change["new"]["items"].get(key, {}))), names="run")
    return seen


def test_a_row_reads_starting_from_when_its_work_begins_until_its_bar_does(tmp_path):
    def work(reporter):
        with working_on("a"):
            reporter.status("estimating the background")
            with reporter.progress("a", 3) as bar:
                for _ in range(3):
                    bar.advance()

    widget = _step(tmp_path, work)
    seen = _watch(widget, "a")
    widget.start()
    run = widget.wait(30)

    assert run["state"] == "finished", widget.problem
    states = [item.get("state") for item in seen]
    assert states.index("starting") < states.index("running")
    assert "waiting" not in states[states.index("starting"):]
    marks = [item["step_times"] for item in seen if item.get("state") == "running"]
    assert [[done for _, done in m] for m in marks] == [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]
    assert all(later >= earlier for m in marks for (earlier, _), (later, _) in zip(m, m[1:]))
    assert run["items"]["a"]["state"] == "done"
    assert run["items"]["b"]["state"] == "waiting", "a row whose work never began stays waiting"


def test_a_row_in_stages_counts_each_from_zero_and_is_done_once_the_last_ends(tmp_path):
    def work(reporter):
        with working_on("a"):
            with reporter.stage_progress("a", "Pass 1 of 2", 2, unit="frames", last=False) as bar:
                bar.advance()
                bar.advance()
            with reporter.stage_progress("a", "Pass 2 of 2", 2, unit="frames", last=True) as bar:
                bar.advance(2)

    widget = _step(tmp_path, work)
    seen = _watch(widget, "a")
    widget.start()
    run = widget.wait(30)

    assert run["state"] == "finished", widget.problem
    running = [(item.get("stage"), item.get("done"), item.get("total")) for item in seen
               if item.get("state") == "running"]
    assert running == [("Pass 1 of 2", 0, 2), ("Pass 1 of 2", 1, 2), ("Pass 1 of 2", 2, 2), ("Pass 2 of 2", 0, 2),
                       ("Pass 2 of 2", 2, 2)], "the row stays running between the stages"
    a = run["items"]["a"]
    assert (a["state"], a["stage"], a["done"], a["total"]) == ("done", "Pass 2 of 2", 2, 2)
    marks = [item["step_times"] for item in seen if item.get("stage") == "Pass 2 of 2"]
    assert [done for _, done in marks[0]] == [0], "the second stage's times begin again"


def test_a_row_whose_clock_is_started_is_timed_from_then(tmp_path):
    """An extraction's second pass fits its models before its first frame: started then
    (``moseq2_common.report.start_clock``), the row's time left counts from that moment, at the steps done."""
    import time

    from moseq2_common.report import start_clock

    def work(reporter):
        with working_on("a"):
            with reporter.stage_progress("a", "Pass 2 of 2", 4, unit="frames", last=True) as bar:
                bar.advance()
                time.sleep(0.05)
                start_clock(bar)
                bar.advance(3)

    widget = _step(tmp_path, work)
    seen = _watch(widget, "a")
    widget.start()
    run = widget.wait(30)

    assert run["state"] == "finished", widget.problem
    marks = [item["step_times"] for item in seen if item.get("state") == "running"]
    assert [[done for _, done in m] for m in marks] == [[0], [0, 1], [1], [1, 4]]
    assert marks[2][0][0] > marks[1][-1][0], "the clock starts when it is started, not when the bar began"


def test_a_clock_started_before_any_step_reaches_the_page_with_the_first_step(tmp_path):
    """An extraction's second pass starts its clock before its first slab: the row reads the same timed from then,
    so it is not sent again; its first step carries the new clock."""
    import time

    from moseq2_common.report import start_clock

    def work(reporter):
        with working_on("a"):
            with reporter.stage_progress("a", "Pass 2 of 2", 4, unit="frames", last=True) as bar:
                time.sleep(0.05)
                start_clock(bar)
                bar.advance(4)

    widget = _step(tmp_path, work)
    seen = _watch(widget, "a")
    widget.start()
    run = widget.wait(30)

    assert run["state"] == "finished", widget.problem
    running = [item for item in seen if item.get("state") == "running"]
    assert [(item["done"], [done for _, done in item["step_times"]]) for item in running] == [(0, [0]), (4, [0, 4])]
    assert running[1]["step_times"][0][0] > running[0]["step_times"][0][0], "timed from when the clock started"


def test_a_row_whose_work_fails_before_its_bar_shows_the_problem(tmp_path):
    def work(reporter):
        try:
            with working_on("a"):
                raise ExpectedError("The recording has no timestamps.", fix="put depth_ts.txt beside it.")
        except ExpectedError:
            pass
        with working_on("b"):
            with reporter.progress("b", 1) as bar:
                bar.advance()

    widget = _step(tmp_path, work)
    widget.start()
    run = widget.wait(30)

    assert run["state"] == "finished", widget.problem
    a = run["items"]["a"]
    assert a["state"] == "failed"
    assert (a["problem"]["title"], a["problem"]["fix"]) == ("The recording has no timestamps.",
                                                           "put depth_ts.txt beside it.")
    assert run["items"]["b"]["state"] == "done"


def test_the_run_says_when_the_page_last_heard_from_it(tmp_path, monkeypatch):
    from moseq2_app.notebook import _widget

    times = iter(f"2:05:{second:02d} pm" for second in range(60))
    monkeypatch.setattr(_widget, "checked_now", lambda: next(times))
    release = threading.Event()

    def work(reporter):
        release.wait(30)
        with working_on("a"):
            pass

    widget = _step(tmp_path, work)
    widget.start()
    assert widget.run["checked"] == "2:05:00 pm"
    widget._checked()
    assert widget.run["checked"] == "2:05:01 pm", "a poll of a run going on moves it"
    release.set()
    run = widget.wait(30)

    assert run["state"] == "finished"
    assert run["checked"] == "2:05:02 pm", "a row change moved it"
    widget._checked()
    assert widget.run["checked"] == "2:05:02 pm", "a run that has ended is not checked again"


# ------------------------------------------------------------------------------- kit.js, under Node.js


def _node(tmp_path, body: str):
    """What ``body``, run after ``kit.js`` under Node.js, printed as JSON."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    script = tmp_path / "check.js"
    script.write_text(KIT.read_text(encoding="utf-8") + "\n" + body)
    done = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_time_left_is_the_steps_left_at_the_pace_since_the_counting_began(tmp_path):
    """The walkthrough's Extract read 9, 11, 7, 5, 4 and 6 minutes left 13 s apart when the time left followed the
    last three steps; the pace since the counting began moves little with one slow or quick step."""
    left = _node(tmp_path, """
const at = (...times) => times.map((t, done) => [t, done]);
console.log(JSON.stringify([
  timeLeft({ done: 0, total: 12, step_times: at(100) }),
  timeLeft({ done: 2, total: 12, step_times: at(100, 120, 145) }),
  timeLeft({ done: 3, total: 12, step_times: at(100, 120, 145, 175) }),
  timeLeft({ done: 4, total: 12, step_times: [[100, 0], [145, 2], [175, 3], [195, 4]] }),
  timeLeft({ done: 5, total: 12, step_times: [[100, 0], [150, 5]] }),
  timeLeft({ done: 12, total: 12, step_times: at(100, 120, 145, 175) }),
  timeLeft({ done: 3, total: null, step_times: at(100, 120, 145, 175) }),
  timeLeft({ done: 0, total: 12 }),
  timeLeft({ done: 9, total: 12, step_times: [[100, 0], [270, 7], [280, 8], [380, 9]] }),
]));
""")

    assert left[:2] == [None, None], "no estimate until three steps are done"
    assert left[2] == 25 * 9, "3 steps in 75 s: 25 s each for the 9 left"
    assert left[3] == 23.75 * 8, "4 steps in 95 s"
    assert left[4] == 10 * 7, "five steps in one mark are five steps of 10 s"
    assert left[5] == 0
    assert left[6:8] == [None, None]
    assert abs(left[8] - 280 / 9 * 3) < 1e-9, "a 100 s step after 10 s ones: 9 steps in 280 s"


def test_time_left_in_words(tmp_path):
    words = _node(tmp_path, """
const after = (step, left) => ({ done: 3, total: 3 + left, step_times: [[0, 0], [step, 1], [2 * step, 2], [3 * step, 3]] });
console.log(JSON.stringify([
  timeLeftText({ done: 1, total: 12, step_times: [[0, 0], [20, 1]] }),
  timeLeftText(after(10, 5)),
  timeLeftText(after(30, 5)),
  timeLeftText(after(60, 59)),
  timeLeftText(after(60, 80)),
  timeLeftText(after(60, 120)),
]));
""")

    assert words == ["Estimating time left", "Less than a minute left", "About 3 min left", "About 59 min left",
                     "About 1 h 20 min left", "About 2 h left"]


def test_a_rebuilt_scroll_box_opens_where_the_last_one_was_scrolled_to(tmp_path):
    tops = _node(tmp_path, """
function box() {
  const listeners = [];
  return { scrollTop: 0, addEventListener: (kind, f) => listeners.push(f), scroll() { listeners.forEach((f) => f()); } };
}
const keep = scrollKeeper();
const first = keep(box());
queueMicrotask(() => {
  first.scrollTop = 240;
  first.scroll();
  const second = keep(box());
  queueMicrotask(() => {
    const other = scrollKeeper()(box());
    queueMicrotask(() => console.log(JSON.stringify([second.scrollTop, other.scrollTop])));
  });
});
""")

    assert tops == [240, 0]


def test_a_run_whose_check_time_alone_moved_rewrites_only_its_last_updated(tmp_path):
    seen = _node(tmp_path, """
let run = { state: "running", checked: "2:05:00 pm", items: { a: { state: "running", done: 1, total: 4 } } };
let handler = null;
const model = { get: () => run, on: (name, f) => { handler = f; } };
const label = { textContent: "Last updated 2:05:00 pm" };
const root = { querySelectorAll: (selector) => (selector === ".m2-updated" ? [label] : []) };
let paints = 0;
onRunChange(model, root, () => { paints += 1; });
run = { ...run, checked: "2:05:03 pm" };
handler();
const afterCheck = [paints, label.textContent];
run = { ...run, checked: "2:05:06 pm", items: { a: { state: "running", done: 2, total: 4 } } };
handler();
console.log(JSON.stringify([afterCheck, [paints]]));
""")

    assert seen == [[0, "Last updated 2:05:03 pm"], [1]]
