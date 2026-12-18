"""A notebook step's work in a process of its own, as its window sees it (``moseq2_app.notebook._widget``).

A run on this computer counting thousands of steps a second reaches the page a
few times a second, its row ending done; the page updates a counting row in
place rather than rebuilding the window (``onRunChange`` in ``static/kit.js``,
under Node.js when it is installed); and a fit's process on this computer,
which watches the kernel rather than the thread that started it, ends with the
kernel.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from moseq2_app.notebook._widget import RunningStep
from moseq2_common.project import Project

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the tests signal processes as Linux does")

COMMON = Path(__file__).resolve().parents[1] / "common"


@pytest.fixture(autouse=True)
def importable(monkeypatch):
    """The child process imports its work by name from ``tests/common``."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(COMMON), str(COMMON.parent),
                                                      os.environ.get("PYTHONPATH", "")]))
    monkeypatch.syspath_prepend(str(COMMON))


class Counting(RunningStep):
    STEP = "extract"

    def _items(self):
        return ["a"]

    def _work(self, settings, reporter):
        import apart_work

        return self._apart(apart_work.counts_a_row, reporter)


def test_a_run_counting_fast_reaches_the_page_a_few_times_a_second(tmp_path):
    import apart_work

    (tmp_path / "config.yaml").write_text("{}\n")
    widget = Counting(Project.at(tmp_path))
    changes = []
    widget.observe(lambda change: changes.append(change["new"]), names="run")

    started = time.monotonic()
    widget.start({})
    run = widget.wait(300)
    seconds = time.monotonic() - started

    assert run["state"] == "finished", widget.problem
    assert run["items"]["a"]["state"] == "done"
    assert run["items"]["a"]["done"] == apart_work.STEPS
    assert len(changes) <= 4 * seconds + 20 < apart_work.STEPS / 10


def test_the_fits_process_ends_with_the_kernel(tmp_path):
    starter = subprocess.Popen([sys.executable, "-c", textwrap.dedent("""
        import os, subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c",
            f"import apart_work; apart_work.ends_with(parent={os.getpid()}, death_signal=False)"])
        print(child.pid, flush=True)
        time.sleep(300)
        """)], stdout=subprocess.PIPE, text=True)
    try:
        child = int(starter.stdout.readline())
        time.sleep(1.0)
        assert _running(child)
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
        with open(f"/proc/{pid}/stat") as stream:
            return stream.read().split(") ")[-1].split()[0] != "Z"
    except (ProcessLookupError, FileNotFoundError):
        return False


def test_a_counting_row_is_updated_in_place(tmp_path):
    from test_kit_js_controls import _node

    seen = _node(tmp_path, """
const listeners = {};
let run = { state: "running", items: { a: { state: "running", done: 1, total: 10, step_times: [] } }, checked: "1" };
const model = { get: () => run, on: (kind, f) => { listeners[kind] = f; } };
const counts = { paint: 0, patch: 0 };
const root = new Node("div"); root.querySelectorAll = () => [];
onRunChange(model, root, () => { counts.paint += 1; }, () => { counts.patch += 1; });
const change = (next) => { run = next; listeners["change:run"](); };
change({ ...run, checked: "2" });
const afterChecked = { ...counts };
change({ ...run, items: { a: { ...run.items.a, done: 5, step_times: [[0, 0], [1, 5]] } } });
const afterCount = { ...counts };
change({ ...run, items: { a: { ...run.items.a, state: "done", done: 10 } } });
console.log(JSON.stringify({ afterChecked, afterCount, afterState: counts }));
""")

    assert seen["afterChecked"] == {"paint": 0, "patch": 0}
    assert seen["afterCount"] == {"paint": 0, "patch": 1}
    assert seen["afterState"] == {"paint": 1, "patch": 1}


class Waiting(RunningStep):
    """A step whose work waits until it is let go."""

    STEP = "extract"

    def __init__(self, project):
        import threading

        self.let_go = threading.Event()
        super().__init__(project)

    def _work(self, settings, reporter):
        self.let_go.wait(60)


def test_a_start_says_at_once_what_it_is_doing(tmp_path):
    """Item 20: the press changes the status before any check runs; a run that ends reads the project again."""
    from moseq2_app.notebook._widget import CHECKING

    (tmp_path / "config.yaml").write_text("{}\n")
    widget = Waiting(Project.at(tmp_path))
    widget.status = {"state": "current", "text": "Up to date.", "blocked": False}

    widget.start({})
    assert widget.status == {"state": "running", "text": CHECKING, "blocked": False}
    widget.let_go.set()
    assert widget.wait(60)["state"] == "finished"


def test_every_ask_is_answered(tmp_path):
    """Item 21: the page counts on an answer to each ask (``pollWhile``), whatever the step does with it."""
    (tmp_path / "config.yaml").write_text("{}\n")
    widget = Counting(Project.at(tmp_path))
    sent = []
    widget.send = lambda content, buffers=None: sent.append(content)

    widget._on_msg(widget, {"action": "poll"}, [])

    assert sent == [{"pong": True}]


def test_unanswered_asks_say_contact_is_lost_until_an_answer_comes(tmp_path):
    from test_kit_js_controls import _node

    seen = _node(tmp_path, """
const watch = contactWatch(0);
const at = (t) => watch.lostSince(t);
const steps = {};
watch.asked(3000); steps.asking = at(3000);
watch.asked(9000); steps.nine = at(9000);
watch.asked(12000); steps.twelve = at(12000);
watch.asked(14000); steps.fourteen = at(14000);
watch.answered(13000); steps.answered = at(13000);
watch.asked(30000); steps.later = at(30000);
watch.idle(31000); steps.idle = at(45000);
const here = lostText(new Date(2026, 11, 18, 12, 43).getTime(), { where: "this computer" });
const job = lostText(new Date(2026, 11, 18, 9, 5).getTime(), { where: "the cluster" });
console.log(JSON.stringify({ steps, text: here, job }));
""")

    assert seen["steps"] == {"asking": None, "nine": None, "twelve": None, "fourteen": 3000, "answered": None,
                             "later": 13000, "idle": None}
    assert seen["text"] == ("Lost contact with the notebook at 12:43 pm. The run goes on while the notebook's kernel "
                            "does; reload the page and run this cell again to see where it stands.")
    assert seen["job"].startswith("Lost contact with the notebook at 9:05 am. The job goes on without it;")
