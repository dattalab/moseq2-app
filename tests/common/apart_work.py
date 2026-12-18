"""Work for ``tests/common/test_apart.py`` to run in a process of its own: functions importable by name, each taking
the ``reporter`` ``moseq2_common.apart.run_apart`` passes."""

from __future__ import annotations

import os
import signal
import time

from moseq2_common.errors import ExpectedError
from moseq2_common.report import checkpoint, working_on

#: How many steps ``counts`` counts, fast.
STEPS = 5000


def counts(*, reporter, label: str = "frames"):
    """A status line, a warning, a bar counted fast, an item's work in two stage bars, and a value."""
    reporter.status("Starting.")
    reporter.warning("the timestamps are short")
    with reporter.progress(label, STEPS, unit="frames") as bar:
        for _ in range(STEPS):
            bar.advance()
            time.sleep(0.0002)
    with working_on("a"):
        stage = getattr(reporter, "stage_progress")
        with stage("a", "Pass 1 of 2", 3, unit="frames", last=False) as bar:
            bar.advance(3)
        with stage("a", "Pass 2 of 2", 4, unit="frames", last=True) as bar:
            bar.advance(4)
    reporter.status("Done.")
    return {"pid": os.getpid(), "steps": STEPS}


def fails(*, reporter):
    """An expected error, raised from inside an item's work."""
    with working_on("a"):
        raise ExpectedError("The recording has no timestamps.", fix="copy them beside it.", help_page="Timestamps")


def holds_memory(*, reporter, megabytes: int = 400):
    """Fill ``megabytes`` of memory, then give back how much it held."""
    block = bytearray(megabytes * 1024 * 1024)
    for start in range(0, len(block), 4096):
        block[start] = 1
    return len(block)


def killed(*, reporter):
    """End the way a process the system kills for memory ends."""
    reporter.status("About to be killed.")
    os.kill(os.getpid(), signal.SIGKILL)


def waits(*, reporter, seconds: float = 120.0):
    """Check for a stop every tenth of a second for ``seconds``."""
    reporter.status("Waiting.")
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        checkpoint()
        time.sleep(0.1)
    return "waited"


def counts_a_row(*, reporter):
    """The work on one item, ``a``, counted fast on a bar of its key, as a step that draws a row per item does."""
    with working_on("a"):
        with reporter.progress("a", STEPS, unit="frames") as bar:
            for _ in range(STEPS):
                bar.advance()
                time.sleep(0.0002)
    return STEPS


def ends_with(*, parent: int, death_signal: bool):
    """Wait to be ended along with the process ``parent`` (``moseq2_common.apart.end_with``)."""
    from moseq2_common.apart import end_with

    end_with(parent, death_signal=death_signal)
    time.sleep(300)
