"""Why saved labels no longer fit a file, as the labelers say it (``moseq2_viz.labels.stale``).

The text names what the labels were made for and when, and what happened to the
file since: each time in 12-hour form after its verb ("at 2:05 pm"), with the
date when it was not today ("on 2026-11-01 at 10:00 am").
"""

from __future__ import annotations

from datetime import datetime

from moseq2_common.records import write_sidecar
from moseq2_viz.labels import stale


def _local(when: datetime) -> str:
    """``when``, a local time, as a record holds it."""
    return when.astimezone().isoformat(timespec="seconds")


def test_labels_for_an_earlier_fit_say_when_each_fit_ended(tmp_path):
    model = tmp_path / "model.p"
    model.write_bytes(b"a model")
    today = datetime.now().replace(hour=14, minute=5, second=0, microsecond=0)
    write_sidecar(model, {"step": "fit-model", "started": _local(today.replace(hour=13)), "ended": _local(today)})
    entry = {"path": str(model), "run": {"step": "fit-model", "started": _local(datetime(2026, 11, 1, 9, 0)),
                                         "ended": _local(datetime(2026, 11, 1, 10, 0))}}

    assert stale(entry, model, "fit") == (f"{model} as fit on 2026-11-01 at 10:00 am, and {model} was fit again "
                                          "at 2:05 pm")


def test_labels_for_the_same_fit_have_nothing_to_say(tmp_path):
    model = tmp_path / "model.p"
    model.write_bytes(b"a model")
    run = {"step": "fit-model", "started": _local(datetime(2026, 11, 1, 9, 0)),
           "ended": _local(datetime(2026, 11, 1, 10, 0))}
    write_sidecar(model, run)

    assert stale({"path": str(model), "run": run}, model, "fit") is None
