"""Times of day as a person reads them.

``time_of_day`` writes every time of day a person reads in the six packages:
status lines, messages, and the notebook GUIs' notes and footers. It is 12-hour,
``2:05 pm`` (``12:37 am`` just after midnight, ``12:00 pm`` at noon), with the
date ahead of it on any day but today: ``2026-12-07 at 2:05 pm``. In a sentence
that puts the time after a verb ("it was started …", "fitted …"), ``at=True``
gives ``at 2:05 pm`` and ``on 2026-12-07 at 2:05 pm``. ``seconds=True`` adds
the seconds, ``2:05:09 pm``, for a time that moves every few seconds, such as
when a live table last heard from its run. It is the computer's local time,
whatever UTC offset the time was written with.

Times that code reads back stay ISO 8601: a record's ``started`` and ``ended``,
a progress file's ``updated``, a lock file's ``started``. The notebook's
scripts show the text Python wrote, and format no time themselves.
"""

from __future__ import annotations

from datetime import datetime

__all__ = ["time_of_day"]


def time_of_day(when: datetime | str | None, *, at: bool = False, seconds: bool = False,
                now: datetime | None = None) -> str:
    """``when`` as a person reads it (module docstring): ``2:05 pm`` today, ``2026-12-07 at 2:05 pm`` on
    another day; with ``at``, ``at 2:05 pm`` and ``on 2026-12-07 at 2:05 pm``; with ``seconds``, ``2:05:09 pm``.

    ``when`` is a ``datetime`` or an ISO time as a record holds it. One with a UTC offset is moved to the
    computer's local time; one without is local time already. Today is ``now``'s date, the computer's clock
    when None. None gives "", and text that is not an ISO time comes back as it is.
    """
    if when is None:
        return ""
    if not isinstance(when, datetime):
        try:
            when = datetime.fromisoformat(str(when))
        except ValueError:
            return str(when)
    when = _local(when)
    today = _local(now if now is not None else datetime.now()).date()
    second = f":{when.second:02d}" if seconds else ""
    clock = f"{when.hour % 12 or 12}:{when.minute:02d}{second} {'am' if when.hour < 12 else 'pm'}"
    if when.date() == today:
        return f"at {clock}" if at else clock
    return f"{'on ' if at else ''}{when:%Y-%m-%d} at {clock}"


def _local(when: datetime) -> datetime:
    """``when`` in the computer's local time, without an offset."""
    return when.astimezone().replace(tzinfo=None) if when.tzinfo is not None else when
