"""Times of day as a person reads them (``moseq2_common.clock.time_of_day``).

12-hour, ``2:05 pm`` today and ``2026-12-07 at 2:05 pm`` on another day; with
``at=True``, ``at 2:05 pm`` and ``on 2026-12-07 at 2:05 pm``; with
``seconds=True``, ``2:05:09 pm``. A time written
with a UTC offset is read in the computer's local time. Every time of day the
packages write for a person goes through it: no package's Python formats an
hour, and no notebook script reads a clock.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from moseq2_common.clock import time_of_day

#: A fixed "now" for every test: the afternoon of 2026-12-08, local time.
NOW = datetime(2026, 12, 8, 15, 0)
REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("hour, minute, text", [
    (0, 0, "12:00 am"),
    (0, 37, "12:37 am"),
    (1, 5, "1:05 am"),
    (11, 59, "11:59 am"),
    (12, 0, "12:00 pm"),
    (12, 30, "12:30 pm"),
    (13, 5, "1:05 pm"),
    (23, 59, "11:59 pm"),
])
def test_today_is_the_time_alone_in_12_hour_form(hour, minute, text):
    assert time_of_day(datetime(2026, 12, 8, hour, minute, 41), now=NOW) == text


def test_another_day_puts_the_date_first():
    assert time_of_day(datetime(2026, 12, 7, 0, 37), now=NOW) == "2026-12-07 at 12:37 am"
    assert time_of_day(datetime(2026, 12, 7, 12, 0), now=NOW) == "2026-12-07 at 12:00 pm"
    assert time_of_day(datetime(2025, 12, 8, 14, 5), now=NOW) == "2025-12-08 at 2:05 pm"
    # a time later than now on another day, as a clock set wrong could write one
    assert time_of_day(datetime(2026, 12, 9, 9, 0), now=NOW) == "2026-12-09 at 9:00 am"


def test_midnight_starts_a_new_day():
    just_after = datetime(2026, 12, 9, 0, 1)

    assert time_of_day(datetime(2026, 12, 8, 23, 59), now=just_after) == "2026-12-08 at 11:59 pm"
    assert time_of_day(datetime(2026, 12, 9, 0, 0), now=just_after) == "12:00 am"


def test_at_gives_the_form_a_sentence_takes_after_a_verb():
    assert time_of_day(datetime(2026, 12, 8, 0, 37), at=True, now=NOW) == "at 12:37 am"
    assert time_of_day(datetime(2026, 12, 8, 12, 0), at=True, now=NOW) == "at 12:00 pm"
    assert time_of_day(datetime(2026, 12, 7, 14, 5), at=True, now=NOW) == "on 2026-12-07 at 2:05 pm"


def test_seconds_for_a_time_that_moves_every_few_seconds():
    assert time_of_day(datetime(2026, 12, 8, 14, 5, 9), seconds=True, now=NOW) == "2:05:09 pm"
    assert time_of_day(datetime(2026, 12, 8, 0, 0, 0), seconds=True, now=NOW) == "12:00:00 am"
    assert time_of_day(datetime(2026, 12, 7, 23, 59, 59), seconds=True, now=NOW) == "2026-12-07 at 11:59:59 pm"


def test_iso_text_as_records_hold_it():
    assert time_of_day("2026-12-08T09:30:12", now=NOW) == "9:30 am"
    assert time_of_day("2026-12-01T21:04:00", now=NOW) == "2026-12-01 at 9:04 pm"


def test_a_time_with_an_offset_is_read_in_local_time():
    """The same moment, written in local time with its offset and in UTC, reads the same: as the local clock."""
    local = datetime(2026, 12, 8, 0, 37).astimezone()
    in_utc = local.astimezone(timezone.utc)

    assert time_of_day(local, now=NOW) == "12:37 am"
    assert time_of_day(in_utc, now=NOW) == "12:37 am"
    assert time_of_day(in_utc.isoformat(timespec="seconds"), now=NOW) == "12:37 am"
    # "today" follows the local date, for a "now" with an offset too
    assert time_of_day(in_utc, now=NOW.astimezone(timezone.utc)) == "12:37 am"


def test_today_defaults_to_the_computers_clock():
    assert time_of_day(datetime.now().replace(hour=0, minute=0)) == "12:00 am"
    assert time_of_day(datetime.now().replace(hour=0, minute=0) - timedelta(days=1)).endswith(" at 12:00 am")


def test_no_time_is_empty_and_other_text_is_left_as_it_is():
    assert time_of_day(None, now=NOW) == ""
    assert time_of_day("", now=NOW) == ""
    assert time_of_day("not a time", now=NOW) == "not a time"


def test_no_package_formats_a_time_of_day_itself():
    """Every time of day a person reads goes through ``time_of_day``: no package's Python formats an hour
    (``%H``, ``%I``, ``%p``), and no notebook script reads a clock. A log format's ``asctime`` is not a time a
    status line shows, and is not checked."""
    roots = [REPO / "moseq2_app", *(REPO / "packages").glob("moseq2-*/moseq2_*")]
    checks = {".py": r"%[HIp]\b",
              ".js": r"getHours|toLocaleTimeString|toLocaleDateString|toTimeString|Intl\.DateTimeFormat"}
    found = [f"{path.relative_to(REPO)}:{number}"
             for root in roots for suffix, pattern in checks.items() for path in sorted(root.rglob(f"*{suffix}"))
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if re.search(pattern, line)]

    assert found == []
