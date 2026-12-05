"""Pure date arithmetic helpers (no calendars, no conventions)."""

from __future__ import annotations

import calendar as _cal
from datetime import date


def is_leap(year: int) -> bool:
    return _cal.isleap(year)


def days_in_month(year: int, month: int) -> int:
    return _cal.monthrange(year, month)[1]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def is_feb_month_end(d: date) -> bool:
    return d.month == 2 and is_month_end(d)


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months.

    The day is clamped to the target month's length. If ``eom`` is set and ``d`` is a
    month end, the result is the target month's end (end-of-month rule).

    Schedules must call this with ``k * step`` from a fixed anchor rather than stepping
    iteratively: iterating clamps 31 -> 28 in February and never recovers (day drift).
    """
    total = d.month - 1 + months
    year, month0 = divmod(total, 12)
    year += d.year
    month = month0 + 1
    last = days_in_month(year, month)
    if eom and is_month_end(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))
