"""Business-day calendars and date-roll conventions.

Calendars are rule-based (no hardcoded date tables) so they work for any year:

* ``WEEKENDS`` - Saturday/Sunday only.
* ``US``       - US bond-market style: federal holidays + Good Friday, weekend observance.
* ``IN``       - Indian fixed-date national holidays (26 Jan, 1 May, 15 Aug, 2 Oct, 25 Dec).
  Lunar-calendar holidays (Diwali, Holi, Eid ...) cannot be derived by rule; supply them
  from the exchange-published list via ``extra_holidays`` / ``register_calendar``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from functools import lru_cache
from typing import Iterable


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


@dataclass(frozen=True)
class HolidayCalendar:
    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({5, 6})  # Monday=0 ... Sunday=6

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            out = self._roll(d, 1)
            if bdc is BusinessDayConvention.MODIFIED_FOLLOWING and out.month != d.month:
                out = self._roll(d, -1)
            return out
        out = self._roll(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_PRECEDING and out.month != d.month:
            out = self._roll(d, 1)
        return out

    def _roll(self, d: date, direction: int) -> date:
        step = timedelta(days=direction)
        for _ in range(366):
            d = d + step
            if self.is_business_day(d):
                return d
        raise ValueError(f"calendar {self.name}: no business day within a year of {d}")

    def add_business_days(self, d: date, n: int) -> date:
        direction = 1 if n >= 0 else -1
        for _ in range(abs(n)):
            d = self._roll(d, direction)
        return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th (1-based) weekday of a month; n=-1 means last."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    d = nxt - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm (Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ll = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ll) // 451
    month, day = divmod(h + ll - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def us_holidays(year: int) -> set[date]:
    out = {
        _nth_weekday(year, 1, 0, 3),  # MLK
        _nth_weekday(year, 2, 0, 3),  # Presidents
        easter_sunday(year) - timedelta(days=2),  # Good Friday
        _nth_weekday(year, 5, 0, -1),  # Memorial
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),  # Labor
        _nth_weekday(year, 10, 0, 2),  # Columbus
        _observed(date(year, 11, 11)),
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),
    }
    ny = date(year, 1, 1)
    if ny.weekday() != 5:  # a Saturday New Year is not observed on the prior Friday
        out.add(_observed(ny))
    if year >= 2022:
        out.add(_observed(date(year, 6, 19)))
    return out


def india_fixed_holidays(year: int) -> set[date]:
    # Indian markets do not shift weekend holidays to Monday.
    return {date(year, 1, 26), date(year, 5, 1), date(year, 8, 15), date(year, 10, 2), date(year, 12, 25)}


_YEARS = range(1950, 2151)
_custom: dict[str, HolidayCalendar] = {}


def register_calendar(cal: HolidayCalendar) -> None:
    _custom[cal.name] = cal
    get_calendar.cache_clear()


def with_extra_holidays(cal: HolidayCalendar, extra: Iterable[date], name: str | None = None) -> HolidayCalendar:
    return HolidayCalendar(name or cal.name, cal.holidays | frozenset(extra), cal.weekend)


@lru_cache(maxsize=None)
def get_calendar(name: str) -> HolidayCalendar:
    if name in _custom:
        return _custom[name]
    if name == "WEEKENDS":
        return HolidayCalendar("WEEKENDS")
    if name == "NONE":
        return HolidayCalendar("NONE", weekend=frozenset())
    if name == "US":
        return HolidayCalendar("US", frozenset(d for y in _YEARS for d in us_holidays(y)))
    if name == "IN":
        return HolidayCalendar("IN", frozenset(d for y in _YEARS for d in india_fixed_holidays(y)))
    raise KeyError(f"unknown calendar {name!r}")


KNOWN_CALENDARS = ("WEEKENDS", "NONE", "US", "IN")


def calendar_exists(name: str) -> bool:
    return name in KNOWN_CALENDARS or name in _custom
