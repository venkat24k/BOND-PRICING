"""Day-count conventions.

All year fractions are computed in exact rational arithmetic (``fractions.Fraction``) so
that accrual math is free of floating-point drift; callers convert to float only at the
discounting stage.

References: ISDA 2006 Definitions s4.16, ICMA Rule 251, SIA Standard Securities
Calculation Methods (30/360 US).
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from fractions import Fraction

from .dates import add_months, is_feb_month_end, is_leap, is_month_end


class DayCount(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    THIRTY_360_US = "30/360 US"  # SIA, with February end-of-month rules (Excel basis 0)
    THIRTY_360_BOND = "30/360 BOND"  # ISDA 2006 4.16(f)
    THIRTY_E_360 = "30E/360"  # ISDA 2006 4.16(g), Eurobond basis
    THIRTY_E_360_ISDA = "30E/360 ISDA"  # ISDA 2006 4.16(h)


_THIRTY = {
    DayCount.THIRTY_360_US,
    DayCount.THIRTY_360_BOND,
    DayCount.THIRTY_E_360,
    DayCount.THIRTY_E_360_ISDA,
}


def days_30_360(start: date, end: date, dc: DayCount, maturity: date | None = None) -> int:
    """Day count numerator for the 30/360 family."""
    d1, d2 = start.day, end.day
    if dc is DayCount.THIRTY_360_US:
        # SIA rules, applied in this exact order.
        if is_feb_month_end(start) and is_feb_month_end(end):
            d2 = 30
        if is_feb_month_end(start):
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if d1 == 31:
            d1 = 30
    elif dc is DayCount.THIRTY_360_BOND:
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
    elif dc is DayCount.THIRTY_E_360:
        d1 = min(d1, 30)
        d2 = min(d2, 30)
    elif dc is DayCount.THIRTY_E_360_ISDA:
        if is_month_end(start):
            d1 = 30
        if is_month_end(end) and not (maturity is not None and end == maturity and end.month == 2):
            d2 = 30
    else:  # pragma: no cover - guarded by caller
        raise ValueError(f"{dc} is not a 30/360 convention")
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _act_act_isda(start: date, end: date) -> Fraction:
    if start.year == end.year:
        return Fraction((end - start).days, 366 if is_leap(start.year) else 365)
    first = Fraction((date(start.year + 1, 1, 1) - start).days, 366 if is_leap(start.year) else 365)
    last = Fraction((end - date(end.year, 1, 1)).days, 366 if is_leap(end.year) else 365)
    return first + (end.year - start.year - 1) + last


def icma_fraction(
    start: date,
    end: date,
    period_start: date,
    period_end: date,
    frequency: int,
    eom: bool,
    backward: bool,
    anchor: date | None = None,
) -> Fraction:
    """ACT/ACT ICMA year fraction of ``[start, end]`` inside coupon period ``[period_start, period_end]``.

    Notional regular periods are rolled on the schedule's regular grid, i.e. from
    ``anchor`` by whole multiples of the coupon step. ``backward`` (front stubs) walks the
    grid down from ``period_end``; forward (back stubs) walks up from ``period_start``.
    Each notional period contributes ``overlap_days / (frequency * notional_days)``. For a
    regular period that is exactly ``days / (frequency * period_days)``; short and long
    stubs fall out of the same formula.

    ``anchor`` must be a grid date (maturity / first regular date). Rolling from a period
    boundary that was itself month-clamped (e.g. 29 Feb on a 30th-paying bond) would put
    every earlier notional date on the 29th - the grid anchor avoids that drift.
    """
    if frequency <= 0:
        raise ValueError("ACT/ACT ICMA requires a positive coupon frequency")
    if end < start:
        raise ValueError("end before start")
    step = 12 // frequency
    edge = period_end if backward else period_start
    if anchor is None:
        anchor = edge
    j0 = ((edge.year - anchor.year) * 12 + edge.month - anchor.month) // step

    def grid(j: int) -> date:
        return add_months(anchor, j * step, eom)

    total = Fraction(0)
    if backward:
        j, hi = j0, period_end
        while hi > period_start:
            lo = grid(j - 1)
            ov = (min(end, hi) - max(start, lo)).days
            if ov > 0:
                total += Fraction(ov, frequency * (hi - lo).days)
            hi, j = lo, j - 1
    else:
        j, lo = j0, period_start
        while lo < period_end:
            hi = grid(j + 1)
            ov = (min(end, hi) - max(start, lo)).days
            if ov > 0:
                total += Fraction(ov, frequency * (hi - lo).days)
            lo, j = hi, j + 1
    return total


def year_fraction(
    start: date,
    end: date,
    dc: DayCount,
    *,
    period_start: date | None = None,
    period_end: date | None = None,
    frequency: int | None = None,
    eom: bool = False,
    backward: bool = True,
    anchor: date | None = None,
    maturity: date | None = None,
) -> Fraction:
    """Exact year fraction between ``start`` and ``end`` (``start <= end``)."""
    if end < start:
        raise ValueError(f"end {end} before start {start}")
    if dc is DayCount.ACT_365F:
        return Fraction((end - start).days, 365)
    if dc is DayCount.ACT_360:
        return Fraction((end - start).days, 360)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if dc in _THIRTY:
        return Fraction(days_30_360(start, end, dc, maturity), 360)
    if dc is DayCount.ACT_ACT_ICMA:
        if frequency is None:
            raise ValueError("ACT/ACT ICMA needs a coupon frequency")
        ps = period_start if period_start is not None else start
        pe = period_end if period_end is not None else end
        return icma_fraction(start, end, ps, pe, frequency, eom, backward, anchor)
    raise ValueError(f"unsupported day count {dc}")  # pragma: no cover
