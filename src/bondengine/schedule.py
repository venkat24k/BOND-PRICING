"""Coupon schedule generation and cash-flow construction.

Design: accrual uses *unadjusted* dates (standard for bonds - coupon amounts do not move
when a payment date rolls), payments use dates adjusted by the bond's calendar and
business-day convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache

from .dates import add_months
from .daycount import DayCount, icma_fraction, year_fraction
from .holidays import get_calendar
from .termsheet import Bond, StubType


class ScheduleError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Period:
    accrual_start: date
    accrual_end: date
    payment_date: date
    anchor: date  # grid date that notional (ICMA) periods are rolled from
    backward: bool  # notional roll direction: True for front stubs / backward-generated grids
    length: Fraction  # length in regular coupon periods (1 for a regular period)


@dataclass(frozen=True, slots=True)
class CashflowSchedule:
    bond: Bond
    periods: tuple[Period, ...]
    rates: tuple[float, ...]
    accrual_factors: tuple[Fraction, ...]  # coupon year fraction under the bond's day count
    outstanding: tuple[float, ...]  # fraction of original face outstanding during the period
    coupons: tuple[float, ...]  # per 100 original face
    principals: tuple[float, ...]  # per 100 original face

    @property
    def amounts(self) -> tuple[float, ...]:
        return tuple(c + p for c, p in zip(self.coupons, self.principals))


def _grid(anchor: date, lo: date, hi: date, step: int, eom: bool, backward: bool) -> list[date]:
    """Grid dates strictly between ``lo`` and ``hi``, rolled from ``anchor`` (ascending)."""
    out: list[date] = []
    k = 1
    if backward:
        while True:
            d = add_months(anchor, -k * step, eom)
            if d <= lo:
                break
            out.append(d)
            k += 1
        out.reverse()
    else:
        while True:
            d = add_months(anchor, k * step, eom)
            if d >= hi:
                break
            out.append(d)
            k += 1
    return out


def _on_grid(d: date, anchor: date, step: int, eom: bool) -> bool:
    months = (anchor.year - d.year) * 12 + anchor.month - d.month
    return months % step == 0 and add_months(anchor, -months, eom) == d


def generate_periods(bond: Bond) -> tuple[Period, ...]:
    cal = get_calendar(bond.calendar)
    bdc = bond.business_day_convention
    iss, mat = bond.issue_date, bond.maturity_date

    if bond.frequency == 0:
        return (Period(iss, mat, cal.adjust(mat, bdc), mat, True, Fraction(1)),)

    step = 12 // bond.frequency
    eom = bond.end_of_month
    fc, pc = bond.first_coupon_date, bond.penultimate_coupon_date
    start_reg = fc or iss
    end_reg = pc or mat
    backward = bond.stub in (StubType.SHORT_FIRST, StubType.LONG_FIRST)
    anchor = end_reg if backward else start_reg

    inner = _grid(anchor, start_reg, end_reg, step, eom, backward)
    if inner and fc is None and bond.stub is StubType.LONG_FIRST and not _on_grid(iss, anchor, step, eom):
        inner = inner[1:]
    if inner and pc is None and bond.stub is StubType.LONG_LAST:
        last_regular = add_months(anchor, (len(inner) + 1) * step, eom) == mat
        if not last_regular:
            inner = inner[:-1]

    # (date, anchor, backward) for each period *end*
    bounds: list[date] = [iss]
    meta: list[tuple[date, bool]] = []
    if fc is not None:
        bounds.append(fc)
        meta.append((fc, True))  # front stub measured back from the first coupon date
    for d in inner + [end_reg]:
        bounds.append(d)
        meta.append((anchor, backward))
    if pc is not None:
        bounds.append(mat)
        meta.append((pc, False))  # back stub measured forward from the penultimate date
    if fc is not None and fc == end_reg:  # first coupon == maturity: single period
        bounds, meta = [iss, mat], [(mat, True)]

    # Consecutive dates of the regular grid bound regular periods (length exactly 1);
    # only stub periods need the notional-period computation.
    grid_set = set(inner)
    grid_set.add(anchor)
    if _on_grid(iss if backward else mat, anchor, step, eom):
        grid_set.add(iss if backward else mat)
    one = Fraction(1)
    periods = []
    for (s, e), (anc, bwd) in zip(zip(bounds[:-1], bounds[1:]), meta):
        if e <= s:
            raise ScheduleError(f"{bond.bond_id}: non-increasing schedule dates {s} -> {e}")
        if anc == anchor and s in grid_set and e in grid_set:
            length = one
        else:
            length = bond.frequency * icma_fraction(s, e, s, e, bond.frequency, eom, bwd, anc)
        periods.append(Period(s, e, cal.adjust(e, bdc), anc, bwd, length))
    return tuple(periods)


def period_fraction(bond: Bond, p: Period, start: date, end: date) -> Fraction:
    """Year fraction of ``[start, end]`` within period ``p`` under the bond's day count."""
    if bond.day_count is DayCount.ACT_ACT_ICMA:
        if start == p.accrual_start and end == p.accrual_end:
            return p.length / bond.frequency  # whole period: L / f by definition
        return icma_fraction(
            start, end, p.accrual_start, p.accrual_end, bond.frequency, bond.end_of_month, p.backward, p.anchor
        )
    return year_fraction(start, end, bond.day_count, maturity=bond.maturity_date)


@lru_cache(maxsize=65536)
def build_cashflows(bond: Bond) -> CashflowSchedule:
    """Full life-of-bond cash flows. Cached: term sheets are immutable and hashable."""
    periods = generate_periods(bond)
    amort = {a.on: a.fraction for a in bond.amortization}
    ends = {p.accrual_end for p in periods}
    missing = [d for d in amort if d not in ends]
    if missing:
        raise ScheduleError(f"{bond.bond_id}: amortization dates {missing} are not coupon dates")

    rates, factors, outs, coupons, principals = [], [], [], [], []
    outstanding = 1.0
    for i, p in enumerate(periods):
        rate = bond.rate_on(p.accrual_start)
        f = period_fraction(bond, p, p.accrual_start, p.accrual_end)
        rates.append(rate)
        factors.append(f)
        outs.append(outstanding)
        coupons.append(100.0 * rate * float(f) * outstanding)
        if i == len(periods) - 1:
            principals.append(bond.redemption * outstanding)
        else:
            repay = amort.get(p.accrual_end, 0.0)
            principals.append(100.0 * repay)
            outstanding -= repay
    return CashflowSchedule(
        bond, periods, tuple(rates), tuple(factors), tuple(outs), tuple(coupons), tuple(principals)
    )
