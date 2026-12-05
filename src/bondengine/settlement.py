"""Project a bond's cash flows onto a settlement date.

Produces the remaining cash flows, their discounting exponents (in compounding periods)
and the accrued interest. This is the single source of truth consumed by both the
scalar reference pricer and the vectorised batch pricer.

Yield convention (ICMA / street, also Excel PRICE/YIELD for multi-period bonds):

    dirty = sum_k CF_k * (1 + y/m) ** -tau_k
    tau_0 = L_0 * (1 - A/E)          (fraction of current period remaining, in periods)
    tau_k = tau_{k-1} + L_k          (L = period length in regular periods; 1 unless a stub)

where A/E is the accrued fraction of the current period under the bond's day count and
m is the coupon frequency. Zero-coupon bonds use annual compounding over the day-count
year fraction to maturity.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction

from .schedule import CashflowSchedule, build_cashflows, period_fraction
from .termsheet import Bond


class SettlementError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class SettledBond:
    bond: Bond
    settlement: date
    amounts: tuple[float, ...]  # remaining cash flows per 100 original face
    taus: tuple[float, ...]  # discount exponents in compounding periods
    pay_dates: tuple[date, ...]
    accrued: float  # per 100 original face (negative when trading ex-coupon)
    compounding: int  # m: compounding periods per year
    accrued_fraction: float  # A/E of the current period
    ex_coupon: bool
    period_index: int


def settle(bond: Bond, settlement: date, cfs: CashflowSchedule | None = None) -> SettledBond:
    if settlement < bond.issue_date:
        raise SettlementError(f"{bond.bond_id}: settlement {settlement} before issue {bond.issue_date}")
    if settlement >= bond.maturity_date:
        raise SettlementError(f"{bond.bond_id}: settlement {settlement} on/after maturity {bond.maturity_date}")
    cfs = cfs or build_cashflows(bond)
    periods = cfs.periods

    if bond.is_zero_coupon:
        p = periods[0]
        if p.payment_date <= settlement:
            raise SettlementError(f"{bond.bond_id}: final payment {p.payment_date} not after settlement")
        tau = period_fraction(bond, p, settlement, bond.maturity_date)
        return SettledBond(
            bond, settlement, (cfs.principals[0],), (float(tau),), (p.payment_date,), 0.0, 1, 0.0, False, 0
        )

    ends = [p.accrual_end for p in periods]
    i = bisect.bisect_right(ends, settlement)  # first period whose accrual_end > settlement
    p = periods[i]
    last = len(periods) - 1

    a = period_fraction(bond, p, p.accrual_start, settlement)
    e = period_fraction(bond, p, p.accrual_start, p.accrual_end)
    ae = a / e if e > 0 else Fraction(0)
    ae = min(max(ae, Fraction(0)), Fraction(1))  # 30/360 day clamping can push A past E

    record_date = p.payment_date - timedelta(days=bond.ex_coupon_days)
    ex = settlement >= record_date or settlement >= p.payment_date
    if ex and i == last:
        if settlement >= p.payment_date:
            raise SettlementError(f"{bond.bond_id}: final payment {p.payment_date} not after settlement")
        ex = False  # final redemption is never traded ex-coupon

    coupon_i = cfs.coupons[i]
    accrued = coupon_i * float(ae) if not ex else -coupon_i * float(1 - ae)

    amounts, taus, dates = [], [], []
    tau = p.length * (1 - ae)
    for j in range(i, len(periods)):
        if j > i:
            tau += periods[j].length
        if j == i and ex:
            continue
        amounts.append(cfs.coupons[j] + cfs.principals[j])
        taus.append(float(tau))
        dates.append(periods[j].payment_date)
    return SettledBond(
        bond, settlement, tuple(amounts), tuple(taus), tuple(dates), accrued, bond.frequency, float(ae), ex, i
    )
