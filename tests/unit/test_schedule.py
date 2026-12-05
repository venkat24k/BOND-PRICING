from datetime import date as D
from fractions import Fraction as F

import pytest
from pydantic import ValidationError

from bondengine.daycount import DayCount as DC
from bondengine.holidays import BusinessDayConvention as BDC
from bondengine.schedule import ScheduleError, build_cashflows, generate_periods
from bondengine.termsheet import Amortization, CouponStep, StubType

from ..conftest import make_bond


def ends(b):
    return [p.accrual_end for p in generate_periods(b)]


def test_regular_semiannual():
    b = make_bond()
    ps = generate_periods(b)
    assert len(ps) == 20
    assert all(p.length == 1 for p in ps)
    cf = build_cashflows(b)
    assert all(c == pytest.approx(3.0, abs=0) for c in cf.coupons)  # 30/360 regular: exactly r/f
    assert cf.principals[-1] == 100.0 and sum(cf.principals[:-1]) == 0


def test_no_day_drift_without_eom():
    # Anchored on 31 Aug: Feb clamps to 28/29 but August stays the 31st (no iterative drift)
    b = make_bond(issue_date=D(2020, 8, 31), maturity_date=D(2030, 8, 31), end_of_month=False)
    for d in ends(b):
        assert (d.month, d.day) in {(2, 28), (2, 29), (8, 31)}


def test_eom_rule_month_end_anchor():
    b = make_bond(issue_date=D(2020, 2, 29), maturity_date=D(2025, 2, 28), end_of_month=True, frequency=4)
    assert all(d.day == {2: 28, 5: 31, 8: 31, 11: 30}.get(d.month, d.day) or d.month == 2 for d in ends(b))
    assert D(2024, 2, 29) in ends(b)


def test_short_first_stub():
    b = make_bond(issue_date=D(2024, 3, 10), maturity_date=D(2029, 6, 15))
    ps = generate_periods(b)
    assert ps[0].accrual_end == D(2024, 6, 15)
    assert ps[0].length == F(97, 183)  # notional 15 Dec 2023 -> 15 Jun 2024
    assert all(p.length == 1 for p in ps[1:])


def test_long_first_stub():
    short = generate_periods(make_bond(issue_date=D(2024, 3, 10), maturity_date=D(2029, 6, 15)))
    long_ = generate_periods(make_bond(issue_date=D(2024, 3, 10), maturity_date=D(2029, 6, 15), stub=StubType.LONG_FIRST))
    assert len(long_) == len(short) - 1
    assert long_[0].accrual_end == D(2024, 12, 15)
    assert long_[0].length == 1 + F(97, 183)


def test_short_and_long_last_stub():
    s = generate_periods(make_bond(issue_date=D(2024, 3, 10), maturity_date=D(2029, 6, 15), stub=StubType.SHORT_LAST))
    lg = generate_periods(make_bond(issue_date=D(2024, 3, 10), maturity_date=D(2029, 6, 15), stub=StubType.LONG_LAST))
    assert s[0].accrual_end == D(2024, 9, 10) and s[-1].accrual_start == D(2029, 3, 10)
    assert s[-1].length < 1
    assert lg[-1].accrual_start == D(2028, 9, 10) and lg[-1].length > 1
    assert len(lg) == len(s) - 1


def test_regular_grid_when_issue_on_grid_any_stub():
    for st in StubType:
        assert all(p.length == 1 for p in generate_periods(make_bond(stub=st)))


def test_explicit_first_coupon():
    b = make_bond(issue_date=D(2020, 1, 15), first_coupon_date=D(2020, 3, 1), maturity_date=D(2023, 3, 1))
    ps = generate_periods(b)
    assert ps[0].accrual_end == D(2020, 3, 1)
    assert ps[1].accrual_end == D(2020, 9, 1)
    assert ps[-1].accrual_end == D(2023, 3, 1)


def test_one_day_stub():
    b = make_bond(issue_date=D(2025, 1, 14), maturity_date=D(2030, 1, 15), day_count=DC.ACT_ACT_ICMA)
    p0 = generate_periods(b)[0]
    assert (p0.accrual_end - p0.accrual_start).days == 1
    assert p0.length == F(1, 184)  # notional 15 Jul 2024 -> 15 Jan 2025 = 184 days


def test_payment_dates_adjusted_accrual_unadjusted():
    # 15 Feb 2026 is a Sunday -> paid Monday 16 Feb; accrual still ends on the 15th
    b = make_bond(calendar="WEEKENDS", business_day_convention=BDC.FOLLOWING)
    p = [p for p in generate_periods(b) if p.accrual_end == D(2026, 1, 15)][0]
    assert p.payment_date == D(2026, 1, 15)
    b2 = make_bond(issue_date=D(2020, 2, 15), maturity_date=D(2030, 2, 15), calendar="WEEKENDS")
    p2 = [p for p in generate_periods(b2) if p.accrual_end == D(2026, 2, 15)][0]
    assert p2.payment_date == D(2026, 2, 16)
    assert build_cashflows(b2).coupons[0] == pytest.approx(3.0)


def test_amortization_and_outstanding():
    b = make_bond(
        amortization=(Amortization(on=D(2025, 1, 15), fraction=0.25), Amortization(on=D(2027, 1, 15), fraction=0.25))
    )
    cf = build_cashflows(b)
    assert sum(cf.principals) == pytest.approx(100.0, abs=1e-12)
    i = [p.accrual_end for p in cf.periods].index(D(2025, 1, 15))
    assert cf.coupons[i] == pytest.approx(3.0) and cf.coupons[i + 1] == pytest.approx(2.25)
    assert cf.coupons[-1] == pytest.approx(1.5)


def test_amortization_off_schedule_rejected():
    b = make_bond(amortization=(Amortization(on=D(2025, 2, 1), fraction=0.5),))
    with pytest.raises(ScheduleError):
        build_cashflows(b)


def test_step_up():
    b = make_bond(coupon_steps=(CouponStep(effective_from=D(2025, 1, 15), rate=0.08),))
    cf = build_cashflows(b)
    i = [p.accrual_start for p in cf.periods].index(D(2025, 1, 15))
    assert cf.coupons[i - 1] == pytest.approx(3.0) and cf.coupons[i] == pytest.approx(4.0)


def test_zero_coupon():
    b = make_bond(frequency=0, coupon_rate=0.0, day_count=DC.ACT_365F)
    cf = build_cashflows(b)
    assert cf.coupons == (0.0,) and cf.principals == (100.0,)


@pytest.mark.parametrize(
    "kw",
    [
        dict(maturity_date=D(2019, 1, 1)),
        dict(frequency=3),
        dict(coupon_rate=-0.01),
        dict(coupon_rate=1.5),
        dict(calendar="MARS"),
        dict(frequency=0),  # coupon 6% with no coupon dates
        dict(frequency=0, coupon_rate=0.0, day_count=DC.ACT_ACT_ICMA),
        dict(first_coupon_date=D(2019, 1, 1)),
        dict(amortization=(Amortization(on=D(2025, 1, 15), fraction=1.0),)),
        dict(amortization=(Amortization(on=D(2025, 1, 15), fraction=0.6), Amortization(on=D(2026, 1, 15), fraction=0.6))),
        dict(coupon_steps=(CouponStep(effective_from=D(2031, 1, 1), rate=0.05),)),
        dict(ex_coupon_days=-1),
        dict(unknown_field=1),
    ],
)
def test_malformed_term_sheets_rejected(kw):
    with pytest.raises(ValidationError):
        make_bond(**kw)
