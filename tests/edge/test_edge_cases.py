"""Edge conditions and adversarial inputs."""

from datetime import date as D

import numpy as np
import pytest

from bondengine import batch
from bondengine.daycount import DayCount as DC
from bondengine.holidays import BusinessDayConvention as BDC
from bondengine.pricer import analyze, dirty_from_yield, yield_from_dirty
from bondengine.settlement import SettlementError, settle
from bondengine.solver import SolverError

from ..conftest import make_bond


def test_settlement_on_issue_date():
    sb = settle(make_bond(), D(2020, 1, 15))
    assert sb.accrued == 0.0 and len(sb.amounts) == 20 and sb.taus[0] == 1.0


def test_settlement_one_day_before_maturity():
    b = make_bond(day_count=DC.ACT_ACT_ICMA)
    sb = settle(b, D(2030, 1, 14))
    assert len(sb.amounts) == 1 and sb.amounts[0] == pytest.approx(103.0)
    assert sb.taus[0] == pytest.approx(1 / 184)
    assert analyze(b, D(2030, 1, 14), ytm=0.05).dirty_price == pytest.approx(103.0 / (1.025 ** (1 / 184)))


@pytest.mark.parametrize("s", [D(2020, 1, 14), D(2030, 1, 15), D(2031, 1, 1)])
def test_settlement_outside_life_rejected(s):
    with pytest.raises(SettlementError):
        settle(make_bond(), s)


def test_leap_day_settlement_and_maturity():
    b = make_bond(issue_date=D(2020, 2, 29), maturity_date=D(2028, 2, 29), day_count=DC.ACT_ACT_ICMA)
    a = analyze(b, D(2024, 2, 29), ytm=0.06)
    assert a.accrued == 0.0 and a.clean_price == pytest.approx(100.0, abs=1e-11)
    z = make_bond(frequency=0, coupon_rate=0.0, day_count=DC.ACT_ACT_ISDA, maturity_date=D(2028, 2, 29))
    assert analyze(z, D(2024, 2, 29), ytm=0.0).dirty_price == pytest.approx(100.0, abs=1e-12)


def test_maturity_on_holiday_paid_next_business_day_without_extra_interest():
    b = make_bond(maturity_date=D(2031, 1, 26), issue_date=D(2021, 1, 26), calendar="IN")  # Sunday + Republic Day... rolls
    cf = settle(b, D(2026, 12, 4))
    assert cf.pay_dates[-1] == D(2031, 1, 27)
    assert cf.amounts[-1] == pytest.approx(103.0)


def test_preceding_roll_paid_before_settlement_is_ex():
    # 15 Nov 2026 is Sunday; PRECEDING pays Friday 13 Nov. Settling Saturday 14 Nov must not include that coupon.
    b = make_bond(issue_date=D(2020, 5, 15), maturity_date=D(2030, 5, 15), calendar="WEEKENDS",
                  business_day_convention=BDC.PRECEDING)
    sb = settle(b, D(2026, 11, 14))
    assert sb.ex_coupon and sb.accrued < 0
    assert sb.pay_dates[0] > D(2026, 11, 14)


def test_30_360_accrued_fraction_clamped():
    # Period ends 31st under 30E/360: settling on the 30th gives A == E -> clamp keeps tau >= 0
    b = make_bond(issue_date=D(2020, 3, 31), maturity_date=D(2030, 3, 31), day_count=DC.THIRTY_E_360, end_of_month=True)
    sb = settle(b, D(2026, 3, 30))
    assert 0.0 <= sb.accrued_fraction <= 1.0 and sb.taus[0] >= 0.0


@pytest.mark.parametrize("y", [-0.05, -0.2, 1.5, 5.0])
def test_extreme_yields_round_trip(y):
    sb = settle(make_bond(maturity_date=D(2050, 1, 15)), D(2026, 12, 4))
    p = dirty_from_yield(sb, y)
    r = yield_from_dirty(sb, p)
    assert r.converged and r.root == pytest.approx(y, rel=1e-10)


def test_long_monthly_bond_no_overflow_near_domain_floor():
    b = make_bond(frequency=12, maturity_date=D(2056, 1, 15), day_count=DC.THIRTY_E_360)
    sb = settle(b, D(2026, 12, 4))
    r = yield_from_dirty(sb, 1e6)  # absurd price -> very negative yield, still finite & converged
    assert r.converged and r.root < 0


@pytest.mark.parametrize("price", [0.0, -5.0, float("nan"), float("inf"), 1e300])
def test_impossible_prices(price):
    sb = settle(make_bond(), D(2026, 12, 4))
    with pytest.raises(SolverError):
        yield_from_dirty(sb, price)
    book = batch.build_book([make_bond()], D(2026, 12, 4))
    r = batch.yield_from_dirty(book, np.array([price]))
    assert not r.converged[0] and np.isnan(r.root[0])


def test_yield_outside_domain_rejected():
    sb = settle(make_bond(), D(2026, 12, 4))
    with pytest.raises(ValueError):
        dirty_from_yield(sb, -2.0)


def test_batch_isolates_bad_rows():
    bonds = [make_bond(bond_id="ok1"), make_bond(bond_id="dead", maturity_date=D(2025, 1, 15)), make_bond(bond_id="ok2")]
    book = batch.build_book(bonds, D(2026, 12, 4))
    assert book.bond_ids == ["ok1", "ok2"] and list(book.errors) == [1]
    # (a clean price of -1 is NOT impossible: + ~2.6 accrued gives a positive dirty price with a real yield)
    out = batch.analyze_book(book, clean_price=np.array([101.0, -50.0]))
    assert out["converged"].tolist() == [True, False]
    assert np.isfinite(out["ytm"][0]) and np.isnan(out["ytm"][1])


def test_exactly_one_quote_required():
    with pytest.raises(ValueError):
        analyze(make_bond(), D(2026, 12, 4))
    with pytest.raises(ValueError):
        analyze(make_bond(), D(2026, 12, 4), ytm=0.05, clean_price=100.0)
