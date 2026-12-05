"""Property-based tests: thousands of random term sheets, checked against invariants.

This is the guard against over-fitting: nothing here is a lookup value.
"""

from datetime import date, timedelta
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from bondengine import batch
from bondengine.daycount import DayCount as DC
from bondengine.daycount import year_fraction
from bondengine.holidays import BusinessDayConvention as BDC
from bondengine.pricer import analyze, dirty_from_yield, yield_from_dirty
from bondengine.schedule import build_cashflows
from bondengine.settlement import settle
from bondengine.termsheet import Bond, StubType

SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@st.composite
def bonds(draw):
    freq = draw(st.sampled_from([0, 1, 2, 4, 12]))
    dcs = [d for d in DC if not (freq == 0 and d is DC.ACT_ACT_ICMA)]
    issue = draw(st.dates(date(1995, 1, 1), date(2035, 12, 31)))
    life = draw(st.integers(20, 40 * 365))
    mat = issue + timedelta(days=life)
    kw = dict(
        bond_id="P",
        issue_date=issue,
        maturity_date=mat,
        frequency=freq,
        coupon_rate=0.0 if freq == 0 else draw(st.floats(0.0, 0.25)),
        day_count=draw(st.sampled_from(dcs)),
        calendar=draw(st.sampled_from(["NONE", "WEEKENDS", "US", "IN"])),
        business_day_convention=draw(st.sampled_from(list(BDC))),
        end_of_month=draw(st.booleans()),
        stub=draw(st.sampled_from(list(StubType))),
        ex_coupon_days=draw(st.sampled_from([0, 0, 7, 15])),
    )
    if freq and draw(st.booleans()):
        fc = issue + timedelta(days=draw(st.integers(1, life)))
        kw["first_coupon_date"] = fc
    return Bond(**kw)


@st.composite
def bond_and_settlement(draw):
    b = draw(bonds())
    life = (b.maturity_date - b.issue_date).days
    s = b.issue_date + timedelta(days=draw(st.integers(0, life - 1)))
    return b, s


@SETTINGS
@given(bond_and_settlement())
def test_settlement_structure(bs):
    b, s = bs
    try:
        sb = settle(b, s)
    except ValueError:
        # only legitimate refusal: the final payment rolled to on/before settlement
        assert build_cashflows(b).periods[-1].payment_date <= s
        return
    assert len(sb.amounts) >= 1
    assert all(a >= 0 for a in sb.amounts) and sb.amounts[-1] > 0
    assert sb.taus[0] >= 0 and all(t2 > t1 for t1, t2 in zip(sb.taus, sb.taus[1:]))
    assert 0.0 <= sb.accrued_fraction <= 1.0
    assert all(d > s for d in sb.pay_dates)
    if not sb.ex_coupon:
        assert sb.accrued >= 0
    else:
        assert sb.accrued <= 0


@SETTINGS
@given(bonds())
def test_coupon_factors_are_additive_for_additive_conventions(b):
    """Sum of period accrual factors == year fraction over the whole life (exact rational equality)."""
    assume(b.day_count in (DC.ACT_365F, DC.ACT_360, DC.ACT_ACT_ISDA, DC.THIRTY_E_360) and b.frequency)
    cf = build_cashflows(b)
    total = sum(cf.accrual_factors, Fraction(0))
    assert total == year_fraction(b.issue_date, b.maturity_date, b.day_count)


@SETTINGS
@given(bonds())
def test_schedule_tiles_bond_life(b):
    ps = build_cashflows(b).periods
    assert ps[0].accrual_start == b.issue_date and ps[-1].accrual_end == b.maturity_date
    assert all(p.accrual_end == q.accrual_start for p, q in zip(ps, ps[1:]))
    assert all(p.length > 0 for p in ps)


@SETTINGS
@given(bond_and_settlement(), st.floats(-0.03, 0.6))
def test_price_yield_round_trip(bs, y):
    b, s = bs
    try:
        sb = settle(b, s)
    except ValueError:
        return
    p = dirty_from_yield(sb, y)
    assume(p > 1e-6)
    r = yield_from_dirty(sb, p)
    assert r.converged
    assert dirty_from_yield(sb, r.root) == pytest.approx(p, rel=1e-12, abs=1e-12)
    assert dirty_from_yield(sb, y + 1e-4) < p


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(bond_and_settlement(), min_size=1, max_size=40), st.floats(0.0, 0.3))
def test_batch_equals_reference(items, y):
    bonds_, sets = zip(*items)
    book = batch.build_book(list(bonds_), list(sets))
    if book.n == 0:
        return
    out = batch.analyze_book(book, ytm=np.full(book.n, y))
    for k, i in enumerate(book.index):
        a = analyze(bonds_[i], sets[i], ytm=y)
        assert out["dirty_price"][k] == pytest.approx(a.dirty_price, rel=1e-12, abs=1e-12)
        assert out["modified_duration"][k] == pytest.approx(a.modified_duration, rel=1e-10, abs=1e-12)
