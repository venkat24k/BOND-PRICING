"""Core financial invariants, checked on a deliberately diverse set of term sheets."""

import hashlib
import math
from datetime import date as D

import numpy as np
import pytest

from bondengine import batch
from bondengine.daycount import DayCount as DC
from bondengine.pricer import (
    analyze,
    dirty_from_curve,
    dirty_from_yield,
    effective_duration,
    key_rate_durations,
    price_derivatives,
    yield_from_dirty,
    z_spread,
)
from bondengine.settlement import settle
from bondengine.termsheet import Amortization, CouponStep, StubType

from ..conftest import make_bond

SETTLE = D(2026, 12, 4)

BONDS = [
    make_bond(),
    make_bond(day_count=DC.ACT_ACT_ICMA, issue_date=D(2024, 3, 10), maturity_date=D(2041, 6, 15)),
    make_bond(day_count=DC.ACT_ACT_ISDA, frequency=1, coupon_rate=0.0825, maturity_date=D(2034, 5, 2), calendar="IN"),
    make_bond(day_count=DC.ACT_360, frequency=4, stub=StubType.LONG_LAST, issue_date=D(2025, 2, 3)),
    make_bond(day_count=DC.THIRTY_E_360_ISDA, frequency=12, maturity_date=D(2028, 2, 29), issue_date=D(2023, 2, 28)),
    make_bond(frequency=0, coupon_rate=0.0, day_count=DC.ACT_365F, maturity_date=D(2027, 3, 31)),
    make_bond(amortization=(Amortization(on=D(2027, 1, 15), fraction=0.3),)),
    make_bond(coupon_steps=(CouponStep(effective_from=D(2027, 1, 15), rate=0.09),), ex_coupon_days=15),
    make_bond(coupon_rate=0.0, maturity_date=D(2055, 1, 15)),
]
IDS = [f"{b.day_count.value}-f{b.frequency}-{i}" for i, b in enumerate(BONDS)]


@pytest.mark.parametrize("b", BONDS, ids=IDS)
@pytest.mark.parametrize("y", [-0.005, 0.0, 0.035, 0.0725, 0.18, 0.9])
def test_round_trip_and_identity(b, y):
    sb = settle(b, SETTLE)
    p = dirty_from_yield(sb, y)
    res = yield_from_dirty(sb, p)
    assert res.converged
    assert res.root == pytest.approx(y, abs=1e-12)
    a = analyze(b, SETTLE, ytm=y)
    assert a.clean_price + a.accrued == pytest.approx(a.dirty_price, abs=1e-12)


@pytest.mark.parametrize("b", BONDS, ids=IDS)
def test_monotone_convex_and_finite_difference(b):
    sb = settle(b, SETTLE)
    ys = np.linspace(-0.02, 0.4, 60)
    ps = [dirty_from_yield(sb, y) for y in ys]
    assert all(p1 > p2 for p1, p2 in zip(ps, ps[1:])), "price must strictly decrease in yield"
    y, h = 0.07, 1e-5
    p, d1, d2 = price_derivatives(sb, y)
    up, dn = dirty_from_yield(sb, y + h), dirty_from_yield(sb, y - h)
    assert d1 == pytest.approx((up - dn) / (2 * h), rel=1e-7)
    assert d2 == pytest.approx((up - 2 * p + dn) / h**2, rel=1e-4)
    assert d2 > 0


@pytest.mark.parametrize("b", BONDS, ids=IDS)
def test_duration_relations(b):
    a = analyze(b, SETTLE, ytm=0.07)
    m = settle(b, SETTLE).compounding
    assert a.modified_duration == pytest.approx(a.macaulay_duration / (1 + 0.07 / m), rel=1e-12)
    assert a.dv01 == pytest.approx(a.modified_duration * a.dirty_price * 1e-4, rel=1e-12)
    assert a.yield_elasticity == pytest.approx(-a.modified_duration * 0.07, rel=1e-12)


def test_zero_coupon_macaulay_equals_maturity():
    b = BONDS[5]
    a = analyze(b, SETTLE, ytm=0.06)
    assert a.macaulay_duration == pytest.approx((b.maturity_date - SETTLE).days / 365, rel=1e-14)


def test_accrued_zero_on_coupon_date_and_grows_within_period():
    b = make_bond(day_count=DC.ACT_ACT_ICMA)
    assert settle(b, D(2026, 7, 15)).accrued == 0.0
    acc = [settle(b, D(2026, 7, 15).fromordinal(D(2026, 7, 15).toordinal() + k)).accrued for k in range(184)]
    assert all(a2 > a1 for a1, a2 in zip(acc, acc[1:]))
    assert acc[-1] < 3.0


def test_ex_coupon_mechanics():
    b = make_bond(ex_coupon_days=15, day_count=DC.ACT_ACT_ICMA)
    cum = settle(b, D(2026, 12, 30))  # record date 31 Dec: still cum-coupon
    ex = settle(b, D(2027, 1, 5))
    assert not cum.ex_coupon and cum.accrued > 0
    assert ex.ex_coupon and ex.accrued < 0
    assert len(ex.amounts) == len(cum.amounts) - 1
    # negative accrued = minus the coupon still to accrue to the payment date
    assert ex.accrued == pytest.approx(-3.0 * 10 / 184, rel=1e-12)


def test_dirty_price_continuity_across_a_coupon():
    # Clean price is continuous through a coupon date (dirty drops by ~the coupon)
    b = make_bond()
    before = analyze(b, D(2027, 1, 14), ytm=0.07)
    after = analyze(b, D(2027, 1, 15), ytm=0.07)
    assert abs(before.clean_price - after.clean_price) < 0.01
    assert before.dirty_price - after.dirty_price == pytest.approx(3.0, abs=0.02)


@pytest.mark.parametrize("b", [x for x in BONDS if x.maturity_date > SETTLE], ids=IDS)
def test_curve_invariants(b, curve):
    sb = settle(b, SETTLE)
    p_curve = dirty_from_curve(sb, curve)
    zs = z_spread(sb, curve, p_curve)
    assert zs.converged and abs(zs.root) < 1e-12
    z = 0.015
    p = dirty_from_curve(sb, curve, z)
    assert z_spread(sb, curve, p).root == pytest.approx(z, abs=1e-12)
    krd = key_rate_durations(sb, curve, z)
    assert sum(krd.values()) == pytest.approx(effective_duration(sb, curve, z), rel=1e-6)
    assert all(v >= -1e-12 for v in krd.values())


def test_batch_matches_reference_and_is_deterministic(curve):
    rng = np.random.default_rng(0)
    bonds = BONDS * 20
    ys = rng.uniform(-0.01, 0.3, len(bonds))
    book = batch.build_book(bonds, SETTLE)
    out = batch.analyze_book(book, ytm=ys, curve=curve)
    for k, b in enumerate(bonds):
        a = analyze(b, SETTLE, ytm=float(ys[k]), curve=curve)
        assert out["dirty_price"][k] == pytest.approx(a.dirty_price, abs=1e-10)
        assert out["convexity"][k] == pytest.approx(a.convexity, rel=1e-10)
        assert out["z_spread"][k] == pytest.approx(a.z_spread, abs=1e-11)
    back = batch.yield_from_dirty(book, out["dirty_price"])
    assert back.converged.all()
    assert np.max(np.abs(back.root - ys)) < 1e-11

    def digest():
        o = batch.analyze_book(batch.build_book(bonds, SETTLE), ytm=ys, curve=curve)
        return hashlib.sha256(b"".join(np.ascontiguousarray(o[k]).tobytes() for k in sorted(o))).hexdigest()

    assert digest() == digest()


def test_sharded_build_is_bitwise_identical(curve):
    bonds = BONDS * 10
    serial = batch.build_book(bonds, SETTLE)
    shard = batch.build_book(bonds, SETTLE, workers=3)
    for f in ("amounts", "taus", "accrued", "index", "starts", "counts", "pay_ord"):
        assert np.array_equal(getattr(serial, f), getattr(shard, f)), f
    assert serial.bond_ids == shard.bond_ids


def test_solver_iteration_bound():
    sb = settle(BONDS[1], SETTLE)
    for y in (0.001, 0.05, 0.5):
        r = yield_from_dirty(sb, dirty_from_yield(sb, y))
        assert r.converged and r.iterations <= 12
        assert math.isfinite(r.residual)
