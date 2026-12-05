from __future__ import annotations

from datetime import date

import pytest

from bondengine.curve import DiscountCurve
from bondengine.datagen import DEFAULT_CURVE
from bondengine.daycount import DayCount
from bondengine.termsheet import Bond


def make_bond(**kw) -> Bond:
    base = dict(
        bond_id="T",
        issue_date=date(2020, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCount.THIRTY_360_US,
        calendar="NONE",
    )
    base.update(kw)
    return Bond(**base)


@pytest.fixture
def bond_factory():
    return make_bond


@pytest.fixture(scope="session")
def curve() -> DiscountCurve:
    return DiscountCurve.bootstrap(date(2026, 12, 4), DEFAULT_CURVE)
