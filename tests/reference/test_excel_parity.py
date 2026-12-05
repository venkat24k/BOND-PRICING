"""Numerical parity with Microsoft Excel's bond functions (values from Excel's documentation).

Excel PRICE/YIELD/DURATION/MDURATION/ACCRINT use the same street convention as the engine
for multi-period bonds (basis 0 = 30/360 US, basis 1 = ACT/ACT ICMA-style coupon periods).
"""

from datetime import date as D

import pytest

from bondengine.daycount import DayCount as DC
from bondengine.pricer import analyze
from bondengine.settlement import settle
from bondengine.termsheet import Bond


def bond(mat, rate, dc, **kw):
    return Bond(bond_id="XL", issue_date=D(2000, 1, 1), maturity_date=mat, coupon_rate=rate, frequency=2,
                day_count=dc, calendar="NONE", **kw)


def test_excel_price():
    a = analyze(bond(D(2017, 11, 15), 0.0575, DC.THIRTY_360_US), D(2008, 2, 15), ytm=0.065)
    assert a.clean_price == pytest.approx(94.63436162, abs=5e-9)


def test_excel_yield():
    a = analyze(bond(D(2016, 11, 15), 0.0575, DC.THIRTY_360_US), D(2008, 2, 15), clean_price=95.04287)
    assert a.ytm == pytest.approx(0.065, abs=1e-7)  # Excel shows 6.50%; input price has 5 dp


def test_excel_duration():
    a = analyze(bond(D(2048, 1, 1), 0.08, DC.ACT_ACT_ICMA), D(2018, 7, 1), ytm=0.09)
    assert a.macaulay_duration == pytest.approx(10.9191453, abs=5e-8)


def test_excel_mduration():
    a = analyze(bond(D(2016, 1, 1), 0.08, DC.ACT_ACT_ICMA), D(2008, 1, 1), ytm=0.09)
    assert a.modified_duration == pytest.approx(5.73567, abs=5e-6)


def test_excel_accrint():
    b = Bond(bond_id="AI", issue_date=D(2008, 3, 1), first_coupon_date=D(2008, 8, 31), maturity_date=D(2012, 8, 31),
             coupon_rate=0.10, frequency=2, day_count=DC.THIRTY_360_US, calendar="NONE")
    assert settle(b, D(2008, 5, 1)).accrued * 10 == pytest.approx(16.66666667, abs=5e-9)  # par 1000


def test_textbook_par_bond():
    # On a coupon date a bond whose yield equals its coupon prices exactly at par (any 30/360 or ICMA bond)
    for dc in (DC.THIRTY_360_US, DC.ACT_ACT_ICMA, DC.THIRTY_E_360):
        a = analyze(bond(D(2030, 6, 15), 0.07, dc, ), D(2024, 6, 15), ytm=0.07)
        assert a.clean_price == pytest.approx(100.0, abs=1e-11)
        assert a.accrued == 0.0
