"""Day-count reference values, hand-derived from ISDA 2006 s4.16 / ICMA Rule 251 / SIA definitions."""

from datetime import date as D
from fractions import Fraction as F

import pytest

from bondengine.dates import add_months
from bondengine.daycount import DayCount as DC
from bondengine.daycount import days_30_360, icma_fraction, year_fraction


# ISDA "EMU and market conventions" canonical example: 1 Nov 2003 -> 1 May 2004.
def test_isda_canonical_period():
    s, e = D(2003, 11, 1), D(2004, 5, 1)
    assert year_fraction(s, e, DC.ACT_ACT_ISDA) == F(61, 365) + F(121, 366)
    assert year_fraction(s, e, DC.ACT_ACT_ICMA, frequency=2) == F(1, 2)
    assert year_fraction(s, e, DC.ACT_365F) == F(182, 365)
    assert year_fraction(s, e, DC.ACT_360) == F(182, 360)


def test_act_act_isda_whole_years_is_integer():
    assert year_fraction(D(2003, 6, 30), D(2006, 6, 30), DC.ACT_ACT_ISDA) == 3


def test_icma_short_first_stub_annual():
    # 1 Feb 1999 -> 1 Jul 1999, annual coupon on 1 Jul: notional 1 Jul 1998 -> 1 Jul 1999 (365 d)
    assert icma_fraction(D(1999, 2, 1), D(1999, 7, 1), D(1999, 2, 1), D(1999, 7, 1), 1, False, True) == F(150, 365)


def test_icma_long_first_stub_annual():
    # 15 Aug 2002 -> 15 Jul 2003, notional 15 Jul 2002 -> 15 Jul 2003
    assert icma_fraction(D(2002, 8, 15), D(2003, 7, 15), D(2002, 8, 15), D(2003, 7, 15), 1, False, True) == F(334, 365)


def test_icma_long_first_stub_semiannual_spans_two_notionals():
    got = icma_fraction(D(2002, 8, 15), D(2003, 7, 15), D(2002, 8, 15), D(2003, 7, 15), 2, False, True)
    # 15 Jan 03 -> 15 Jul 03 fully covered (181 d) ; 15 Jul 02 -> 15 Jan 03 (184 d) overlap 153 d
    assert got == F(181, 2 * 181) + F(153, 2 * 184)


def test_icma_short_last_stub_forward():
    # quarterly, period 15 Jan 2020 -> 1 Mar 2020 rolled forward: notional 15 Jan -> 15 Apr (91 d)
    assert icma_fraction(D(2020, 1, 15), D(2020, 3, 1), D(2020, 1, 15), D(2020, 3, 1), 4, False, False) == F(46, 364)


def test_icma_anchor_prevents_clamped_drift():
    # A 30th-paying bond: the 29 Feb 2004 boundary is clamped. Rolling from it would give 29 Aug;
    # rolling on the grid anchored at 30 Aug 2010 gives the true 30 Aug 2003 -> regular period.
    got = icma_fraction(D(2003, 8, 30), D(2004, 2, 29), D(2003, 8, 30), D(2004, 2, 29), 2, False, True, D(2010, 8, 30))
    assert got == F(1, 2)


@pytest.mark.parametrize(
    "dc,s,e,mat,expected",
    [
        (DC.THIRTY_360_US, D(2007, 2, 28), D(2007, 8, 31), None, 180),  # Feb-EOM start -> 30, then D2 31->30
        (DC.THIRTY_360_US, D(2008, 2, 29), D(2009, 2, 28), None, 360),  # both Feb EOM
        (DC.THIRTY_360_US, D(2007, 1, 15), D(2007, 1, 31), None, 16),  # D2=31 kept when D1<30
        (DC.THIRTY_360_BOND, D(2007, 2, 28), D(2007, 8, 31), None, 183),  # no Feb rule in bond basis
        (DC.THIRTY_360_BOND, D(2007, 3, 31), D(2007, 8, 31), None, 150),
        (DC.THIRTY_E_360, D(2007, 2, 28), D(2007, 8, 31), None, 182),
        (DC.THIRTY_E_360, D(2007, 1, 15), D(2007, 1, 31), None, 15),
        (DC.THIRTY_E_360_ISDA, D(2007, 2, 28), D(2007, 8, 31), None, 180),
        (DC.THIRTY_E_360_ISDA, D(2007, 8, 31), D(2008, 2, 29), D(2008, 2, 29), 179),  # Feb maturity exempt
        (DC.THIRTY_E_360_ISDA, D(2007, 8, 31), D(2008, 2, 29), None, 180),
    ],
)
def test_30_360_family(dc, s, e, mat, expected):
    assert days_30_360(s, e, dc, mat) == expected


def test_excel_accrint_30_360():
    # Excel ACCRINT docs example: 1 Mar 2008 -> 1 May 2008, 30/360 -> 60 days
    assert year_fraction(D(2008, 3, 1), D(2008, 5, 1), DC.THIRTY_360_US) == F(60, 360)


def test_negative_interval_rejected():
    with pytest.raises(ValueError):
        year_fraction(D(2020, 1, 2), D(2020, 1, 1), DC.ACT_365F)


@pytest.mark.parametrize(
    "d,n,eom,expected",
    [
        (D(2024, 1, 31), 1, False, D(2024, 2, 29)),
        (D(2024, 2, 29), 12, False, D(2025, 2, 28)),
        (D(2024, 2, 29), 6, True, D(2024, 8, 31)),
        (D(2024, 2, 29), 6, False, D(2024, 8, 29)),
        (D(2024, 11, 30), 3, True, D(2025, 2, 28)),
        (D(2025, 3, 15), -15, False, D(2023, 12, 15)),
    ],
)
def test_add_months(d, n, eom, expected):
    assert add_months(d, n, eom) == expected
