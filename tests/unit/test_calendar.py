from datetime import date as D

import pytest

from bondengine.holidays import BusinessDayConvention as BDC
from bondengine.holidays import HolidayCalendar, easter_sunday, get_calendar, register_calendar, with_extra_holidays


@pytest.mark.parametrize("year,expected", [(2024, D(2024, 3, 31)), (2025, D(2025, 4, 20)), (2026, D(2026, 4, 5)), (2000, D(2000, 4, 23))])
def test_easter(year, expected):
    assert easter_sunday(year) == expected


def test_us_rules():
    us = get_calendar("US")
    assert not us.is_business_day(D(2024, 3, 29))  # Good Friday
    assert not us.is_business_day(D(2026, 11, 26))  # Thanksgiving
    assert not us.is_business_day(D(2026, 7, 3))  # 4 July 2026 is a Saturday -> observed Friday
    assert not us.is_business_day(D(2024, 6, 19))  # Juneteenth
    assert us.is_business_day(D(2021, 12, 31))  # Saturday New Year 2022 is not observed on the Friday


def test_india_fixed_holidays_not_shifted():
    ind = get_calendar("IN")
    assert not ind.is_business_day(D(2027, 1, 26))
    assert ind.adjust(D(2027, 1, 26), BDC.FOLLOWING) == D(2027, 1, 27)
    assert ind.is_business_day(D(2026, 8, 17))  # 15 Aug 2026 is a Saturday; no Monday substitute


def test_roll_conventions():
    cal = get_calendar("WEEKENDS")
    sat = D(2026, 10, 31)  # month-end Saturday
    assert cal.adjust(sat, BDC.FOLLOWING) == D(2026, 11, 2)
    assert cal.adjust(sat, BDC.MODIFIED_FOLLOWING) == D(2026, 10, 30)
    assert cal.adjust(sat, BDC.PRECEDING) == D(2026, 10, 30)
    assert cal.adjust(D(2026, 11, 1), BDC.MODIFIED_PRECEDING) == D(2026, 11, 2)
    assert cal.adjust(sat, BDC.UNADJUSTED) == sat
    assert cal.adjust(D(2026, 10, 30), BDC.FOLLOWING) == D(2026, 10, 30)


def test_add_business_days_and_custom_calendar():
    cal = with_extra_holidays(get_calendar("WEEKENDS"), [D(2026, 11, 9)], name="TEST_CUSTOM")
    register_calendar(cal)
    assert get_calendar("TEST_CUSTOM").add_business_days(D(2026, 11, 6), 1) == D(2026, 11, 10)
    assert cal.add_business_days(D(2026, 11, 10), -1) == D(2026, 11, 6)


def test_degenerate_calendar_raises():
    never = HolidayCalendar("NEVER", weekend=frozenset(range(7)))
    with pytest.raises(ValueError):
        never.adjust(D(2026, 1, 1), BDC.FOLLOWING)
