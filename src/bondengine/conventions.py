"""Market convention profiles used by the sample-data generator and documented in the README.

These are illustrative defaults for common instrument families; a term sheet always
states its own conventions explicitly, the engine never infers them.
"""

from __future__ import annotations

from .daycount import DayCount
from .holidays import BusinessDayConvention as BDC

PROFILES: dict[str, dict] = {
    # Indian central government securities: semi-annual, 30/360.
    "IN_GSEC": dict(frequency=2, day_count=DayCount.THIRTY_360_BOND, calendar="IN", business_day_convention=BDC.FOLLOWING),
    # Indian listed corporate bonds: actual/actual (leap-year aware), record date 15 days before payment.
    "IN_CORP": dict(frequency=1, day_count=DayCount.ACT_ACT_ISDA, calendar="IN", business_day_convention=BDC.FOLLOWING, ex_coupon_days=15),
    # Indian T-bill style zero (priced here on yield, annual compounding over ACT/365F).
    "IN_ZERO": dict(frequency=0, day_count=DayCount.ACT_365F, calendar="IN", business_day_convention=BDC.FOLLOWING),
    # US Treasury notes/bonds.
    "US_TSY": dict(frequency=2, day_count=DayCount.ACT_ACT_ICMA, calendar="US", business_day_convention=BDC.FOLLOWING),
    # US corporates.
    "US_CORP": dict(frequency=2, day_count=DayCount.THIRTY_360_US, calendar="US", business_day_convention=BDC.FOLLOWING),
    # Eurobonds.
    "EUROBOND": dict(frequency=1, day_count=DayCount.THIRTY_E_360, calendar="WEEKENDS", business_day_convention=BDC.FOLLOWING),
    # Quarterly-paying money-market style note.
    "QTR_NOTE": dict(frequency=4, day_count=DayCount.ACT_360, calendar="WEEKENDS", business_day_convention=BDC.MODIFIED_FOLLOWING),
    "MONTHLY_ABS": dict(frequency=12, day_count=DayCount.THIRTY_E_360_ISDA, calendar="WEEKENDS", business_day_convention=BDC.MODIFIED_FOLLOWING),
}
