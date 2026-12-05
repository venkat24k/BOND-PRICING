"""Validated bond term sheets.

Every monetary quantity in the engine is expressed per 100 of *original* face value.
Validation happens once, at the boundary; downstream code may assume a consistent bond.
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .daycount import DayCount
from .holidays import BusinessDayConvention, calendar_exists


class StubType(str, Enum):
    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class CouponStep(BaseModel):
    """Coupon rate that applies to accrual periods starting on/after ``effective_from``."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    effective_from: date
    rate: float = Field(ge=0.0, le=1.0)


class Amortization(BaseModel):
    """Principal repayment of ``fraction`` x original face, paid on coupon date ``on``."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    on: date
    fraction: float = Field(gt=0.0, le=1.0)


VALID_FREQUENCIES = (0, 1, 2, 4, 12)


class Bond(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str = Field(min_length=1)
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(ge=0.0, le=1.0, description="annual rate as a decimal, 0.0725 = 7.25%")
    frequency: int = Field(description="coupons per year; 0 = zero-coupon")
    day_count: DayCount
    redemption: float = Field(100.0, gt=0.0, description="% of outstanding face repaid at maturity")
    calendar: str = "WEEKENDS"
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    end_of_month: bool = True
    stub: StubType = StubType.SHORT_FIRST
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    coupon_steps: tuple[CouponStep, ...] = ()
    amortization: tuple[Amortization, ...] = ()
    ex_coupon_days: int = Field(0, ge=0, le=60, description="record date = payment date - N calendar days")

    @field_validator("frequency")
    @classmethod
    def _freq(cls, v: int) -> int:
        if v not in VALID_FREQUENCIES:
            raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}")
        return v

    @field_validator("calendar")
    @classmethod
    def _cal(cls, v: str) -> str:
        if not calendar_exists(v):
            raise ValueError(f"unknown calendar {v!r}")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> "Bond":
        iss, mat = self.issue_date, self.maturity_date
        if mat <= iss:
            raise ValueError("maturity_date must be after issue_date")
        if self.frequency == 0:
            if self.coupon_rate != 0.0 or self.coupon_steps:
                raise ValueError("zero-coupon bond (frequency 0) must have coupon_rate 0 and no steps")
            if self.amortization:
                raise ValueError("zero-coupon bond cannot amortize")
            if self.first_coupon_date or self.penultimate_coupon_date:
                raise ValueError("zero-coupon bond has no coupon dates")
            if self.day_count is DayCount.ACT_ACT_ICMA:
                raise ValueError("ACT/ACT ICMA needs a coupon frequency")
        lo = iss
        if self.first_coupon_date is not None:
            if not iss < self.first_coupon_date <= mat:
                raise ValueError("first_coupon_date must be in (issue_date, maturity_date]")
            lo = self.first_coupon_date
        if self.penultimate_coupon_date is not None:
            if not lo < self.penultimate_coupon_date < mat:
                raise ValueError("penultimate_coupon_date must be in (first coupon / issue, maturity)")
        prev = None
        for s in self.coupon_steps:
            if not iss < s.effective_from < mat:
                raise ValueError("coupon step dates must lie strictly inside the bond's life")
            if prev is not None and s.effective_from <= prev:
                raise ValueError("coupon steps must be strictly increasing in date")
            prev = s.effective_from
        prev, total = None, 0.0
        for a in self.amortization:
            if not iss < a.on < mat:
                raise ValueError("amortization dates must lie strictly inside the bond's life")
            if prev is not None and a.on <= prev:
                raise ValueError("amortization dates must be strictly increasing")
            prev = a.on
            total += a.fraction
        if total >= 1.0 - 1e-12 and self.amortization:
            raise ValueError("amortization must leave principal outstanding until maturity (sum < 1)")
        return self

    @property
    def is_zero_coupon(self) -> bool:
        return self.frequency == 0

    def rate_on(self, d: date) -> float:
        """Coupon rate applicable to an accrual period starting on ``d``."""
        rate = self.coupon_rate
        for s in self.coupon_steps:
            if s.effective_from <= d:
                rate = s.rate
            else:
                break
        return rate
