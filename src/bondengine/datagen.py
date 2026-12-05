"""Seeded synthetic book generator (term sheets + quotes + curve).

Every seed yields a different, out-of-sample book: random conventions, stubs, odd first
coupons, step-ups, amortisers, zero coupons, holiday calendars, settlement dates near
coupon dates. Clean-price quotes are produced from a hidden "true" yield and rounded to
6 decimals (realistic screen precision), so the run can verify yield recovery.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import batch
from .conventions import PROFILES
from .curve import CurveQuote
from .dates import add_months
from .termsheet import Amortization, Bond, CouponStep, StubType

DEFAULT_CURVE = [
    CurveQuote(0.25, 0.0565, "deposit"),
    CurveQuote(0.5, 0.0575, "deposit"),
    CurveQuote(1.0, 0.0590, "par"),
    CurveQuote(2.0, 0.0610, "par"),
    CurveQuote(3.0, 0.0625, "par"),
    CurveQuote(5.0, 0.0645, "par"),
    CurveQuote(7.0, 0.0660, "par"),
    CurveQuote(10.0, 0.0675, "par"),
    CurveQuote(15.0, 0.0690, "par"),
    CurveQuote(20.0, 0.0700, "par"),
    CurveQuote(30.0, 0.0710, "par"),
]


@dataclass
class Sample:
    bonds: list[Bond]
    settlements: list[date]
    ytm: np.ndarray  # quoted yields (NaN if price-quoted)
    clean_price: np.ndarray  # quoted clean prices (NaN if yield-quoted)
    true_yield: np.ndarray  # generator's hidden yield (for recovery checks)


def generate(n: int, seed: int, valuation: date, workers: int = 1) -> Sample:
    rng = np.random.default_rng(seed)
    names = list(PROFILES)
    bonds: list[Bond] = []
    for i in range(n):
        prof = dict(PROFILES[names[rng.integers(len(names))]])
        freq = prof["frequency"]
        tenor_m = int(rng.integers(6, 361)) if freq else int(rng.integers(1, 25))
        age_m = int(rng.integers(0, max(1, tenor_m)))
        day = int(rng.integers(1, 32))
        anchor = add_months(date(valuation.year, valuation.month, 1), -age_m)
        last = (add_months(anchor, 1) - timedelta(days=1)).day
        issue = date(anchor.year, anchor.month, min(day, last))
        if rng.random() < 0.1:  # month-end issue -> exercise EOM logic
            issue = date(anchor.year, anchor.month, last)
        if issue >= valuation:
            issue = valuation - timedelta(days=int(rng.integers(1, 60)))
        maturity = add_months(issue, tenor_m, eom=True)
        if maturity <= valuation + timedelta(days=3):
            maturity = add_months(valuation, int(rng.integers(1, 13)))
            if maturity <= issue:
                maturity = issue + timedelta(days=400)
        kw: dict = dict(prof)
        kw.update(bond_id=f"B{seed:04d}-{i:07d}", issue_date=issue, maturity_date=maturity)
        if freq:
            kw["coupon_rate"] = round(float(rng.uniform(0.0, 0.14)), 4)
            kw["end_of_month"] = bool(rng.random() < 0.8)
            kw["stub"] = StubType(list(StubType)[rng.integers(4)])
            step = 12 // freq
            if rng.random() < 0.15 and tenor_m > 2 * step:  # odd first coupon
                fc = issue + timedelta(days=int(rng.integers(1, 30 * step * 2)))
                if fc < maturity:
                    kw["first_coupon_date"] = fc
            if rng.random() < 0.05 and tenor_m > 24:
                d = add_months(issue, int(rng.integers(12, tenor_m - 6)))
                if issue < d < maturity:
                    kw["coupon_steps"] = (CouponStep(effective_from=d, rate=round(kw["coupon_rate"] + 0.01, 4)),)
        else:
            kw["coupon_rate"] = 0.0
        try:
            b = Bond(**kw)
            if freq and rng.random() < 0.05:
                b = _with_amortization(b, rng)
        except ValueError:
            b = Bond(**{**kw, "first_coupon_date": None, "coupon_steps": ()})
        bonds.append(b)

    settlements = [valuation] * n
    true_y = np.round(rng.uniform(0.03, 0.16, n), 6)
    by_price = rng.random(n) < 0.5
    book = batch.build_book(bonds, settlements, workers=workers)
    clean = np.full(n, np.nan)
    if book.n:
        p = batch.dirty_from_yield(book, true_y[book.index]) - book.accrued
        clean[book.index] = np.round(p, 6)
    ytm = np.where(by_price, np.nan, true_y)
    clean = np.where(by_price, clean, np.nan)
    return Sample(bonds, settlements, ytm, clean, true_y)


def _with_amortization(b: Bond, rng: np.random.Generator) -> Bond:
    from .schedule import build_cashflows

    ends = [p.accrual_end for p in build_cashflows(b).periods][:-1]
    ends = [d for d in ends if d > b.issue_date]
    if len(ends) < 2:
        return b
    k = min(len(ends), int(rng.integers(2, 6)))
    picks = sorted(rng.choice(len(ends), size=k, replace=False))
    frac = round(0.8 / k, 6)
    am = tuple(Amortization(on=ends[j], fraction=frac) for j in picks)
    return Bond(**{**b.model_dump(), "amortization": am, "bond_id": b.bond_id + "-AM"})


def _corrupt(rec: dict, kind: int) -> dict:
    """Adversarial records: each must be rejected (or isolated) without affecting the rest."""
    b = dict(rec["bond"])
    if kind == 0:
        b["maturity_date"] = b["issue_date"]  # zero-length life
    elif kind == 1:
        b["frequency"] = 3  # unsupported frequency
    elif kind == 2:
        b["coupon_rate"] = -0.01  # negative coupon
    elif kind == 3:
        b["calendar"] = "MARS"  # unknown calendar
    elif kind == 4:
        rec.pop("ytm", None)
        rec.pop("clean_price", None)  # no quote
    elif kind == 5:
        rec["settlement"] = "2199-01-01"  # settles after maturity -> isolated at book build
    elif kind == 6:
        rec.pop("ytm", None)
        rec["clean_price"] = -5.0  # impossible price -> NO_SOLUTION, not a crash
    return {**rec, "bond": b}


def write_jsonl(sample: Sample, path: Path, malformed_every: int = 0) -> None:
    """``malformed_every=k`` corrupts every k-th record (cycling through ``_corrupt`` kinds)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for i, (b, s, y, c) in enumerate(zip(sample.bonds, sample.settlements, sample.ytm, sample.clean_price)):
            rec = {"bond": b.model_dump(mode="json", exclude_defaults=True), "settlement": s.isoformat()}
            if np.isnan(y):
                rec["clean_price"] = float(c)
            else:
                rec["ytm"] = float(y)
            if malformed_every and i % malformed_every == malformed_every - 1:
                rec = _corrupt(rec, (i // malformed_every) % 7)
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def write_curve_csv(quotes: list[CurveQuote], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("tenor_years,rate,kind\n")
        for q in quotes:
            fh.write(f"{q.tenor},{q.rate},{q.kind}\n")
