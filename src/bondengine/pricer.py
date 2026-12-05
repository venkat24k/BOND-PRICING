"""Scalar *reference* pricer.

Deliberately simple and readable (plain Python floats, ``math.fsum`` for exactly-rounded
summation). The vectorised batch pricer must agree with it to 1e-10; this file is the
specification, ``batch.py`` is the fast path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

from .curve import DiscountCurve, year_frac_365
from .settlement import SettledBond, settle
from .solver import SolverError, SolverResult, solve_decreasing
from .termsheet import Bond

BP = 1e-4


def _check_yield(sb: SettledBond, y: float) -> float:
    base = 1.0 + y / sb.compounding
    if not base > 0.0 or not math.isfinite(y):
        raise ValueError(f"yield {y} outside domain (must exceed {-sb.compounding})")
    return base


def dirty_from_yield(sb: SettledBond, y: float) -> float:
    base = _check_yield(sb, y)
    return math.fsum(a * base ** (-t) for a, t in zip(sb.amounts, sb.taus))


def price_derivatives(sb: SettledBond, y: float) -> tuple[float, float, float]:
    """(P, dP/dy, d2P/dy2) of the dirty price."""
    m = sb.compounding
    base = _check_yield(sb, y)
    pvs = [a * base ** (-t) for a, t in zip(sb.amounts, sb.taus)]
    p = math.fsum(pvs)
    d1 = -math.fsum(pv * t for pv, t in zip(pvs, sb.taus)) / (m * base)
    d2 = math.fsum(pv * t * (t + 1.0) for pv, t in zip(pvs, sb.taus)) / (m * m * base * base)
    return p, d1, d2


MAX_LOG10_GROWTH = 250.0  # keep (1+y/m)^-tau below 1e250: no float overflow anywhere in the bracket


def yield_floor(m: float, tau_max: float) -> float:
    """Lowest yield searched: (1 + y/m)^-tau_max <= 10^250. Shared with the batch pricer."""
    return max(-0.9 * m, m * (10.0 ** (-MAX_LOG10_GROWTH / max(tau_max, 1.0)) - 1.0))


def yield_from_dirty(sb: SettledBond, dirty: float, guess: float | None = None) -> SolverResult:
    if not dirty > 0.0 or not math.isfinite(dirty):
        raise SolverError(f"price must be positive and finite, got {dirty}")
    m = sb.compounding
    x0 = guess if guess is not None else 0.05

    def fdf(y: float) -> tuple[float, float]:
        p, d1, _ = price_derivatives(sb, y)
        return p, d1

    return solve_decreasing(fdf, dirty, x0=x0, lo=yield_floor(m, max(sb.taus)), hi=1.0, hi_limit=1e3)


# ---- curve-based valuation ------------------------------------------------------------------


def _curve_terms(sb: SettledBond, curve: DiscountCurve) -> tuple[list[float], list[float]]:
    ts = year_frac_365(curve.ref_date, sb.settlement)
    if ts < 0:
        raise ValueError("settlement before curve reference date")
    df_s = float(curve.df(ts))
    tk = [year_frac_365(curve.ref_date, d) for d in sb.pay_dates]
    dfs = [float(x) / df_s for x in curve.df(tk)]
    pv = [a * d for a, d in zip(sb.amounts, dfs)]
    return pv, [t - ts for t in tk]


def dirty_from_curve(sb: SettledBond, curve: DiscountCurve, z: float = 0.0) -> float:
    pv, dt = _curve_terms(sb, curve)
    return math.fsum(v * math.exp(-z * t) for v, t in zip(pv, dt))


def z_spread(sb: SettledBond, curve: DiscountCurve, dirty: float) -> SolverResult:
    """Continuously compounded constant spread over the zero curve that reprices ``dirty``."""
    pv, dt = _curve_terms(sb, curve)

    def fdf(z: float) -> tuple[float, float]:
        e = [v * math.exp(-z * t) for v, t in zip(pv, dt)]
        return math.fsum(e), -math.fsum(x * t for x, t in zip(e, dt))

    return solve_decreasing(fdf, dirty, x0=0.0, lo=-0.5, hi=0.5, hi_limit=1e2)


# ---- full analytics ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BondAnalytics:
    bond_id: str
    settlement: date
    ytm: float
    dirty_price: float
    clean_price: float
    accrued: float
    macaulay_duration: float  # years
    modified_duration: float
    convexity: float
    dv01: float  # price change per 1bp per 100 face (positive for a long position)
    yield_elasticity: float  # (dP/P) / (dy/y)
    solver_iterations: int = 0
    z_spread: float | None = None
    curve_dirty_price: float | None = None
    key_rate_durations: dict[float, float] = field(default_factory=dict)


def analyze(
    bond: Bond,
    settlement: date,
    *,
    ytm: float | None = None,
    clean_price: float | None = None,
    curve: DiscountCurve | None = None,
    key_rates: bool = False,
) -> BondAnalytics:
    """Price-or-yield analytics for one bond. Exactly one of ``ytm`` / ``clean_price``."""
    if (ytm is None) == (clean_price is None):
        raise ValueError("give exactly one of ytm or clean_price")
    sb = settle(bond, settlement)
    iters = 0
    if ytm is None:
        res = yield_from_dirty(sb, clean_price + sb.accrued)
        if not res.converged:
            raise SolverError(f"{bond.bond_id}: yield solve did not converge")
        ytm, iters = res.root, res.iterations
    p, d1, d2 = price_derivatives(sb, ytm)
    m = sb.compounding
    mac = math.fsum(a * (1 + ytm / m) ** (-t) * t for a, t in zip(sb.amounts, sb.taus)) / (m * p)
    mod = -d1 / p
    out = dict(
        bond_id=bond.bond_id,
        settlement=settlement,
        ytm=ytm,
        dirty_price=p,
        clean_price=p - sb.accrued,
        accrued=sb.accrued,
        macaulay_duration=mac,
        modified_duration=mod,
        convexity=d2 / p,
        dv01=-d1 * BP,
        yield_elasticity=-mod * ytm,
        solver_iterations=iters,
    )
    if curve is not None:
        zs = z_spread(sb, curve, p)
        out["z_spread"] = zs.root
        out["curve_dirty_price"] = dirty_from_curve(sb, curve)
        if key_rates:
            out["key_rate_durations"] = key_rate_durations(sb, curve, zs.root)
    return BondAnalytics(**out)


def key_rate_durations(sb: SettledBond, curve: DiscountCurve, z: float, bump: float = BP) -> dict[float, float]:
    """Central-difference key-rate durations, z-spread held fixed. Pillar t=0 is skipped."""
    p0 = dirty_from_curve(sb, curve, z)
    out = {}
    for i, t in enumerate(curve.times):
        if i == 0:
            continue
        up = dirty_from_curve(sb, curve.key_rate_bump(i, bump), z)
        dn = dirty_from_curve(sb, curve.key_rate_bump(i, -bump), z)
        out[float(t)] = -(up - dn) / (2 * bump * p0) + 0.0  # +0.0 normalises -0.0 for pillars beyond maturity
    return out


def effective_duration(sb: SettledBond, curve: DiscountCurve, z: float, bump: float = BP) -> float:
    p0 = dirty_from_curve(sb, curve, z)
    up = dirty_from_curve(sb, curve.bumped(bump), z)
    dn = dirty_from_curve(sb, curve.bumped(-bump), z)
    return -(up - dn) / (2 * bump * p0)
