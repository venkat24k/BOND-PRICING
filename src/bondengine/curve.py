"""Discount curve: bootstrapping from market quotes, interpolation, bumping.

Interpolation is linear in log discount factor (piecewise-flat instantaneous forwards):
it guarantees positive, monotone discount factors for positive rates, and makes a
parallel shift of pillar zero rates an *exact* parallel shift of the whole curve, so
key-rate durations sum to the effective duration. Beyond the last pillar the last
forward rate is extrapolated flat.

Times are ACT/365F year fractions from the curve reference date.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Literal, Sequence

import numpy as np

from .solver import solve_decreasing

QuoteKind = Literal["deposit", "zero", "par"]


@dataclass(frozen=True, slots=True)
class CurveQuote:
    tenor: float  # years
    rate: float  # decimal
    kind: QuoteKind = "par"


def year_frac_365(ref: date, d: date) -> float:
    return (d - ref).days / 365.0


class DiscountCurve:
    def __init__(self, ref_date: date, times: Sequence[float], log_dfs: Sequence[float]):
        t = np.asarray(times, dtype=np.float64)
        ldf = np.asarray(log_dfs, dtype=np.float64)
        if t.ndim != 1 or t.shape != ldf.shape or t.size < 2:
            raise ValueError("curve needs >= 2 matching pillars")
        if t[0] != 0.0 or ldf[0] != 0.0:
            raise ValueError("first pillar must be t=0 with DF=1")
        if np.any(np.diff(t) <= 0):
            raise ValueError("pillar times must be strictly increasing")
        if not np.all(np.isfinite(ldf)):
            raise ValueError("non-finite discount factor")
        self.ref_date = ref_date
        self.times = t
        self.log_dfs = ldf
        self._tail_slope = (ldf[-1] - ldf[-2]) / (t[-1] - t[-2])

    # ---- evaluation (vectorised) -------------------------------------------------------
    def log_df(self, t: np.ndarray | float) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        if np.any(t < 0):
            raise ValueError("negative time on curve")
        out = np.interp(t, self.times, self.log_dfs)
        beyond = t > self.times[-1]
        if np.any(beyond):
            out = np.where(beyond, self.log_dfs[-1] + (t - self.times[-1]) * self._tail_slope, out)
        return out

    def df(self, t: np.ndarray | float) -> np.ndarray:
        return np.exp(self.log_df(t))

    def zero_rate(self, t: np.ndarray | float) -> np.ndarray:
        """Continuously compounded zero rate."""
        t = np.asarray(t, dtype=np.float64)
        return -self.log_df(t) / np.where(t > 0, t, 1.0)

    def df_date(self, d: date) -> float:
        return float(self.df(year_frac_365(self.ref_date, d)))

    # ---- scenario bumps -----------------------------------------------------------------
    def bumped(self, bumps: Sequence[float] | float) -> "DiscountCurve":
        """Shift pillar zero rates (continuous comp.) by ``bumps`` (decimal, per pillar or scalar)."""
        b = np.broadcast_to(np.asarray(bumps, dtype=np.float64), self.times.shape)
        return DiscountCurve(self.ref_date, self.times, self.log_dfs - b * self.times)

    def key_rate_bump(self, pillar: int, size: float) -> "DiscountCurve":
        b = np.zeros_like(self.times)
        b[pillar] = size
        return self.bumped(b)

    # ---- construction -------------------------------------------------------------------
    @classmethod
    def from_zero_rates(cls, ref_date: date, tenors: Iterable[float], rates: Iterable[float]) -> "DiscountCurve":
        """Annually compounded zero rates."""
        t = [0.0] + list(tenors)
        ldf = [0.0] + [-ti * math.log1p(r) for ti, r in zip(t[1:], rates)]
        return cls(ref_date, t, ldf)

    @classmethod
    def bootstrap(cls, ref_date: date, quotes: Iterable[CurveQuote], par_frequency: int = 2) -> "DiscountCurve":
        """Sequential bootstrap.

        * deposit: simple money-market rate, DF = 1 / (1 + r t)
        * zero:    annually compounded zero, DF = (1 + r) ** -t
        * par:     par yield of a bond paying ``par_frequency`` coupons a year; solves
                   c/f * sum DF(t_j) + DF(T) = 1 for DF(T), where intermediate DF(t_j) are
                   log-linearly interpolated against the unknown pillar.
        """
        qs = sorted(quotes, key=lambda q: q.tenor)
        if not qs:
            raise ValueError("no curve quotes")
        times, ldfs = [0.0], [0.0]
        for q in qs:
            if q.tenor <= times[-1]:
                raise ValueError(f"duplicate or non-positive tenor {q.tenor}")
            if q.kind == "deposit":
                ldfs.append(-math.log1p(q.rate * q.tenor))
            elif q.kind == "zero":
                ldfs.append(-q.tenor * math.log1p(q.rate))
            elif q.kind == "par":
                ldfs.append(cls._solve_par_pillar(times, ldfs, q, par_frequency))
            else:
                raise ValueError(f"unknown quote kind {q.kind!r}")
            times.append(q.tenor)
        return cls(ref_date, times, ldfs)

    @staticmethod
    def _solve_par_pillar(times: list[float], ldfs: list[float], q: CurveQuote, f: int) -> float:
        T, c = q.tenor, q.rate
        n = round(T * f)
        if abs(n - T * f) > 1e-9 or n < 1:
            raise ValueError(f"par tenor {T} is not a whole number of {f}-per-year coupon periods")
        pay_t = np.array([(k + 1) / f for k in range(n)])
        t_prev, l_prev = times[-1], ldfs[-1]
        known_t = np.array(times)
        known_l = np.array(ldfs)

        def ldf_at(x: float) -> np.ndarray:
            # log-DF at payment times, given candidate pillar value x at T
            inside = pay_t <= t_prev
            out = np.empty_like(pay_t)
            out[inside] = np.interp(pay_t[inside], known_t, known_l)
            w = (pay_t[~inside] - t_prev) / (T - t_prev)
            out[~inside] = l_prev + w * (x - l_prev)
            return out

        dw = np.where(pay_t <= t_prev, 0.0, (pay_t - t_prev) / (T - t_prev))
        cpn = np.full(n, c / f)
        cpn[-1] += 1.0

        # PV(z) with z = -x is strictly decreasing in z: solve PV(z) = 1.
        def fdf(z: float) -> tuple[float, float]:
            dfs = np.exp(ldf_at(-z))
            pv = cpn * dfs
            return float(pv.sum()), float(-(pv * dw).sum())

        res = solve_decreasing(fdf, 1.0, x0=c * T, lo=-1.0 * T, hi=max(c * T, 0.01), hi_limit=50.0)
        if not res.converged:
            raise ValueError(f"bootstrap failed at tenor {T}")
        return -res.root
