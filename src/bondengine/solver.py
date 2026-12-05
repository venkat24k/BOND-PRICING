"""Safeguarded Newton root finder for strictly decreasing functions (price vs. yield/spread).

Newton converges quadratically near the root; whenever a Newton step would leave the
current bracket (or the derivative is degenerate) we bisect instead. The bracket shrinks
every iteration, so convergence is guaranteed for any continuous monotone function -
there is no silent NaN / divergence failure mode. Callers always get the status back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable


class SolverError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class SolverResult:
    root: float
    iterations: int
    converged: bool
    residual: float


def solve_decreasing(
    fdf: Callable[[float], tuple[float, float]],
    target: float,
    x0: float,
    lo: float,
    hi: float,
    hi_limit: float = 1e4,
    rtol: float = 1e-14,
    xtol: float = 1e-15,
    max_iter: int = 200,
) -> SolverResult:
    """Find x in (lo, hi) with f(x) = target for strictly decreasing f.

    ``hi`` is doubled up to ``hi_limit`` until it brackets the root. Raises SolverError if
    no root exists in the domain (e.g. a price above the undiscounted cash-flow sum).
    """
    flo = fdf(lo)[0] - target
    if not flo > 0:
        raise SolverError(f"target {target!r} not attainable: f(lo={lo}) - target = {flo}")
    fhi = fdf(hi)[0] - target
    while fhi > 0:
        if hi >= hi_limit:
            raise SolverError(f"target {target!r} not attainable below x={hi_limit}")
        lo, hi = hi, min(hi * 2.0 if hi > 0 else 1.0, hi_limit)
        fhi = fdf(hi)[0] - target
    if fhi == 0:
        return SolverResult(hi, 0, True, 0.0)

    x = min(max(x0, lo), hi)
    if not lo < x < hi:
        x = 0.5 * (lo + hi)
    scale = max(1.0, abs(target))
    g = math.inf
    for it in range(1, max_iter + 1):
        fx, dfx = fdf(x)
        g = fx - target
        if abs(g) <= rtol * scale:
            return SolverResult(x, it, True, g)
        if g > 0:
            lo = x
        else:
            hi = x
        nxt = x - g / dfx if dfx < 0 and math.isfinite(dfx) else math.nan
        if not lo < nxt < hi:
            nxt = 0.5 * (lo + hi)
        if abs(nxt - x) <= xtol * max(1.0, abs(x)) or hi - lo <= xtol * max(1.0, abs(x)):
            return SolverResult(nxt, it, True, g)
        x = nxt
    return SolverResult(x, max_iter, False, g)
