"""Vectorised high-throughput pricing over a book of bonds.

Layout: all remaining cash flows of all bonds are flattened into contiguous float64
arrays (CSR style: ``starts[i]`` indexes bond i's first cash flow). Per-bond sums are
``np.add.reduceat`` over the flat arrays - a single sequential pass, so results are
deterministic run-to-run. Yield and z-spread solves run the same safeguarded Newton
iteration as the scalar solver, on every bond at once with masks.

Schedule generation (Python, cached per term sheet) is done once in ``build_book``;
everything after that is pure NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Sequence

import numpy as np

from .curve import DiscountCurve
from .pricer import MAX_LOG10_GROWTH
from .settlement import settle
from .termsheet import Bond

BP = 1e-4


@dataclass
class Book:
    bond_ids: list[str]
    index: np.ndarray  # positions (in the input list) of bonds that settled successfully
    starts: np.ndarray
    counts: np.ndarray
    amounts: np.ndarray
    taus: np.ndarray
    pay_ord: np.ndarray  # payment date ordinals (flat)
    settle_ord: np.ndarray  # per bond
    comp: np.ndarray  # compounding frequency per bond (float)
    accrued: np.ndarray
    errors: dict[int, str] = field(default_factory=dict)  # input position -> reason

    @property
    def n(self) -> int:
        return int(self.starts.size)

    def per_flow(self, x: np.ndarray) -> np.ndarray:
        return np.repeat(x, self.counts)

    def seg_sum(self, x: np.ndarray) -> np.ndarray:
        return np.add.reduceat(x, self.starts)


def build_book(bonds: Sequence[Bond], settlements: Sequence[date] | date, workers: int = 1) -> Book:
    """Settle every bond and flatten the cash flows.

    ``workers > 1`` shards the (pure-Python, CPU-bound) schedule construction across
    processes. Shards are contiguous and merged in input order, so the resulting book -
    and every downstream number - is bit-identical to the single-process build.
    """
    if isinstance(settlements, date):
        settlements = [settlements] * len(bonds)
    if len(settlements) != len(bonds):
        raise ValueError("bonds and settlements differ in length")
    if workers > 1 and len(bonds) >= 4 * workers:
        return _build_parallel(list(bonds), list(settlements), workers)
    return _build_serial(bonds, settlements)


def _build_parallel(bonds: list[Bond], settlements: list[date], workers: int) -> Book:
    from concurrent.futures import ProcessPoolExecutor

    n = len(bonds)
    bounds = [n * k // workers for k in range(workers + 1)]
    chunks = [(bonds[a:b], settlements[a:b]) for a, b in zip(bounds, bounds[1:])]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_build_serial_args, chunks))
    return merge_books(parts, bounds[:-1])


def _build_serial_args(args: tuple[list[Bond], list[date]]) -> Book:
    return _build_serial(*args)


def merge_books(parts: Sequence[Book], offsets: Sequence[int]) -> Book:
    counts = np.concatenate([p.counts for p in parts])
    starts = np.zeros(counts.size, dtype=np.int64)
    if counts.size:
        starts[1:] = np.cumsum(counts)[:-1]
    errors: dict[int, str] = {}
    for p, off in zip(parts, offsets):
        errors.update({k + off: v for k, v in p.errors.items()})
    return Book(
        [i for p in parts for i in p.bond_ids],
        np.concatenate([p.index + off for p, off in zip(parts, offsets)]),
        starts,
        counts,
        np.concatenate([p.amounts for p in parts]),
        np.concatenate([p.taus for p in parts]),
        np.concatenate([p.pay_ord for p in parts]),
        np.concatenate([p.settle_ord for p in parts]),
        np.concatenate([p.comp for p in parts]),
        np.concatenate([p.accrued for p in parts]),
        errors,
    )


def _build_serial(bonds: Sequence[Bond], settlements: Sequence[date]) -> Book:
    ids, idx, counts, amts, taus, pay, sord, comp, acc = [], [], [], [], [], [], [], [], []
    errors: dict[int, str] = {}
    for k, (b, s) in enumerate(zip(bonds, settlements, strict=True)):
        try:
            sb = settle(b, s)
        except ValueError as exc:  # bad settlement / schedule: isolate, never poison the batch
            errors[k] = str(exc)
            continue
        ids.append(b.bond_id)
        idx.append(k)
        counts.append(len(sb.amounts))
        amts.extend(sb.amounts)
        taus.extend(sb.taus)
        pay.extend(d.toordinal() for d in sb.pay_dates)
        sord.append(s.toordinal())
        comp.append(sb.compounding)
        acc.append(sb.accrued)
    counts_a = np.asarray(counts, dtype=np.int64)
    starts = np.zeros(counts_a.size, dtype=np.int64)
    if counts_a.size:
        starts[1:] = np.cumsum(counts_a)[:-1]
    return Book(
        ids,
        np.asarray(idx, dtype=np.int64),
        starts,
        counts_a,
        np.asarray(amts, dtype=np.float64),
        np.asarray(taus, dtype=np.float64),
        np.asarray(pay, dtype=np.int64),
        np.asarray(sord, dtype=np.int64),
        np.asarray(comp, dtype=np.float64),
        np.asarray(acc, dtype=np.float64),
        errors,
    )


# ---- yield space ----------------------------------------------------------------------------


def price_derivatives(book: Book, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dirty price and its first two yield derivatives, per bond."""
    y = np.asarray(y, dtype=np.float64)
    if np.any(1.0 + y / book.comp <= 0.0):
        raise ValueError("yield outside domain")
    lb = np.log1p(y / book.comp)  # log(1 + y/m), per bond
    pv = book.amounts * np.exp(-book.taus * book.per_flow(lb))
    p = book.seg_sum(pv)
    base = 1.0 + y / book.comp
    d1 = -book.seg_sum(pv * book.taus) / (book.comp * base)
    d2 = book.seg_sum(pv * book.taus * (book.taus + 1.0)) / (book.comp**2 * base**2)
    return p, d1, d2


def dirty_from_yield(book: Book, y: np.ndarray) -> np.ndarray:
    return price_derivatives(book, y)[0]


@dataclass
class VecSolve:
    root: np.ndarray
    iterations: np.ndarray
    converged: np.ndarray


def solve_decreasing_vec(
    fdf: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    target: np.ndarray,
    x0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    hi_limit: float,
    rtol: float = 1e-14,
    xtol: float = 1e-15,
    max_iter: int = 200,
) -> VecSolve:
    """Masked, vectorised twin of ``solver.solve_decreasing``. Unattainable targets -> converged=False, root=NaN."""
    target = np.asarray(target, dtype=np.float64)
    lo, hi = lo.astype(np.float64).copy(), hi.astype(np.float64).copy()
    n = target.size
    ok = (fdf(lo)[0] - target) > 0  # root lies above lo
    fhi = fdf(hi)[0] - target
    while True:  # expand upper bracket
        need = ok & (fhi > 0)
        if not need.any():
            break
        stuck = need & (hi >= hi_limit)
        ok &= ~stuck
        need &= ~stuck
        lo = np.where(need, hi, lo)
        hi = np.where(need, np.minimum(np.where(hi > 0, hi * 2.0, 1.0), hi_limit), hi)
        fhi = fdf(hi)[0] - target

    x = np.clip(x0, lo, hi)
    x = np.where((x > lo) & (x < hi), x, 0.5 * (lo + hi))
    done = ~ok
    conv = np.zeros(n, dtype=bool)
    iters = np.zeros(n, dtype=np.int64)
    scale = np.maximum(1.0, np.abs(target))
    for _ in range(max_iter):
        active = ~done
        if not active.any():
            break
        iters += active
        f, df = fdf(x)
        g = f - target
        hit = active & (np.abs(g) <= rtol * scale)
        conv |= hit
        done |= hit
        active &= ~hit
        lo = np.where(active & (g > 0), x, lo)
        hi = np.where(active & (g <= 0), x, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            nxt = np.where((df < 0) & np.isfinite(df), x - g / df, np.nan)
        bad = ~((nxt > lo) & (nxt < hi))
        nxt = np.where(bad, 0.5 * (lo + hi), nxt)
        tiny = active & (
            (np.abs(nxt - x) <= xtol * np.maximum(1.0, np.abs(x))) | (hi - lo <= xtol * np.maximum(1.0, np.abs(x)))
        )
        conv |= tiny
        done |= tiny
        x = np.where(active, nxt, x)
    root = np.where(ok, x, np.nan)
    return VecSolve(root, iters, conv & ok)


def yield_from_dirty(book: Book, dirty: np.ndarray, guess: np.ndarray | None = None) -> VecSolve:
    dirty = np.asarray(dirty, dtype=np.float64)
    m = book.comp
    x0 = guess if guess is not None else np.full(book.n, 0.05)

    def fdf(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, d1, _ = price_derivatives(book, y)
        return p, d1

    bad = ~(np.isfinite(dirty) & (dirty > 0))
    safe = np.where(bad, 1.0, dirty)
    tau_max = np.maximum.reduceat(book.taus, book.starts)
    lo = np.maximum(-0.9 * m, m * (10.0 ** (-MAX_LOG10_GROWTH / np.maximum(tau_max, 1.0)) - 1.0))
    res = solve_decreasing_vec(fdf, safe, x0, lo, np.ones(book.n), hi_limit=1e3)
    res.root[bad] = np.nan
    res.converged[bad] = False
    return res


# ---- curve space ----------------------------------------------------------------------------


@dataclass
class CurveTerms:
    pv0: np.ndarray  # flat: amount * DF(t_k)/DF(t_s)
    dt: np.ndarray  # flat: t_k - t_s (years)


def curve_terms(book: Book, curve: DiscountCurve) -> CurveTerms:
    ref = curve.ref_date.toordinal()
    ts = (book.settle_ord - ref) / 365.0
    tk = (book.pay_ord - ref) / 365.0
    ts_f = book.per_flow(ts)
    pv0 = book.amounts * np.exp(curve.log_df(tk) - curve.log_df(ts_f))
    return CurveTerms(pv0, tk - ts_f)


def dirty_from_curve(book: Book, ct: CurveTerms, z: np.ndarray | float = 0.0) -> np.ndarray:
    z = np.broadcast_to(np.asarray(z, dtype=np.float64), (book.n,))
    return book.seg_sum(ct.pv0 * np.exp(-book.per_flow(z) * ct.dt))


def z_spread(book: Book, ct: CurveTerms, dirty: np.ndarray) -> VecSolve:
    def fdf(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e = ct.pv0 * np.exp(-book.per_flow(z) * ct.dt)
        return book.seg_sum(e), -book.seg_sum(e * ct.dt)

    dirty = np.asarray(dirty, dtype=np.float64)
    bad = ~(np.isfinite(dirty) & (dirty > 0))
    safe = np.where(bad, 1.0, dirty)
    res = solve_decreasing_vec(fdf, safe, np.zeros(book.n), np.full(book.n, -0.5), np.full(book.n, 0.5), hi_limit=1e2)
    res.root[bad] = np.nan
    res.converged[bad] = False
    return res


# ---- one-shot analytics -----------------------------------------------------------------------


def analyze_book(
    book: Book,
    *,
    ytm: np.ndarray | None = None,
    clean_price: np.ndarray | None = None,
    curve: DiscountCurve | None = None,
) -> dict[str, np.ndarray]:
    """Per-bond analytics. Supply ``ytm`` and/or ``clean_price`` arrays (NaN = not quoted);
    each bond must have exactly one of them. Arrays are aligned with ``book`` order."""
    n = book.n
    y_in = np.full(n, np.nan) if ytm is None else np.asarray(ytm, dtype=np.float64)
    c_in = np.full(n, np.nan) if clean_price is None else np.asarray(clean_price, dtype=np.float64)
    from_price = np.isnan(y_in)
    iters = np.zeros(n, dtype=np.int64)
    converged = np.ones(n, dtype=bool)
    y = y_in.copy()
    if from_price.any():
        res = yield_from_dirty(book, c_in + book.accrued)
        y = np.where(from_price, res.root, y_in)
        iters = np.where(from_price, res.iterations, 0)
        converged = np.where(from_price, res.converged, True)
    y_eval = np.where(np.isfinite(y), y, 0.0)
    p, d1, d2 = price_derivatives(book, y_eval)
    base = 1.0 + y_eval / book.comp
    pv = book.amounts * np.exp(-book.taus * book.per_flow(np.log(base)))
    mac = book.seg_sum(pv * book.taus) / (book.comp * p)
    mod = -d1 / p
    out = {
        "ytm": y,
        "dirty_price": p,
        "clean_price": p - book.accrued,
        "accrued": book.accrued.copy(),
        "macaulay_duration": mac,
        "modified_duration": mod,
        "convexity": d2 / p,
        "dv01": -d1 * BP,
        "yield_elasticity": -mod * y_eval,
        "solver_iterations": iters,
        "converged": converged,
    }
    if curve is not None:
        ct = curve_terms(book, curve)
        zs = z_spread(book, ct, p)
        out["z_spread"] = zs.root
        out["curve_dirty_price"] = dirty_from_curve(book, ct)
        out["converged"] = out["converged"] & zs.converged
    bad = ~out["converged"]
    if bad.any():
        for k in ("ytm", "dirty_price", "clean_price", "macaulay_duration", "modified_duration", "convexity", "dv01", "yield_elasticity"):
            out[k] = np.where(bad, np.nan, out[k])
    return out
