"""Command-line entry point.

    bondengine run    [--n 100000] [--seed 42] [--valuation 2026-12-04] [--book FILE] [--out output]
    bondengine price  --bond bond.json --settlement 2026-12-04 (--ytm 0.07 | --clean 98.5) [--curve FILE] [--krd]
    bondengine gen    --n 1000 --seed 7 --out data/sample/book_small.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from . import batch, pricer
from .curve import DiscountCurve
from .datagen import DEFAULT_CURVE, generate, write_curve_csv, write_jsonl
from .io import load_book, load_curve_quotes, write_results
from .schedule import build_cashflows
from .settlement import settle
from .termsheet import Bond

DEFAULT_CURVE_FILE = Path("data/market/curve_quotes.csv")


def _pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


def _hash(res: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(res):
        h.update(k.encode())
        h.update(np.ascontiguousarray(res[k]).tobytes())
    return h.hexdigest()


def _load_curve(path: Path | None, valuation: date) -> tuple[DiscountCurve, list]:
    quotes = load_curve_quotes(path) if path and path.exists() else DEFAULT_CURVE
    return DiscountCurve.bootstrap(valuation, quotes, par_frequency=2), quotes


def cmd_run(args: argparse.Namespace) -> int:
    t_all = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    valuation = date.fromisoformat(args.valuation)
    log = print

    log(f"== bondengine run | n={args.n} seed={args.seed} valuation={valuation}")
    if args.book:
        book_path = Path(args.book)
    else:
        book_path = out / f"book_n{args.n}_s{args.seed}.jsonl"
        t = time.perf_counter()
        write_jsonl(generate(args.n, args.seed, valuation, workers=args.workers), book_path,
                    malformed_every=args.malformed_every)
        log(f"[1/6] generated synthetic out-of-sample book -> {book_path} ({time.perf_counter() - t:.2f}s)")

    curve, quotes = _load_curve(Path(args.curve) if args.curve else DEFAULT_CURVE_FILE, valuation)
    t = time.perf_counter()
    lb = load_book(book_path)
    t_load = time.perf_counter() - t
    log(f"[2/6] loaded {len(lb.bonds)} term sheets, rejected {len(lb.rejected)} invalid lines ({t_load:.2f}s)")

    build_cashflows.cache_clear()
    t = time.perf_counter()
    book = batch.build_book(lb.bonds, lb.settlements, workers=args.workers)
    t_build = time.perf_counter() - t
    log(f"[3/6] schedules + settlement for {book.n} bonds, {book.amounts.size} cash flows ({t_build:.2f}s, "
        f"{args.workers} worker(s)); {len(book.errors)} isolated errors")
    if args.workers > 1 and args.verify_sharding:
        serial = batch.build_book(lb.bonds[:5000], lb.settlements[:5000])
        shard = batch.build_book(lb.bonds[:5000], lb.settlements[:5000], workers=args.workers)
        same = all(np.array_equal(getattr(serial, f), getattr(shard, f)) for f in ("amounts", "taus", "accrued", "index"))
        sharding_check = ("sharded build == serial build (bitwise)", same, "5000-bond prefix")
    else:
        sharding_check = None

    ytm_q, px_q = lb.ytm[book.index], lb.clean_price[book.index]
    t = time.perf_counter()
    res = batch.analyze_book(book, ytm=ytm_q, clean_price=px_q, curve=curve)
    t_an = time.perf_counter() - t
    log(f"[4/6] batch analytics (price/yield, duration, convexity, DV01, elasticity, z-spread) ({t_an:.3f}s)")

    ids = book.bond_ids
    sets = [lb.settlements[i] for i in book.index]
    errs = {lb.bonds[i].bond_id: why for i, why in book.errors.items()}
    write_results(out / "results.csv", ids, sets, res, errs)

    # ---- verification ---------------------------------------------------------------------
    checks: list[tuple[str, bool, str]] = []
    conv = res["converged"]
    sane = np.isnan(px_q) | (px_q > 0)
    checks.append(("every valid quote solved", bool(conv[sane].all()), f"{int((~conv[sane]).sum())} failures"))
    checks.append(("impossible quotes flagged, not crashed", bool((~conv[~sane]).all()),
                   f"{int((~sane).sum())} flagged NO_SOLUTION"))
    ok = conv
    d = np.abs(res["clean_price"][ok] + res["accrued"][ok] - res["dirty_price"][ok]).max(initial=0)
    checks.append(("clean + accrued == dirty", d <= 1e-9, f"max |err| = {d:.2e}"))
    pq = ~np.isnan(px_q) & ok
    d = np.abs(res["clean_price"][pq] - px_q[pq]).max(initial=0)
    checks.append(("price -> yield -> price round trip", d <= 1e-8, f"max |err| = {d:.2e}"))
    up = batch.dirty_from_yield(book, np.where(ok, res["ytm"], 0.05) + 1e-4)
    mono = bool(np.all(up[ok] < res["dirty_price"][ok]))
    checks.append(("price strictly decreasing in yield", mono, "P(y+1bp) < P(y) for every bond"))
    checks.append(("convexity > 0 (option-free)", bool(np.all(res["convexity"][ok] > 0)), ""))
    checks.append(("DV01 > 0", bool(np.all(res["dv01"][ok] > 0)), ""))
    ct = batch.curve_terms(book, curve)
    zd = np.abs(batch.dirty_from_curve(book, ct, res["z_spread"])[ok] - res["dirty_price"][ok]).max(initial=0)
    checks.append(("z-spread reprices dirty price", zd <= 1e-8, f"max |err| = {zd:.2e}"))

    # curve bootstrap reprices its own par quotes
    worst = 0.0
    for q in quotes:
        if q.kind == "par":
            n = round(q.tenor * 2)
            ts = np.arange(1, n + 1) / 2
            pv = (q.rate / 2) * curve.df(ts).sum() + float(curve.df(q.tenor))
            worst = max(worst, abs(pv - 1.0))
    checks.append(("bootstrapped curve reprices par quotes", worst <= 1e-12, f"max |err| = {worst:.2e}"))

    # scalar reference parity on a random sample
    rng = np.random.default_rng(12345)
    sample = rng.choice(book.n, size=min(args.parity_sample, book.n), replace=False)
    worst = dict(ytm=0.0, dirty_price=0.0, modified_duration=0.0, convexity=0.0, z_spread=0.0)
    lat = []
    for k in sample:
        if not ok[k]:
            continue
        b, s = lb.bonds[book.index[k]], sets[k]
        kw = dict(ytm=float(ytm_q[k])) if not np.isnan(ytm_q[k]) else dict(clean_price=float(px_q[k]))
        t0 = time.perf_counter_ns()
        a = pricer.analyze(b, s, curve=curve, **kw)
        lat.append(time.perf_counter_ns() - t0)
        for f in worst:
            worst[f] = max(worst[f], abs(getattr(a, f) - float(res[f][k])))
    par_ok = worst["ytm"] <= 1e-10 and worst["dirty_price"] <= 1e-9
    checks.append((f"batch == scalar reference ({len(lat)} bonds)", par_ok,
                   ", ".join(f"{k} {v:.1e}" for k, v in worst.items())))

    h1 = _hash(res)
    h2 = _hash(batch.analyze_book(book, ytm=ytm_q, clean_price=px_q, curve=curve))
    checks.append(("deterministic (bitwise identical rerun)", h1 == h2, h1[:16]))
    if sharding_check:
        checks.append(sharding_check)

    log("[5/6] invariant verification")
    for name, passed, detail in checks:
        log(f"   {'PASS' if passed else 'FAIL'}  {name:42s} {detail}")

    # ---- benchmarks -------------------------------------------------------------------------
    reps = 5
    y_eval = np.where(ok, res["ytm"], 0.05)
    t = time.perf_counter()
    for _ in range(reps):
        batch.price_derivatives(book, y_eval)
    t_px = (time.perf_counter() - t) / reps
    dirty = res["dirty_price"].copy()
    dirty[~ok] = 100.0
    t = time.perf_counter()
    ys = batch.yield_from_dirty(book, dirty)
    t_y = time.perf_counter() - t
    t = time.perf_counter()
    batch.z_spread(book, ct, dirty)
    t_z = time.perf_counter() - t
    lat_us = np.asarray(lat) / 1e3
    bench = {
        "bonds": book.n,
        "cash_flows": int(book.amounts.size),
        "load_validate_s": t_load,
        "schedule_build_s": t_build,
        "schedule_build_bonds_per_s": book.n / t_build if t_build else 0,
        "price_from_yield_s": t_px,
        "price_from_yield_bonds_per_s": book.n / t_px,
        "yield_solve_s": t_y,
        "yield_solve_bonds_per_s": book.n / t_y,
        "yield_solve_mean_iters": float(ys.iterations.mean()) if book.n else 0,
        "yield_solve_max_iters": int(ys.iterations.max()) if book.n else 0,
        "z_spread_s": t_z,
        "full_analytics_s": t_an,
        "scalar_analyze_p50_us": _pct(lat_us, 50) if lat else 0,
        "scalar_analyze_p99_us": _pct(lat_us, 99) if lat else 0,
        "scalar_analyze_p999_us": _pct(lat_us, 99.9) if lat else 0,
        "batch_vs_scalar_speedup": (np.mean(lat_us) * 1e-6 * book.n) / t_an if lat else 0,
    }
    log("[6/6] benchmarks")
    for k, v in bench.items():
        log(f"   {k:34s} {v:,.3f}" if isinstance(v, float) else f"   {k:34s} {v:,}")

    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }
    all_ok = all(bool(p) for _, p, _ in checks)
    report = {"env": env, "checks": [dict(name=n, passed=bool(p), detail=d) for n, p, d in checks], "bench": bench,
              "rejected_lines": len(lb.rejected), "isolated_errors": len(book.errors), "result_sha256": h1}
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"== {'ALL CHECKS PASSED' if all_ok else 'CHECK FAILURES'} | results -> {out / 'results.csv'} | "
        f"report -> {out / 'report.json'} | wall {time.perf_counter() - t_all:.1f}s")
    return 0 if all_ok else 1


def cmd_price(args: argparse.Namespace) -> int:
    bond = Bond.model_validate_json(Path(args.bond).read_text(encoding="utf-8"))
    s = date.fromisoformat(args.settlement)
    curve = None
    if args.curve:
        curve, _ = _load_curve(Path(args.curve), date.fromisoformat(args.curve_date or args.settlement))
    a = pricer.analyze(bond, s, ytm=args.ytm, clean_price=args.clean, curve=curve, key_rates=args.krd)
    sb = settle(bond, s)
    out = dataclasses.asdict(a)
    out["settlement"] = s.isoformat()
    out["cashflows"] = [dict(date=d.isoformat(), amount=x, tau=t) for d, x, t in zip(sb.pay_dates, sb.amounts, sb.taus)]
    print(json.dumps(out, indent=2, default=str))
    return 0


def cmd_gen(args: argparse.Namespace) -> int:
    write_jsonl(generate(args.n, args.seed, date.fromisoformat(args.valuation)), Path(args.out))
    if args.curve_out:
        write_curve_csv(DEFAULT_CURVE, Path(args.curve_out))
    print(f"wrote {args.n} bonds to {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bondengine", description="Deterministic high-throughput bond pricing engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="end-to-end: generate book, price, verify invariants, benchmark")
    r.add_argument("--n", type=int, default=100_000)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--valuation", default="2026-12-04")
    r.add_argument("--book", help="price this JSONL book instead of generating one")
    r.add_argument("--curve", help="curve quotes CSV (default data/market/curve_quotes.csv)")
    r.add_argument("--out", default="output")
    r.add_argument("--parity-sample", type=int, default=2000)
    r.add_argument("--malformed-every", type=int, default=1000, help="inject an adversarial record every k lines (0=off)")
    r.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                   help="processes for schedule construction (default: cores, max 8)")
    r.add_argument("--no-verify-sharding", dest="verify_sharding", action="store_false")
    r.set_defaults(fn=cmd_run)

    q = sub.add_parser("price", help="full analytics for one bond")
    q.add_argument("--bond", required=True, help="term sheet JSON file")
    q.add_argument("--settlement", required=True)
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--ytm", type=float)
    g.add_argument("--clean", type=float)
    q.add_argument("--curve")
    q.add_argument("--curve-date")
    q.add_argument("--krd", action="store_true", help="key-rate durations (needs --curve)")
    q.set_defaults(fn=cmd_price)

    gn = sub.add_parser("gen", help="write a synthetic book")
    gn.add_argument("--n", type=int, default=1000)
    gn.add_argument("--seed", type=int, default=7)
    gn.add_argument("--valuation", default="2026-12-04")
    gn.add_argument("--out", required=True)
    gn.add_argument("--curve-out")
    gn.set_defaults(fn=cmd_gen)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
