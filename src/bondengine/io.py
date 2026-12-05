"""File I/O: JSON-lines books, curve-quote CSV, result CSV."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from .curve import CurveQuote
from .termsheet import Bond


@dataclass
class LoadedBook:
    bonds: list[Bond]
    settlements: list[date]
    ytm: np.ndarray
    clean_price: np.ndarray
    rejected: list[tuple[int, str]] = field(default_factory=list)  # (line number, reason)


def load_book(path: Path) -> LoadedBook:
    """Each line: {"bond": {...term sheet...}, "settlement": "YYYY-MM-DD", "ytm": x | "clean_price": x}.

    Invalid lines are rejected with a reason instead of aborting the whole book.
    """
    bonds, sets, ys, ps, rejected = [], [], [], [], []
    with path.open(encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                bond = Bond.model_validate(rec["bond"])
                s = date.fromisoformat(rec["settlement"])
                has_y, has_p = "ytm" in rec, "clean_price" in rec
                if has_y == has_p:
                    raise ValueError("exactly one of ytm / clean_price required")
                y = float(rec["ytm"]) if has_y else math.nan
                p = float(rec["clean_price"]) if has_p else math.nan
                if not math.isfinite(y if has_y else p):
                    raise ValueError("quote must be finite")
            except (ValueError, KeyError, TypeError, ValidationError) as exc:
                rejected.append((ln, str(exc).splitlines()[0][:200]))
                continue
            bonds.append(bond)
            sets.append(s)
            ys.append(y)
            ps.append(p)
    return LoadedBook(bonds, sets, np.asarray(ys, dtype=np.float64), np.asarray(ps, dtype=np.float64), rejected)


def load_curve_quotes(path: Path) -> list[CurveQuote]:
    with path.open(encoding="utf-8") as fh:
        return [CurveQuote(float(r["tenor_years"]), float(r["rate"]), r["kind"].strip()) for r in csv.DictReader(fh)]


RESULT_COLUMNS = [
    "bond_id",
    "settlement",
    "ytm",
    "clean_price",
    "dirty_price",
    "accrued",
    "macaulay_duration",
    "modified_duration",
    "convexity",
    "dv01",
    "yield_elasticity",
    "z_spread",
    "curve_dirty_price",
    "solver_iterations",
    "status",
]


def _fmt(x: float) -> str:
    # Fixed 10 dp; Python's formatting is correctly rounded (half-even on the binary value), so output is deterministic.
    return "" if not math.isfinite(x) else f"{x:.10f}"


def write_results(path: Path, ids: list[str], settlements: list[date], res: dict[str, np.ndarray], errors: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(RESULT_COLUMNS)
        for k, bid in enumerate(ids):
            row = [bid, settlements[k].isoformat()]
            for c in RESULT_COLUMNS[2:-2]:
                row.append(_fmt(float(res[c][k])) if c in res else "")
            row.append(str(int(res["solver_iterations"][k])))
            row.append("OK" if res["converged"][k] else "NO_SOLUTION")
            w.writerow(row)
        for bid, why in errors.items():
            w.writerow([bid] + [""] * (len(RESULT_COLUMNS) - 2) + [f"REJECTED: {why}"])
