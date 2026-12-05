# bondengine: a deterministic, high-throughput bond pricing engine

[![ci](https://github.com/venkat24k/BOND-PRICING/actions/workflows/ci.yml/badge.svg)](https://github.com/venkat24k/BOND-PRICING/actions/workflows/ci.yml)

Yubi Engineering Campus Challenge, **Problem 1: High-Precision Bond Pricing Engine**.
Candidate: Venkata Krishnan G (23BCE1841)

The engine takes three inputs: term sheets, market data (a yield curve or quotes), and a settlement date. It returns:

- clean price, dirty price and accrued interest
- yield to maturity
- Macaulay and modified duration, convexity and DV01
- yield elasticity (the "price elasticity" asked for in the brief)
- z-spread, curve fair value and key-rate durations
- the full cash-flow schedule

On a 4-core laptop it prices **100,000 bonds end to end in about 50 s**. All of the analytics, including yield and z-spread solves, take **2.5 s**. Output is **bit-for-bit reproducible**.

---

## One-command run

```bash
uv run --locked bondengine run          # any OS with uv installed  (or: make run)
docker build -t yubi-bondengine . && docker run --rm yubi-bondengine   # container (or: make docker)
```

The run does six things:
1. Generates a fresh synthetic book of 100k bonds with seed 42. It mixes 8 convention families, stubs, step-ups, amortizers, zero-coupon bonds and holiday calendars. One record in every 1000 is deliberately corrupted to test rejection.
2. Validates every term sheet.
3. Builds schedules in parallel.
4. Prices the whole book in vectorized NumPy.
5. Checks 12 invariants on the live results.
6. Prints benchmarks.

It writes `output/results.csv` and `output/report.json`, and the exit code is non-zero if any invariant fails.

```bash
uv run --locked pytest                                   # 194 tests (make test)
uv run bondengine run --n 300000 --seed 2026             # different out-of-sample book / stress size
uv run bondengine run --book data/sample/book_small.jsonl
uv run bondengine price --bond data/sample/gsec_7.18_2033.json --settlement 2026-12-04 \
       --clean 101.25 --curve data/market/curve_quotes.csv --krd   # one bond, full analytics + cash flows
```

Requirements: [uv](https://docs.astral.sh/uv/) 0.13. It installs the pinned Python 3.12 and the locked dependencies itself. Runtime dependencies are only `numpy==2.5.5` and `pydantic==2.14.4`, with test dependencies `pytest` and `hypothesis`. Every transitive package is hash-pinned in `uv.lock`.

---

## Architecture and execution flow

```
 term sheet JSONL ─► termsheet.Bond (pydantic, frozen, validated once at the boundary)
                         │  invalid rows → rejected with reason, never abort the batch
                         ▼
 schedule.build_cashflows   (cached per term sheet; sharded across processes)
   holidays  → business-day calendars + roll conventions
   dates     → month arithmetic, anchored (no day drift)
   daycount  → exact rational year fractions (fractions.Fraction)
                         ▼
 settlement.settle   remaining flows, discount exponents τ (in periods), accrued, ex-coupon
                         ▼
     ┌───────────────────┴───────────────────┐
 pricer.py (scalar REFERENCE)          batch.py (vectorised FAST PATH)
 plain floats + math.fsum              flat CSR arrays + np.add.reduceat
 safeguarded Newton (solver.py)        same algorithm, masked over all bonds
     └──────── must agree to ≤1e-10 ─────────┘
                         ▼
 curve.py  bootstrap (deposit/zero/par) → log-linear DF → z-spread, KRDs
```

| Module | Responsibility |
|---|---|
| `daycount.py` | ACT/365F, ACT/360, ACT/ACT ISDA, ACT/ACT ICMA (with stub handling via notional periods), 30/360 US (SIA), 30/360 Bond, 30E/360, 30E/360 ISDA |
| `holidays.py` | Rule-based calendars: `WEEKENDS`, `NONE`, `US`, and `IN` (fixed national holidays; lunar holidays are loaded from a file). Roll conventions: Following, Modified Following, Preceding, Modified Preceding, Unadjusted |
| `schedule.py` | Backward or forward generation, short or long first and last stubs, explicit first and penultimate coupon dates, end-of-month rule, amortization, step-up coupons, zero-coupon bonds |
| `settlement.py` | Splits the schedule at settlement: accrued interest, ex-coupon (record date), and discount exponents |
| `solver.py` | Safeguarded Newton: a Newton step when it stays inside the bracket, otherwise bisection. Convergence is guaranteed and the status is always reported |
| `curve.py` | Bootstrapping, interpolation linear in log-DF, flat-forward extrapolation, parallel and key-rate bumps |
| `pricer.py` / `batch.py` | Reference and vectorized analytics |
| `datagen.py` / `io.py` / `cli.py` | Synthetic out-of-sample books, JSONL/CSV I/O, the one-command pipeline |

### Pricing convention (ICMA street convention, also used by Excel PRICE/YIELD)

```
dirty(y) = Σ CF_k · (1 + y/m)^(-τ_k)      τ_0 = L_0·(1 − A/E),  τ_k = τ_{k−1} + L_k
```

- `A/E` is the fraction of the current coupon period that has accrued, under the bond's day count.
- `L` is a period's length in regular coupon periods: 1 for a regular period, and less or more than 1 for a stub.
- `m` is the coupon frequency.
- Zero-coupon bonds use annual compounding over the day-count year fraction to maturity.

The risk measures follow from that formula:

- **Modified duration** = −P′/P
- **Macaulay duration** = Σ(τ/m)·PV / P
- **Convexity** = P″/P
- **DV01** = −P′ × 1bp

**"Price elasticity of demand"** is interpreted for a bond as the elasticity of price with respect to yield: `(dP/P)/(dy/y) = −ModDur × y`.

**Market data:** a curve is bootstrapped from deposit and par-yield quotes. The **z-spread** is the constant, continuously compounded spread that reprices the dirty price. **Key-rate durations** come from bumping one pillar zero rate at a time, which spreads into a triangular "tent" shape because the curve interpolates log discount factors linearly.

### Convention profiles (`conventions.py`, used by the generator)

`IN_GSEC` (30/360, semi-annual, IN calendar) · `IN_CORP` (ACT/ACT, annual, 15-day record date) · `IN_ZERO` · `US_TSY` (ACT/ACT ICMA) · `US_CORP` (30/360 US) · `EUROBOND` (30E/360, annual) · `QTR_NOTE` (ACT/360, Modified Following) · `MONTHLY_ABS` (30E/360 ISDA)

---

## Invariants and where they are proven

| Invariant | Test |
|---|---|
| Excel parity: PRICE, YIELD, DURATION, MDURATION, ACCRINT | `tests/reference/test_excel_parity.py` |
| ISDA/ICMA day-count reference values, including short and long stubs, and February/EOM handling in the 30/360 family | `tests/unit/test_daycount.py` |
| clean + accrued = dirty; price → yield → price round trip ≤ 1e-12 | `tests/invariants`, `tests/property` |
| Price strictly decreasing and convex in yield; analytic P′ and P″ match finite differences | `tests/invariants` |
| A bond whose yield equals its coupon prices at par on a coupon date | `tests/reference` |
| Schedule periods tile the bond's life exactly; coupon factors add up to the whole-life year fraction (exact rationals) | `tests/property` (hypothesis, 300 random bonds per property) |
| Batch result = scalar reference; parallel build is bitwise identical to serial | `tests/invariants`, `tests/property`, live in `run` |
| Key-rate durations sum to effective duration; the z-spread round trip holds; the bootstrap reprices its own par quotes ≤ 1e-12 | `tests/invariants`, `tests/unit/test_curve.py` |
| Bad input never crashes a batch: malformed term sheets, impossible prices, settlement outside the bond's life, overflow near the yield floor | `tests/edge`, e2e |

## Input format

Each line of a book file looks like this. Only `bond_id`, the dates, `coupon_rate`, `frequency` and `day_count` are required:

```json
{"bond": {"bond_id": "X1", "issue_date": "2024-03-10", "maturity_date": "2034-03-10",
          "coupon_rate": 0.0725, "frequency": 2, "day_count": "ACT/ACT ICMA", "calendar": "IN",
          "business_day_convention": "FOLLOWING", "stub": "SHORT_FIRST", "first_coupon_date": null,
          "coupon_steps": [{"effective_from": "2029-03-10", "rate": 0.08}],
          "amortization": [{"on": "2031-03-10", "fraction": 0.25}], "ex_coupon_days": 0},
 "settlement": "2026-12-04", "clean_price": 99.85}
```

Every quote carries either `"ytm"` or `"clean_price"`. All amounts are expressed per 100 of original face value.

## Known limits

- Bonds with embedded options (callable, putable) and floating-rate notes are out of scope.
- The `IN` calendar covers only fixed-date holidays. Exchange lunar holidays must be loaded with `register_calendar`.
- For a single-period bond, Excel switches to simple-interest pricing in the final period. This engine compounds throughout, following ICMA, so its results differ from Excel there by design.
- The Docker image is built and run on every push by GitHub Actions (`.github/workflows/ci.yml`). The author's own machine has no Docker.
