**Submission Header:** Problem 1: High-Precision Bond Pricing Engine
**Candidate Name:** Venkata Krishnan G
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BCE1841
**GitHub Repository Link:** https://github.com/venkat24k/BOND-PRICING
**Target Commit Hash:** ef02e6c (last code commit, CI-verified; the only later commit fills in this header)

## 1. Problem Definition
Price bonds, and their risk measures, exactly, deterministically and at volume, given a term sheet, market data and a settlement date. Correctness depends on conventions: day count, calendars, stubs, end-of-month rules and ex-coupon dates. "Price elasticity" is read as yield elasticity, (dP/P)/(dy/y).

## 2. Solution Approach
1. The user supplies term sheets with a yield or clean-price quote each (JSONL).
2. Each term sheet is validated once. Bad rows are rejected with a reason and never abort the batch.
3. Schedules are built (cached, sharded across processes) and split at settlement.
4. The book is priced in vectorized NumPy: yield, prices, durations, convexity, DV01, elasticity, z-spread.
5. Twelve invariants are re-checked on the live output, and results and a report are written.

**Trade-offs:**
- Exact `Fraction` day counts: bit-exact accruals, about 2× slower schedule build, recovered by caching and sharding.
- A scalar reference pricer serves as the specification; the vectorized fast path must match it to 1e-10.

## 3. User Interface
CLI only: `run` (end-to-end), `price` (one bond's analytics, key-rate durations and cash flows as JSON), `gen`.

## 4. System Architecture & Technical Approach
- **Pricing formula:** dirty = Σ CF·(1+y/m)^(−τ), with τ₀ = L₀(1−A/E) and τₖ = τₖ₋₁ + Lₖ. L is a period's length in regular periods, so stubs need no special case.
- **ICMA notional periods:** rolled from the schedule's grid anchor.
- **Curve:** bootstrapped from deposit and par quotes, linear in log-DF.
- **Solver:** safeguarded Newton with bisection fallback. It always converges, with a mean of 5.3 iterations.
- **Batch layout:** flat CSR cash-flow arrays plus `np.add.reduceat`, a single deterministic pass.
- **Term sheets:** immutable pydantic models, which makes them hashable and lets schedules be cached.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants:**
- clean + accrued = dirty
- price → yield → price ≤ 1e-12
- price strictly decreasing and convex in yield
- analytic derivatives match finite differences
- yield equal to coupon gives par on a coupon date
- periods tile the bond's life
- coupon factors sum exactly to the whole-life year fraction
- key-rate durations sum to effective duration
- the curve reprices its own par quotes
- batch matches scalar
- sharded build is bitwise identical to serial (checked by SHA-256)

**Edge cases tested:**
- leap days and end-of-month rolls
- one-day stubs
- settlement on the issue date, on a coupon date, or one day before maturity
- a PRECEDING roll paid before settlement
- record dates
- 30/360 cases where accrued fraction A exceeds period length E
- yields from −20% to 500%
- overflow near the yield floor
- impossible or NaN prices
- seven malformed-record classes

Tests: 194, including hypothesis property tests over random term sheets.

## 6. Empirical Benchmarks
Machine: i7-1165G7 (4 cores, 8 threads), 16 GB, Windows 11, Python 3.12.16, NumPy 2.5.5. Book: seed 42, 100k bonds, 2.35M cash flows, 8 convention families.

| Metric | Result |
|---|---|
| End-to-end `run` | 51 s |
| Schedule build | 5,970 bonds/s (8 processes) |
| Price + derivatives | 1.5M bonds/s |
| Yield solve | 134k bonds/s, max 9 iterations |
| Full analytics incl. z-spread | 2.46 s |
| Scalar reference latency | p50 286 µs, p99 2.5 ms |

**Parity:**
- Batch vs scalar: yield 2e-15, price 2e-12.
- Excel PRICE 94.63436162 matched to 1e-9.

## 7. Trade-Off Analysis & Scalability Limits
- **Main trade-off:** Python schedule construction (auditable) over compiled speed. It takes 85% of wall time; the NumPy core is about 5%.
- **At 10× (1M bonds):** schedule build takes about 170 s, process-pool pickling caps parallel speedup at about 2×, and the arrays need about 400 MB.
- **Remediation:**
  1. Persist schedules by term-sheet hash; they don't depend on settlement.
  2. Port `schedule`/`daycount` to Rust with PyO3, keeping the Python version as the test oracle.
  3. Stream the book in chunks.
  4. Shard by issuer across nodes.

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5). I directed and reviewed every change.

- **ICMA drift:** the first version rolled notional periods from the clamped period end. For a bond paying on the 30th, rolling back from 29 Feb gives 29 Aug, not 30 Aug, which corrupts accrual. **Fix:** roll from the grid anchor. Regression test: `test_icma_anchor_prevents_clamped_drift`.
- **Overflow:** the solver floor of −0.9m overflowed for 30-year monthly bonds (0.1^−360). **Fix:** a floor that depends on the longest discount exponent τ.
- **Generator bug:** issue dates fell after the valuation date, producing 257 NaN quotes. The run report caught it.
- **Wrong test oracles:** the AI expected a 181-day period where the correct figure is 184, and called a clean price of −1 "impossible" when accrued interest makes the dirty price positive. The engine was right both times, so the expected values in tests need verifying too.
