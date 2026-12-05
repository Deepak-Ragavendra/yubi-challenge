# Submission — Problem 3: Adversarial Market-Making Agent

**Candidate Name:** Deepak Ragavendra Panbhukarasu
**Institution & Roll Identifier:** Vellore Institute of Technology-Chennai | 23BRS1434
**GitHub Repository Link:** https://github.com/Deepak-Ragavendra/yubi-challenge
**Target Commit Hash:** b8886ebcfda36e524af08cf4c7ac3aa0c2a9ff7c

## 1. Problem Definition

Build an automated market maker that earns spread while surviving informed
traders who see the latent fundamental, latency arbitrageurs and momentum
sweepers: positive risk-adjusted PnL across calm, stress and toxic regimes
with risk ceilings never breached, on unseen seeds.

## 2. Solution Approach

- Deterministic event simulator: per-command latency, three adversaries,
  regime-switching flow; every order gated on inventory, quote cap, rate
  limit and kill switch.
- Fair value from **public data only**: micro-price, order-flow imbalance,
  signed flow — never the fundamental.
- Reservation-price quoting: half-spread from volatility and VPIN, shifted by
  inventory skew.
- Ablations (`MM-NoToxicity`, `MM-NoSkew`, `MM-Static`) isolate each
  mechanism; held-out seeds validate.

**Trade-off:** no marketable orders — resting-only quoting keeps adverse cost
measurable and the ledger exactly conserved, but misses toxic flow.

## 3. User Interface Design

CLI: `make run | test | demo | leaderboard | serve`, emitting a
markdown report, JSON artifacts and a live leaderboard on `:8787`. No GUI:
the contract is one command, so the interface is the Makefile.

## 4. System Architecture & Technical Approach

A discrete-event simulator: one min-heap keyed `(ts, seq)` gives a
deterministic total order in O(log n), no threads; agents get an `EngineCtx`,
never the exchange or fundamental.

Matching is price-time priority with self-trade prevention. Integer ticks and
an integer ledger make money conservation **exact**; `Fraction` splits PnL
without float drift.

Fair value fuses size-weighted micro-price with OFI and signed-flow drift,
clamped to one spread of mid; σ is a capped EWMA of squared returns on a
250 ms grid, toxicity is VPIN over equal-volume buckets, and quoting follows
the Avellaneda–Stoikov / Guéant reservation form in integer ticks:

```
h = max(base + k·σ√T, fee)·(1 + k_tox·VPIN) + k_inv·base·|q|/q_max
r = fair − (q/q_max)·(skew_floor + k_skew·σ√T)
bid = ⌊r − h⌋ ,  ask = ⌈r + h⌉   # never crosses
```

## 5. Invariants, Concurrency & Edge Conditions

- **Money:** `Σ cash == 0` exactly; `executed_qty ≤ order_qty` per order id.
- **Inventory:** worst-case `|q| ≤ 40` — the gate counts *pending* orders at
  full quantity; sizing is headroom-capped, proved by enumerating every
  reachable `(inventory, exposure)` state.
- **Kill switch:** arms at most once, permanently, on start-equity drawdown
  ≥ 3000 ticks.
- **Determinism:** identical seed ⇒ byte-identical episode.
- **Concurrency:** single-threaded loop, no locks; latency races are
  timestamped delays.
- **Edge cases:** empty/one-sided/crossed books, zero duration, zero/extreme
  latency, no opponents, zero background traders, degenerate collars,
  fractional average cost, resubmission attacks, arrival-timestamp races,
  rate-limit floods.

## 6. Empirical Benchmarks & Performance Metrics

**Environment:** CPython 3.12.3, Linux x86-64, stdlib; `pytest==7.4.4`.
80 episodes = 4 variants × 4 scenarios × 5 seeds (48 in-sample / 32
held-out), 60 s each.

| variant | PnL | Sharpe | adv | kill% |
|---|---|---|---|---|
| **MM-Full** | **146.55** | **9.64** | 0.924 | 0 |
| MM-NoSkew | 144.94 | 9.09 | 0.778 | 0 |
| MM-NoToxicity | 137.30 | 9.49 | 0.803 | 0 |
| MM-Static | 106.80 | 8.13 | 0.281 | 0 |

All invariants pass across 80 episodes; zero kill switches. p99 decision
latency **< 100 µs** vs a 25 ms timer; `make run` takes **32-36 s**
(budget 180 s), 158 tests in ≈40 s; held-out seeds keep the ordering.

## 7. Trade-Off Analysis & Scalability Limits

- **Stdlib over NumPy:** removes wheel/build risk in grading containers;
  100 µs decisions are 250× under the timer, so vectorisation buys nothing.
  Cost: hand-written EWMA/heap code.
- **Single thread over async:** reproducibility is graded and beats
  throughput. At 10× the heap dominates (O(n log n)); fix: bucket events
  into per-millisecond deques and shard by time window.
- **Exact `Fraction` PnL** costs CPU versus float but stays in fill
  accounting, making the money invariant tolerance-free.
- **60 s horizon** limits Sharpe confidence; multi-day runs need
  regime-restart seeding.

## 8. AI Assistance Audit Log

**Engines used:** OpenCode with MiMo-V2.6-Flash for scaffolding,
implementation, tests and debugging; no model produced reported numbers.

**Bug 1 (invariant-breaking):** `EngineCtx.order_state` returned `"unknown"`
when `arrival_ts == now` for an order not yet dequeued. `_prune_and_expose`
treats anything but `pending`/`resting` as dead, so an in-flight order dropped
out of risk accounting for one tick and the gate approved an order that
pushed inventory past the cap. Symptom: `|42| > 40`, 221 occurrences,
correlated with the latency sampler hitting the current millisecond.
**Diagnosis:** logged `(oid, arrival, now, returned)` per call; violations
matched `arrival == now` — the state machine conflated *not yet processed*
with *rejected*. **Fix:** return `"pending"` whenever `arrival_ts <= now` and
no venue status exists. Regression: `test_edge_cases.py::TestOrderStateRace`.

**Bug 2:** `build_config(..., duration_ms=0)` used `duration_ms or default`,
swallowing a legitimate zero; fixed with an `is None` check
(`test_zero_duration_episode`).
