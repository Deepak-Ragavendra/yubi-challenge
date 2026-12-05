# Adversarial Market-Making Agent

**Yubi Engineering Campus Challenge — Problem 3**

An automated market maker that quotes a two-sided market while staying
resilient to adverse selection, toxic order flow and hostile counterparties.
Pure Python 3.12 standard library at runtime — **zero third-party
dependencies** — driven by a deterministic discrete-event simulator.

---

## One-command execution

```bash
make run
```

That single command runs the entire evaluation end-to-end: 4 participant
variants × 4 scenarios × 5 seeds = **80 episodes**, verifies every system
invariant, writes `benchmarks/results.json` and `benchmarks/report.md`, and
prints the leaderboard. Measured wall time **≈ 36 s** against the 180 s budget.

Alternative entry points:

```bash
make test        # 158 unit / edge-case / invariant tests (≈ 40 s)
make demo        # verbose single-episode trace (scenario=toxic, seed=7)
make leaderboard # round-robin board over all variants
make serve       # live board at http://localhost:8787
docker build -t yubi-mm-challenge:1.0 . && docker run --rm yubi-mm-challenge:1.0
```

Requirements: CPython 3.12 and `make`. `pytest==7.4.4` is pinned in
`requirements.txt` for `make test` only; the runtime path imports nothing
outside the standard library, so container initialisation cannot fail on
third-party resolution.

---

## Architectural execution flow

```
make run
  └─ yubi_mm.cli run
       ├─ [1/4] benchmark matrix      bench/runner.run_matrix
       │        for each variant × scenario × seed:
       │          build_config → Simulator → run()
       │            ├─ event loop: min-heap ordered by (ts, seq)
       │            │    FLOW | CMD | TIMER | BG_CANCEL | MARK | REGIME
       │            ├─ EngineCtx  ← the only surface agents may touch
       │            ├─ RiskManager.mark() on every equity tick
       │            └─ invariant checks at finalize
       ├─ [2/4] metrics               metrics/stats.compute_metrics
       ├─ [3/4] invariant verification (all 80 episodes)
       └─ [4/4] leaderboard           bench/leaderboard.score / format_board
            → benchmarks/results.json, benchmarks/report.md
```

### Per-episode event loop

1. **World advances.** `flow/regime.py` steps the latent fundamental and
   emits regime flips on the scenario schedule; `flow/background.py` emits
   noise resters/takers anchored to the *fundamental* (never to the touch);
   `flow/adversaries.py` runs an informed trader, a latency arb and a sweeper.
2. **Latency is real.** Every command is stamped with a sampled
   arrival time (`core/latency.py`) and sits in the heap until then, so quote
   staleness — and therefore adverse selection — is modelled, not assumed.
3. **Agent decides.** On book change / trade / timer, `mm/agent.py`:
   updates the public fair-value and VPIN estimators → applies the toxicity
   gate → computes a reservation price with inventory skew → clamps against
   its own live opposite quote → applies lifecycle (TTL / requote threshold)
   → passes the risk gate (worst-case inventory, open-quote cap, rate limit,
   kill switch) → submits through `EngineCtx`.
4. **Venue matches.** `core/exchange.py` validates, matches on price-time
   priority with self-trade prevention, and posts to an integer cash ledger.
5. **Invariants verified** at episode finalisation.

### Repository layout

```
yubi-challenge/
├── README.md               ← this file
├── SUBMISSION.md           ← technical report (≤ 800 words)
├── Dockerfile              ← pinned python:3.12.3-slim
├── Makefile                ← one-command entry points
├── pyproject.toml          ← pinned build + pytest config
├── requirements.txt        ← pytest==7.4.4 (dev only)
├── src/yubi_mm/
│   ├── core/               types, limit order book, exchange, latency
│   ├── engine/             accounting, context, deterministic simulator
│   ├── mm/                 fair value, toxicity, strategy, risk, agent
│   ├── flow/               regime, background liquidity, adversaries
│   ├── agents/             base agent interface
│   ├── metrics/            PnL, Sharpe, drawdown, adverse cost, uptime
│   ├── bench/              scenarios, runner, leaderboard
│   └── cli.py              run / bench / leaderboard / demo
├── tests/                  158 tests: unit, edge-case, invariant, determinism
└── benchmarks/             generated results.json + report.md
```

---

## Design highlights

**Integer ticks, exact money.** Prices are integer ticks and the cash ledger
is an integer, so *money conservation* (`Σ cash == 0`) and *no double-fill*
(`executed ≤ submitted`) hold **exactly**, not within a tolerance.
Realised/unrealised PnL is split with `fractions.Fraction` so
`realised + unrealised == total` with zero float drift.

**Never quote off your own orders.** Fair value is computed from
`LimitOrderBook.top_excluding(owner)` — the public book with our own orders
removed. If nobody else quotes two-sided, the agent stands down instead of
letting its own liquidity become the market's only reference.

**Background liquidity anchors to the fundamental**, never to the current
touch, and *skips* rather than chases when the anchored price would cross.
A wandering quote can therefore never drag the whole market away from value.

**Worst-case inventory bound.** `RiskManager.check_new` validates against
`inventory + exposure + qty`, counting *pending* orders at full size. Sizing
is headroom-aware and asymmetric: the liquidating side keeps full size, the
adding side shrinks with `|inventory|`. The cap is proved by enumeration over
every reachable `(inventory, exposure)` state in `tests/test_strategy.py`.

**IOC for all aggressive flow.** Background takers and adversaries cancel
immediately, so no stale remainder can sit at a price chosen against an old
touch and poison the book.

**Deterministic by construction.** A single min-heap ordered by `(ts, seq)`
plus per-actor `random.Random(f"{seed}:...")` streams means identical seeds
produce byte-identical results (verified in `tests/test_determinism.py`).

---

## Results

Full matrix: 4 variants × 4 scenarios × seeds `{7, 13, 21, 101, 202}`
(48 in-sample / 32 out-of-sample), 60 s episodes.

```
#  participant           mean PnL   Sharpe  adv.cost   maxDD  uptime  kill%   p99 us
------------------------------------------------------------------------------------
1  MM-Full               146.5470    9.643     0.924   333.6   65.2%     0%    <100
2  MM-NoSkew             144.9375    9.092     0.778   375.9   63.7%     0%    <100
3  MM-NoToxicity         137.3015    9.486     0.803   324.2   63.7%     0%    <100
4  MM-Static             106.8035    8.127     0.281   326.1   62.0%     0%    <100
```

`MM-Full` is the submitted system; the other three are **ablations** run on
the *same* venue, flow and adversary seeds, so the deltas are attributable to
the quoting logic alone:

| variant | removed | mean PnL | Δ vs Full |
|---|---|---|---|
| `MM-NoToxicity` | VPIN widening + toxicity pull | 137.30 | **−9.25** |
| `MM-NoSkew` | inventory skew + spread penalty | 144.94 | **−1.61** |
| `MM-Static` | all adaptive logic (fixed spread, static fair) | 106.80 | **−39.74** |

Held-out seeds (101, 202) were never tuned against and show the same ordering.
Per-scenario, `MM-Full` PnL ranges from ≈66 (calm) to ≈184 (toxic) — the
toxicity filter earns most exactly where the flow is worst, while adverse cost
stays ≈0.9 ticks/fill.

**Invariants: ALL PASSED across all 80 episodes** — zero-sum ledger, inventory
cap `|q| ≤ 40`, no double-fill, kill switch armed at most once. Kill switches
fired **0** times. p99 decision latency **< 100 µs** (wall-clock, so it
tracks machine load; observed 44-96 µs across runs).

---

## System invariants

| invariant | enforcement | test |
|---|---|---|
| Money conservation — every credit has an exact offsetting debit | integer ledger | `test_exchange.py`, `test_invariants.py` |
| No double-fill — `executed_qty ≤ order_qty` for every order id | exchange bookkeeping | `test_exchange.py`, `test_invariants.py` |
| Inventory cap — worst-case `|q| ≤ 40` even if all live orders fill | risk gate + headroom sizing | `test_strategy.py` (enumerated), `test_risk.py` |
| Kill switch arms at most once, permanently | `RiskManager.mark` | `test_risk.py`, `test_invariants.py` |
| Price-time priority + self-trade prevention | `LimitOrderBook.execute` | `test_book.py` |
| Exact PnL split — `realised + unrealised == total` | `Fraction` accounting | `test_accounting.py` |
| Determinism — identical seed ⇒ identical episode | seeded RNG streams, `(ts, seq)` heap | `test_determinism.py` |
| Never quote blind — no reference ⇒ no quotes | `top_excluding` + stand-down | `test_edge_cases.py` |

Edge cases covered: empty/one-sided/crossed books, `duration_ms=0`, zero and
extreme latency, empty opponent list, zero background traders, single-tick and
degenerate collars, fractional average cost, rapid resubmission attacks,
order-arriving-exactly-at-arrival-timestamp races, and rate-limit floods.

---

## License

Submitted as an entry to the Yubi Engineering Campus Challenge. See
`SUBMISSION.md` for the full technical write-up.
