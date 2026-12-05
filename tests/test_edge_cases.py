"""Edge cases: empty books, latency races, degenerate configs.

Includes the regression test for the exposure race where an order reading
``unknown`` at its exact arrival timestamp was dropped from risk accounting
while it could still fill.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from yubi_mm.bench.runner import build_config, make_agent, make_opponents
from yubi_mm.bench.scenarios import SCENARIOS
from yubi_mm.core.types import BookTop, Side
from yubi_mm.engine.simulator import Simulator


def _top(ts: int, bid=10_000, ask=10_006, bid_sz=5, ask_sz=5) -> BookTop:
    total = bid_sz + ask_sz
    return BookTop(
        ts_ms=ts,
        bid=bid,
        ask=ask,
        bid_sz=bid_sz,
        ask_sz=ask_sz,
        mid=(bid + ask) / 2.0,
        micro=(bid * ask_sz + ask * bid_sz) / total,
    )


class _StubCtx:
    """EngineCtx stand-in with a controllable reference top.

    Implements exactly the surface ``MarketMakerAgent`` consumes, so the
    withdrawal logic can be driven deterministically without a full episode.
    """

    def __init__(self, top: BookTop | None, ref: BookTop | None) -> None:
        self.top_value = top
        self.ref = ref
        self.submitted: list[tuple[str, Side, int, int]] = []
        self.cancelled: list[str] = []
        self._states: dict[str, str] = {}
        self._qty: dict[str, int] = {}
        self._n = 0

    # --- time / top
    def now(self) -> int:
        return 0

    def top(self) -> BookTop | None:
        return self.top_value

    def ref_top(self, owner: str) -> BookTop | None:
        return self.ref

    def last_price(self) -> int:
        return 10_003

    # --- commands
    def submit_new(self, owner, side, price, qty, ts_ms, tag="") -> str:
        self._n += 1
        oid = f"stub-{self._n}"
        self.submitted.append((oid, side, price, qty))
        self._states[oid] = "pending"
        self._qty[oid] = qty
        return oid

    def cancel(self, owner, order_id, ts_ms, tag="") -> None:
        self.cancelled.append(order_id)
        self._states[order_id] = "cancelled"

    def cancel_all(self, owner, ts_ms) -> int:
        n = 0
        for oid in list(self._states):
            if self._states[oid] in ("pending", "resting"):
                self.cancel(oid, oid, ts_ms)
                n += 1
        return n

    # --- state
    def open_orders(self, owner) -> list:
        return []

    def order_state(self, order_id: str, now_ms: int) -> str:
        return self._states.get(order_id, "unknown")

    def remaining(self, order_id: str) -> int:
        return self._qty.get(order_id, 0)

    def position(self, owner: str) -> int:
        return 0

    def cash(self, owner: str) -> int:
        return 0

    def equity(self, owner: str) -> int:
        return 10_000


def _sim(scenario="calm", seed=7, duration_ms=5_000, variant="MM-Full"):
    cfg = build_config(SCENARIOS[scenario], seed, duration_ms)
    mm = make_agent(variant, seed)
    return Simulator(cfg, mm, make_opponents(seed, cfg))


class TestOrderStateRace:
    """Regression: order arriving *at* now must read pending, not unknown."""

    def test_order_at_exact_arrival_reads_pending(self):
        sim = _sim(duration_ms=1_000)
        oid = sim.schedule_new("mm0", Side.BUY, 10_000, 5, ts_ms=100)
        arrive = sim._arrivals[oid]
        # command not yet processed: it is in flight, not "unknown"
        assert sim.order_state(oid, arrive) == "pending"
        assert sim.order_state(oid, arrive - 1) == "pending"

    def test_order_reads_resting_after_processing(self):
        sim = _sim(duration_ms=1_000)
        oid = sim.schedule_new("mm0", Side.BUY, 10_000, 5, ts_ms=100)
        arrive = sim._arrivals[oid]
        sim.now_ms = arrive
        sim._handle_cmd(_new_cmd("mm0", oid, arrive, qty=5), arrive)
        assert sim.order_state(oid, arrive) == "resting"

    def test_exposure_never_drops_in_flight_order(self):
        """The exact bug: an order must count toward exposure while pending."""
        sim = _sim(duration_ms=1_000)
        mm = sim.mm
        mm.on_start(sim.ctx, 0)
        oid = sim.schedule_new("mm0", Side.BUY, 10_000, 7, ts_ms=100)
        arrive = sim._arrivals[oid]
        mm._outstanding[oid] = (Side.BUY, 7, 100)

        # at the arrival instant - the previously-broken timestamp
        buy, sell = mm._prune_and_expose(arrive)
        assert buy == 7, "in-flight order dropped from exposure at arrival"
        assert sell == 0

        # still counted before arrival
        buy, _ = mm._prune_and_expose(arrive - 5)
        assert buy == 7

        # after it rests, exposure follows remaining qty
        sim.now_ms = arrive
        sim._handle_cmd(_new_cmd("mm0", oid, arrive), arrive)
        buy, _ = mm._prune_and_expose(arrive)
        assert buy == 7

    def test_unknown_only_for_truly_unscheduled_ids(self):
        sim = _sim(duration_ms=1_000)
        assert sim.order_state("never-scheduled", 0) == "unknown"


def _new_cmd(owner, order_id, ts, qty=7):
    from yubi_mm.core.types import NewOrder

    return NewOrder(
        owner=owner,
        order_id=order_id,
        side=Side.BUY,
        price=10_000,
        qty=qty,
        submit_ts_ms=ts,
        arrive_ts_ms=ts,
    )


class TestDegenerateEpisodes:
    def test_zero_duration_episode(self):
        cfg = build_config(SCENARIOS["calm"], 7, duration_ms=0)
        mm = make_agent("MM-Full", 7)
        sim = Simulator(cfg, mm, make_opponents(7, cfg))
        result = sim.run()
        assert result.total_cash == 0
        assert result.mm_end_position == 0
        assert all(result.invariants.values())

    def test_tiny_duration_no_crash(self):
        cfg = build_config(SCENARIOS["mixed"], 13, duration_ms=50)
        mm = make_agent("MM-Full", 13)
        sim = Simulator(cfg, mm, make_opponents(13, cfg))
        result = sim.run()
        assert result.total_cash == 0

    def test_empty_opponents_list(self):
        cfg = build_config(SCENARIOS["calm"], 7, duration_ms=2_000)
        mm = make_agent("MM-Full", 7)
        sim = Simulator(cfg, mm, [])
        result = sim.run()
        # alone in the market: the agent must not invent a reference price
        assert result.total_cash == 0
        assert all(result.invariants.values())

    def test_aggressive_latency_extremes(self):
        """Zero latency and huge latency both keep invariants."""
        for latency in (0, 50):
            cfg = replace(
                build_config(SCENARIOS["calm"], 7, duration_ms=3_000),
                mm_latency_ms=latency,
                mm_latency_jitter_ms=0,
                adv_latency_ms=latency,
                adv_latency_jitter_ms=0,
            )
            mm = make_agent("MM-Full", 7)
            sim = Simulator(cfg, mm, make_opponents(7, cfg))
            result = sim.run()
            assert all(result.invariants.values()), (
                latency, result.violations
            )

    def test_kill_threshold_zero_trips_immediately(self):
        cfg = build_config(SCENARIOS["calm"], 7, duration_ms=1_000)
        mm = make_agent("MM-Full", 7)
        mm.limits = replace(mm.limits, max_loss_ticks=0)
        from yubi_mm.mm.risk import RiskManager

        mm.risk = RiskManager(mm.limits)
        sim = Simulator(cfg, mm, make_opponents(7, cfg))
        result = sim.run()
        # baseline mark then any tick down at all arms the switch
        assert result.kill_switch or result.mm_pnl_ticks >= 0


class TestAgentGuards:
    def test_empty_market_never_quotes_blind(self):
        """Alone on an empty venue: place nothing, invent no reference."""
        cfg = replace(
            build_config(SCENARIOS["calm"], 7, duration_ms=3_000),
            n_background=0,  # no resting liquidity at all
        )
        mm = make_agent("MM-Full", 7)
        sim = Simulator(cfg, mm, [])
        result = sim.run()
        assert result.stats.get("quotes_placed", 0) == 0
        assert result.n_fills == 0
        assert result.total_cash == 0
        assert all(result.invariants.values())

    def test_solo_liquidity_withdraws_after_standdown(self):
        """Our quotes must not become the market's only price reference.

        With a public top present the agent quotes normally; once only our
        own liquidity is two-sided it may keep quoting for
        ``solo_standdown_ms`` (using the last *external* estimate), then it
        must withdraw so the venue always has a genuine reference.
        """
        from yubi_mm.mm.strategy import QuotingParams

        ts_top = _top(0)
        ctx = _StubCtx(top=ts_top, ref=ts_top)
        mm = make_agent("MM-Full", 7)
        mm.on_start(ctx, 0)

        mm._decide(0)
        assert len(mm._quotes) == 2  # public reference: quote two-sided

        # the rest of the market pulls its quotes: only ours remain
        ctx.ref = None
        mm._decide(500)
        assert len(mm._quotes) == 2  # still within the grace period

        mm._decide(500 + QuotingParams().solo_standdown_ms)
        assert mm._quotes == {}  # withdrawn
        assert mm.stats["no_reference_standdowns"] >= 1
        assert len(ctx.cancelled) >= 2

    def test_self_cross_is_clamped(self):
        from yubi_mm.mm.strategy import QuotingParams, compute_quotes
        from yubi_mm.mm.fair_value import FairEstimate

        est = FairEstimate(
            ts_ms=0, fair=10_000.0, mid=10_000.0, micro=10_000.0,
            spread=6.0, sigma=0.0, imbalance=0.0, flow=0.0, ofi=0.0,
        )
        q = compute_quotes(est, 0.0, 0, 0, 0, 40, QuotingParams())
        assert q.bid < q.ask  # never self-crossing at the source

    def test_requote_threshold_respected(self):
        from yubi_mm.mm.strategy import QuotingParams

        assert QuotingParams().requote_threshold_ticks >= 1.0
        assert QuotingParams().max_quote_age_ms > 0

    def test_rate_limit_guards_flood(self):
        sim = _sim(duration_ms=3_000)
        mm = sim.mm
        mm.on_start(sim.ctx, 0)
        # hammer the risk manager: after the budget it must refuse
        from yubi_mm.core.types import RejectReason

        for i in range(mm.limits.max_orders_per_sec):
            mm.risk.note_submit(0)
        ok, reason = mm.risk.check_new(0, Side.BUY, 1, 0, 0, 0, 0)
        assert not ok and reason == RejectReason.RATE_LIMITED
