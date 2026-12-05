"""Deterministic event-driven simulator.

Event loop
----------
A single min-heap ordered by ``(ts, seq)`` - time first, insertion order as a
deterministic tie-break.  Every actor (market maker, adversaries, background
flow, the venue) advances only through heap events, so a given seed replays
**bit-identically**: there is no wall-clock, no dict-ordering and no set
iteration anywhere in the decision path.

Events
------
``FLOW``      background order flow (+ latent fundamental step)
``CMD``       an order/cancel arriving at the venue after network latency
``TIMER``     an agent wake-up (quoting cadence)
``BG_CANCEL`` TTL expiry of a background resting order
``MARK``      periodic mark-to-market (equity, toxicity, fair-value history)
``REGIME``    scheduled regime switch
"""
from __future__ import annotations

import heapq
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from ..agents.base import Agent
from ..core.exchange import Exchange
from ..core.types import CancelOrder, Fill, NewOrder, Side
from ..flow.background import BackgroundFlow, act as background_act
from ..flow.regime import REGIMES, MarketWorld
from ..mm.agent import MarketMakerAgent
from .accounting import Portfolio
from .context import EngineCtx

KIND_FLOW = 0
KIND_CMD = 1
KIND_TIMER = 2
KIND_BG_CANCEL = 3
KIND_MARK = 4
KIND_REGIME = 5


class InvariantViolation(RuntimeError):
    """Raised when a hard system invariant would have been violated."""


@dataclass(frozen=True, slots=True)
class SimConfig:
    name: str = "calm"
    seed: int = 7
    duration_ms: int = 60_000
    start_price_ticks: int = 10_000
    tick_size: float = 0.01
    fee_ticks: int = 1
    collar_low: int = 1
    collar_high: int = 10_000_000
    schedule: tuple[tuple[int, str], ...] = ((0, "calm"),)
    n_background: int = 16
    background_max_qty: int = 8
    mm_latency_ms: int = 2
    mm_latency_jitter_ms: int = 3
    adv_latency_ms: int = 1
    adv_latency_jitter_ms: int = 2
    mark_interval_ms: int = 100
    assert_invariants: bool = True


@dataclass(slots=True)
class EpisodeResult:
    name: str
    seed: int
    duration_ms: int
    n_events: int
    n_fills: int
    regime_log: list[tuple[int, str]]
    mm_owner: str
    mm_pnl_ticks: int
    mm_realised: float
    mm_unrealised: float
    mm_end_position: int
    mm_max_abs_position: int
    mm_fills: int
    mm_buy_qty: int
    mm_sell_qty: int
    kill_switch: bool
    kill_ts: int | None
    stats: dict[str, int]
    risk_rejects: dict[str, int]
    decision_ns: list[int]
    fill_marks: list[tuple[int, int, int, int, float]]
    equity_curve: list[tuple[int, int]]
    toxicity_samples: list[float]
    fair_history: list[tuple[int, float]]
    quote_marks: list[int]
    rejects: dict[str, int]
    invariants: dict[str, bool]
    adversaries: dict[str, dict[str, Any]]
    total_cash: int
    two_sided_marks: int
    n_marks: int
    tick_size: float
    fee_ticks: int
    violations: list[str] = field(default_factory=list)


class Simulator:
    def __init__(
        self,
        config: SimConfig,
        mm: MarketMakerAgent,
        opponents: list[Agent] | None = None,
    ) -> None:
        self.cfg = config
        self.mm = mm
        self.opponents = list(opponents or [])
        self.agents: list[Agent] = [mm, *self.opponents]
        self._agent_by_owner: dict[str, Agent] = {a.owner: a for a in self.agents}

        self.exchange = Exchange(
            tick_size=config.tick_size,
            collar_low=config.collar_low,
            collar_high=config.collar_high,
            fee_ticks=config.fee_ticks,
        )
        self.world = MarketWorld(
            config.start_price_ticks,
            random.Random(f"{config.seed}:world"),
            config.collar_low,
            config.collar_high,
        )
        self.flow = BackgroundFlow(
            self.world,
            random.Random(f"{config.seed}:flow"),
            n_traders=config.n_background,
            max_qty=config.background_max_qty,
            collar_low=config.collar_low,
            collar_high=config.collar_high,
        )
        self.ctx = EngineCtx(self)
        self.portfolios: dict[str, Portfolio] = {}

        # wire the latent fundamental into opponents that need it (built-ins
        # only; external submissions never receive it)
        for opp in self.opponents:
            if hasattr(opp, "world") and getattr(opp, "world") is None:
                opp.world = self.world

        # --- command routing
        self._latency_by_owner: dict[str, Any] = {a.owner: a.latency for a in self.agents}
        self._arrivals: dict[str, int] = {}
        self._cancel_pending: set[str] = set()
        self._owner_orders: dict[str, set[str]] = defaultdict(set)
        self._order_seq = 0

        # --- event loop
        self._queue: list[tuple[int, int, int, Any]] = []
        self._seq = 0
        self.now_ms = 0
        self.last_price = config.start_price_ticks
        self.n_events = 0
        self.n_fills = 0
        self._max_abs_position = 0

        # --- observability
        self.regime_log: list[tuple[int, str]] = []
        self.equity_curve: list[tuple[int, int]] = []
        self.toxicity_samples: list[float] = []
        self.fair_history: list[tuple[int, float]] = []
        self.quote_marks: list[int] = []
        self._two_sided_marks = 0
        self._n_marks = 0
        self.violations: list[str] = []

    # ================================================================ helpers
    @property
    def book(self):
        """Convenience alias for the venue's limit order book."""
        return self.exchange.book

    def _push(self, ts: int, kind: int, payload: Any) -> None:
        self._seq += 1
        heapq.heappush(self._queue, (ts, self._seq, kind, payload))

    def _portfolio(self, owner: str) -> Portfolio:
        p = self.portfolios.get(owner)
        if p is None:
            p = Portfolio(owner)
            self.portfolios[owner] = p
        return p

    def equity_of(self, owner: str) -> int:
        p = self._portfolio(owner)
        return self.exchange.cash.get(owner, 0) + p.position * self.last_price

    def position_of(self, owner: str) -> int:
        return self._portfolio(owner).position

    def order_state(self, order_id: str, now_ms: int) -> str:
        arrival = self._arrivals.get(order_id)
        if arrival is None:
            return "unknown"
        if now_ms < arrival:
            return "pending"
        status = self.exchange.status.get(order_id)
        if status is None:
            # The order was scheduled to arrive at ``now_ms`` but its command
            # has not been processed yet at this timestamp (events at equal
            # timestamps run in scheduling order).  It is *about to land*, so
            # it must read as pending: reporting "unknown" would drop it from
            # exposure accounting while it can still rest and fill, letting
            # the next quote be sized against phantom headroom.
            return "pending"
        return status

    def order_remaining(self, order_id: str) -> int:
        order = self.exchange.book.orders.get(order_id)
        return order.remaining if order is not None else 0

    # ======================================================== scheduling APIs
    def schedule_flow(self, ts: int) -> None:
        if ts <= self.cfg.duration_ms:
            self._push(ts, KIND_FLOW, None)

    def schedule_new(
        self, owner: str, side: Side, price: int, qty: int, ts_ms: int, tag: str = ""
    ) -> str:
        self._order_seq += 1
        order_id = f"{owner}#{self._order_seq}"
        model = self._latency_by_owner.get(owner)
        latency = model.sample() if model is not None else 0
        arrive = ts_ms + latency
        self._arrivals[order_id] = arrive
        self._owner_orders[owner].add(order_id)
        cmd = NewOrder(
            owner=owner,
            order_id=order_id,
            side=side,
            price=price,
            qty=qty,
            submit_ts_ms=ts_ms,
            arrive_ts_ms=arrive,
            tag=tag,
        )
        self._push(arrive, KIND_CMD, cmd)
        return order_id

    def schedule_cancel(self, owner: str, order_id: str, ts_ms: int, tag: str = "") -> None:
        model = self._latency_by_owner.get(owner)
        latency = model.sample() if model is not None else 0
        arrive = ts_ms + latency
        cmd = CancelOrder(
            owner=owner,
            order_id=order_id,
            submit_ts_ms=ts_ms,
            arrive_ts_ms=arrive,
            tag=tag,
        )
        self._push(arrive, KIND_CMD, cmd)

    def schedule_cancel_all(self, owner: str, ts_ms: int) -> int:
        """Cancel resting *and* in-flight orders of ``owner`` (idempotent)."""
        n = 0
        for order_id in self._owner_orders.get(owner, ()):  # deterministic order
            state = self.order_state(order_id, ts_ms)
            if state in ("pending", "resting"):
                self.schedule_cancel(owner, order_id, ts_ms, tag="cancel_all")
                n += 1
        return n

    def submit_background(
        self, owner: str, side: Side, price: int, qty: int, ts_ms: int
    ) -> str:
        return self.schedule_new(owner, side, price, qty, ts_ms, tag="bg")

    def schedule_bg_cancel(self, order_id: str, ts: int) -> None:
        if ts <= self.cfg.duration_ms:
            self._push(ts, KIND_BG_CANCEL, order_id)

    def schedule_timer(self, agent: Agent, ts: int) -> None:
        if ts <= self.cfg.duration_ms:
            self._push(ts, KIND_TIMER, agent)

    # ========================================================== event handlers
    def _handle_flow(self, ts: int) -> None:
        background_act(self, ts)

    def _handle_cmd(self, cmd: NewOrder | CancelOrder, ts: int) -> None:
        book = self.exchange.book
        version = book.version

        if isinstance(cmd, NewOrder):
            fills = self.exchange.submit(cmd)
            if fills:
                self._handle_fills(fills, ts)
            # a cancel that beat its own order to the venue: apply on arrival
            if cmd.order_id in self._cancel_pending:
                self._cancel_pending.discard(cmd.order_id)
                self._process_cancel(
                    CancelOrder(cmd.owner, cmd.order_id, ts, ts, "deferred"), ts
                )
        else:
            self._process_cancel(cmd, ts)

        if book.version != version:
            top = book.top(ts)
            for agent in self.agents:
                agent.on_book_change(ts, top)

    def _process_cancel(self, cmd: CancelOrder, ts: int) -> None:
        arrival = self._arrivals.get(cmd.order_id)
        if arrival is not None and ts < arrival:
            # cancel reached the venue before its own order: defer
            self._cancel_pending.add(cmd.order_id)
            return
        version = self.exchange.book.version
        self.exchange.cancel(cmd)
        if self.exchange.book.version != version:
            top = self.exchange.book.top(ts)
            for agent in self.agents:
                agent.on_book_change(ts, top)

    def _handle_fills(self, fills: list[Fill], ts: int) -> None:
        # Phase 1 - ledger state.  The exchange has already applied the cash
        # side of *every* fill in this match cycle, so the position side must
        # be applied for every fill before any callback runs.  Marking in
        # between would value complete cash against a partial position: a
        # phantom drawdown large enough to trip the kill switch on a perfectly
        # healthy book.
        touched: dict[str, None] = {}  # ordered set (deterministic)
        for fill in fills:
            self.n_fills += 1
            self.last_price = fill.price

            # portfolios first: agents read position inside their callbacks
            self._portfolio(fill.taker_owner).on_fill(
                fill.aggressor, fill.price, fill.qty
            )
            self._portfolio(fill.maker_owner).on_fill(
                fill.aggressor.opposite, fill.price, fill.qty
            )
            touched[fill.taker_owner] = None
            touched[fill.maker_owner] = None

            if self.cfg.assert_invariants:
                for oid in (fill.maker_order_id, fill.taker_order_id):
                    if (
                        self.exchange.executed_qty[oid]
                        > self.exchange.order_qty.get(oid, 0)
                    ):
                        msg = f"double-fill detected on order {oid}"
                        self.violations.append(msg)
                        raise InvariantViolation(msg)

        if self.cfg.assert_invariants:
            pos = self._portfolio(self.mm.owner).position
            if abs(pos) > self._max_abs_position:
                self._max_abs_position = abs(pos)
            if abs(pos) > self.mm.limits.max_inventory:
                msg = (
                    f"inventory cap breached: |{pos}| > "
                    f"{self.mm.limits.max_inventory}"
                )
                self.violations.append(msg)
                raise InvariantViolation(msg)

        # Phase 2 - public tape, then own fills: every agent now observes a
        # book, a position and a cash balance that agree with each other.
        for fill in fills:
            for agent in self.agents:
                agent.on_trade(fill, ts)
        for fill in fills:
            for owner in (fill.taker_owner, fill.maker_owner):
                agent = self._agent_by_owner.get(owner)
                if agent is not None:
                    agent.on_fill(fill, ts)

        # Phase 3 - re-mark the touched accounts once, on consistent state.
        for owner in touched:
            agent = self._agent_by_owner.get(owner)
            if agent is not None:
                self._mark_agent(agent, ts)

    def _mark_agent(self, agent: Agent, ts: int) -> None:
        owner = agent.owner
        agent.on_equity(
            ts, self.equity_of(owner), self._portfolio(owner).position
        )

    def _handle_timer(self, agent: Agent, ts: int) -> None:
        agent.on_timer(ts)
        self.schedule_timer(agent, ts + agent.timer_interval_ms)

    def _handle_bg_cancel(self, order_id: str, ts: int) -> None:
        """Background resting-order TTL expiry (routes through cancel path so
        book-change notifications fire exactly like any other cancel)."""
        owner = self.exchange.book.orders[order_id].owner if order_id in self.exchange.book.orders else None
        if owner is None:
            return
        self._process_cancel(
            CancelOrder(owner=owner, order_id=order_id, submit_ts_ms=ts, arrive_ts_ms=ts, tag="ttl"),
            ts,
        )

    def _handle_mark(self, ts: int) -> None:
        top = self.exchange.book.top(ts)
        if top is not None:
            self.last_price = int(round(top.mid))

        for agent in self.agents:
            self._mark_agent(agent, ts)

        # MM observability samples
        self.equity_curve.append((ts, self.equity_of(self.mm.owner)))
        self.toxicity_samples.append(self.mm.tox.value)
        est = self.mm.fair.last
        self.fair_history.append((ts, est.fair if est is not None else float(self.last_price)))
        two_sided = self.mm.two_sided(ts)
        self.quote_marks.append(1 if two_sided else 0)
        self._n_marks += 1
        if two_sided:
            self._two_sided_marks += 1

        self._push(ts + self.cfg.mark_interval_ms, KIND_MARK, None)

    def _handle_regime(self, name: str, ts: int) -> None:
        self._apply_regime(name, ts)

    def _apply_regime(self, name: str, ts: int) -> None:
        regime = REGIMES[name]
        self.world.regime = regime
        for opp in self.opponents:
            hook = getattr(opp, "apply_regime", None)
            if hook is not None:
                hook(regime)
        self.regime_log.append((ts, name))

    # ============================================================ main loop
    def run(self) -> EpisodeResult:
        self._bootstrap()
        duration = self.cfg.duration_ms

        while self._queue:
            ts, _seq, kind, payload = heapq.heappop(self._queue)
            if ts > duration:
                break
            self.now_ms = ts
            self.n_events += 1

            if kind == KIND_FLOW:
                self._handle_flow(ts)
            elif kind == KIND_CMD:
                self._handle_cmd(payload, ts)
            elif kind == KIND_TIMER:
                self._handle_timer(payload, ts)
            elif kind == KIND_BG_CANCEL:
                self._handle_bg_cancel(payload, ts)
            elif kind == KIND_MARK:
                self._handle_mark(ts)
            elif kind == KIND_REGIME:
                self._handle_regime(payload, ts)
            else:  # pragma: no cover - defensive
                raise RuntimeError(f"unknown event kind {kind}")

        return self._finalize(duration)

    def _bootstrap(self) -> None:
        for start_ms, regime_name in self.cfg.schedule:
            if start_ms <= 0:
                self._apply_regime(regime_name, 0)
            else:
                self._push(start_ms, KIND_REGIME, regime_name)

        for agent in self.agents:
            agent.on_start(self.ctx, 0)

        # flow first at t=0 so the book exists before agents wake
        self.schedule_flow(0)
        for agent in self.agents:
            self.schedule_timer(agent, 0)
        self._push(0, KIND_MARK, None)

    def _finalize(self, duration: int) -> EpisodeResult:
        self.now_ms = duration
        for agent in self.agents:
            try:
                agent.on_stop(duration)
            except Exception:  # pragma: no cover - never mask results
                self.violations.append(f"on_stop failed for {agent.owner}")

        top = self.exchange.book.top(duration)
        if top is not None:
            self.last_price = int(round(top.mid))

        mm = self.mm
        mm_port = self._portfolio(mm.owner)
        cash = self.exchange.cash.get(mm.owner, 0)
        mark = self.last_price
        total = mm_port.total_pnl(cash, mark)
        realised = mm_port.realised(cash, mark)
        unrealised = mm_port.unrealised(mark)

        invariants: dict[str, bool] = {}
        if self.cfg.assert_invariants:
            total_cash = self.exchange.total_cash()
            invariants["zero_sum_ledger"] = total_cash == 0
            invariants["inventory_cap"] = (
                abs(mm_port.position) <= mm.limits.max_inventory
                and self._max_abs_position <= mm.limits.max_inventory
            )
            invariants["no_double_fill"] = all(
                self.exchange.executed_qty[oid] <= qty
                for oid, qty in self.exchange.order_qty.items()
            )
            invariants["kill_switch_armed_once"] = not mm.risk.killed or (
                mm.stats["kill_switch"] >= 1 and mm.risk.kill_ts is not None
            )
            for key, ok in invariants.items():
                if not ok:
                    self.violations.append(f"invariant failed: {key}")
            if self.violations:
                raise InvariantViolation("; ".join(self.violations))
        else:
            total_cash = self.exchange.total_cash()

        adversaries: dict[str, dict[str, Any]] = {}
        for opp in self.opponents:
            port = self._portfolio(opp.owner)
            adversaries[opp.owner] = {
                "name": getattr(opp, "name", opp.owner),
                "fills_as_taker": getattr(opp, "fills_as_taker", 0),
                "actions": getattr(opp, "n_actions", 0),
                "end_position": port.position,
                "pnl_ticks": self.exchange.cash.get(opp.owner, 0)
                + port.position * mark,
            }

        return EpisodeResult(
            name=self.cfg.name,
            seed=self.cfg.seed,
            duration_ms=duration,
            n_events=self.n_events,
            n_fills=self.n_fills,
            regime_log=list(self.regime_log),
            mm_owner=mm.owner,
            mm_pnl_ticks=int(total),
            mm_realised=float(realised),
            mm_unrealised=float(unrealised),
            mm_end_position=mm_port.position,
            mm_max_abs_position=self._max_abs_position,
            mm_fills=mm.stats.get("fills", 0),
            mm_buy_qty=mm.stats.get("buy_qty", 0),
            mm_sell_qty=mm.stats.get("sell_qty", 0),
            kill_switch=mm.risk.killed,
            kill_ts=mm.risk.kill_ts,
            stats=dict(mm.stats),
            risk_rejects=dict(mm.risk.rejections),
            decision_ns=list(mm.decision_ns),
            fill_marks=list(mm.fill_marks),
            equity_curve=list(self.equity_curve),
            toxicity_samples=list(self.toxicity_samples),
            fair_history=list(self.fair_history),
            quote_marks=list(self.quote_marks),
            rejects={k.name: v for k, v in self.exchange.rejects.items()},
            invariants=invariants,
            adversaries=adversaries,
            total_cash=total_cash,
            two_sided_marks=self._two_sided_marks,
            n_marks=self._n_marks,
            tick_size=self.cfg.tick_size,
            fee_ticks=self.cfg.fee_ticks,
            violations=list(self.violations),
        )
