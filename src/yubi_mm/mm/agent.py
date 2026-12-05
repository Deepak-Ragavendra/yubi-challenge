"""The market-making agent: the submission's core intelligence.

Decision cycle (every ``timer_interval_ms``, plus on book changes/fills):

1. update public estimators (micro-price/OFI fair value, VPIN toxicity)
2. **toxicity gate** - if VPIN >= pull level: cancel everything, cool down
3. compute desired quote (reservation price + inventory skew + widened spread)
4. clamp against the live opposite quote so the book can never self-cross
5. lifecycle: replace only if moved >= threshold or older than TTL
6. **risk gate** - worst-case inventory, open-quote cap, rate limit, kill switch

All state transitions are driven by order *states* reported by the venue
(``pending/resting/filled/cancelled``), so in-flight cancellations, partial
fills and rejected orders can never leave a ghost quote behind.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from ..agents.base import BaseAgent
from ..core.latency import LatencyModel
from ..core.types import BookTop, Fill, RejectReason, Side
from .fair_value import FairEstimate, FairValueEstimator
from .risk import RiskLimits, RiskManager
from .strategy import QuotingParams, compute_quotes
from .toxicity import ToxicityEstimator


@dataclass(slots=True)
class QuoteState:
    order_id: str
    price: int
    qty: int
    placed_ts: int


class MarketMakerAgent(BaseAgent):
    def __init__(
        self,
        owner: str = "mm0",
        name: str = "MM",
        params: QuotingParams | None = None,
        limits: RiskLimits | None = None,
        latency: LatencyModel | None = None,
        collar_low: int = 1,
        collar_high: int = 10_000_000,
        timer_interval_ms: int = 25,
        min_requote_interval_ms: int = 20,
    ) -> None:
        if latency is None:
            raise ValueError("MarketMakerAgent requires a LatencyModel")
        self.owner = owner
        self.name = name
        self.params = params or QuotingParams()
        self.limits = limits or RiskLimits()
        self.risk = RiskManager(self.limits)
        self.fair = FairValueEstimator()
        self.tox = ToxicityEstimator()
        self.latency = latency
        self.collar_low = collar_low
        self.collar_high = collar_high
        self.timer_interval_ms = timer_interval_ms
        self.min_requote_interval_ms = min_requote_interval_ms

        # --- quote lifecycle state
        self.ctx = None
        self._quotes: dict[Side, QuoteState] = {}
        self._outstanding: dict[str, tuple[Side, int, int]] = {}
        self._cooldown_until = 0
        self._last_decide_ts = -10**9
        self._equity_start: int | None = None
        self._solo_since: int | None = None  # no external two-sided reference

        # --- observability
        self.stats: dict[str, int] = {
            "decisions": 0,
            "quotes_placed": 0,
            "cancels": 0,
            "pulls": 0,
            "toxicity_fades": 0,
            "fills": 0,
            "buy_qty": 0,
            "sell_qty": 0,
            "risk_rejects": 0,
            "clamp_adjusts": 0,
            "kill_switch": 0,
            "ttl_refreshes": 0,
            "requotes": 0,
            "no_reference_standdowns": 0,
        }
        self.decision_ns: list[int] = []
        # (ts_ms, side_sign, qty, price, fair_at_fill) for adverse-selection cost
        self.fill_marks: list[tuple[int, int, int, int, float]] = []

    # =============================================================== callbacks
    def on_start(self, ctx, ts_ms: int) -> None:
        self.ctx = ctx

    def on_book_change(self, ts_ms: int, top: BookTop | None) -> None:
        # Fair value is driven by the *reference* top - the book without our
        # own orders - so our quotes can never become their own anchor.
        if self.ctx is not None:
            ref = self.ctx.ref_top(self.owner)
            if ref is not None:
                self.fair.on_top(ref)
        self._maybe_requote(ts_ms)

    def on_trade(self, fill: Fill, ts_ms: int) -> None:
        self.tox.on_fill(fill)
        self.fair.on_trade(fill, ts_ms)

    def on_fill(self, fill: Fill, ts_ms: int) -> None:
        if fill.taker_owner == self.owner:
            my_side = fill.aggressor
        else:
            my_side = fill.aggressor.opposite
        self.stats["fills"] += 1
        if my_side is Side.BUY:
            self.stats["buy_qty"] += fill.qty
        else:
            self.stats["sell_qty"] += fill.qty
        est = self.fair.last
        self.fill_marks.append(
            (ts_ms, int(my_side), fill.qty, fill.price, est.fair if est else float(fill.price))
        )
        self._maybe_requote(ts_ms)

    def on_equity(self, ts_ms: int, equity_ticks: int, position: int) -> None:
        if self._equity_start is None:
            self._equity_start = equity_ticks
        if self.risk.mark(ts_ms, equity_ticks):
            self.stats["kill_switch"] += 1
            self._pull(ts_ms, reason="kill_switch")

    def on_timer(self, ts_ms: int) -> None:
        self._decide(ts_ms)

    def on_stop(self, ts_ms: int) -> None:
        if self.ctx is not None and not self.risk.killed:
            self.ctx.cancel_all(self.owner, ts_ms)

    def two_sided(self, ts_ms: int) -> bool:
        """True when both quotes are live at the venue (pending or resting).

        Order *states* are consulted rather than the local quote dict, so a
        filled or cancelled order can never be counted as a live quote.
        """
        if self.ctx is None:
            return False
        buy = self._quotes.get(Side.BUY)
        sell = self._quotes.get(Side.SELL)
        if buy is None or sell is None:
            return False
        return self.ctx.order_state(buy.order_id, ts_ms) in (
            "pending",
            "resting",
        ) and self.ctx.order_state(sell.order_id, ts_ms) in ("pending", "resting")

    # =============================================================== internals
    def _maybe_requote(self, ts_ms: int) -> None:
        if self.ctx is None or self.risk.killed or ts_ms < self._cooldown_until:
            return
        if ts_ms - self._last_decide_ts < self.min_requote_interval_ms:
            return
        self._decide(ts_ms)

    def _decide(self, ts_ms: int) -> None:
        t0 = time.perf_counter_ns()
        self.stats["decisions"] += 1
        try:
            self._decide_impl(ts_ms)
        finally:
            self.decision_ns.append(time.perf_counter_ns() - t0)
            self._last_decide_ts = ts_ms

    def _prune_and_expose(self, ts_ms: int) -> tuple[int, int]:
        """Drop dead orders from tracking; return (buy_exposure, sell_exposure).

        Exposure counts *pending* orders at full size (they may still rest and
        fill) and *resting* orders at their remaining size (they may still
        fill).  Cancelled/filled/rejected orders are pruned.  This is what
        makes the worst-case inventory bound airtight.
        """
        assert self.ctx is not None
        buy = sell = 0
        dead: list[str] = []
        for oid, (side, qty, _ts) in self._outstanding.items():
            state = self.ctx.order_state(oid, ts_ms)
            if state == "pending":
                remaining = qty
            elif state == "resting":
                remaining = self.ctx.remaining(oid)
            else:
                dead.append(oid)
                continue
            if remaining <= 0:
                dead.append(oid)
                continue
            if side is Side.BUY:
                buy += remaining
            else:
                sell += remaining
        for oid in dead:
            del self._outstanding[oid]
        return buy, sell

    def _decide_impl(self, ts_ms: int) -> None:
        ctx = self.ctx
        assert ctx is not None
        if self.risk.killed or ts_ms < self._cooldown_until:
            return

        # drop quotes that are no longer live (filled / cancelled / rejected)
        for side in list(self._quotes):
            if ctx.order_state(self._quotes[side].order_id, ts_ms) not in (
                "pending",
                "resting",
            ):
                del self._quotes[side]

        top = ctx.top()
        if top is None:
            # No two-sided public market at all: never quote blind.  This is
            # what stops a lone resting quote from becoming the market's only
            # reference and walking the price away from fair value.
            if self._quotes:
                for side in list(self._quotes):
                    self._cancel_live(side, ts_ms)
                self.stats["no_reference_standdowns"] += 1
            if self._solo_since is None:
                self._solo_since = ts_ms
            return

        # Fair value comes from the reference top (book minus our own orders).
        ref = ctx.ref_top(self.owner)
        if ref is not None:
            est: FairEstimate | None = self.fair.last
            if est is None or est.ts_ms < ts_ms:
                est = self.fair.on_top(ref)
            self._solo_since = None
        else:
            # Only our own liquidity is two-sided.  Hold the last *external*
            # estimate - ours must never drive it - and withdraw if this
            # persists, so the venue always has a genuine price reference.
            est = self.fair.last
            if est is None:
                return  # no external reference has ever existed: quote nothing
            if self._solo_since is None:
                self._solo_since = ts_ms
            elif ts_ms - self._solo_since >= self.params.solo_standdown_ms:
                if self._quotes:
                    for side in list(self._quotes):
                        self._cancel_live(side, ts_ms)
                    self.stats["no_reference_standdowns"] += 1
                self._solo_since = ts_ms  # re-evaluate on the next tick
                return

        toxicity = self.tox.value
        if toxicity >= self.params.toxicity_pull_level:
            self.stats["toxicity_fades"] += 1
            self._pull(ts_ms, reason="toxicity")
            return

        inventory = ctx.position(self.owner)
        buy_exp, sell_exp = self._prune_and_expose(ts_ms)
        quote = compute_quotes(
            est,
            toxicity,
            inventory,
            buy_exp,
            sell_exp,
            self.limits.max_inventory,
            self.params,
            self.collar_low,
            self.collar_high,
        )

        # clamp against live opposite quotes so we can never self-cross
        live_bid = self._quotes.get(Side.BUY)
        live_ask = self._quotes.get(Side.SELL)
        bid_px = quote.bid
        ask_px = quote.ask
        if bid_px is not None and live_ask is not None:
            capped = live_ask.price - 1
            if bid_px > capped:
                bid_px = capped
                self.stats["clamp_adjusts"] += 1
        if ask_px is not None and live_bid is not None:
            floored = live_bid.price + 1
            if ask_px < floored:
                ask_px = floored
                self.stats["clamp_adjusts"] += 1

        self._refresh(
            Side.BUY, bid_px, quote.bid_sz, est, ts_ms, inventory, buy_exp, sell_exp
        )
        # refresh may have added a pending buy; recompute sell exposure headroom
        if quote.ask is not None or self._quotes.get(Side.SELL) is not None:
            buy_exp2, sell_exp2 = self._prune_and_expose(ts_ms)
            self._refresh(
                Side.SELL, ask_px, quote.ask_sz, est, ts_ms, inventory, buy_exp2, sell_exp2
            )

    def _refresh(
        self,
        side: Side,
        target_px: int | None,
        target_sz: int,
        est: FairEstimate,
        ts_ms: int,
        inventory: int,
        buy_exp: int,
        sell_exp: int,
    ) -> None:
        ctx = self.ctx
        assert ctx is not None
        live = self._quotes.get(side)

        if target_px is None or target_sz <= 0:
            if live is not None:
                self._cancel_live(side, ts_ms)
            return

        if live is not None:
            age = ts_ms - live.placed_ts
            moved = abs(target_px - live.price) >= self.params.requote_threshold_ticks
            stale = age >= self.params.max_quote_age_ms
            if not (moved or stale):
                return  # quote still competitive and fresh
            if stale and not moved:
                self.stats["ttl_refreshes"] += 1
            else:
                self.stats["requotes"] += 1
            self._cancel_live(side, ts_ms)

        open_quotes = len(self._outstanding)
        ok, reason = self.risk.check_new(
            ts_ms, side, target_sz, inventory, buy_exp, sell_exp, open_quotes
        )
        if not ok:
            self.stats["risk_rejects"] += 1
            self.risk.note_rejection(reason)
            if reason is RejectReason.KILL_SWITCH:
                self._pull(ts_ms, reason="kill_switch")
            return

        order_id = ctx.submit_new(
            self.owner, side, target_px, target_sz, ts_ms, tag="quote"
        )
        self.risk.note_submit(ts_ms)
        self._outstanding[order_id] = (side, target_sz, ts_ms)
        self._quotes[side] = QuoteState(order_id, target_px, target_sz, ts_ms)
        self.stats["quotes_placed"] += 1

    def _cancel_live(self, side: Side, ts_ms: int) -> None:
        live = self._quotes.pop(side, None)
        if live is None:
            return
        assert self.ctx is not None
        self.ctx.cancel(self.owner, live.order_id, ts_ms, tag="requote")
        self.stats["cancels"] += 1

    def _pull(self, ts_ms: int, reason: str) -> None:
        """Emergency withdrawal: cancel everything and cool down."""
        assert self.ctx is not None
        self.ctx.cancel_all(self.owner, ts_ms)
        self._quotes.clear()
        self._cooldown_until = ts_ms + self.params.toxicity_cool_ms
        self.stats["pulls"] += 1
