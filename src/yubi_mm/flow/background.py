"""Background order flow: noise resters, noise takers, TTL cancellations.

Behaviour is regime-driven and fully seed-deterministic:

* **resters** post one to three ticks behind the current touch (or around the
  blended mid/fundamental anchor when the book is empty), giving the market
  maker backup depth that survives a quote pull.
* **takers** cross the spread with a small slip, generating the two-sided flow
  a market maker earns on - and the signed volume the toxicity filter reads.
* **bursts** (stress) fire several takes back-to-back to simulate sweeps.
"""
from __future__ import annotations

import random

from ..core.types import Side
from .regime import MarketWorld, Regime


class BackgroundFlow:
    def __init__(
        self,
        world: MarketWorld,
        rng: random.Random,
        n_traders: int = 16,
        max_qty: int = 8,
        collar_low: int = 1,
        collar_high: int = 10_000_000,
        anchor_low: int = 7,
        anchor_high: int = 9,
    ) -> None:
        self.world = world
        self.rng = rng
        self.owners = [f"bg{i}" for i in range(n_traders)]
        self.max_qty = max_qty
        self.collar_low = collar_low
        self.collar_high = collar_high
        # resting liquidity is posted this many ticks away from the latent
        # fundamental, i.e. *outside* a market maker's normal half-spread
        self.anchor_low = anchor_low
        self.anchor_high = anchor_high
        self.n_orders = 0

    # ------------------------------------------------------------- actions
    def _qty(self) -> int:
        return self.rng.randint(1, self.max_qty)

    def _clip(self, price: float) -> int:
        return int(max(self.collar_low, min(self.collar_high, round(price))))

    def take(self, engine, ts_ms: int, regime: Regime) -> None:
        top = engine.book.top(ts_ms)
        if top is None:
            return
        side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
        # mild directional bias toward recent mid momentum
        if regime.fundamental_drift != 0.0:
            side = Side.BUY if self.world.value > top.mid else Side.SELL
        slip = self.rng.randint(0, 1)
        price = top.ask + slip if side is Side.BUY else top.bid - slip
        owner = self.rng.choice(self.owners)
        order_id = self._submit(engine, owner, side, price, self._qty(), ts_ms)
        if order_id is not None:
            # immediate-or-cancel: an aggressive take must never leave a
            # resting remainder behind.  A stale remainder would sit at a
            # price chosen against an old touch, poisoning the book (and the
            # fundamental-anchored band's anti-crossing rule) indefinitely.
            engine.schedule_cancel(owner, order_id, ts_ms, tag="ioc")

    def rest(self, engine, ts_ms: int, regime: Regime) -> None:
        book = engine.book
        owner = self.rng.choice(self.owners)
        side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
        rng = self.rng
        fundamental = float(self.world.value)

        # Background liquidity is anchored to the latent fundamental - never
        # to the current touch.  Following the touch would let any wandering
        # quote (possibly a market maker's own) drag the whole market away
        # from value; anchoring gives the venue a stable reference band that
        # a drifting quote can never escape.  If the anchored price would
        # cross the book the order is *skipped*, not re-anchored: the band
        # must never chase.
        offset = rng.randint(self.anchor_low, self.anchor_high)
        if side is Side.BUY:
            price = fundamental - offset
            if book.best_ask is not None and price >= book.best_ask:
                return
        else:
            price = fundamental + offset
            if book.best_bid is not None and price <= book.best_bid:
                return
        price = self._clip(price)
        if price <= 0:
            return

        qty = self._qty()
        order_id = self._submit(engine, owner, side, price, qty, ts_ms)
        if order_id is not None:
            ttl = rng.randint(*regime.rest_ttl)
            engine.schedule_bg_cancel(order_id, ts_ms + ttl)

    def burst(self, engine, ts_ms: int, regime: Regime) -> None:
        n = self.rng.randint(*regime.burst_size)
        for _ in range(n):
            self.take(engine, ts_ms, regime)

    def _submit(self, engine, owner: str, side: Side, price: int, qty: int, ts_ms: int) -> str | None:
        if price <= 0 or qty <= 0:
            return None
        self.n_orders += 1
        return engine.submit_background(owner, side, price, qty, ts_ms)


def act(engine, ts_ms: int) -> None:
    """One background event: advance the world and emit flow."""
    flow: BackgroundFlow = engine.flow
    world: MarketWorld = engine.world
    regime: Regime = world.regime
    world.step(ts_ms)

    rng = flow.rng

    # No background traders configured: the latent fundamental and regime
    # schedule still advance (so the episode stays reproducible), but no
    # orders are emitted.  Emitting would call rng.choice([]) and raise.
    if flow.owners:
        roll = rng.random()

        if roll < regime.take_fraction:
            flow.take(engine, ts_ms, regime)
            if regime.burst_prob > 0 and rng.random() < regime.burst_prob:
                flow.burst(engine, ts_ms, regime)
        else:
            flow.rest(engine, ts_ms, regime)
            if rng.random() < 0.55:  # some traders post both sides
                flow.rest(engine, ts_ms, regime)

    # schedule the next background event (exponential inter-arrival)
    interval = rng.expovariate(max(regime.arrival_per_ms, 1e-9))
    engine.schedule_flow(ts_ms + max(1, int(interval)))
