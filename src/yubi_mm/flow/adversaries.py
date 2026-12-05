"""Adversarial opposing agents (the "live opposing agents" of the evaluation).

* :class:`InformedTrader`  - observes the latent fundamental; buys whenever an
  ask sits below fair value by ``edge`` and sells whenever a bid sits above it.
  This is the toxic order flow that punishes stale or mispriced quotes.
* :class:`Sweeper`        - momentum/imbalance sniper: takes the thin side of
  the book in bursts, punishing oversized one-sided quoting.
* :class:`LatencyArb`     - reacts to mid-price moves and hits quotes that
  failed to reprice in time: the direct test of TTL / requote defences.

Each adversary runs on its own network latency and submits exclusively through
the engine context - exactly like a real competing submission would.
"""
from __future__ import annotations

import random

from ..agents.base import BaseAgent
from ..core.latency import LatencyModel
from ..core.types import Side
from .regime import MarketWorld


class _Taker(BaseAgent):
    """Common behaviour: flatten any unfilled remainder before re-arming."""

    def _arm(self, ts_ms: int) -> None:
        assert self.ctx is not None
        self.ctx.cancel_all(self.owner, ts_ms)

    def _take(self, ts_ms: int, side: Side, price: int, qty: int) -> None:
        assert self.ctx is not None
        if qty <= 0 or price <= 0:
            return
        if abs(self.ctx.position(self.owner)) > 400:  # adversary sanity cap
            return
        order_id = self.ctx.submit_new(self.owner, side, price, qty, ts_ms, tag="take")
        # immediate-or-cancel: adversaries attack quotes, they do not build
        # inventory, and a resting remainder would pollute the public book.
        self.ctx.cancel(self.owner, order_id, ts_ms, tag="ioc")
        self.n_actions += 1


class InformedTrader(_Taker):
    name = "informed"
    owner = "informed"
    timer_interval_ms = 40

    def __init__(
        self,
        rng: random.Random,
        latency: LatencyModel,
        world: MarketWorld | None = None,
        max_qty: int = 12,
    ) -> None:
        self.world = world  # wired by the Simulator before the run starts
        self.rng = rng
        self.latency = latency
        self.max_qty = max_qty
        self.edge = 2.0
        self.aggression = 0.5
        self.n_actions = 0
        self.fills_as_taker = 0
        self.ctx = None

    def on_start(self, ctx, ts_ms: int) -> None:
        self.ctx = ctx

    def on_fill(self, fill, ts_ms: int) -> None:
        if fill.taker_owner == self.owner:
            self.fills_as_taker += 1

    def on_timer(self, ts_ms: int) -> None:
        assert self.ctx is not None
        if self.world is None:  # pragma: no cover - wiring guard
            return
        self._arm(ts_ms)
        top = self.ctx.top()
        if top is None:
            return
        # privileged observation of the fundamental + small perception noise
        value = self.world.value + self.rng.gauss(0.0, 0.25)
        qty = max(1, round(self.max_qty * self.aggression))
        slip = 1
        if value - top.ask >= self.edge:
            self._take(ts_ms, Side.BUY, top.ask + slip, qty)
        elif top.bid - value >= self.edge:
            self._take(ts_ms, Side.SELL, top.bid - slip, qty)

    def apply_regime(self, regime) -> None:
        self.edge = regime.informed_edge
        self.aggression = regime.informed_aggression


class Sweeper(_Taker):
    name = "sweeper"
    owner = "sweeper"
    timer_interval_ms = 70

    def __init__(self, rng: random.Random, latency: LatencyModel, max_qty: int = 15) -> None:
        self.rng = rng
        self.latency = latency
        self.max_qty = max_qty
        self.intensity = 0.5
        self.n_actions = 0
        self.fills_as_taker = 0
        self._last_mid: float | None = None
        self.ctx = None

    def on_start(self, ctx, ts_ms: int) -> None:
        self.ctx = ctx

    def on_fill(self, fill, ts_ms: int) -> None:
        if fill.taker_owner == self.owner:
            self.fills_as_taker += 1

    def on_timer(self, ts_ms: int) -> None:
        assert self.ctx is not None
        self._arm(ts_ms)
        top = self.ctx.top()
        if top is None:
            return

        total = top.bid_sz + top.ask_sz
        imb = (top.bid_sz - top.ask_sz) / total if total > 0 else 0.0
        momentum = 0.0
        if self._last_mid is not None:
            momentum = (top.mid - self._last_mid) * self.intensity
        self._last_mid = top.mid

        signal = imb * self.intensity + momentum
        threshold = 0.22
        slip = 1
        if signal >= threshold:
            qty = max(1, min(self.max_qty, top.ask_sz))
            self._take(ts_ms, Side.BUY, top.ask + slip, qty)
        elif signal <= -threshold:
            qty = max(1, min(self.max_qty, top.bid_sz))
            self._take(ts_ms, Side.SELL, top.bid - slip, qty)

    def apply_regime(self, regime) -> None:
        self.intensity = regime.sweep_intensity


class LatencyArb(_Taker):
    name = "latency_arb"
    owner = "larb"
    timer_interval_ms = 55

    def __init__(self, rng: random.Random, latency: LatencyModel, max_qty: int = 10) -> None:
        self.rng = rng
        self.latency = latency
        self.max_qty = max_qty
        self.intensity = 0.5
        self.n_actions = 0
        self.fills_as_taker = 0
        self._last_mid: float | None = None
        self.ctx = None

    def on_start(self, ctx, ts_ms: int) -> None:
        self.ctx = ctx

    def on_fill(self, fill, ts_ms: int) -> None:
        if fill.taker_owner == self.owner:
            self.fills_as_taker += 1

    def on_timer(self, ts_ms: int) -> None:
        assert self.ctx is not None
        self._arm(ts_ms)
        top = self.ctx.top()
        if top is None:
            return
        if self._last_mid is None:
            self._last_mid = top.mid
            return
        move = top.mid - self._last_mid
        self._last_mid = top.mid
        # sensitivity scales with regime intensity: higher => smaller trigger
        trigger = 2.0 - 1.2 * self.intensity
        slip = 1
        if move >= trigger:
            self._take(ts_ms, Side.BUY, top.ask + slip, self.max_qty)
        elif move <= -trigger:
            self._take(ts_ms, Side.SELL, top.bid - slip, self.max_qty)

    def apply_regime(self, regime) -> None:
        self.intensity = regime.arb_intensity
