"""Engine context: the only surface through which agents touch the market.

Agents never call the exchange directly.  Every command goes through the
context, which schedules it onto the event loop with the agent's sampled
network latency.  This is what makes quote staleness - and therefore adverse
selection - real rather than theoretical.

The engine handle is deliberately underscore-prefixed: it is an implementation
detail of the built-in agents.  An external submission only ever needs the
public methods below, and must not reach through to privileged state (the
latent fundamental price, for instance).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..core.types import BookTop, Order, Side

if TYPE_CHECKING:  # pragma: no cover
    from .simulator import Simulator


@dataclass(slots=True)
class EngineCtx:
    _engine: "Simulator"

    # ------------------------------------------------------------- time/top
    def now(self) -> int:
        return self._engine.now_ms

    def top(self) -> BookTop | None:
        return self._engine.exchange.book.top(self._engine.now_ms)

    def ref_top(self, owner: str) -> BookTop | None:
        """Top of book **excluding** ``owner``'s own orders.

        This is the participant's public reference price: what the rest of the
        market is quoting.  Any observer can derive it from the public book
        plus knowledge of its own orders, so it leaks nothing privileged.
        Returns ``None`` when no other participant quotes two-sided.
        """
        book = self._engine.exchange.book
        return book.top_excluding(self._engine.now_ms, frozenset({owner}))

    def last_price(self) -> int:
        return self._engine.last_price

    # ------------------------------------------------------------- commands
    def submit_new(
        self,
        owner: str,
        side: Side,
        price: int,
        qty: int,
        ts_ms: int,
        tag: str = "",
    ) -> str:
        return self._engine.schedule_new(owner, side, price, qty, ts_ms, tag)

    def cancel(self, owner: str, order_id: str, ts_ms: int, tag: str = "") -> None:
        self._engine.schedule_cancel(owner, order_id, ts_ms, tag)

    def cancel_all(self, owner: str, ts_ms: int) -> int:
        return self._engine.schedule_cancel_all(owner, ts_ms)

    # --------------------------------------------------------------- state
    def open_orders(self, owner: str) -> list[Order]:
        """This owner's *publicly resting* orders."""
        return self._engine.exchange.book.resting_orders(owner)

    def order_state(self, order_id: str, now_ms: int) -> str:
        """pending | resting | filled | cancelled | unknown (rejected)."""
        return self._engine.order_state(order_id, now_ms)

    def remaining(self, order_id: str) -> int:
        return self._engine.order_remaining(order_id)

    def position(self, owner: str) -> int:
        return self._engine.position_of(owner)

    def cash(self, owner: str) -> int:
        return self._engine.exchange.cash.get(owner, 0)

    def equity(self, owner: str) -> int:
        return self._engine.equity_of(owner)
