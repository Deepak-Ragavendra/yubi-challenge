"""Agent protocol: the tournament plug-in point.

Any submission (or built-in adversary) is an object satisfying :class:`Agent`.
The simulator drives it exclusively through these callbacks - agents never
touch the exchange directly, they submit commands through an
:class:`EngineCtx`, which is where network latency is injected.

This is the interface a live opposing submission would implement to join the
leaderboard round-robin.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..core.latency import LatencyModel
from ..core.types import BookTop, Fill, Order, Side

if TYPE_CHECKING:  # pragma: no cover
    from ..engine.context import EngineCtx


@runtime_checkable
class Agent(Protocol):
    name: str
    owner: str
    timer_interval_ms: int
    latency: LatencyModel

    def on_start(self, ctx: "EngineCtx", ts_ms: int) -> None: ...
    def on_book_change(self, ts_ms: int, top: BookTop | None) -> None: ...
    def on_trade(self, fill: Fill, ts_ms: int) -> None: ...
    def on_fill(self, fill: Fill, ts_ms: int) -> None: ...
    def on_equity(self, ts_ms: int, equity_ticks: int, position: int) -> None: ...
    def on_timer(self, ts_ms: int) -> None: ...
    def on_stop(self, ts_ms: int) -> None: ...


class BaseAgent:
    """Convenience base with no-op callbacks; subclasses override what they need."""

    name: str = "base"
    owner: str = "base"
    timer_interval_ms: int = 100
    latency: LatencyModel

    def on_start(self, ctx: "EngineCtx", ts_ms: int) -> None:
        self.ctx = ctx

    def on_book_change(self, ts_ms: int, top: BookTop | None) -> None:
        return None

    def on_trade(self, fill: Fill, ts_ms: int) -> None:
        return None

    def on_fill(self, fill: Fill, ts_ms: int) -> None:
        return None

    def on_equity(self, ts_ms: int, equity_ticks: int, position: int) -> None:
        return None

    def on_timer(self, ts_ms: int) -> None:
        return None

    def on_stop(self, ts_ms: int) -> None:
        return None

    # ------------------------------------------------------------- helpers
    def _next_id(self, ts_ms: int) -> str:
        self._seq = getattr(self, "_seq", 0) + 1
        return f"{self.owner}:{ts_ms}:{self._seq}"
