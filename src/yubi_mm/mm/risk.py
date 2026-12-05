"""Hard risk limits: inventory cap, loss kill-switch, rate limit, quote cap.

These are *enforced* boundaries, not advisory ones:

* **Inventory cap** - checked against the **worst-case** position: current
  inventory + every open/pending risk-increasing quantity.  Even if all live
  orders filled simultaneously the cap could not be breached.
* **Kill switch** - evaluated on every equity mark; once tripped the agent
  cancels all quotes and is barred from submitting anything new.
* **Rate limit** - sliding one-second window on order submissions.
* **Quote cap** - bounds the number of simultaneously live quotes so a buggy
  requote loop cannot flood the venue.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..core.types import RejectReason, Side


@dataclass(frozen=True, slots=True)
class RiskLimits:
    max_inventory: int = 40
    max_loss_ticks: int = 3_000
    max_orders_per_sec: int = 40
    max_open_quotes: int = 6
    rate_window_ms: int = 1_000


class RiskManager:
    __slots__ = (
        "limits",
        "killed",
        "kill_ts",
        "kill_reason",
        "_submits",
        "rejections",
        "max_seen_loss",
        "_start_equity",
    )

    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits
        self.killed = False
        self.kill_ts: int | None = None
        self.kill_reason: str | None = None
        self._submits: deque[int] = deque()
        self.rejections: dict[str, int] = {}
        self.max_seen_loss: int = 0
        self._start_equity: int | None = None

    # ------------------------------------------------------------ new order
    def check_new(
        self,
        now_ms: int,
        side: Side,
        qty: int,
        inventory: int,
        exposure_buy: int,
        exposure_sell: int,
        open_quotes: int,
    ) -> tuple[bool, RejectReason]:
        if self.killed:
            return False, RejectReason.KILL_SWITCH

        # worst-case inventory bound (both directions)
        if side is Side.BUY:
            worst_high = inventory + exposure_buy + qty
            if worst_high > self.limits.max_inventory:
                return False, RejectReason.INVENTORY_CAP
        else:
            worst_low = inventory - exposure_sell - qty
            if worst_low < -self.limits.max_inventory:
                return False, RejectReason.INVENTORY_CAP

        if open_quotes >= self.limits.max_open_quotes:
            return False, RejectReason.TOO_MANY_OPEN_QUOTES

        if self._rate_exceeded(now_ms):
            return False, RejectReason.RATE_LIMITED

        return True, RejectReason.OK

    def note_submit(self, now_ms: int) -> None:
        self._submits.append(now_ms)

    def _rate_exceeded(self, now_ms: int) -> bool:
        window = self.limits.rate_window_ms
        while self._submits and now_ms - self._submits[0] > window:
            self._submits.popleft()
        return len(self._submits) >= self.limits.max_orders_per_sec

    def note_rejection(self, reason: RejectReason) -> None:
        key = reason.name
        self.rejections[key] = self.rejections.get(key, 0) + 1

    # ------------------------------------------------------------ kill switch
    def mark(self, now_ms: int, equity_ticks: int) -> bool:
        """Update mark-to-market; returns True if the kill switch just tripped."""
        if self._start_equity is None:
            self._start_equity = equity_ticks
            return False
        loss = self._start_equity - equity_ticks
        if loss > self.max_seen_loss:
            self.max_seen_loss = loss
        if not self.killed and loss >= self.limits.max_loss_ticks:
            self.killed = True
            self.kill_ts = now_ms
            self.kill_reason = "max_loss"
            return True
        return False

    @property
    def start_equity(self) -> int | None:
        return self._start_equity
