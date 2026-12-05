"""Exchange: order validation, matching, self-trade prevention, cash ledger.

Accounting convention (exact integer ticks)
-------------------------------------------
* the **buyer** of a fill has ``cash -= price * qty``
* the **seller** of a fill has ``cash += price * qty``
* round-trip fees are charged to both counterparties and credited to the
  ``:exchange:`` account

Because every credit has an exactly offsetting debit, the sum of *all*
accounts (including ``:exchange:``) is exactly zero after any sequence of
operations.  That is the money-conservation invariant asserted by the test
suite - it holds by construction, not by tolerance.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from .book import LimitOrderBook
from .types import CancelOrder, Fill, NewOrder, Order, RejectReason, Side

EXCHANGE_OWNER = ":exchange:"


class Exchange:
    __slots__ = (
        "book",
        "tick_size",
        "collar_low",
        "collar_high",
        "fee_ticks",
        "cash",
        "fills",
        "rejects",
        "_seen_ids",
        "_fill_seq",
        "order_qty",
        "executed_qty",
        "status",
    )

    def __init__(
        self,
        tick_size: float = 0.01,
        collar_low: int = 1,
        collar_high: int = 10_000_000,
        fee_ticks: int = 1,
    ) -> None:
        self.book = LimitOrderBook()
        self.tick_size = tick_size
        self.collar_low = collar_low
        self.collar_high = collar_high
        self.fee_ticks = fee_ticks
        self.cash: dict[str, int] = defaultdict(int)
        self.fills: list[Fill] = []
        self.rejects: Counter[RejectReason] = Counter()
        self._seen_ids: set[str] = set()
        self._fill_seq: int = 0
        self.order_qty: dict[str, int] = {}
        self.executed_qty: dict[str, int] = defaultdict(int)
        # lifecycle status: resting | filled | cancelled   (absent = never accepted)
        self.status: dict[str, str] = {}

    # ---------------------------------------------------------------- submit
    def submit(self, cmd: NewOrder) -> list[Fill]:
        reason = self._validate(cmd)
        if reason is not RejectReason.OK:
            self.rejects[reason] += 1
            return []

        self._seen_ids.add(cmd.order_id)
        self.order_qty[cmd.order_id] = cmd.qty
        self.status[cmd.order_id] = "resting"
        order = Order(
            order_id=cmd.order_id,
            owner=cmd.owner,
            side=cmd.side,
            price=cmd.price,
            qty=cmd.qty,
            ts_ms=cmd.arrive_ts_ms,
            seq=self.book.next_seq,
        )

        pairs, remaining = self.book.execute(
            cmd.side, cmd.price, cmd.owner, cmd.qty
        )
        fills: list[Fill] = []
        for maker, qty in pairs:
            fills.append(
                self._record_fill(
                    ts_ms=cmd.arrive_ts_ms,
                    price=maker.price,
                    qty=qty,
                    maker=maker,
                    taker=order,
                    aggressor=cmd.side,
                )
            )
        order.remaining = remaining
        if remaining > 0:
            self.book.add(order)
        else:
            self.status[cmd.order_id] = "filled"
        return fills

    def _validate(self, cmd: NewOrder) -> RejectReason:
        if cmd.order_id in self._seen_ids:
            return RejectReason.DUPLICATE_ID
        if cmd.qty <= 0:
            return RejectReason.NON_POSITIVE_QTY
        if cmd.price <= 0:
            return RejectReason.NON_POSITIVE_PRICE
        if not (self.collar_low <= cmd.price <= self.collar_high):
            return RejectReason.OUT_OF_COLLAR
        return RejectReason.OK

    # ---------------------------------------------------------------- cancel
    def cancel(self, cmd: CancelOrder) -> tuple[Order | None, RejectReason]:
        if cmd.order_id not in self._seen_ids:
            self.rejects[RejectReason.UNKNOWN_ORDER] += 1
            return None, RejectReason.UNKNOWN_ORDER
        order = self.book.cancel(cmd.order_id)
        if order is None:
            # Known id but no longer resting (already filled / cancelled):
            # cancels are idempotent by design.
            return None, RejectReason.OK
        self.status[cmd.order_id] = "cancelled"
        return order, RejectReason.OK

    def cancel_all(self, owner: str) -> list[Order]:
        cancelled: list[Order] = []
        for order in self.book.resting_orders(owner):
            removed = self.book.remove(order.order_id)
            if removed is not None:
                self.status[order.order_id] = "cancelled"
                cancelled.append(removed)
        return cancelled

    def is_seen(self, order_id: str) -> bool:
        """True if the venue ever accepted (or already knows) this id."""
        return order_id in self._seen_ids

    # ----------------------------------------------------------------- fills
    def _record_fill(
        self,
        ts_ms: int,
        price: int,
        qty: int,
        maker: Order,
        taker: Order,
        aggressor: Side,
    ) -> Fill:
        self._fill_seq += 1
        fill = Fill(
            fill_id=self._fill_seq,
            ts_ms=ts_ms,
            price=price,
            qty=qty,
            maker_order_id=maker.order_id,
            taker_order_id=taker.order_id,
            maker_owner=maker.owner,
            taker_owner=taker.owner,
            aggressor=aggressor,
        )
        self.fills.append(fill)

        # Cash ledger: buyer pays, seller receives (integer ticks, exact).
        if aggressor is Side.BUY:
            self.cash[taker.owner] -= price * qty
            self.cash[maker.owner] += price * qty
        else:
            self.cash[maker.owner] -= price * qty
            self.cash[taker.owner] += price * qty

        # Round-trip fee: both counterparties pay, the venue accrues it.
        if self.fee_ticks > 0:
            fee = self.fee_ticks * qty
            self.cash[taker.owner] -= fee
            self.cash[maker.owner] -= fee
            self.cash[EXCHANGE_OWNER] += 2 * fee

        # Fill bookkeeping for the no-double-fill invariant.
        self.executed_qty[maker.order_id] += qty
        self.executed_qty[taker.order_id] += qty
        if maker.remaining == 0:
            self.status[maker.order_id] = "filled"
        return fill

    # -------------------------------------------------------------- helpers
    def total_cash(self) -> int:
        """Sum over every account (including the venue). Must stay == 0."""
        return sum(self.cash.values())

    def last_price(self) -> int | None:
        if self.fills:
            return self.fills[-1].price
        top = self.book.top(0)
        return int(top.mid) if top is not None else None
