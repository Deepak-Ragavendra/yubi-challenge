"""Limit order book with price-time priority and self-trade prevention.

The book owns *matching mechanics only*: it never sees ledgers, agents or
risk.  The exchange layer wraps it and turns the (maker, qty) pairs returned
by :meth:`LimitOrderBook.execute` into :class:`Fill` records.

Self-trade prevention (STP) uses **skip** semantics: an incoming order never
executes against a resting order owned by the same ``owner``.  Own orders are
skipped *in place* - they keep their queue position untouched (never popped
and re-inserted) - and matching continues deeper into the book.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Set as AbstractSet

from .types import BookTop, Order, Side


class LimitOrderBook:
    __slots__ = ("bids", "asks", "orders", "_best_bid", "_best_ask", "_seq", "version")

    def __init__(self) -> None:
        # price -> deque[Order] (front = highest time priority at that level)
        self.bids: dict[int, deque[Order]] = {}
        self.asks: dict[int, deque[Order]] = {}
        self.orders: dict[str, Order] = {}  # every resting order, by id
        self._best_bid: int | None = None
        self._best_ask: int | None = None
        self._seq: int = 0
        self.version: int = 0  # bumped on every structural change

    # ------------------------------------------------------------------ book
    @property
    def best_bid(self) -> int | None:
        return self._best_bid

    @property
    def best_ask(self) -> int | None:
        return self._best_ask

    @property
    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def best_bid_qty(self) -> int:
        if self._best_bid is None:
            return 0
        return sum(o.remaining for o in self.bids[self._best_bid])

    def best_ask_qty(self) -> int:
        if self._best_ask is None:
            return 0
        return sum(o.remaining for o in self.asks[self._best_ask])

    def mid(self) -> float | None:
        if self._best_bid is None or self._best_ask is None:
            return None
        return (self._best_bid + self._best_ask) / 2.0

    def spread(self) -> int | None:
        if self._best_bid is None or self._best_ask is None:
            return None
        return self._best_ask - self._best_bid

    def micro_price(self) -> float | None:
        """Size-weighted micro price: (pb*aq + pa*bq) / (aq + bq)."""
        if self._best_bid is None or self._best_ask is None:
            return None
        bq = sum(o.remaining for o in self.bids[self._best_bid])
        aq = sum(o.remaining for o in self.asks[self._best_ask])
        total = bq + aq
        if total <= 0:
            return None
        return (self._best_bid * aq + self._best_ask * bq) / total

    def top(self, ts_ms: int) -> BookTop | None:
        if self._best_bid is None or self._best_ask is None:
            return None
        micro = self.micro_price()
        mid = self.mid()
        if micro is None or mid is None:
            return None
        return BookTop(
            ts_ms=ts_ms,
            bid=self._best_bid,
            ask=self._best_ask,
            bid_sz=sum(o.remaining for o in self.bids[self._best_bid]),
            ask_sz=sum(o.remaining for o in self.asks[self._best_ask]),
            mid=mid,
            micro=micro,
        )

    def top_excluding(self, ts_ms: int, exclude: AbstractSet[str]) -> BookTop | None:
        """Best bid/ask **ignoring** orders owned by ``exclude``.

        A participant's own liquidity must never drive its own fair-value
        estimate: if a market maker were the only two-sided quote, its
        micro-price would be the midpoint of its own quotes and the estimate
        would walk with the quote loop.  This view answers "what does the rest
        of the market think?" and returns ``None`` when nobody else quotes
        two-sided.
        """
        bid, bq = self._best_public_level(self.bids, exclude, reverse=True)
        ask, aq = self._best_public_level(self.asks, exclude, reverse=False)
        if bid is None or ask is None:
            return None
        total = bq + aq
        if total <= 0:  # pragma: no cover - defensive
            return None
        return BookTop(
            ts_ms=ts_ms,
            bid=bid,
            ask=ask,
            bid_sz=bq,
            ask_sz=aq,
            mid=(bid + ask) / 2.0,
            micro=(bid * aq + ask * bq) / total,
        )

    @staticmethod
    def _best_public_level(
        book: dict[int, deque[Order]], exclude: AbstractSet[str], reverse: bool
    ) -> tuple[int | None, int]:
        for price in sorted(book, reverse=reverse):
            size = sum(o.remaining for o in book[price] if o.owner not in exclude)
            if size > 0:
                return price, size
        return None, 0

    def depth(self, side: Side, levels: int = 5) -> list[tuple[int, int]]:
        book = self.bids if side is Side.BUY else self.asks
        prices = sorted(book, reverse=(side is Side.BUY))[:levels]
        return [(p, sum(o.remaining for o in book[p])) for p in prices]

    def __len__(self) -> int:
        return len(self.orders)

    def resting_orders(self, owner: str | None = None) -> list[Order]:
        if owner is None:
            return list(self.orders.values())
        return [o for o in self.orders.values() if o.owner == owner]

    # --------------------------------------------------------------- insert
    def add(self, order: Order) -> None:
        book = self.bids if order.side is Side.BUY else self.asks
        level = book.get(order.price)
        if level is None:
            level = deque()
            book[order.price] = level
        level.append(order)
        self.orders[order.order_id] = order
        self.version += 1
        if order.side is Side.BUY:
            if self._best_bid is None or order.price > self._best_bid:
                self._best_bid = order.price
        else:
            if self._best_ask is None or order.price < self._best_ask:
                self._best_ask = order.price

    def remove(self, order_id: str) -> Order | None:
        order = self.orders.pop(order_id, None)
        if order is None:
            return None
        self.version += 1
        book = self.bids if order.side is Side.BUY else self.asks
        level = book.get(order.price)
        if level is not None:
            try:
                level.remove(order)
            except ValueError:  # pragma: no cover - defensive
                pass
            if not level:
                del book[order.price]
                self._recompute_best(order.side)
        return order

    def cancel(self, order_id: str) -> Order | None:
        return self.remove(order_id)

    def _recompute_best(self, side: Side) -> None:
        if side is Side.BUY:
            self._best_bid = max(self.bids) if self.bids else None
        else:
            self._best_ask = min(self.asks) if self.asks else None

    # -------------------------------------------------------------- matching
    @staticmethod
    def _crosses(side: Side, limit: int, level: int) -> bool:
        return limit >= level if side is Side.BUY else limit <= level

    def execute(
        self, side: Side, limit: int, owner: str, qty: int
    ) -> tuple[list[tuple[Order, int]], int]:
        """Execute up to ``qty`` of a limit order against resting liquidity.

        Returns ``(executed_pairs, remaining_qty)`` and **mutates** the resting
        side (decrements ``remaining``, evicts fully filled orders).

        The set of candidate price levels is snapshotted up-front and walked in
        price-time order; this is safe because execution is single-threaded and
        synchronous - nothing can insert levels while we walk.
        """
        out: list[tuple[Order, int]] = []
        budget = qty
        book = self.asks if side is Side.BUY else self.bids

        if side is Side.BUY:
            prices = sorted(p for p in book if p <= limit)          # walk up
        else:
            prices = sorted((p for p in book if p >= limit), reverse=True)

        for price in prices:
            if budget <= 0:
                break
            level = book.get(price)
            if not level:
                continue  # level emptied by an earlier fill in this walk
            while budget > 0:
                maker: Order | None = None
                for o in level:  # price-time priority front -> back
                    if o.owner != owner:  # self-trade prevention: skip own
                        maker = o
                        break
                if maker is None:
                    break  # whole level is ours -> step to the next price
                take = min(budget, maker.remaining)
                maker.remaining -= take
                budget -= take
                out.append((maker, take))
                if maker.remaining == 0:
                    self.remove(maker.order_id)
        return out, budget
