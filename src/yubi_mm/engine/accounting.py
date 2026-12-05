"""Per-owner portfolio accounting (integer ledger + exact rational PnL).

* ``cash``    - single source of truth is the exchange ledger (integer ticks)
* ``position``- signed units held
* ``basis``   - exact entry cost of ``abs(position)`` units (:class:`Fraction`)

Average-cost accounting is carried out in :class:`fractions.Fraction`, so the
realised/unrealised split is mathematically exact (no float drift).  The
conservation invariant itself only ever involves integers:

    equity_ticks = exchange.cash[owner] + position * mark_price   (exact int)
"""
from __future__ import annotations

from fractions import Fraction

from ..core.types import Fill, Side


class Portfolio:
    __slots__ = ("owner", "position", "basis", "n_fills", "buy_qty", "sell_qty")

    def __init__(self, owner: str) -> None:
        self.owner = owner
        self.position: int = 0
        self.basis: Fraction = Fraction(0)
        self.n_fills: int = 0
        self.buy_qty: int = 0
        self.sell_qty: int = 0

    def on_fill(self, side: Side, price: int, qty: int) -> None:
        """Apply one fill. ``side`` is the *owner's* side of the trade."""
        self.n_fills += 1
        px = Fraction(price)

        if side is Side.BUY:
            self.buy_qty += qty
            if self.position < 0:  # cover short first
                cover = min(qty, -self.position)
                self.basis -= self.avg_cost() * cover
                self.position += cover
                qty -= cover
            if qty:
                self.position += qty
                self.basis += px * qty
        else:
            self.sell_qty += qty
            if self.position > 0:  # close long first
                closed = min(qty, self.position)
                self.basis -= self.avg_cost() * closed
                self.position -= closed
                qty -= closed
            if qty:
                self.position -= qty  # flat or short
                self.basis += px * qty

        if self.position == 0:
            self.basis = Fraction(0)

    # ------------------------------------------------------------------ PnL
    def avg_cost(self) -> Fraction:
        if self.position == 0:
            return Fraction(0)
        return self.basis / abs(self.position)

    def unrealised(self, mark: int) -> Fraction:
        """Unrealised PnL at ``mark`` (works for long *and* short)."""
        if self.position == 0:
            return Fraction(0)
        return Fraction(self.position) * (Fraction(mark) - self.avg_cost())

    def total_pnl(self, cash: int, mark: int) -> Fraction:
        """Mark-to-market PnL: cash + position*mark (start state is zero)."""
        return Fraction(cash) + Fraction(self.position) * Fraction(mark)

    def realised(self, cash: int, mark: int) -> Fraction:
        return self.total_pnl(cash, mark) - self.unrealised(mark)

    @property
    def net_qty(self) -> int:
        return self.position

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Portfolio({self.owner}, pos={self.position}, basis={self.basis})"
