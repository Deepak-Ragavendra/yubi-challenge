"""Portfolio accounting: exact integer ledger + Fraction PnL split."""
from __future__ import annotations

from fractions import Fraction

from yubi_mm.core.types import Side
from yubi_mm.engine.accounting import Portfolio


class TestPositionTracking:
    def test_starts_flat(self):
        p = Portfolio("a")
        assert p.position == 0
        assert p.basis == 0
        assert p.avg_cost() == 0

    def test_buy_then_flat(self):
        p = Portfolio("a")
        p.on_fill(Side.BUY, 100, 10)
        assert p.position == 10
        assert p.avg_cost() == 100
        p.on_fill(Side.SELL, 110, 10)
        assert p.position == 0
        assert p.basis == 0  # flat resets basis exactly

    def test_short_position(self):
        p = Portfolio("a")
        p.on_fill(Side.SELL, 100, 10)
        assert p.position == -10
        assert p.avg_cost() == 100
        p.on_fill(Side.BUY, 90, 10)
        assert p.position == 0

    def test_cover_short_first_on_buy(self):
        p = Portfolio("a")
        p.on_fill(Side.SELL, 100, 10)  # short 10 @100
        p.on_fill(Side.BUY, 90, 4)  # cover 4 -> flat, then open long 0
        assert p.position == -6
        assert p.avg_cost() == 100
        p.on_fill(Side.BUY, 90, 6)
        assert p.position == 0
        assert p.basis == 0

    def test_close_long_first_on_sell(self):
        p = Portfolio("a")
        p.on_fill(Side.BUY, 100, 10)
        p.on_fill(Side.SELL, 110, 4)
        assert p.position == 6
        assert p.avg_cost() == 100  # avg cost unchanged by closing trade

    def test_averaging_increases_basis(self):
        p = Portfolio("a")
        p.on_fill(Side.BUY, 100, 10)
        p.on_fill(Side.BUY, 110, 10)
        assert p.position == 20
        assert p.avg_cost() == Fraction(105)


class TestPnLSplit:
    def test_realised_on_round_trip(self):
        p = Portfolio("a")
        p.on_fill(Side.BUY, 100, 10)
        p.on_fill(Side.SELL, 110, 10)
        # cash from the two trades: -1000 + 1100 = +100
        cash = -100 * 10 + 110 * 10
        assert p.total_pnl(cash, mark=110) == 100
        assert p.realised(cash, mark=110) == 100
        assert p.unrealised(110) == 0

    def test_unrealised_on_open_position(self):
        p = Portfolio("a")
        p.on_fill(Side.BUY, 100, 10)
        cash = -1000
        assert p.unrealised(105) == Fraction(50)
        assert p.total_pnl(cash, 105) == Fraction(50)
        assert p.realised(cash, 105) == 0

    def test_short_unrealised(self):
        p = Portfolio("a")
        p.on_fill(Side.SELL, 100, 10)
        cash = 1000
        # price dropping is a gain for a short
        assert p.unrealised(95) == Fraction(50)
        assert p.unrealised(105) == Fraction(-50)

    def test_split_sums_to_total_exactly(self):
        """realised + unrealised == total, with no float drift."""
        p = Portfolio("a")
        ops = [
            (Side.BUY, 100, 7),
            (Side.SELL, 103, 3),
            (Side.BUY, 99, 5),
            (Side.SELL, 101, 6),
            (Side.BUY, 104, 4),
        ]
        cash = 0
        for side, price, qty in ops:
            p.on_fill(side, price, qty)
            cash += price * qty if side is Side.SELL else -price * qty
        for mark in (95, 100, 101, 110):
            total = p.total_pnl(cash, mark)
            assert p.realised(cash, mark) + p.unrealised(mark) == total

    def test_pnl_is_exact_at_fractional_avg_cost(self):
        p = Portfolio("a")
        p.on_fill(Side.BUY, 100, 3)
        p.on_fill(Side.BUY, 101, 3)  # avg = 100.5 exactly
        assert p.avg_cost() == Fraction(201, 2)
        # 6 units marked 1.5 ticks above an exactly-fractional average cost
        assert p.unrealised(102) == 6 * (Fraction(102) - Fraction(201, 2))
        assert p.unrealised(102) == Fraction(9)

    def test_net_qty_property(self):
        p = Portfolio("a")
        p.on_fill(Side.SELL, 100, 5)
        assert p.net_qty == -5
        p.on_fill(Side.BUY, 100, 5)
        assert p.net_qty == 0
