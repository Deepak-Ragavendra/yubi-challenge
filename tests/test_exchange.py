"""Exchange: validation, matching, cash ledger, lifecycle status."""
from __future__ import annotations

import random

from yubi_mm.core.exchange import EXCHANGE_OWNER, Exchange
from yubi_mm.core.types import CancelOrder, NewOrder, RejectReason, Side


def _new(oid, owner, side, price, qty, ts=0, arrive=None):
    return NewOrder(
        owner=owner,
        order_id=oid,
        side=side,
        price=price,
        qty=qty,
        submit_ts_ms=ts,
        arrive_ts_ms=ts if arrive is None else arrive,
    )


def _cancel(oid, owner, ts=0, arrive=None):
    return CancelOrder(
        owner=owner,
        order_id=oid,
        submit_ts_ms=ts,
        arrive_ts_ms=ts if arrive is None else arrive,
    )


class TestValidation:
    def test_duplicate_id_rejected(self):
        ex = Exchange()
        assert ex.submit(_new("a1", "x", Side.BUY, 100, 5)) == []
        fills = ex.submit(_new("a1", "x", Side.BUY, 100, 5))
        assert fills == []
        assert ex.rejects[RejectReason.DUPLICATE_ID] == 1
        # the first order is untouched
        assert ex.book.orders["a1"].remaining == 5

    def test_non_positive_qty_rejected(self):
        ex = Exchange()
        assert ex.submit(_new("a1", "x", Side.BUY, 100, 0)) == []
        assert ex.rejects[RejectReason.NON_POSITIVE_QTY] == 1

    def test_non_positive_price_rejected(self):
        ex = Exchange()
        assert ex.submit(_new("a1", "x", Side.BUY, 0, 5)) == []
        assert ex.rejects[RejectReason.NON_POSITIVE_PRICE] == 1

    def test_out_of_collar_rejected(self):
        ex = Exchange(collar_low=10, collar_high=200)
        assert ex.submit(_new("lo", "x", Side.BUY, 9, 5)) == []
        assert ex.submit(_new("hi", "x", Side.BUY, 201, 5)) == []
        assert ex.rejects[RejectReason.OUT_OF_COLLAR] == 2
        assert ex.submit(_new("ok", "x", Side.BUY, 10, 5)) == []

    def test_cancel_unknown_order_rejected(self):
        ex = Exchange()
        order, reason = ex.cancel(_cancel("ghost", "x"))
        assert order is None
        assert reason == RejectReason.UNKNOWN_ORDER
        assert ex.rejects[RejectReason.UNKNOWN_ORDER] == 1

    def test_cancel_is_idempotent(self):
        ex = Exchange()
        ex.submit(_new("a1", "x", Side.BUY, 100, 5))
        order, reason = ex.cancel(_cancel("a1", "x"))
        assert order is not None and reason == RejectReason.OK
        # second cancel: known id, nothing resting -> OK, not a rejection
        order, reason = ex.cancel(_cancel("a1", "x"))
        assert order is None and reason == RejectReason.OK
        assert ex.rejects[RejectReason.UNKNOWN_ORDER] == 0
        assert ex.status["a1"] == "cancelled"


class TestMatching:
    def test_immediate_cross_fills_at_maker_price(self):
        ex = Exchange()
        ex.submit(_new("m1", "m", Side.SELL, 100, 5))
        fills = ex.submit(_new("t1", "t", Side.BUY, 105, 5))
        assert len(fills) == 1
        # taker pays the *maker's* price, not its own limit
        assert fills[0].price == 100
        assert fills[0].aggressor is Side.BUY
        assert fills[0].maker_owner == "m" and fills[0].taker_owner == "t"
        assert ex.status["m1"] == "filled" and ex.status["t1"] == "filled"

    def test_partial_taker_rests_remainder(self):
        ex = Exchange()
        ex.submit(_new("m1", "m", Side.SELL, 100, 3))
        fills = ex.submit(_new("t1", "t", Side.BUY, 100, 10))
        assert len(fills) == 1 and fills[0].qty == 3
        assert ex.status["t1"] == "resting"
        assert ex.book.orders["t1"].remaining == 7
        assert ex.order_qty["t1"] == 10

    def test_taker_order_never_rests_when_fully_filled(self):
        ex = Exchange()
        ex.submit(_new("m1", "m", Side.SELL, 100, 5))
        ex.submit(_new("t1", "t", Side.BUY, 100, 5))
        assert "t1" not in ex.book.orders
        assert ex.status["t1"] == "filled"

    def test_no_double_fill_on_rapid_resubmission(self):
        ex = Exchange()
        ex.submit(_new("m1", "m", Side.SELL, 100, 5))
        ex.submit(_new("t1", "t", Side.BUY, 100, 5))
        # repeat attack with a *different* id: m1 is gone, nothing to fill
        fills = ex.submit(_new("t2", "t", Side.BUY, 100, 5))
        assert fills == []
        assert ex.executed_qty["m1"] == 5
        assert ex.order_qty["m1"] == 5


class TestCashLedger:
    def test_buyer_pays_seller_receives(self):
        ex = Exchange(fee_ticks=0)
        ex.submit(_new("m1", "m", Side.SELL, 100, 5))
        ex.submit(_new("t1", "t", Side.BUY, 100, 5))
        assert ex.cash["t"] == -500
        assert ex.cash["m"] == 500
        assert ex.total_cash() == 0

    def test_fees_accrue_to_venue(self):
        ex = Exchange(fee_ticks=1)
        ex.submit(_new("m1", "m", Side.SELL, 100, 5))
        ex.submit(_new("t1", "t", Side.BUY, 100, 5))
        # both sides pay 1 tick x 5 units, venue keeps it
        assert ex.cash[EXCHANGE_OWNER] == 10
        assert ex.cash["t"] == -500 - 5
        assert ex.cash["m"] == 500 - 5
        assert ex.total_cash() == 0

    def test_zero_sum_after_random_operation_stream(self):
        """Money conservation holds for *any* sequence, not just tidy ones."""
        ex = Exchange(fee_ticks=1)
        rng = random.Random(20261203)
        live: list[tuple[str, str]] = []
        for i in range(400):
            if live and rng.random() < 0.35:
                owner, oid = live.pop(rng.randrange(len(live)))
                ex.cancel(_cancel(oid, owner, ts=i))
            else:
                owner = rng.choice(["a", "b", "c", "d"])
                side = Side.BUY if rng.random() < 0.5 else Side.SELL
                oid = f"{owner}#{i}"
                ex.submit(
                    _new(oid, owner, side, rng.randint(95, 105),
                         rng.randint(1, 6), ts=i)
                )
                if oid in ex.book.orders:
                    live.append((owner, oid))
            assert ex.total_cash() == 0, f"ledger broke at op {i}"
            for oid, qty in ex.order_qty.items():
                assert ex.executed_qty[oid] <= qty, f"double-fill on {oid}"

    def test_last_price_prefers_trade_then_top(self):
        ex = Exchange()
        assert ex.last_price() is None
        ex.submit(_new("b1", "x", Side.BUY, 99, 5))
        ex.submit(_new("a1", "x", Side.SELL, 101, 5))
        assert ex.last_price() == 100  # mid of a quote-only book
        ex.submit(_new("t1", "y", Side.BUY, 101, 5))
        assert ex.last_price() == 101  # the actual trade


class TestCancelAll:
    def test_cancel_all_only_touches_owner(self):
        ex = Exchange()
        ex.submit(_new("b1", "x", Side.BUY, 100, 5))
        ex.submit(_new("b2", "y", Side.BUY, 99, 5))
        ex.submit(_new("a1", "x", Side.SELL, 110, 5))
        cancelled = ex.cancel_all("x")
        assert sorted(o.order_id for o in cancelled) == ["a1", "b1"]
        assert ex.status["b1"] == "cancelled" and ex.status["a1"] == "cancelled"
        assert ex.status["b2"] == "resting"
        assert len(ex.book.resting_orders("x")) == 0
        assert len(ex.book.resting_orders("y")) == 1
