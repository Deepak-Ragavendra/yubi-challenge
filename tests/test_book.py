"""Limit order book: price-time priority, self-trade prevention, views."""
from __future__ import annotations

import random

from yubi_mm.core.book import LimitOrderBook
from yubi_mm.core.types import Order, Side


def _add(book, oid, owner, side, price, qty, seq=None):
    order = Order(
        order_id=oid, owner=owner, side=side, price=price, qty=qty, ts_ms=0
    )
    if seq is not None:
        order.seq = seq
    else:
        order.seq = book.next_seq
    book.add(order)
    return order


class TestBestPriceMaintenance:
    def test_empty_book(self):
        book = LimitOrderBook()
        assert book.best_bid is None and book.best_ask is None
        assert book.top(0) is None
        assert len(book) == 0

    def test_one_sided_book_has_no_top(self):
        book = LimitOrderBook()
        _add(book, "b1", "x", Side.BUY, 100, 5)
        # a top needs both sides
        assert book.top(0) is None
        assert book.best_bid == 100 and book.best_ask is None

    def test_best_updates_on_add_and_remove(self):
        book = LimitOrderBook()
        _add(book, "b1", "x", Side.BUY, 100, 5)
        _add(book, "b2", "x", Side.BUY, 105, 5)
        _add(book, "a1", "x", Side.SELL, 110, 5)
        _add(book, "a2", "x", Side.SELL, 108, 5)
        assert (book.best_bid, book.best_ask) == (105, 108)

        book.remove("b2")
        assert book.best_bid == 100
        book.remove("a2")
        assert book.best_ask == 110
        book.remove("b1")
        book.remove("a1")
        assert book.best_bid is None and book.best_ask is None

    def test_remove_unknown_is_noop(self):
        book = LimitOrderBook()
        assert book.remove("nope") is None
        assert book.version == 0

    def test_version_bumps_on_structural_change(self):
        book = LimitOrderBook()
        v0 = book.version
        _add(book, "b1", "x", Side.BUY, 100, 5)
        assert book.version > v0
        v1 = book.version
        book.remove("b1")
        assert book.version > v1


class TestPriceTimePriority:
    def test_better_price_fills_first(self):
        book = LimitOrderBook()
        # later arrival, but better price must win
        _add(book, "worse", "m", Side.SELL, 102, 5, seq=1)
        _add(book, "better", "m", Side.SELL, 100, 5, seq=2)
        pairs, remaining = book.execute(Side.BUY, 105, "t", 5)
        assert remaining == 0
        assert pairs[0][0].order_id == "better"

    def test_same_price_earlier_seq_fills_first(self):
        book = LimitOrderBook()
        _add(book, "first", "m1", Side.SELL, 100, 5, seq=1)
        _add(book, "second", "m2", Side.SELL, 100, 5, seq=2)
        pairs, _ = book.execute(Side.BUY, 100, "t", 5)
        assert pairs[0][0].order_id == "first"
        assert pairs[0][1] == 5

    def test_partial_fill_leaves_remainder(self):
        book = LimitOrderBook()
        _add(book, "m1", "m", Side.SELL, 100, 10, seq=1)
        pairs, remaining = book.execute(Side.BUY, 100, "t", 4)
        assert remaining == 0
        assert pairs == [(book.orders["m1"], 4)]
        assert book.orders["m1"].remaining == 6
        assert book.best_ask == 100

    def test_overfill_consumes_multiple_levels(self):
        book = LimitOrderBook()
        _add(book, "l1", "m1", Side.SELL, 100, 3, seq=1)
        _add(book, "l2", "m2", Side.SELL, 101, 3, seq=2)
        _add(book, "l3", "m3", Side.SELL, 102, 3, seq=3)
        pairs, remaining = book.execute(Side.BUY, 102, "t", 7)
        assert remaining == 0
        assert [p[0].order_id for p in pairs] == ["l1", "l2", "l3"]
        assert [p[1] for p in pairs] == [3, 3, 1]
        # fully filled levels are evicted
        assert 100 not in book.asks and 101 not in book.asks
        assert book.best_ask == 102

    def test_no_cross_no_fill(self):
        book = LimitOrderBook()
        _add(book, "m1", "m", Side.SELL, 110, 5)
        pairs, remaining = book.execute(Side.BUY, 105, "t", 5)
        assert pairs == [] and remaining == 5
        assert len(book) == 1


class TestSelfTradePrevention:
    def test_own_orders_skipped_matching_continues_deeper(self):
        book = LimitOrderBook()
        _add(book, "mine", "mm", Side.SELL, 100, 5, seq=1)
        _add(book, "theirs", "other", Side.SELL, 101, 5, seq=2)
        # incoming buy from "mm" must not fill "mm"'s own ask at 100
        pairs, remaining = book.execute(Side.BUY, 105, "mm", 10)
        assert remaining == 5
        assert [p[0].order_id for p in pairs] == ["theirs"]
        # own order kept its queue position untouched
        assert book.orders["mine"].remaining == 5
        assert book.best_ask == 100

    def test_whole_level_ours_steps_to_next(self):
        book = LimitOrderBook()
        _add(book, "mine1", "mm", Side.SELL, 100, 5, seq=1)
        _add(book, "mine2", "mm", Side.SELL, 100, 5, seq=2)
        _add(book, "theirs", "other", Side.SELL, 101, 5, seq=3)
        pairs, remaining = book.execute(Side.BUY, 101, "mm", 5)
        assert remaining == 0
        assert [p[0].order_id for p in pairs] == ["theirs"]
        assert book.orders["mine1"].remaining == 5
        assert book.orders["mine2"].remaining == 5

    def test_no_counterparty_at_all(self):
        book = LimitOrderBook()
        _add(book, "mine", "mm", Side.SELL, 100, 5)
        pairs, remaining = book.execute(Side.BUY, 105, "mm", 5)
        assert pairs == [] and remaining == 5


class TestReferenceViews:
    def test_top_excluding_own_orders(self):
        book = LimitOrderBook()
        _add(book, "mm-bid", "mm", Side.BUY, 100, 5)
        _add(book, "mm-ask", "mm", Side.SELL, 110, 5)
        _add(book, "pub-bid", "p", Side.BUY, 98, 4)
        _add(book, "pub-ask", "p", Side.SELL, 112, 6)

        pub = book.top_excluding(0, frozenset({"mm"}))
        assert pub is not None
        # excluding our own quotes *widens* the reference on both sides
        assert (pub.bid, pub.ask) == (98, 112)

        full = book.top(0)
        assert (full.bid, full.ask) == (100, 110)

    def test_top_excluding_none_when_only_own(self):
        # The self-anchoring regression: if the participant is the only
        # two-sided quote, its reference must be None, not its own spread.
        book = LimitOrderBook()
        _add(book, "mm-bid", "mm", Side.BUY, 100, 5)
        _add(book, "mm-ask", "mm", Side.SELL, 110, 5)
        assert book.top(0) is not None
        assert book.top_excluding(0, frozenset({"mm"})) is None

    def test_top_excluding_one_sided_public(self):
        book = LimitOrderBook()
        _add(book, "mm-ask", "mm", Side.SELL, 110, 5)
        _add(book, "pub-bid", "p", Side.BUY, 98, 4)
        # public has only a bid -> no two-sided reference
        assert book.top_excluding(0, frozenset({"mm"})) is None

    def test_top_excluding_size_ignores_own_qty(self):
        book = LimitOrderBook()
        _add(book, "mm-ask", "mm", Side.SELL, 104, 50)
        _add(book, "pub-ask", "p", Side.SELL, 104, 6)
        _add(book, "pub-bid", "p", Side.BUY, 100, 4)
        pub = book.top_excluding(0, frozenset({"mm"}))
        assert pub is not None
        assert pub.ask == 104 and pub.ask_sz == 6  # not 56


class TestQuotes:
    def test_micro_price_is_size_weighted(self):
        book = LimitOrderBook()
        _add(book, "b", "x", Side.BUY, 100, 1)
        _add(book, "a", "x", Side.SELL, 102, 3)
        # (100*3 + 102*1) / 4 = 100.5
        assert abs(book.micro_price() - 100.5) < 1e-9

    def test_depth_levels(self):
        book = LimitOrderBook()
        _add(book, "b1", "x", Side.BUY, 100, 2)
        _add(book, "b2", "x", Side.BUY, 99, 3)
        _add(book, "a1", "x", Side.SELL, 101, 4)
        assert book.depth(Side.BUY) == [(100, 2), (99, 3)]
        assert book.depth(Side.SELL) == [(101, 4)]

    def test_resting_orders_by_owner(self):
        book = LimitOrderBook()
        _add(book, "b1", "x", Side.BUY, 100, 2)
        _add(book, "b2", "y", Side.BUY, 99, 3)
        assert len(book.resting_orders()) == 2
        assert [o.order_id for o in book.resting_orders("x")] == ["b1"]


class TestDeterminism:
    def test_same_insert_order_same_priority(self):
        def build():
            book = LimitOrderBook()
            rng = random.Random(7)
            for i in range(200):
                side = Side.BUY if rng.random() < 0.5 else Side.SELL
                _add(book, f"o{i}", f"own{i % 3}", side, rng.randint(95, 105),
                     rng.randint(1, 5))
            return book

        b1, b2 = build(), build()
        p1, r1 = b1.execute(Side.BUY, 105, "t", 25)
        p2, r2 = b2.execute(Side.BUY, 105, "t", 25)
        assert r1 == r2
        assert [(p.order_id, q) for p, q in p1] == [
            (p.order_id, q) for p, q in p2
        ]
