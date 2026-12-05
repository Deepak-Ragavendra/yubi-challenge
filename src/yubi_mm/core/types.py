"""Primitive domain types for the market-making system.

Design note
-----------
All prices are stored as **integer ticks** and all quantities as integer units.
Currency conversion (`tick_size`) happens only at the reporting boundary.  This
makes the system's financial invariants *exactly* checkable:

* money conservation  -> integer ledger, sum(cash) == 0 exactly
* spread floor        -> integer comparison, no float rounding escape hatch
* tick alignment      -> free by construction (prices ARE ticks)
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Side(IntEnum):
    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY

    @property
    def sign(self) -> int:
        return int(self)


class Op(IntEnum):
    NEW = 1
    CANCEL = 2


class RejectReason(IntEnum):
    """Why an order command was refused. Counted for observability/tests."""

    OK = 0
    DUPLICATE_ID = 1
    NON_POSITIVE_PRICE = 2
    NON_POSITIVE_QTY = 3
    OUT_OF_COLLAR = 4
    UNKNOWN_ORDER = 5
    RATE_LIMITED = 6
    INVENTORY_CAP = 7
    KILL_SWITCH = 8
    TOO_MANY_OPEN_QUOTES = 9
    NO_LIQUIDITY = 10


@dataclass(slots=True)
class Order:
    """A resting or incoming limit order.  Price-time priority uses ``seq``."""

    order_id: str
    owner: str
    side: Side
    price: int
    qty: int
    ts_ms: int
    seq: int = 0
    remaining: int = 0

    def __post_init__(self) -> None:
        self.remaining = self.qty


@dataclass(frozen=True, slots=True)
class Fill:
    """An execution between a resting maker and an incoming taker."""

    fill_id: int
    ts_ms: int
    price: int
    qty: int
    maker_order_id: str
    taker_order_id: str
    maker_owner: str
    taker_owner: str
    aggressor: Side  # side of the *taker* (incoming) order


@dataclass(frozen=True, slots=True)
class BookTop:
    """Public top-of-book snapshot handed to agents."""

    ts_ms: int
    bid: int
    ask: int
    bid_sz: int
    ask_sz: int
    mid: float
    micro: float


@dataclass(slots=True)
class NewOrder:
    owner: str
    order_id: str
    side: Side
    price: int
    qty: int
    submit_ts_ms: int
    arrive_ts_ms: int = 0
    tag: str = ""


@dataclass(slots=True)
class CancelOrder:
    owner: str
    order_id: str
    submit_ts_ms: int
    arrive_ts_ms: int = 0
    tag: str = ""


Command = NewOrder | CancelOrder
