"""Quoting strategy: reservation price, inventory skew, toxicity widening.

Formulation (Avellaneda-Stoikov 2008 / Guéant-Lehalle-Fernandez-Tapia 2013,
adapted to integer ticks):

* expected move over the quoting horizon   ``v = sigma * sqrt(T)``   [ticks]
* half-spread   ``h = max(base + k_vol * v, min, fee_buffer) * (1 + k_tox * VPIN)
                   + k_inv_half * base * |q| / q_max``
* reservation   ``r = fair - skew``,  ``skew = (q / q_max) * (inv_skew_floor +
                   k_inv_skew * v)``  ->  positive inventory pushes quotes down
  (encouraging sales), negative inventory pushes them up.  The floor keeps
  this meaningful in calm markets where ``v`` is small.
* bid ``= floor(r - h)``, ask ``= ceil(r + h)`` - rounding always moves the
  quotes *apart*, so the quoted spread can never fall below ``2h``.

Sizing is headroom-aware **and asymmetric**: the side that reduces |inventory|
keeps full size while the side that would add to the position shrinks with
|inventory|.  Combined with the worst-case headroom cap, **no sequence of
fills can breach the inventory cap** - the risk invariant holds by
construction, not by hope.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..mm.fair_value import FairEstimate


@dataclass(frozen=True, slots=True)
class QuotingParams:
    # --- spread construction
    base_half_spread: float = 3.0
    min_half_spread: float = 1.0
    vol_scale: float = 0.5  # weight on expected volatility move
    horizon_ms: int = 3_000
    fee_buffer_ticks: float = 3.0  # 2 * venue fee + 1 tick of edge
    # hard bounds: a thin/gappy book can never manufacture an unbounded
    # spread, and quotes can never drift arbitrarily far from the mid
    max_vol_move_ticks: float = 6.0
    max_half_spread: float = 9.0
    max_drift_from_mid: float = 12.0
    # --- adverse-selection defence
    toxicity_widen_k: float = 3.5
    toxicity_pull_level: float = 0.72
    toxicity_cool_ms: int = 500
    # --- inventory management
    inv_skew_k: float = 1.0
    inv_skew_floor: float = 4.0  # ticks of skew at full inventory, calm market
    inv_half_k: float = 1.0
    # --- quote lifecycle
    requote_threshold_ticks: float = 1.5
    max_quote_age_ms: int = 700
    # if no *other* participant quotes two-sided for this long, withdraw:
    # our own liquidity must never become the market's only reference
    solo_standdown_ms: int = 400
    # --- sizing
    base_size: int = 6


@dataclass(frozen=True, slots=True)
class Quote:
    bid: int | None
    ask: int | None
    bid_sz: int
    ask_sz: int
    half_spread: float
    skew: float
    fair: float
    reason: str

    @property
    def two_sided(self) -> bool:
        return self.bid is not None and self.ask is not None


def _side_size(
    inventory: int,
    exposure: int,
    side_is_buy: bool,
    max_inventory: int,
    params: QuotingParams,
) -> int:
    """Headroom-aware size for one side (worst-case fill is respected).

    Sizing is *asymmetric*: the side that reduces |inventory| keeps full size
    so the position can actually be worked back to flat, while the side that
    would add to a growing position shrinks with |inventory|.  Shrinking both
    sides would leave the agent unable to unwind - it would simply stop
    quoting instead of correcting.
    """
    if side_is_buy:
        # worst-case high after a full fill: inventory + exposure + size
        headroom = max_inventory - (inventory + exposure)
        reduces = inventory < 0
    else:
        # worst-case low after a full fill: inventory - exposure - size
        headroom = max_inventory + (inventory - exposure)
        reduces = inventory > 0
    if headroom <= 0:
        return 0
    inv_frac = abs(inventory) / max(1, max_inventory)
    if reduces:
        size = params.base_size
    else:
        size = round(params.base_size * max(0.0, 1.0 - inv_frac))
    return max(0, min(size, headroom))


def compute_quotes(
    est: FairEstimate,
    toxicity: float,
    inventory: int,
    exposure_buy: int,
    exposure_sell: int,
    max_inventory: int,
    params: QuotingParams,
    collar_low: int = 1,
    collar_high: int = 10_000_000,
) -> Quote:
    """Produce the desired two-sided quote (or a pull decision)."""
    if max_inventory <= 0:
        raise ValueError("max_inventory must be positive")

    sigma_horizon = max(0.0, est.sigma * math.sqrt(params.horizon_ms))
    vol_term = params.vol_scale * min(sigma_horizon, params.max_vol_move_ticks)

    half = params.base_half_spread + vol_term
    half = max(half, params.min_half_spread, params.fee_buffer_ticks)
    half *= 1.0 + params.toxicity_widen_k * max(0.0, toxicity)
    half += params.inv_half_k * params.base_half_spread * (
        abs(inventory) / max_inventory
    )
    # hard cap: adversarial widening is bounded so the agent can never quote
    # itself into an unbounded price walk
    half = min(half, params.max_half_spread)
    half = max(half, params.min_half_spread)

    inv_frac = inventory / max_inventory
    # A floor keeps mean-reversion meaningful even when the volatility
    # estimate is small: a calm market still needs inventory control.
    skew = inv_frac * (params.inv_skew_floor + params.inv_skew_k * sigma_horizon)
    reservation = est.fair - skew

    # Keep the *reservation* near the observed mid and build the quotes from
    # it.  Clamping bid/ask after construction (the previous approach) could
    # push one side past mid - or past the collar - and cross the book or
    # compress the spread below the fee floor.  The band leaves room for the
    # full half-spread so the spread floor survives the clamp.
    mid = est.mid
    band = params.max_drift_from_mid - half
    if band >= 0:
        reservation = max(mid - band, min(mid + band, reservation))
    else:
        # half-spread wider than the drift budget (degenerate params):
        # centre on mid rather than quote an unbounded distance away
        reservation = mid

    bid = math.floor(reservation - half)
    ask = math.ceil(reservation + half)

    # Venue collar is a hard constraint: an out-of-collar quote is rejected
    # by the exchange, so it is applied last and is authoritative.
    bid = max(bid, collar_low)
    ask = min(ask, collar_high)
    if ask <= bid:
        # Degenerate: the collar excludes the mid band entirely (mid is
        # itself outside the collar).  Quote the valid one-tick market
        # nearest mid instead of producing a crossing or out-of-collar pair.
        if collar_high <= collar_low:
            bid = ask = collar_low  # single-tick collar: no spread exists
        elif mid >= collar_high:
            bid, ask = collar_high - 1, collar_high
        else:
            bid, ask = collar_low, collar_low + 1

    bid_sz = _side_size(inventory, exposure_buy, True, max_inventory, params)
    ask_sz = _side_size(inventory, exposure_sell, False, max_inventory, params)
    if bid_sz <= 0:
        bid = None
    if ask_sz <= 0:
        ask = None

    reason = "ok"
    if bid is None and ask is None:
        reason = "no_headroom"
    return Quote(
        bid=bid,
        ask=ask,
        bid_sz=bid_sz,
        ask_sz=ask_sz,
        half_spread=half,
        skew=skew,
        fair=est.fair,
        reason=reason,
    )
