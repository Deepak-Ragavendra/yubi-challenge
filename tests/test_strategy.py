"""Quoting strategy: spread floor, skew direction, headroom sizing.

These are the *construction* proofs behind the risk invariants: for every
reachable (inventory, exposure) state the produced quote cannot breach the
cap even if it fills completely.
"""
from __future__ import annotations

import itertools

from yubi_mm.mm.fair_value import FairEstimate
from yubi_mm.mm.strategy import QuotingParams, _side_size, compute_quotes


def _est(fair=10_000.0, mid=10_000.0, sigma=0.0, spread=6.0, micro=None):
    return FairEstimate(
        ts_ms=0,
        fair=fair,
        mid=mid,
        micro=micro if micro is not None else fair,
        spread=spread,
        sigma=sigma,
        imbalance=0.0,
        flow=0.0,
        ofi=0.0,
    )


class TestSpreadConstruction:
    def test_baseline_two_sided(self):
        q = compute_quotes(_est(), 0.0, 0, 0, 0, 40, QuotingParams())
        assert q.two_sided
        assert q.bid < q.ask

    def test_quoted_spread_never_below_twice_half(self):
        """Rounding must move quotes *apart*, never together."""
        params = QuotingParams()
        for sigma in (0.0, 0.05, 0.15, 0.25):
            for tox in (0.0, 0.3, 0.7):
                for inv in (-40, -7, 0, 13, 40):
                    q = compute_quotes(
                        _est(sigma=sigma), tox, inv, 0, 0, 40, params
                    )
                    if q.two_sided:
                        assert q.ask - q.bid >= 2 * q.half_spread - 1e-9, (
                            sigma, tox, inv, q
                        )

    def test_half_spread_bounded(self):
        params = QuotingParams()
        q = compute_quotes(_est(sigma=10.0), 5.0, 0, 0, 0, 40, params)
        assert q.half_spread <= params.max_half_spread

    def test_toxicity_widens_spread(self):
        tight = compute_quotes(_est(), 0.0, 0, 0, 0, 40, QuotingParams())
        wide = compute_quotes(_est(), 0.6, 0, 0, 0, 40, QuotingParams())
        assert wide.half_spread > tight.half_spread

    def test_fee_buffer_floor(self):
        """Even a dead-calm book quotes wide enough to pay the venue fee."""
        params = QuotingParams()
        q = compute_quotes(_est(sigma=0.0), 0.0, 0, 0, 0, 40, params)
        assert q.half_spread >= params.fee_buffer_ticks

    def test_quotes_stay_near_mid(self):
        params = QuotingParams()
        q = compute_quotes(_est(fair=10_500.0), 0.0, 0, 0, 0, 40, params)
        assert q.bid >= 10_000 - params.max_drift_from_mid
        assert q.ask <= 10_000 + params.max_drift_from_mid

    def test_never_crosses_on_wild_fair(self):
        for fair in (1.0, 5_000.0, 10_000.0, 9_999_999.0):
            q = compute_quotes(_est(fair=fair), 0.0, 0, 0, 0, 40, QuotingParams())
            assert q.bid is None or q.ask is None or q.bid < q.ask


class TestInventorySkew:
    """Skew must lean the quote *toward* liquidating the position.

    Note on integer ticks: the reservation moves by ``skew`` while the
    half-spread also widens by ``inv_half_k * base * |q|/q_max``.  On the
    inner side those partially cancel, so at partial inventory the move can
    be sub-tick and round away.  The properties that always hold are the
    sign of the skew, the direction of the quote *midpoint*, and a strict
    move on both sides at full inventory.
    """

    def test_positive_inventory_pushes_quotes_down(self):
        flat = compute_quotes(_est(), 0.0, 0, 0, 0, 40, QuotingParams())
        long_ = compute_quotes(_est(), 0.0, 30, 0, 0, 40, QuotingParams())
        assert long_.skew > 0
        # the whole quote leans down: midpoint, bid and (weakly) ask
        assert (long_.bid + long_.ask) / 2 < (flat.bid + flat.ask) / 2
        assert long_.bid < flat.bid
        assert long_.ask <= flat.ask

    def test_negative_inventory_pushes_quotes_up(self):
        flat = compute_quotes(_est(), 0.0, 0, 0, 0, 40, QuotingParams())
        short = compute_quotes(_est(), 0.0, -30, 0, 0, 40, QuotingParams())
        assert short.skew < 0
        assert (short.bid + short.ask) / 2 > (flat.bid + flat.ask) / 2
        assert short.ask > flat.ask
        assert short.bid >= flat.bid

    def test_full_inventory_moves_quotes_strictly(self):
        """Near the cap the skew dominates the widening on the outer side;
        at the cap the inner side moves too (the other side has no headroom
        left and is correctly omitted rather than oversized)."""
        flat = compute_quotes(_est(), 0.0, 0, 0, 0, 40, QuotingParams())

        long_ = compute_quotes(_est(), 0.0, 36, 0, 0, 40, QuotingParams())
        assert long_.bid < flat.bid
        assert (long_.bid + long_.ask) / 2 < (flat.bid + flat.ask) / 2

        at_cap = compute_quotes(_est(), 0.0, 40, 0, 0, 40, QuotingParams())
        assert at_cap.bid is None  # no headroom left to buy
        assert at_cap.ask < flat.ask  # but the sell side leans in

        short = compute_quotes(_est(), 0.0, -36, 0, 0, 40, QuotingParams())
        assert short.ask > flat.ask
        assert (short.bid + short.ask) / 2 > (flat.bid + flat.ask) / 2

        at_floor = compute_quotes(_est(), 0.0, -40, 0, 0, 40, QuotingParams())
        assert at_floor.ask is None
        assert at_floor.bid > flat.bid

    def test_inventory_widens_half_spread(self):
        params = QuotingParams()
        flat = compute_quotes(_est(), 0.0, 0, 0, 0, 40, params)
        loaded = compute_quotes(_est(), 0.0, 40, 0, 0, 40, params)
        assert loaded.half_spread > flat.half_spread

    def test_skew_is_zero_at_flat(self):
        q = compute_quotes(_est(), 0.0, 0, 0, 0, 40, QuotingParams())
        assert q.skew == 0.0


class TestHeadroomSizing:
    """No sequence of fills can breach the cap - proved by enumeration."""

    def test_buy_worst_case_respects_cap(self):
        params = QuotingParams()
        for inv, exp in itertools.product(range(-40, 41), range(0, 41)):
            size = _side_size(inv, exp, True, 40, params)
            if size > 0:
                assert inv + exp + size <= 40, (inv, exp, size)

    def test_sell_worst_case_respects_cap(self):
        params = QuotingParams()
        for inv, exp in itertools.product(range(-40, 41), range(0, 41)):
            size = _side_size(inv, exp, False, 40, params)
            if size > 0:
                assert inv - exp - size >= -40, (inv, exp, size)

    def test_zero_headroom_means_zero_size(self):
        params = QuotingParams()
        assert _side_size(40, 0, True, 40, params) == 0
        assert _side_size(-40, 0, False, 40, params) == 0
        assert _side_size(35, 5, True, 40, params) == 0

    def test_reducing_side_keeps_full_size(self):
        """Asymmetry: the unwind side must not shrink, or we can never exit."""
        params = QuotingParams()
        # long 30: the SELL reduces, the BUY adds
        assert _side_size(30, 0, False, 40, params) == params.base_size
        assert _side_size(30, 0, True, 40, params) < params.base_size
        # short 30: mirrored
        assert _side_size(-30, 0, True, 40, params) == params.base_size
        assert _side_size(-30, 0, False, 40, params) < params.base_size

    def test_reducing_side_still_respects_headroom(self):
        params = QuotingParams()
        # long 38: selling *reduces*, so it keeps full size - the binding
        # headroom (40 + 38 - 1 = 77) is on the wrong side to matter
        assert _side_size(38, 1, False, 40, params) == params.base_size
        # buying *adds*: headroom is 40 - (38 + 1) = 1, and the inventory
        # shrink already limits it to 0
        assert _side_size(38, 1, True, 40, params) == 0
        assert _side_size(38, 1, True, 40, params) <= 1

    def test_compute_quotes_sizes_respect_cap(self):
        params = QuotingParams()
        for inv, eb, es in itertools.product(
            (-40, -20, 0, 20, 40), (0, 10, 20), (0, 10, 20)
        ):
            q = compute_quotes(_est(), 0.0, inv, eb, es, 40, params)
            if q.bid is not None:
                assert inv + eb + q.bid_sz <= 40
            if q.ask is not None:
                assert inv - es - q.ask_sz >= -40

    def test_no_headroom_yields_no_quote(self):
        params = QuotingParams()
        # long at the cap with buy exposure: nothing left to buy
        q = compute_quotes(_est(), 0.0, 40, 0, 0, 40, params)
        assert q.bid is None
        assert q.ask is not None  # the reducing side still works
        # both sides exhausted
        q2 = compute_quotes(_est(), 0.0, 40, 0, 100, 40, params)
        assert q2.bid is None and q2.ask is None
        assert q2.reason == "no_headroom"


class TestCollarGuards:
    def test_quotes_clamped_into_collar(self):
        params = QuotingParams()
        q = compute_quotes(_est(fair=5.0), 0.0, 0, 0, 0, 40, params,
                           collar_low=1, collar_high=100)
        assert q.bid >= 1 and q.ask <= 100

    def test_invalid_max_inventory_rejected(self):
        import pytest

        with pytest.raises(ValueError):
            compute_quotes(_est(), 0.0, 0, 0, 0, 0, QuotingParams())
