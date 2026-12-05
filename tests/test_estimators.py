"""Fair-value estimator and toxicity (VPIN) filters."""
from __future__ import annotations

from yubi_mm.core.types import BookTop, Fill, Side
from yubi_mm.mm.fair_value import FairValueEstimator
from yubi_mm.mm.toxicity import ToxicityEstimator


def _top(ts, bid=10_000, ask=10_006, bid_sz=5, ask_sz=5):
    total = bid_sz + ask_sz
    return BookTop(
        ts_ms=ts,
        bid=bid,
        ask=ask,
        bid_sz=bid_sz,
        ask_sz=ask_sz,
        mid=(bid + ask) / 2.0,
        micro=(bid * ask_sz + ask * bid_sz) / total,
    )


def _fill(qty, aggressor, ts=0, price=10_003):
    return Fill(
        fill_id=1,
        ts_ms=ts,
        price=price,
        qty=qty,
        maker_order_id="m",
        taker_order_id="t",
        maker_owner="m",
        taker_owner="t",
        aggressor=aggressor,
    )


class TestFairValue:
    def test_first_observation_seeds_estimate(self):
        f = FairValueEstimator()
        est = f.on_top(_top(0))
        assert est.fair == est.micro  # no drift before any signal builds
        assert f.last is est

    def test_fair_stays_within_band_of_mid(self):
        f = FairValueEstimator()
        est = f.on_top(_top(0, bid=10_000, ask=10_010))
        assert abs(est.fair - est.mid) <= max(2.0, est.spread)

    def test_sigma_is_capped(self):
        f = FairValueEstimator(sigma_cap=0.25)
        # violent reference-mid jumps
        for i in range(50):
            f.on_top(_top(i * 300, bid=10_000 + (i % 2) * 400,
                          ask=10_006 + (i % 2) * 400))
        assert f.last is not None
        assert f.last.sigma <= 0.25

    def test_sigma_low_in_quiet_market(self):
        f = FairValueEstimator(sigma_cap=0.25)
        for i in range(60):
            f.on_top(_top(i * 300))
        assert f.last.sigma < 0.02

    def test_sigma_rises_with_movement(self):
        quiet = FairValueEstimator(sigma_cap=0.25)
        for i in range(60):
            quiet.on_top(_top(i * 300))
        wild = FairValueEstimator(sigma_cap=0.25)
        for i in range(60):
            drift = 6 if (i // 4) % 2 == 0 else -6
            wild.on_top(_top(i * 300, bid=10_000 + drift * i // 4,
                             ask=10_006 + drift * i // 4))
        assert wild.last.sigma > quiet.last.sigma

    def test_single_spike_cannot_explode_sigma(self):
        """Per-sample returns are clipped: one gap is not 'volatility'."""
        f = FairValueEstimator(sigma_cap=1.0, max_sigma_return_ticks=8.0)
        for i in range(20):
            f.on_top(_top(i * 300))
        base = f.last.sigma
        f.on_top(_top(20 * 300, bid=50_000, ask=50_006))  # absurd gap
        assert f.last.sigma - base < 0.5

    def test_imbalance_extremes_are_bounded(self):
        f = FairValueEstimator()
        est = f.on_top(_top(0, bid_sz=10_000, ask_sz=1))
        assert -1.0 <= est.imbalance <= 1.0

    def test_flow_sign_follows_aggressor(self):
        def run(aggressor: Side) -> float:
            f = FairValueEstimator()
            f.on_top(_top(0))
            for i in range(1, 201):
                f.on_trade(_fill(50, aggressor), ts_ms=i)
                f.on_top(_top(i))
            assert f.last is not None
            return f.last.flow

        assert run(Side.BUY) > 0 > run(Side.SELL)

    def test_fair_is_deterministic(self):
        def run():
            f = FairValueEstimator()
            out = []
            for i in range(40):
                out.append(
                    f.on_top(_top(i * 250, bid=10_000 + (i % 3) * 2,
                                  ask=10_006 + (i % 3) * 2)).fair
                )
            return out

        assert run() == run()


class TestToxicity:
    def test_starts_at_zero(self):
        assert ToxicityEstimator().value == 0.0

    def test_balanced_flow_is_not_toxic(self):
        t = ToxicityEstimator(bucket_volume=100)
        for i in range(50):
            t.on_fill(_fill(10, Side.BUY if i % 2 == 0 else Side.SELL))
        assert t.value < 0.35

    def test_one_sided_flow_is_toxic(self):
        t = ToxicityEstimator(bucket_volume=100)
        for _ in range(50):
            t.on_fill(_fill(10, Side.BUY))
        assert t.value > 0.9

    def test_value_bounded_in_unit_interval(self):
        t = ToxicityEstimator(bucket_volume=50)
        for _ in range(300):
            t.on_fill(_fill(37, Side.BUY))
        assert 0.0 <= t.value <= 1.0

    def test_window_bounds_memory(self):
        t = ToxicityEstimator(bucket_volume=10, window=3)
        for _ in range(100):
            t.on_fill(_fill(10, Side.BUY))
        assert t.buckets_closed <= 3

    def test_invalid_config_rejected(self):
        import pytest

        with pytest.raises(ValueError):
            ToxicityEstimator(bucket_volume=0)
        with pytest.raises(ValueError):
            ToxicityEstimator(window=0)

    def test_deterministic(self):
        def run():
            t = ToxicityEstimator(bucket_volume=100)
            for i in range(80):
                t.on_fill(_fill(11, Side.BUY if i % 3 else Side.SELL))
            return t.value

        assert run() == run()
