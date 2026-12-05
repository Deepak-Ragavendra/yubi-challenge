"""Risk manager: kill switch, inventory gate, rate limit, quote cap."""
from __future__ import annotations

from yubi_mm.core.types import RejectReason, Side
from yubi_mm.mm.risk import RiskLimits, RiskManager


def _rm(**kw) -> RiskManager:
    return RiskManager(RiskLimits(**kw))


class TestKillSwitch:
    def test_first_mark_baselines_start_equity(self):
        rm = _rm()
        assert rm.mark(0, 10_000) is False
        assert rm.start_equity == 10_000

    def test_no_trip_below_threshold(self):
        rm = _rm(max_loss_ticks=3_000)
        rm.mark(0, 10_000)
        assert rm.mark(100, 7_001) is False
        assert not rm.killed

    def test_trips_at_threshold(self):
        rm = _rm(max_loss_ticks=3_000)
        rm.mark(0, 10_000)
        assert rm.mark(100, 7_000) is True
        assert rm.killed
        assert rm.kill_ts == 100
        assert rm.kill_reason == "max_loss"

    def test_arms_only_once(self):
        rm = _rm(max_loss_ticks=3_000)
        rm.mark(0, 10_000)
        assert rm.mark(100, 7_000) is True
        assert rm.mark(200, 6_000) is False  # already killed: no re-arm
        assert rm.kill_ts == 100

    def test_recovery_does_not_disarm(self):
        rm = _rm(max_loss_ticks=3_000)
        rm.mark(0, 10_000)
        assert rm.mark(100, 7_000) is True
        rm.mark(200, 20_000)
        assert rm.killed  # permanent until restart

    def test_drawdown_is_measured_from_start_equity(self):
        rm = _rm(max_loss_ticks=3_000)
        rm.mark(0, 10_000)
        rm.mark(50, 50_000)  # big run-up
        # the switch guards *start* equity: a pull-back that stays above the
        # starting balance is not a loss of capital we ever had at risk
        assert rm.mark(100, 46_500) is False
        assert not rm.killed
        # 3,000 below the starting balance trips it
        assert rm.mark(200, 7_000) is True
        assert rm.kill_ts == 200

    def test_max_seen_loss_tracked(self):
        rm = _rm(max_loss_ticks=3_000)
        rm.mark(0, 10_000)
        rm.mark(10, 9_000)
        rm.mark(20, 9_500)
        assert rm.max_seen_loss == 1_000


class TestInventoryGate:
    def test_buy_rejected_when_would_breach_cap(self):
        rm = _rm(max_inventory=40)
        ok, reason = rm.check_new(0, Side.BUY, 6, inventory=35,
                                  exposure_buy=0, exposure_sell=0,
                                  open_quotes=0)
        assert not ok and reason == RejectReason.INVENTORY_CAP

    def test_buy_allowed_at_exact_cap_boundary(self):
        rm = _rm(max_inventory=40)
        ok, reason = rm.check_new(0, Side.BUY, 5, inventory=35,
                                  exposure_buy=0, exposure_sell=0,
                                  open_quotes=0)
        assert ok, reason

    def test_exposure_counts_toward_cap(self):
        rm = _rm(max_inventory=40)
        ok, _ = rm.check_new(0, Side.BUY, 5, inventory=30,
                             exposure_buy=10, exposure_sell=0, open_quotes=0)
        assert not ok  # 30 + 10 + 5 = 45 > 40

    def test_sell_side_mirrored(self):
        rm = _rm(max_inventory=40)
        ok, _ = rm.check_new(0, Side.SELL, 6, inventory=-35,
                             exposure_buy=0, exposure_sell=0, open_quotes=0)
        assert not ok
        ok, _ = rm.check_new(0, Side.SELL, 5, inventory=-35,
                             exposure_buy=0, exposure_sell=0, open_quotes=0)
        assert ok

    def test_killed_agent_cannot_submit(self):
        rm = _rm(max_loss_ticks=0)
        rm.mark(0, 100)
        rm.mark(1, 99)
        assert rm.killed
        ok, reason = rm.check_new(2, Side.BUY, 1, 0, 0, 0, 0)
        assert not ok and reason == RejectReason.KILL_SWITCH


class TestRateAndQuoteLimits:
    def test_rate_limit_blocks_after_budget(self):
        rm = _rm(max_orders_per_sec=5, rate_window_ms=1_000)
        for i in range(5):
            rm.note_submit(0)
        ok, reason = rm.check_new(0, Side.BUY, 1, 0, 0, 0, 0)
        assert not ok and reason == RejectReason.RATE_LIMITED

    def test_rate_window_slides(self):
        rm = _rm(max_orders_per_sec=5, rate_window_ms=1_000)
        for _ in range(5):
            rm.note_submit(0)
        # one second later the old submits have expired
        ok, reason = rm.check_new(1_001, Side.BUY, 1, 0, 0, 0, 0)
        assert ok, reason

    def test_open_quote_cap(self):
        rm = _rm(max_open_quotes=6)
        ok, reason = rm.check_new(0, Side.BUY, 1, 0, 0, 0, open_quotes=6)
        assert not ok and reason == RejectReason.TOO_MANY_OPEN_QUOTES
        ok, _ = rm.check_new(0, Side.BUY, 1, 0, 0, 0, open_quotes=5)
        assert ok

    def test_rejection_counter(self):
        rm = _rm()
        rm.note_rejection(RejectReason.RATE_LIMITED)
        rm.note_rejection(RejectReason.RATE_LIMITED)
        assert rm.rejections["RATE_LIMITED"] == 2
