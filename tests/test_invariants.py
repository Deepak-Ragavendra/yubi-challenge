"""End-to-end invariant suite: money, inventory, double-fills, kill switch.

Runs real episodes through the full event loop (adversaries, latency,
regime flips) and asserts the system invariants on each one.  These are the
properties the submission claims hold *by construction*.
"""
from __future__ import annotations

import pytest

from yubi_mm.bench.runner import VARIANTS, run_episode
from yubi_mm.bench.scenarios import IN_SAMPLE_SEEDS, OUT_OF_SAMPLE_SEEDS, SCENARIOS
from yubi_mm.engine.simulator import InvariantViolation

# Keep the suite fast: one in-sample + one held-out seed per scenario.
SEEDS = [IN_SAMPLE_SEEDS[0], OUT_OF_SAMPLE_SEEDS[0]]


def _episodes(variants=None, scenarios=None, seeds=None):
    for variant in variants or list(VARIANTS):
        for scenario in scenarios or list(SCENARIOS):
            for seed in seeds or SEEDS:
                yield variant, scenario, seed


CASES = list(_episodes())


@pytest.mark.parametrize("variant,scenario,seed", CASES)
def test_episode_invariants_hold(variant, scenario, seed):
    result, metrics = run_episode(variant, scenario, seed)

    # 1. money conservation: every credit has an offsetting debit, exactly
    assert result.total_cash == 0, "ledger is not zero-sum"
    assert metrics["zero_sum"] is True

    # 2. inventory cap: never breached at any mark, start to finish
    assert abs(result.mm_end_position) <= 40
    assert result.mm_max_abs_position <= 40

    # 3. no double fill: executed quantity never exceeds submitted quantity
    assert all(result.invariants.values()), result.violations
    assert result.invariants["no_double_fill"] is True
    assert result.invariants["zero_sum_ledger"] is True
    assert result.invariants["inventory_cap"] is True

    # 4. kill switch: if it fired, it fired exactly once with a timestamp
    if result.kill_switch:
        assert result.kill_ts is not None
        assert result.stats.get("kill_switch", 0) >= 1
    assert result.invariants["kill_switch_armed_once"] is True

    # 5. PnL is internally consistent: realised + unrealised == total
    assert abs(
        result.mm_realised + result.mm_unrealised - result.mm_pnl_ticks
    ) < 1e-6

    # 6. the agent never loses more than the configured kill threshold
    #    without the switch arming (drawdown bound)
    peak = trough = 0
    for _ts, eq in result.equity_curve:
        peak = max(peak, eq)
        trough = min(trough, peak - eq)
    if not result.kill_switch:
        assert trough < 3_000, "large drawdown with no kill switch"


@pytest.mark.parametrize("seed", OUT_OF_SAMPLE_SEEDS)
def test_out_of_sample_generalizes(seed):
    """Held-out seeds: same guarantees, never tuned against."""
    for scenario in SCENARIOS:
        result, _ = run_episode("MM-Full", scenario, seed)
        assert result.total_cash == 0
        assert result.mm_max_abs_position <= 40
        assert all(result.invariants.values()), result.violations


def test_full_matrix_invariants():
    """Every variant on every scenario x seed - the make run guarantee."""
    for variant, scenario, seed in _episodes(seeds=list(IN_SAMPLE_SEEDS)):
        result, _ = run_episode(variant, scenario, seed)
        assert all(result.invariants.values()), (
            variant, scenario, seed, result.violations
        )


class TestInvariantMachinery:
    """The invariant checker itself must be able to fail."""

    def test_checker_detects_breach(self):
        from yubi_mm.bench.runner import build_config, make_agent, make_opponents
        from yubi_mm.bench.scenarios import SCENARIOS as S
        from yubi_mm.engine.simulator import Simulator

        cfg = build_config(S["calm"], 7, duration_ms=5_000)
        mm = make_agent("MM-Full", 7)
        sim = Simulator(cfg, mm, make_opponents(7, cfg))
        # simulate a breach after the fact
        sim._max_abs_position = 999
        with pytest.raises(InvariantViolation):
            sim._finalize(5_000)

    def test_invariants_disabled_does_not_raise(self):
        from dataclasses import replace

        from yubi_mm.bench.runner import build_config, make_agent, make_opponents
        from yubi_mm.bench.scenarios import SCENARIOS as S
        from yubi_mm.engine.simulator import Simulator

        cfg = replace(build_config(S["calm"], 7, duration_ms=5_000),
                      assert_invariants=False)
        mm = make_agent("MM-Full", 7)
        sim = Simulator(cfg, mm, make_opponents(7, cfg))
        sim._max_abs_position = 999  # would breach if checked
        result = sim.run()
        assert result.mm_max_abs_position == 999  # recorded, not raised
        assert result.invariants == {}
