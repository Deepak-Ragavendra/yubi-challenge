"""Determinism: identical seeds produce identical episodes, byte for byte.

The evaluation mandates reproducibility.  Everything except wall-clock
timing (decision latency samples) must match exactly across runs, and a
different seed must produce a genuinely different market.
"""
from __future__ import annotations

from yubi_mm.bench.runner import run_episode


def _comparable(result) -> dict:
    """EpisodeResult minus wall-clock measurements."""
    return {
        "pnl": result.mm_pnl_ticks,
        "realised": result.mm_realised,
        "unrealised": result.mm_unrealised,
        "end_pos": result.mm_end_position,
        "max_pos": result.mm_max_abs_position,
        "fills": result.mm_fills,
        "buy": result.mm_buy_qty,
        "sell": result.mm_sell_qty,
        "n_events": result.n_events,
        "n_fills": result.n_fills,
        "kill": result.kill_switch,
        "kill_ts": result.kill_ts,
        "stats": result.stats,
        "risk_rejects": result.risk_rejects,
        "rejects": result.rejects,
        "invariants": result.invariants,
        "regimes": result.regime_log,
        "equity": result.equity_curve,
        "fill_marks": result.fill_marks,
        "quote_marks": result.quote_marks,
        "fair_history": result.fair_history,
        "toxicity": result.toxicity_samples,
        "total_cash": result.total_cash,
        "two_sided": (result.two_sided_marks, result.n_marks),
        "violations": result.violations,
    }


def test_same_seed_same_episode():
    r1, _ = run_episode("MM-Full", "toxic", 7)
    r2, _ = run_episode("MM-Full", "toxic", 7)
    assert _comparable(r1) == _comparable(r2)


def test_same_seed_same_episode_across_variants():
    """Adversary flow is variant-independent: same seed, same world."""
    r1, _ = run_episode("MM-Full", "calm", 13)
    r2, _ = run_episode("MM-Static", "calm", 13)
    # same venue fill count only if the MM behaved identically - which it
    # did not - but the *invariants* and regime schedule must match
    assert r1.regime_log == r2.regime_log
    assert r1.invariants == r2.invariants
    assert r1.total_cash == r2.total_cash == 0


def test_different_seed_different_market():
    r1, _ = run_episode("MM-Full", "calm", 7)
    r2, _ = run_episode("MM-Full", "calm", 13)
    assert r1.fill_marks != r2.fill_marks
    assert r1.equity_curve != r2.equity_curve


def test_out_of_sample_seed_reproducible():
    r1, m1 = run_episode("MM-Full", "mixed", 202)
    r2, m2 = run_episode("MM-Full", "mixed", 202)
    assert _comparable(r1) == _comparable(r2)
    # metrics that are not wall-clock must match too
    for key in ("pnl_ticks", "max_abs_position", "fills", "quote_uptime",
                "sharpe_ep", "max_drawdown_ticks", "adverse_cost_ticks"):
        assert m1[key] == m2[key], key


def test_metrics_json_safe_and_stable():
    import json

    _, m = run_episode("MM-Full", "stress", 21)
    json.dumps(m)  # must not raise
    _, m2 = run_episode("MM-Full", "stress", 21)
    for key in m:
        if key.startswith("decisions_"):  # wall-clock
            continue
        assert m[key] == m2[key], key


def test_regime_schedule_is_scenario_deterministic():
    r1, _ = run_episode("MM-Full", "mixed", 7)
    r2, _ = run_episode("MM-NoSkew", "mixed", 7)
    assert r1.regime_log == r2.regime_log
    assert [name for _, name in r1.regime_log] == [
        "calm", "stress", "calm", "toxic", "stress"
    ]
