"""Benchmark runner: builds episodes and collects metrics.

Participants (all share the *same* venue, flow and adversary seeds, so
differences are attributable to the quoting logic alone):

* ``MM-Full``          - the submitted system
* ``MM-NoToxicity``    - ablation: no VPIN widening, no toxicity pull
* ``MM-NoSkew``        - ablation: no inventory skew / spread penalty
* ``MM-Static``        - baseline: fixed half-spread around the micro price
"""
from __future__ import annotations

import random
import time
from dataclasses import replace
from typing import Any

from ..core.latency import LatencyModel
from ..core.types import Side  # noqa: F401  (re-exported for tests)
from ..engine.simulator import EpisodeResult, SimConfig, Simulator
from ..flow.adversaries import InformedTrader, LatencyArb, Sweeper
from ..metrics.stats import compute_metrics
from ..mm.agent import MarketMakerAgent
from ..mm.risk import RiskLimits
from ..mm.strategy import QuotingParams
from .scenarios import SCENARIOS, Scenario

# ---------------------------------------------------------------- variants
_FULL = QuotingParams()

VARIANTS: dict[str, QuotingParams] = {
    "MM-Full": _FULL,
    "MM-NoToxicity": replace(
        _FULL, toxicity_widen_k=0.0, toxicity_pull_level=1.1
    ),
    "MM-NoSkew": replace(_FULL, inv_skew_k=0.0, inv_half_k=0.0),
    "MM-Static": replace(
        _FULL,
        base_half_spread=3.0,
        vol_scale=0.0,
        inv_skew_k=0.0,
        inv_half_k=0.0,
        toxicity_widen_k=0.0,
        toxicity_pull_level=1.1,
    ),
}

STATIC_FAIR_KWARGS: dict[str, float] = {"k_imb": 0.0, "k_flow": 0.0, "max_drift_ticks": 0.0}

LIMITS = RiskLimits(
    max_inventory=40,
    max_loss_ticks=3_000,
    max_orders_per_sec=60,
    max_open_quotes=6,
)


def make_agent(variant: str, seed: int) -> MarketMakerAgent:
    if variant not in VARIANTS:
        raise KeyError(f"unknown variant {variant!r}; known: {sorted(VARIANTS)}")
    fair_kwargs = STATIC_FAIR_KWARGS if variant == "MM-Static" else None
    latency = LatencyModel(2, 3, random.Random(f"{seed}:mm-latency"))
    agent = MarketMakerAgent(
        owner="mm0",
        name=variant,
        params=VARIANTS[variant],
        limits=LIMITS,
        latency=latency,
        timer_interval_ms=25,
        min_requote_interval_ms=20,
    )
    if fair_kwargs:
        from ..mm.fair_value import FairValueEstimator

        agent.fair = FairValueEstimator(**fair_kwargs)
    return agent


def make_opponents(seed: int, cfg: SimConfig) -> list[Any]:
    """Adversaries are byte-identical across variants for a given seed."""
    return [
        InformedTrader(
            rng=random.Random(f"{seed}:informed"),
            latency=LatencyModel(cfg.adv_latency_ms, cfg.adv_latency_jitter_ms,
                                 random.Random(f"{seed}:informed-lat")),
        ),
        Sweeper(
            rng=random.Random(f"{seed}:sweeper"),
            latency=LatencyModel(cfg.adv_latency_ms, cfg.adv_latency_jitter_ms,
                                 random.Random(f"{seed}:sweeper-lat")),
        ),
        LatencyArb(
            rng=random.Random(f"{seed}:arb"),
            latency=LatencyModel(cfg.adv_latency_ms, cfg.adv_latency_jitter_ms,
                                 random.Random(f"{seed}:arb-lat")),
        ),
    ]


def build_config(scenario: Scenario, seed: int, duration_ms: int | None = None) -> SimConfig:
    return SimConfig(
        name=scenario.name,
        seed=seed,
        schedule=scenario.schedule,
        # NB: `or` would swallow a legitimate duration_ms=0 (falsy but valid)
        duration_ms=scenario.duration_ms if duration_ms is None else duration_ms,
    )


def run_episode(
    variant: str,
    scenario_name: str,
    seed: int,
    duration_ms: int | None = None,
) -> tuple[EpisodeResult, dict[str, Any]]:
    scenario = SCENARIOS[scenario_name]
    cfg = build_config(scenario, seed, duration_ms)
    mm = make_agent(variant, seed)
    opponents = make_opponents(seed, cfg)
    sim = Simulator(cfg, mm, opponents)
    result = sim.run()
    metrics = compute_metrics(result)
    metrics["variant"] = variant
    return result, metrics


def run_matrix(
    variants: list[str],
    scenario_names: list[str],
    seeds: list[int],
    split: str = "in-sample",
    duration_ms: int | None = None,
    progress: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total = len(variants) * len(scenario_names) * len(seeds)
    n = 0
    started = time.perf_counter()
    for variant in variants:
        for scenario_name in scenario_names:
            for seed in seeds:
                _, metrics = run_episode(variant, scenario_name, seed, duration_ms)
                metrics["split"] = split
                rows.append(metrics)
                n += 1
                if progress:
                    print(
                        f"  [{n}/{total}] {variant:<16} {scenario_name:<8} "
                        f"seed={seed:<5} pnl={metrics['pnl_ccy']:>10.4f} "
                        f"({time.perf_counter() - started:5.1f}s)",
                        flush=True,
                    )
    return rows
