"""Statistical metrics: latency percentiles, PnL quality, adverse selection.

All computations are dependency-free (standard library only) and operate on
the exact data captured by the simulator, so reported numbers can be
recomputed from ``benchmarks/results.json`` by any reviewer.
"""
from __future__ import annotations

import bisect
import math
from typing import TYPE_CHECKING, Iterable, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from ..engine.simulator import EpisodeResult


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile, ``p`` in [0, 100]."""
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[int(rank)])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo))


def distribution(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def max_drawdown(equity_curve: Sequence[tuple[int, int]]) -> int:
    """Peak-to-trough drawdown in ticks (>= 0)."""
    peak = -10**18
    worst = 0
    for _, equity in equity_curve:
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return worst


def sharpe_episode(equity_curve: Sequence[tuple[int, int]]) -> float:
    """Episode-horizon Sharpe over per-mark PnL increments.

    ``mu / sigma * sqrt(N)`` with N = number of 100 ms buckets.  Annualisation
    is deliberately *not* applied: a 60-second simulated episode carries no
    meaningful annual frequency, and inflating Sharpe with an annualisation
    factor would be dishonest.
    """
    if len(equity_curve) < 3:
        return 0.0
    pnls = [e for _, e in equity_curve]
    rets = [pnls[i] - pnls[i - 1] for i in range(1, len(pnls))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    if var <= 0.0:
        return 0.0
    return mean / math.sqrt(var) * math.sqrt(len(rets))


def profit_factor(equity_curve: Sequence[tuple[int, int]]) -> float:
    if len(equity_curve) < 3:
        return 0.0
    pnls = [e for _, e in equity_curve]
    rets = [pnls[i] - pnls[i - 1] for i in range(1, len(pnls))]
    gains = sum(r for r in rets if r > 0)
    losses = -sum(r for r in rets if r < 0)
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return gains / losses


def _fair_at(fair_history: Sequence[tuple[int, float]], ts_ms: int) -> float | None:
    if not fair_history:
        return None
    times = [t for t, _ in fair_history]
    idx = bisect.bisect_right(times, ts_ms) - 1
    if idx < 0:
        idx = 0
    return fair_history[idx][1]


def edge_at_fill(
    fill_marks: Sequence[tuple[int, int, int, int, float]]
) -> float:
    """Average quote edge vs fair value at the moment of fill (ticks/qty).

    Positive = the fill happened on the favourable side of fair value.
    """
    total_qty = 0
    total = 0.0
    for _ts, sign, qty, price, fair in fill_marks:
        total += (fair - price) * sign * qty
        total_qty += qty
    return total / total_qty if total_qty else 0.0


def adverse_selection_cost(
    fill_marks: Sequence[tuple[int, int, int, int, float]],
    fair_history: Sequence[tuple[int, float]],
    horizon_ms: int = 500,
) -> float:
    """Adverse selection cost in ticks per unit filled (positive = harmed).

    ``-(fair[t+h] - fair[t]) * side`` averaged over fills: if the fair value
    moves against the fill within ``horizon_ms``, the cost is positive.
    """
    if not fill_marks or not fair_history:
        return 0.0
    times = [t for t, _ in fair_history]
    fairs = [f for _, f in fair_history]
    total_qty = 0
    total = 0.0
    for ts, sign, qty, _price, fair0 in fill_marks:
        idx = bisect.bisect_right(times, ts + horizon_ms) - 1
        if idx < 0:
            idx = 0
        fair1 = fairs[idx]
        total += -(fair1 - fair0) * sign * qty
        total_qty += qty
    return total / total_qty if total_qty else 0.0


def compute_metrics(result: "EpisodeResult") -> dict[str, object]:
    """Flatten an episode into reportable metrics (JSON-safe)."""
    lat_us = [ns / 1000.0 for ns in result.decision_ns]
    lat = distribution(lat_us)
    fills = result.mm_fills
    qty = result.mm_buy_qty + result.mm_sell_qty

    return {
        "scenario": result.name,
        "seed": result.seed,
        "pnl_ticks": result.mm_pnl_ticks,
        "pnl_ccy": round(result.mm_pnl_ticks * result.tick_size, 6),
        "realised_ccy": round(result.mm_realised * result.tick_size, 6),
        "unrealised_ccy": round(result.mm_unrealised * result.tick_size, 6),
        "end_position": result.mm_end_position,
        "max_abs_position": result.mm_max_abs_position,
        "fills": fills,
        "buy_qty": result.mm_buy_qty,
        "sell_qty": result.mm_sell_qty,
        "kill_switch": result.kill_switch,
        "events": result.n_events,
        "venue_fills": result.n_fills,
        "throughput_eps": round(result.n_events / max(result.duration_ms / 1000.0, 1e-9), 1),
        "decisions": result.stats.get("decisions", 0),
        "decisions_p50_us": round(lat["p50"], 2),
        "decisions_p95_us": round(lat["p95"], 2),
        "decisions_p99_us": round(lat["p99"], 2),
        "decisions_max_us": round(lat["max"], 2),
        "quotes_placed": result.stats.get("quotes_placed", 0),
        "cancels": result.stats.get("cancels", 0),
        "pulls": result.stats.get("pulls", 0),
        "ttl_refreshes": result.stats.get("ttl_refreshes", 0),
        "requotes": result.stats.get("requotes", 0),
        "clamp_adjusts": result.stats.get("clamp_adjusts", 0),
        "risk_rejects": result.stats.get("risk_rejects", 0),
        "exchange_rejects": result.rejects,
        "quote_uptime": round(
            result.two_sided_marks / result.n_marks, 4
        )
        if result.n_marks
        else 0.0,
        "sharpe_ep": round(sharpe_episode(result.equity_curve), 4),
        "max_drawdown_ticks": max_drawdown(result.equity_curve),
        "profit_factor": round(profit_factor(result.equity_curve), 4),
        "toxicity_mean": round(
            sum(result.toxicity_samples) / len(result.toxicity_samples), 4
        )
        if result.toxicity_samples
        else 0.0,
        "edge_at_fill_ticks": round(edge_at_fill(result.fill_marks), 4),
        "adverse_cost_ticks": round(
            adverse_selection_cost(result.fill_marks, result.fair_history), 4
        ),
        "invariants": result.invariants,
        "regimes": result.regime_log,
        "adversaries": result.adversaries,
        "zero_sum": result.total_cash == 0,
    }


def aggregate(rows: Iterable[dict[str, object]], key: str = "pnl_ccy") -> dict[str, float]:
    values = [float(r[key]) for r in rows]
    if not values:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    return {
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }
