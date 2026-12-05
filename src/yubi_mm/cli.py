"""Command-line entry point.

One-command evaluation (mandated):  ``make run``  ->  ``python -m yubi_mm.cli run``

Runs the full participant x scenario x seed matrix on both seed splits,
verifies every system invariant, prints the leaderboard and writes
``benchmarks/results.json`` + ``benchmarks/report.md``.  Budget: < 3 minutes.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .bench.leaderboard import LiveLeaderboard, format_board, score
from .bench.runner import VARIANTS, run_episode, run_matrix
from .bench.scenarios import IN_SAMPLE_SEEDS, OUT_OF_SAMPLE_SEEDS, SCENARIOS

BUDGET_SECONDS = 180.0
BENCH_DIR = Path(__file__).resolve().parents[2] / "benchmarks"


# ------------------------------------------------------------------ helpers
def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(r[key]) for r in rows) / len(rows) if rows else 0.0


def _scenario_table(rows: list[dict[str, Any]], split: str) -> str:
    subset = [r for r in rows if r["split"] == split]
    lines = [
        f"{'scenario':<10}{'participant':<17}{'mean PnL':>11}{'Sharpe':>9}"
        f"{'adv.cost':>10}{'uptime':>8}{'kills':>6}"
    ]
    lines.append("-" * len(lines[0]))
    for scenario in SCENARIOS:
        for variant in VARIANTS:
            group = [
                r
                for r in subset
                if r["scenario"] == scenario and r["variant"] == variant
            ]
            if not group:
                continue
            lines.append(
                f"{scenario:<10}{variant:<17}"
                f"{_mean(group, 'pnl_ccy'):>11.4f}"
                f"{_mean(group, 'sharpe_ep'):>9.3f}"
                f"{_mean(group, 'adverse_cost_ticks'):>10.3f}"
                f"{_mean(group, 'quote_uptime'):>8.1%}"
                f"{sum(1 for r in group if r['kill_switch']):>6}"
            )
        lines.append("")
    return "\n".join(lines)


def _all_invariants_ok(rows: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    problems: list[str] = []
    for row in rows:
        if not row.get("zero_sum", False):
            problems.append(f"{row['variant']}/{row['scenario']}/s{row['seed']}: zero-sum")
        for name, ok in (row.get("invariants") or {}).items():
            if not ok:
                problems.append(
                    f"{row['variant']}/{row['scenario']}/s{row['seed']}: {name}"
                )
    return (not problems), problems


def _write_artifacts(rows: list[dict[str, Any]], leaderboard: list[dict[str, Any]], elapsed: float) -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "version": __version__,
            "python": platform.python_version(),
            "generated_unix": int(time.time()),
            "elapsed_seconds": round(elapsed, 2),
            "duration_ms_per_episode": 60_000,
            "in_sample_seeds": list(IN_SAMPLE_SEEDS),
            "out_of_sample_seeds": list(OUT_OF_SAMPLE_SEEDS),
            "variants": list(VARIANTS),
            "scenarios": list(SCENARIOS),
            "fee_ticks_per_fill": 1,
            "tick_size": 0.01,
            "mm_latency_ms": "2 + U(0,3)",
        },
        "leaderboard": leaderboard,
        "rows": rows,
    }
    (BENCH_DIR / "results.json").write_text(json.dumps(payload, indent=2))

    ok, problems = _all_invariants_ok(rows)
    in_rows = [r for r in rows if r["split"] == "in-sample"]
    out_rows = [r for r in rows if r["split"] == "out-of-sample"]
    md: list[str] = [
        "# Benchmark Report - Adversarial Market-Making Agent",
        "",
        f"- generated: `{time.strftime('%Y-%m-%d %H:%M:%S')}`  ",
        f"- wall time: **{elapsed:.1f}s** (budget 180s)  ",
        f"- episodes: **{len(rows)}** ({len(in_rows)} in-sample / {len(out_rows)} out-of-sample)  ",
        f"- environment: CPython {platform.python_version()} on {platform.platform()}  ",
        f"- invariants: **{'ALL PASSED' if ok else 'FAILED'}**",
        "",
        "## Leaderboard (all episodes)",
        "",
        "```",
        format_board(leaderboard),
        "```",
        "",
        "## In-sample breakdown",
        "",
        "```",
        _scenario_table(rows, "in-sample"),
        "```",
        "",
        "## Out-of-sample breakdown (held-out seeds, never tuned against)",
        "",
        "```",
        _scenario_table(rows, "out-of-sample"),
        "```",
        "",
        "## Invariant verification",
        "",
    ]
    invariant_names = sorted(
        {k for r in rows for k in (r.get("invariants") or {})}
    )
    for name in invariant_names:
        passed = all(
            bool((r.get("invariants") or {}).get(name, False)) for r in rows
        )
        md.append(f"- `{name}`: {'PASS' if passed else 'FAIL'}")
    if "zero_sum_ledger" not in invariant_names:
        md.append(f"- `zero_sum_ledger`: {'PASS' if all(r.get('zero_sum') for r in rows) else 'FAIL'}")
    if problems:
        md += ["", "### Failures", ""] + [f"- {p}" for p in problems[:50]]
    md += [
        "",
        "## Environment parameters",
        "",
        "| parameter | value |",
        "|---|---|",
        "| episode duration | 60,000 ms |",
        "| venue fee | 1 tick per fill, per side |",
        "| tick size | 0.01 currency |",
        "| market-maker latency | 2 ms + U(0,3) ms |",
        "| adversary latency | 1 ms + U(0,2) ms |",
        "| inventory cap | 40 units (hard) |",
        "| kill switch | 3,000 ticks max loss |",
        "| order rate limit | 60 new orders / second |",
        "| background traders | 16 |",
        "",
        "Baseline assumption: the naive baseline (`MM-Static`) quotes a fixed",
        "3-tick half-spread around the micro-price with no inventory, volatility",
        "or toxicity adjustment - all participants share identical venue, flow",
        "and adversary seeds.",
        "",
    ]
    (BENCH_DIR / "report.md").write_text("\n".join(md))


# --------------------------------------------------------------- subcommands
def cmd_run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    variants = list(VARIANTS)
    scenarios = list(SCENARIOS)

    print("=" * 78)
    print("  Yubi Engineering Campus Challenge - Problem 3")
    print("  Adversarial Market-Making Agent: full evaluation matrix")
    print("=" * 78)
    print(
        f"  participants : {', '.join(variants)}\n"
        f"  scenarios    : {', '.join(scenarios)}\n"
        f"  seeds        : in-sample {list(IN_SAMPLE_SEEDS)} | "
        f"out-of-sample {list(OUT_OF_SAMPLE_SEEDS)}\n"
    )

    print("[1/4] in-sample matrix ...")
    in_rows = run_matrix(
        variants, scenarios, list(IN_SAMPLE_SEEDS), "in-sample",
        progress=not args.quiet,
    )
    print("\n[2/4] out-of-sample matrix (held-out seeds) ...")
    out_rows = run_matrix(
        variants, scenarios, list(OUT_OF_SAMPLE_SEEDS), "out-of-sample",
        progress=not args.quiet,
    )
    rows = in_rows + out_rows

    print("\n[3/4] invariant verification ...")
    ok, problems = _all_invariants_ok(rows)
    if not ok:
        for p in problems[:20]:
            print(f"   FAIL {p}")
        print(f"   -> {len(problems)} invariant failures")
    else:
        print(f"   ALL INVARIANTS PASSED across {len(rows)} episodes")

    print("\n[4/4] leaderboard ...\n")
    leaderboard = score(rows)
    print(format_board(leaderboard))
    print()

    elapsed = time.perf_counter() - started
    _write_artifacts(rows, leaderboard, elapsed)

    best = leaderboard[0]
    print(f"\n  winner: {best['variant']}  "
          f"(mean PnL {best['mean_pnl_ccy']:+.4f} ccy, "
          f"Sharpe {best['mean_sharpe']:.3f}, "
          f"adverse cost {best['mean_adverse_cost']:.3f} ticks/fill)")
    print(f"  artifacts: benchmarks/results.json, benchmarks/report.md")
    print(f"  wall time: {elapsed:.1f}s (budget {BUDGET_SECONDS:.0f}s)")

    if elapsed > BUDGET_SECONDS:
        print("  ERROR: exceeded the 3-minute one-command budget", file=sys.stderr)
        return 1
    if not ok:
        return 1
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    seeds = list(IN_SAMPLE_SEEDS[:2]) if args.quick else list(IN_SAMPLE_SEEDS)
    scenarios = ["calm", "toxic"] if args.quick else list(SCENARIOS)
    variants = ["MM-Full", "MM-Static"] if args.quick else list(VARIANTS)
    rows = run_matrix(variants, scenarios, seeds, "in-sample", progress=not args.quiet)
    leaderboard = score(rows)
    print(format_board(leaderboard))
    elapsed = time.perf_counter() - started
    _write_artifacts(rows, leaderboard, elapsed)
    print(f"\n  {len(rows)} episodes in {elapsed:.1f}s -> benchmarks/")
    return 0 if _all_invariants_ok(rows)[0] else 1


def cmd_leaderboard(args: argparse.Namespace) -> int:
    if args.serve:
        board = LiveLeaderboard(
            variants=list(VARIANTS),
            scenarios=list(SCENARIOS),
            seeds=list(IN_SAMPLE_SEEDS),
        )
        board.serve(port=args.port)
        return 0
    rows = run_matrix(
        list(VARIANTS), list(SCENARIOS), list(IN_SAMPLE_SEEDS), "in-sample",
        progress=not args.quiet,
    )
    print(format_board(score(rows)))
    return 0 if _all_invariants_ok(rows)[0] else 1


def cmd_demo(args: argparse.Namespace) -> int:
    print(f"demo: scenario={args.scenario} seed={args.seed} variant=MM-Full\n")
    result, metrics = run_episode("MM-Full", args.scenario, args.seed)
    print("regime schedule:")
    for ts, name in result.regime_log:
        print(f"   t={ts:>7} ms  -> {name}")
    print("\nmarket-maker outcome:")
    for key in (
        "pnl_ccy", "realised_ccy", "unrealised_ccy", "fills", "buy_qty",
        "sell_qty", "max_abs_position", "quote_uptime", "sharpe_ep",
        "max_drawdown_ticks", "adverse_cost_ticks", "edge_at_fill_ticks",
        "toxicity_mean", "decisions_p50_us", "decisions_p95_us",
        "decisions_p99_us", "pulls", "ttl_refreshes", "requotes",
        "clamp_adjusts", "risk_rejects",
    ):
        print(f"   {key:<22} {metrics[key]}")
    print("\nvenue rejects:", metrics["exchange_rejects"])
    print("risk rejects :", result.risk_rejects)
    print("invariants   :", result.invariants)
    print("adversaries  :", json.dumps(result.adversaries, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yubi_mm",
        description="Adversarial Market-Making Agent (Yubi Challenge Problem 3)",
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="full end-to-end evaluation (< 3 min)")
    p_run.add_argument("--quiet", action="store_true", help="suppress per-episode lines")
    p_run.set_defaults(func=cmd_run)

    p_bench = sub.add_parser("bench", help="benchmark matrix -> benchmarks/")
    p_bench.add_argument("--quick", action="store_true")
    p_bench.add_argument("--quiet", action="store_true")
    p_bench.set_defaults(func=cmd_bench)

    p_lb = sub.add_parser("leaderboard", help="round-robin ranking")
    p_lb.add_argument("--serve", action="store_true", help="live web view")
    p_lb.add_argument("--port", type=int, default=8787)
    p_lb.add_argument("--quiet", action="store_true")
    p_lb.set_defaults(func=cmd_leaderboard)

    p_demo = sub.add_parser("demo", help="single verbose episode")
    p_demo.add_argument("--scenario", default="toxic", choices=list(SCENARIOS))
    p_demo.add_argument("--seed", type=int, default=7)
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"run", "bench", "leaderboard", "demo"}
    # bare invocation (or only global flags) defaults to the mandated `run`
    if not argv or (argv[0] not in commands and argv[0] not in {"-h", "--help"}):
        argv = ["run", *argv]
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
