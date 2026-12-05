"""Leaderboard: round-robin ranking of participants + live web view.

Ranking key (documented, deterministic):

1. mean PnL across the whole scenario x seed matrix (primary)
2. mean episode Sharpe (risk-adjusted tie-break)
3. mean adverse-selection cost, lower is better (second tie-break)
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterable

from .runner import run_matrix


def score(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_variant.setdefault(str(row["variant"]), []).append(row)

    scored: list[dict[str, Any]] = []
    for variant, group in by_variant.items():
        n = len(group)

        def mean(key: str) -> float:
            return sum(float(r[key]) for r in group) / n

        invariant_passes = sum(
            1 for r in group if all(bool(v) for v in (r.get("invariants") or {}).values())
        )
        scored.append(
            {
                "variant": variant,
                "episodes": n,
                "mean_pnl_ccy": round(mean("pnl_ccy"), 6),
                "mean_pnl_ticks": round(mean("pnl_ticks"), 3),
                "mean_sharpe": round(mean("sharpe_ep"), 4),
                "mean_adverse_cost": round(mean("adverse_cost_ticks"), 4),
                "mean_drawdown_ticks": round(mean("max_drawdown_ticks"), 2),
                "mean_edge_at_fill": round(mean("edge_at_fill_ticks"), 4),
                "mean_uptime": round(mean("quote_uptime"), 4),
                "kill_switch_rate": round(
                    sum(1 for r in group if r["kill_switch"]) / n, 3
                ),
                "mean_p99_us": round(mean("decisions_p99_us"), 2),
                "invariant_pass_rate": round(invariant_passes / n, 4),
                "pulls": int(sum(int(r["pulls"]) for r in group)),
            }
        )

    scored.sort(
        key=lambda s: (
            -s["mean_pnl_ccy"],
            -s["mean_sharpe"],
            s["mean_adverse_cost"],
        )
    )
    for i, entry in enumerate(scored, start=1):
        entry["rank"] = i
    return scored


def format_board(scored: list[dict[str, Any]]) -> str:
    header = (
        f"{'#':<3}{'participant':<18}{'mean PnL':>12}{'Sharpe':>9}"
        f"{'adv.cost':>10}{'maxDD':>8}{'uptime':>8}{'kill%':>7}{'p99 us':>9}"
    )
    lines = [header, "-" * len(header)]
    for s in scored:
        lines.append(
            f"{s['rank']:<3}{s['variant']:<18}"
            f"{s['mean_pnl_ccy']:>12.4f}{s['mean_sharpe']:>9.3f}"
            f"{s['mean_adverse_cost']:>10.3f}{s['mean_drawdown_ticks']:>8.1f}"
            f"{s['mean_uptime']:>8.1%}{s['kill_switch_rate']:>7.0%}"
            f"{s['mean_p99_us']:>9.1f}"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------- live view
_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Yubi MM Leaderboard</title>
<style>
 body{font-family:ui-monospace,Menlo,Consolas,monospace;background:#0d1117;
      color:#e6edf3;margin:0;padding:2rem}
 h1{font-size:1.2rem;color:#58a6ff}
 table{border-collapse:collapse;width:100%;max-width:1100px}
 th,td{padding:.5rem .75rem;border-bottom:1px solid #30363d;text-align:right}
 th:first-child,td:first-child{text-align:left}
 tr:first-child td{color:#3fb950;font-weight:700}
 .sub{color:#8b949e;font-size:.85rem}
</style></head><body>
<h1>Yubi Market-Making Challenge &mdash; Live Leaderboard</h1>
<div class="sub" id="meta">connecting&hellip;</div>
<table><thead><tr><th>#</th><th>participant</th><th>mean PnL</th>
<th>Sharpe</th><th>adv.cost</th><th>maxDD</th><th>uptime</th>
<th>kill%</th><th>episodes</th></tr></thead>
<tbody id="rows"></tbody></table>
<script>
async function tick(){
  try{
    const r = await fetch('/api/scores'); const d = await r.json();
    document.getElementById('meta').textContent =
      `round ${d.round} - ${d.episodes} episodes - updated ${d.updated}`;
    document.getElementById('rows').innerHTML = d.scores.map(s=>`<tr>
      <td>${s.rank}</td><td>${s.variant}</td>
      <td>${s.mean_pnl_ccy.toFixed(4)}</td><td>${s.mean_sharpe.toFixed(3)}</td>
      <td>${s.mean_adverse_cost.toFixed(3)}</td>
      <td>${s.mean_drawdown_ticks.toFixed(1)}</td>
      <td>${(s.mean_uptime*100).toFixed(0)}%</td>
      <td>${(s.kill_switch_rate*100).toFixed(0)}%</td>
      <td>${s.episodes}</td></tr>`).join('');
  }catch(e){document.getElementById('meta').textContent='waiting for first round...';}
}
tick(); setInterval(tick, 2000);
</script></body></html>"""


class LiveLeaderboard:
    """Continuously runs rounds in a worker thread and serves the results."""

    def __init__(
        self,
        variants: list[str],
        scenarios: list[str],
        seeds: list[int],
        duration_ms: int | None = None,
    ) -> None:
        self.variants = variants
        self.scenarios = scenarios
        self.seeds = list(seeds)
        self.duration_ms = duration_ms
        self._lock = threading.Lock()
        self._rows: list[dict[str, Any]] = []
        self._round = 0
        self._updated = "-"
        self._stop = threading.Event()

    # ------------------------------------------------------------- worker
    def run_forever(self) -> None:
        cursor = 0
        while not self._stop.is_set():
            scenario = self.scenarios[cursor % len(self.scenarios)]
            seed = self.seeds[cursor % len(self.seeds)]
            cursor += 1
            try:
                new_rows = run_matrix(
                    self.variants, [scenario], [seed], split="live",
                    duration_ms=self.duration_ms, progress=False,
                )
            except Exception as exc:  # pragma: no cover - keep serving
                print(f"[leaderboard] round failed: {exc}")
                time.sleep(1.0)
                continue
            with self._lock:
                self._rows.extend(new_rows)
                self._round += 1
                self._updated = time.strftime("%H:%M:%S")
            # gentle pacing so a laptop stays responsive
            time.sleep(0.5)

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------- serving
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            rows = list(self._rows)
            round_no = self._round
            updated = self._updated
        return {
            "round": round_no,
            "updated": updated,
            "episodes": len(rows),
            "scores": score(rows),
        }

    def serve(self, host: str = "127.0.0.1", port: int = 8787) -> None:
        board = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:  # quiet
                return None

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/api/scores"):
                    body = json.dumps(board.snapshot()).encode()
                    ctype = "application/json"
                else:
                    body = _HTML.encode()
                    ctype = "text/html; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        worker = threading.Thread(target=board.run_forever, daemon=True)
        worker.start()
        server = ThreadingHTTPServer((host, port), Handler)
        print(f"live leaderboard: http://{host}:{port}  (Ctrl-C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:  # pragma: no cover
            board.stop()
            server.shutdown()
