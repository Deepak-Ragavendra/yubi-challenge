"""Fair-value estimation from public microstructure only.

The market maker never observes the latent fundamental price - it only sees
the book and the trade tape.  The estimator fuses three public signals:

1. **micro price** - size-weighted top-of-book (Cont, Kukanov & Stoikov style)
2. **order-flow imbalance (OFI)** - momentum of the bid/ask depth split
3. **signed trade flow** - aggressor-side volume imbalance (EWMA)

plus an EWMA volatility estimate in *ticks per sqrt(ms)* used by the quoting
strategy for the volatility-dependent half-spread and inventory skew.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..core.types import BookTop, Fill, Side


def _decay(dt_ms: float, halflife_ms: float) -> float:
    """Exponential decay factor over ``dt_ms`` for a given half-life."""
    if halflife_ms <= 0:
        return 0.0
    return math.exp(-math.log(2.0) * max(0.0, dt_ms) / halflife_ms)


@dataclass(frozen=True, slots=True)
class FairEstimate:
    ts_ms: int
    fair: float
    mid: float
    micro: float
    spread: float
    sigma: float  # ticks / sqrt(ms)
    imbalance: float  # [-1, 1]
    flow: float  # [-1, 1]
    ofi: float


class FairValueEstimator:
    __slots__ = (
        "sigma_halflife_ms",
        "sigma_smooth_halflife_ms",
        "sigma_sample_ms",
        "flow_halflife_ms",
        "ofi_halflife_ms",
        "k_imb",
        "k_flow",
        "max_drift_ticks",
        "max_sigma_return_ticks",
        "sigma_cap",
        "_prev_ts",
        "_prev_micro",
        "_prev_mid",
        "_prev_imb",
        "_mid_ewma",
        "_sig_ts",
        "_sig_mid",
        "_ewma_var",
        "_ewma_flow",
        "_ewma_vol",
        "_ewma_ofi",
        "_last",
    )

    def __init__(
        self,
        sigma_halflife_ms: float = 2_000.0,
        sigma_smooth_halflife_ms: float = 1_000.0,
        sigma_sample_ms: float = 250.0,
        flow_halflife_ms: float = 1_500.0,
        ofi_halflife_ms: float = 750.0,
        k_imb: float = 0.5,
        k_flow: float = 0.6,
        max_drift_ticks: float = 3.0,
        max_sigma_return_ticks: float = 8.0,
        sigma_cap: float = 0.25,
    ) -> None:
        self.sigma_halflife_ms = sigma_halflife_ms
        # The public reference price is a step function of discrete book
        # levels: orders appear and expire at the touch without any price
        # discovery taking place.  Volatility is therefore measured on an
        # EWMA-smoothed reference sampled on a fixed grid, which separates a
        # genuinely calmer market from a level-churning one.
        self.sigma_smooth_halflife_ms = sigma_smooth_halflife_ms
        self.sigma_sample_ms = sigma_sample_ms
        self.flow_halflife_ms = flow_halflife_ms
        self.ofi_halflife_ms = ofi_halflife_ms
        self.k_imb = k_imb
        self.k_flow = k_flow
        self.max_drift_ticks = max_drift_ticks
        # robustness: a single update can move the variance estimate by at
        # most ``max_sigma_return_ticks``, and sigma is hard-capped so a thin
        # or gappy book can never manufacture an unbounded spread.
        self.max_sigma_return_ticks = max_sigma_return_ticks
        self.sigma_cap = sigma_cap
        self._prev_ts: int | None = None
        self._prev_micro: float | None = None
        self._prev_mid: float | None = None
        self._prev_imb: float | None = None
        self._mid_ewma: float | None = None
        self._sig_ts: int | None = None
        self._sig_mid: float | None = None
        self._ewma_var: float = 0.0
        self._ewma_flow: float = 0.0
        self._ewma_vol: float = 1.0
        self._ewma_ofi: float = 0.0
        self._last: FairEstimate | None = None

    # ------------------------------------------------------------- updates
    def on_trade(self, fill: Fill, ts_ms: int) -> None:
        dt = float(ts_ms - self._prev_ts) if self._prev_ts is not None else 0.0
        lam = _decay(dt, self.flow_halflife_ms)
        signed = fill.qty if fill.aggressor is Side.BUY else -fill.qty
        self._ewma_flow = lam * self._ewma_flow + signed
        self._ewma_vol = lam * self._ewma_vol + fill.qty
        if self._prev_ts is None:
            self._prev_ts = ts_ms

    def on_top(self, top: BookTop) -> FairEstimate:
        ts = top.ts_ms
        total = top.bid_sz + top.ask_sz
        imb = (top.bid_sz - top.ask_sz) / total if total > 0 else 0.0
        micro = top.micro
        mid = top.mid
        spread = float(top.ask - top.bid)

        if self._prev_ts is None:
            dt = 1.0
        else:
            dt = max(1.0, float(ts - self._prev_ts))

        # --- volatility: EWMA of squared increments of the *smoothed*
        # reference mid, sampled on a fixed grid (see __init__).  Micro-price
        # is deliberately not used: it jumps whenever depth rebalances across
        # the spread, which is not a price move.  Returns are clipped and
        # sigma is hard-capped.
        if self._prev_mid is not None:
            lam_s = _decay(dt, self.sigma_smooth_halflife_ms)
            self._mid_ewma = (
                mid
                if self._mid_ewma is None
                else lam_s * self._mid_ewma + (1.0 - lam_s) * mid
            )
            smoothed = self._mid_ewma if self._mid_ewma is not None else mid
            if self._sig_ts is None:
                self._sig_ts, self._sig_mid = ts, smoothed
            elif ts - self._sig_ts >= self.sigma_sample_ms:
                dt_s = float(ts - self._sig_ts)
                r = smoothed - (self._sig_mid if self._sig_mid is not None else smoothed)
                r = max(-self.max_sigma_return_ticks, min(self.max_sigma_return_ticks, r))
                lam_var = _decay(dt_s, self.sigma_halflife_ms)
                self._ewma_var = lam_var * self._ewma_var + (1.0 - lam_var) * (r * r / dt_s)
                self._sig_ts, self._sig_mid = ts, smoothed
        sigma = math.sqrt(max(self._ewma_var, 1e-12))
        sigma = min(sigma, self.sigma_cap)

        # --- OFI: EWMA of micro-price imbalance increments
        if self._prev_imb is not None:
            lam_ofi = _decay(dt, self.ofi_halflife_ms)
            self._ewma_ofi = lam_ofi * self._ewma_ofi + (1.0 - lam_ofi) * (
                imb - self._prev_imb
            )

        # --- signed trade flow (time-decayed)
        lam_flow = _decay(dt, self.flow_halflife_ms)
        self._ewma_flow *= lam_flow
        self._ewma_vol = max(lam_flow * self._ewma_vol, 1.0)
        flow = max(-1.0, min(1.0, self._ewma_flow / self._ewma_vol))

        # --- fuse signals into a drift in ticks, bounded by max_drift_ticks
        drift = self.k_imb * self._ewma_ofi * spread + self.k_flow * flow * (spread / 2.0)
        drift = max(-self.max_drift_ticks, min(self.max_drift_ticks, drift))

        fair = micro + drift
        # Hard clip: the estimate can never wander more than one spread from
        # the observed mid - prevents runaway feedback with the quote loop.
        band = max(2.0, spread)
        fair = max(mid - band, min(mid + band, fair))

        est = FairEstimate(
            ts_ms=ts,
            fair=fair,
            mid=mid,
            micro=micro,
            spread=spread,
            sigma=sigma,
            imbalance=imb,
            flow=flow,
            ofi=self._ewma_ofi,
        )
        self._prev_ts = ts
        self._prev_micro = micro
        self._prev_mid = mid
        self._prev_imb = imb
        self._last = est
        return est

    @property
    def last(self) -> FairEstimate | None:
        return self._last
