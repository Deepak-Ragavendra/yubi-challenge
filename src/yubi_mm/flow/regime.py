"""Market regimes and the latent fundamental price.

Three regimes drive the evaluation scenarios:

* ``calm``   - balanced two-sided flow, no direction, tight risk
* ``stress`` - volatility spike, jump-diffusion fundamentals, sweep bursts
* ``toxic``  - persistent one-sided informed flow: the fundamental drifts
  steadily while informed traders snipe stale quotes

The market maker **never** observes ``MarketWorld.fundamental`` - only the
informed trader does.  Everything the agent sees is the public book and trade
tape, which is exactly the adverse-selection problem to be solved.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Regime:
    name: str
    arrival_per_ms: float  # background order arrivals
    take_fraction: float  # share of arrivals that are marketable
    rest_ttl: tuple[int, int]  # resting order lifetime range (ms)
    fundamental_drift: float  # ticks per ms
    fundamental_vol: float  # ticks per background event
    jump_prob: float
    jump_ticks: int
    burst_prob: float  # probability of a multi-fill sweep burst
    burst_size: tuple[int, int]
    informed_edge: float  # informed trader required edge (ticks)
    informed_aggression: float  # 0..1 -> order size / frequency scale
    sweep_intensity: float  # 0..1
    arb_intensity: float  # 0..1


CALM = Regime(
    name="calm",
    arrival_per_ms=0.018,
    take_fraction=0.35,
    rest_ttl=(500, 3_000),
    fundamental_drift=0.0,
    fundamental_vol=0.10,
    jump_prob=0.0,
    jump_ticks=0,
    burst_prob=0.02,
    burst_size=(2, 4),
    informed_edge=3.0,
    informed_aggression=0.25,
    sweep_intensity=0.15,
    arb_intensity=0.15,
)

STRESS = Regime(
    name="stress",
    arrival_per_ms=0.055,
    take_fraction=0.60,
    rest_ttl=(150, 900),
    fundamental_drift=0.0,
    fundamental_vol=0.45,
    jump_prob=0.035,
    jump_ticks=5,
    burst_prob=0.18,
    burst_size=(4, 9),
    informed_edge=2.0,
    informed_aggression=0.55,
    sweep_intensity=0.75,
    arb_intensity=0.60,
)

TOXIC = Regime(
    name="toxic",
    arrival_per_ms=0.040,
    take_fraction=0.55,
    rest_ttl=(250, 1_400),
    fundamental_drift=0.0035,  # persistent drift: quotes must keep up
    fundamental_vol=0.22,
    jump_prob=0.015,
    jump_ticks=3,
    burst_prob=0.10,
    burst_size=(3, 6),
    informed_edge=1.2,
    informed_aggression=1.0,
    sweep_intensity=0.50,
    arb_intensity=0.45,
)

REGIMES: dict[str, Regime] = {r.name: r for r in (CALM, STRESS, TOXIC)}


class MarketWorld:
    """Latent fundamental price + the current regime."""

    __slots__ = ("fundamental", "rng", "regime", "_last_ts", "collar_low", "collar_high")

    def __init__(self, start_price: int, rng: random.Random, collar_low: int, collar_high: int) -> None:
        self.fundamental: float = float(start_price)
        self.rng = rng
        self.regime: Regime = CALM
        self._last_ts: int = 0
        self.collar_low = collar_low
        self.collar_high = collar_high

    def step(self, ts_ms: int) -> None:
        """Advance the fundamental between background events."""
        dt = max(0, ts_ms - self._last_ts)
        self._last_ts = ts_ms
        r = self.regime
        self.fundamental += r.fundamental_drift * dt
        self.fundamental += r.fundamental_vol * self.rng.gauss(0.0, 1.0)
        if r.jump_prob > 0 and self.rng.random() < r.jump_prob:
            sign = 1 if self.rng.random() < 0.5 else -1
            self.fundamental += sign * r.jump_ticks
        # keep the latent price inside the venue collar
        self.fundamental = float(
            max(self.collar_low, min(self.collar_high, self.fundamental))
        )

    @property
    def value(self) -> float:
        return self.fundamental
