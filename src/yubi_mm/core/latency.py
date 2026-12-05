"""Command latency model.

Every order/cancel an agent submits travels through the simulated network and
only becomes visible at the exchange *after* ``base + U(0, jitter)`` ms.  This
is what makes adverse selection real: a quote is stale by the time a cancel
lands, so the agent must defend itself with TTLs, requote thresholds and
toxicity fades rather than assuming instantaneous cancellation.
"""
from __future__ import annotations

import random


class LatencyModel:
    __slots__ = ("base_ms", "jitter_ms", "_rng", "samples")

    def __init__(self, base_ms: int, jitter_ms: int, rng: random.Random) -> None:
        self.base_ms = base_ms
        self.jitter_ms = jitter_ms
        self._rng = rng
        self.samples: list[int] = []

    def sample(self) -> int:
        if self.jitter_ms <= 0:
            value = self.base_ms
        else:
            value = self.base_ms + self._rng.randint(0, self.jitter_ms)
        if len(self.samples) < 1_000_000:  # bounded memory
            self.samples.append(value)
        return value
