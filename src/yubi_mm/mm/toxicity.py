"""Order-flow toxicity estimator (VPIN-style, Easley, Lopez de Prado, O'Hara).

Volume-bucketed signed volume imbalance: the market is partitioned into
buckets of equal *volume*; each bucket contributes ``|buy - sell| / total``;
the reported toxicity is the mean over the trailing window of buckets.

Why volume buckets (not time buckets): toxic order flow arrives in
volume-bursts, so equal-volume sampling is invariant to the rate at which the
market happens to trade and reacts to the *information* content instead.
"""
from __future__ import annotations

from collections import deque

from ..core.types import Fill, Side


class ToxicityEstimator:
    __slots__ = ("bucket_volume", "window", "_buckets", "_buy", "_sell", "_ewma", "alpha")

    def __init__(self, bucket_volume: int = 400, window: int = 24, alpha: float = 0.15) -> None:
        if bucket_volume <= 0 or window <= 0:
            raise ValueError("bucket_volume and window must be positive")
        self.bucket_volume = bucket_volume
        self.window = window
        self._buckets: deque[float] = deque(maxlen=window)
        self._buy: int = 0
        self._sell: int = 0
        self._ewma: float = 0.0
        self.alpha = alpha

    def on_fill(self, fill: Fill) -> None:
        if fill.aggressor is Side.BUY:
            self._buy += fill.qty
        else:
            self._sell += fill.qty
        while self._buy + self._sell >= self.bucket_volume:
            total = self._buy + self._sell
            ratio = abs(self._buy - self._sell) / total
            self._buckets.append(ratio)
            self._ewma = (1.0 - self.alpha) * self._ewma + self.alpha * ratio
            # carry the overflow into the next bucket
            carry = total - self.bucket_volume
            if self._buy >= self._sell:
                self._buy = carry
                self._sell = 0
            else:
                self._sell = carry
                self._buy = 0
            if carry == 0:
                break

    @property
    def value(self) -> float:
        """VPIN in [0, 1]: 0 = balanced flow, 1 = fully one-sided (toxic)."""
        if not self._buckets:
            return 0.0
        return sum(self._buckets) / len(self._buckets)

    @property
    def ewma(self) -> float:
        return self._ewma

    @property
    def buckets_closed(self) -> int:
        return len(self._buckets)
