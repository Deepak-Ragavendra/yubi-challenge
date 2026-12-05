"""Evaluation scenarios and participant variants.

Two seed splits are reported separately, as required by the "dynamic &
adversarial generalization" mandate:

* **in-sample** seeds  - used during development for tuning
* **out-of-sample**    - held back until the end; never tuned against
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    schedule: tuple[tuple[int, str], ...]
    duration_ms: int = 60_000
    description: str = ""


SCENARIOS: dict[str, Scenario] = {
    "calm": Scenario(
        name="calm",
        schedule=((0, "calm"),),
        description="Baseline: balanced flow, no direction, 60 s",
    ),
    "stress": Scenario(
        name="stress",
        schedule=((0, "calm"), (15_000, "stress"), (45_000, "calm")),
        description="Volatility spike with jump-diffusion + sweep bursts",
    ),
    "toxic": Scenario(
        name="toxic",
        schedule=((0, "calm"), (10_000, "toxic"), (40_000, "stress")),
        description="Persistent informed drift, then a stress tail",
    ),
    "mixed": Scenario(
        name="mixed",
        schedule=(
            (0, "calm"),
            (8_000, "stress"),
            (20_000, "calm"),
            (30_000, "toxic"),
            (50_000, "stress"),
        ),
        description="Four regime flips - out-of-distribution schedule",
    ),
}

IN_SAMPLE_SEEDS: tuple[int, ...] = (7, 13, 21)
OUT_OF_SAMPLE_SEEDS: tuple[int, ...] = (101, 202)
