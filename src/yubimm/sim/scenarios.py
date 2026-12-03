"""Market scenarios.

A scenario fixes the *distribution* of the market (volatility, jumps, how much toxic
flow, which adversaries are present). The seed fixes the realisation. Named presets are
for interpretability; ``randomized`` draws every parameter from a wide range and is the
out-of-sample workload: the agent's parameters were never tuned on those draws.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str = "base"
    steps: int = 2_000
    v0: float = 10_000.0  # ticks
    sigma: float = 0.6  # ticks / step
    vol_mult: float = 1.0  # high-vol regime multiplier
    regime_switch: float = 0.0  # per-step switch probability
    jump_prob: float = 0.0
    jump_size: float = 0.0  # ticks
    scheduled_jumps: tuple[tuple[int, float], ...] = ()  # (step, size) e.g. flash crash
    noise_rate: float = 1.2  # Poisson arrivals / step
    noise_slip: int = 3
    informed_rate: float = 0.15
    informed_edge: float = 1.5
    informed_noise: float = 0.5
    informed_size: int = 8
    snipe_prob: float = 0.0
    snipe_edge: float = 1.0
    snipe_size: int = 25
    meta_prob: float = 0.0  # per-step probability a hidden meta-order starts
    meta_drift: float = 0.0  # ticks/step permanent impact while active
    meta_rate: float = 0.6
    meta_len: tuple[int, int] = (60, 200)
    spoof_prob: float = 0.0
    spoof_size: int = 80
    spoof_hit: int = 6
    bg_lag: float = 0.15  # EWMA weight of the background LP's anchor (lower = staler)
    bg_half_spread: int = 3
    bg_levels: int = 4
    bg_size: int = 6
    bg_noise: float = 0.5

    def with_steps(self, steps: int) -> "Scenario":
        return replace(self, steps=steps)

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, Scenario] = {
    "calm": Scenario(name="calm", sigma=0.4, informed_rate=0.08),
    "volatile": Scenario(name="volatile", sigma=0.7, vol_mult=3.0, regime_switch=0.01),
    "toxic_flow": Scenario(name="toxic_flow", informed_rate=0.5, informed_edge=1.0,
                           meta_prob=0.01, meta_drift=0.25, meta_rate=1.0),
    "jumps_snipers": Scenario(name="jumps_snipers", jump_prob=0.01, jump_size=10.0,
                              snipe_prob=0.6, snipe_edge=1.0),
    "trending": Scenario(name="trending", meta_prob=0.02, meta_drift=0.4, meta_rate=0.8,
                         meta_len=(150, 400)),
    "spoofing": Scenario(name="spoofing", spoof_prob=0.15, spoof_size=120, spoof_hit=8),
    "flash_crash": Scenario(name="flash_crash", scheduled_jumps=((900, -120.0), (960, 60.0)),
                            snipe_prob=0.5, informed_rate=0.3),
    # stress workloads: scales and structures far outside anything parameters were tuned on
    "stress_vol_x5": Scenario(name="stress_vol_x5", sigma=3.0, informed_rate=0.5, informed_edge=4.0,
                              meta_prob=0.01, meta_drift=0.25, meta_rate=1.0, bg_half_spread=8, noise_slip=10),
    "stress_vol_x15": Scenario(name="stress_vol_x15", sigma=9.0, informed_rate=0.5, informed_edge=10.0,
                               meta_prob=0.01, meta_drift=0.25, meta_rate=1.0, bg_half_spread=20, noise_slip=30),
    "stress_big_jumps": Scenario(name="stress_big_jumps", jump_prob=0.01, jump_size=60.0, snipe_prob=0.6),
    "stress_thin_book": Scenario(name="stress_thin_book", informed_rate=0.5, informed_edge=1.0, meta_prob=0.01,
                                 meta_drift=0.25, meta_rate=1.0, bg_size=1, bg_levels=2),
    "stress_empty_book": Scenario(name="stress_empty_book", bg_levels=0, informed_rate=0.3, noise_rate=1.5),
}


def randomized(rng: np.random.Generator, steps: int = 2_000) -> Scenario:
    """Out-of-sample market: every knob drawn independently from a wide range."""
    u = rng.uniform
    return Scenario(
        name="randomized",
        steps=steps,
        sigma=float(u(0.2, 1.2)),
        vol_mult=float(u(1.0, 4.0)),
        regime_switch=float(u(0.0, 0.02)),
        jump_prob=float(u(0.0, 0.015)),
        jump_size=float(u(2.0, 20.0)),
        noise_rate=float(u(0.5, 2.5)),
        informed_rate=float(u(0.0, 0.6)),
        informed_edge=float(u(0.5, 2.5)),
        snipe_prob=float(u(0.0, 0.8)),
        snipe_edge=float(u(0.5, 2.0)),
        meta_prob=float(u(0.0, 0.02)),
        meta_drift=float(u(0.0, 0.5)),
        meta_rate=float(u(0.2, 1.2)),
        spoof_prob=float(u(0.0, 0.2)),
        bg_lag=float(u(0.05, 0.5)),
        bg_half_spread=int(rng.integers(1, 6)),
        bg_levels=int(rng.integers(2, 6)),
        bg_size=int(rng.integers(2, 12)),
    )


def load_scenarios(path: Path) -> list[Scenario]:
    """Load scenario overrides from JSON: a list of {"preset": name, ...overrides}."""
    raw = json.loads(Path(path).read_text())
    out = []
    for item in raw:
        item = dict(item)
        base = PRESETS[item.pop("preset")] if "preset" in item else Scenario()
        for key in ("meta_len",):
            if key in item:
                item[key] = tuple(item[key])
        if "scheduled_jumps" in item:
            item["scheduled_jumps"] = tuple(tuple(x) for x in item["scheduled_jumps"])
        out.append(replace(base, **item))
    return out
