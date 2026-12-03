"""Statistical validation: paired bootstrap on per-session PnL differences.

Sessions are paired (same scenario, same seed, therefore the same exogenous order flow),
so the difference Sentinel - baseline removes most market noise and the bootstrap CI on
its mean is a fair test of "is Sentinel actually better, or did it get lucky?".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class PairedComparison:
    n: int
    mean_diff: float
    ci_low: float
    ci_high: float
    win_rate: float

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 5_000, alpha: float = 0.05,
                     seed: int = 0) -> PairedComparison:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired samples must be non-empty and the same length")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return PairedComparison(int(d.size), float(d.mean()), float(lo), float(hi), float(np.mean(d > 0)))
