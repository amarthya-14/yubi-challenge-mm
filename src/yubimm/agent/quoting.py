"""Optimal quoting: Gueant-Lehalle-Fernandez-Tapia (GLFT, 2013) closed form.

Model: mid follows arithmetic Brownian motion with vol ``sigma`` (ticks/sqrt(step)); market
orders hit a quote at distance ``delta`` with intensity ``A * exp(-k * delta)``; the market
maker has CARA risk aversion ``gamma``. In the infinite-horizon (ergodic) limit the optimal
distances, for inventory ``q`` measured in quote-size units, are approximately

    delta_bid = h + (2q + 1)/2 * c
    delta_ask = h - (2q - 1)/2 * c

    h = (1/gamma) * ln(1 + gamma/k)
    c = sqrt( sigma^2 * gamma / (2 k A) * (1 + gamma/k)^(1 + k/gamma) )

which we rewrite as a reservation price ``r = fair - q*c`` and a symmetric half-spread
``h + c/2``. Unlike Avellaneda-Stoikov there is no terminal time T, which suits a
continuous tournament with no known end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GLFTTerms:
    half_spread: float  # h + c/2, ticks
    skew_per_unit: float  # c, ticks per quote-size unit of inventory


def glft_terms(sigma: float, gamma: float, k: float, A: float) -> GLFTTerms:
    if sigma < 0 or gamma <= 0 or k <= 0 or A <= 0:
        raise ValueError("glft requires sigma>=0 and gamma, k, A > 0")
    h = math.log1p(gamma / k) / gamma
    # (1+g/k)^(1+k/g) computed in log space: it overflows for k/g >> 1
    log_pow = (1.0 + k / gamma) * math.log1p(gamma / k)
    log_c2 = math.log(sigma * sigma * gamma / (2.0 * k * A)) + log_pow if sigma > 0 else -math.inf
    c = math.exp(0.5 * min(log_c2, 50.0)) if sigma > 0 else 0.0
    return GLFTTerms(half_spread=h + c / 2.0, skew_per_unit=c)


def avellaneda_stoikov(mid: float, q: float, sigma: float, gamma: float, k: float, horizon: float) -> tuple[float, float]:
    """Classic finite-horizon A-S quotes (used by the baseline agent)."""
    r = mid - q * gamma * sigma * sigma * horizon
    half = 0.5 * gamma * sigma * sigma * horizon + math.log1p(gamma / k) / gamma
    return r - half, r + half
