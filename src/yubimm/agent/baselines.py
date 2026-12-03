"""Reference market makers used as benchmarks and as opponents in the arena.

Both baselines get the same hard position cap as Sentinel (via the same RiskGate), so
any PnL difference comes from quoting logic, not from taking more risk.
"""

from __future__ import annotations

import math

from yubimm.agent.base import Agent, Gateway
from yubimm.agent.estimators import VolEstimator, external_levels
from yubimm.agent.order_manager import OrderManager, Quote
from yubimm.agent.quoting import avellaneda_stoikov
from yubimm.agent.risk import RiskGate, RiskLimits
from yubimm.core.types import MarketView, Side


def _mid(view: MarketView, last: float | None) -> float | None:
    if view.best_bid is not None and view.best_ask is not None:
        return (view.best_bid + view.best_ask) / 2
    return last


class NaiveMM(Agent):
    """Symmetric fixed spread around the visible mid. No skew, no toxicity awareness."""

    def __init__(self, name: str = "naive", half_spread: int = 2, size: int = 5,
                 limits: RiskLimits | None = None) -> None:
        self.name = name
        self.half = half_spread
        self.size = size
        self.gate = RiskGate(limits or RiskLimits())
        self.om = OrderManager()
        self._mid: float | None = None

    def on_step(self, view: MarketView, gw: Gateway) -> None:
        self._mid = _mid(view, self._mid)
        if self._mid is None:
            return
        m = self._mid
        desired = {Side.BUY: Quote(max(1, math.floor(m) - self.half), self.size),
                   Side.SELL: Quote(math.ceil(m) + self.half, self.size)}
        if view.best_ask is not None and desired[Side.BUY].price >= view.best_ask:
            desired[Side.BUY] = None
        if view.best_bid is not None and desired[Side.SELL].price <= view.best_bid:
            desired[Side.SELL] = None
        self.om.reconcile(gw, view.my_orders, desired, self.gate, view.position, m)


class AvellanedaStoikovMM(Agent):
    """Textbook A-S (2008) with a rolling horizon, EWMA vol from the mid, fixed k."""

    def __init__(self, name: str = "avellaneda", gamma: float = 0.05, k: float = 0.5,
                 horizon: float = 100.0, size: int = 5, limits: RiskLimits | None = None) -> None:
        self.name = name
        self.gamma, self.k, self.horizon, self.size = gamma, k, horizon, size
        self.gate = RiskGate(limits or RiskLimits())
        self.om = OrderManager()
        self.vol = VolEstimator(clip_sigmas=None)  # textbook: plain EWMA variance
        self._mid: float | None = None

    def on_step(self, view: MarketView, gw: Gateway) -> None:
        self._mid = _mid(view, self._mid)
        if self._mid is None:
            return
        m = self._mid
        sigma = self.vol.update(m)
        q = view.position / self.size
        b, a = avellaneda_stoikov(m, q, sigma, self.gamma, self.k, self.horizon)
        bid, ask = max(1, math.floor(b)), math.ceil(a)
        if view.best_ask is not None:
            bid = min(bid, view.best_ask - 1)
        if view.best_bid is not None:
            ask = max(ask, view.best_bid + 1)
        desired = {Side.BUY: Quote(bid, self.size) if bid < ask else None,
                   Side.SELL: Quote(ask, self.size) if bid < ask else None}
        self.om.reconcile(gw, view.my_orders, desired, self.gate, view.position, m)


class PennyJumper(Agent):
    """Predatory competitor: always steps one tick in front of the best quote to steal flow.

    This is the standard way to beat a competitive quoter. It exists to check that
    Sentinel's break-even floor stops a race to zero spread instead of joining it.
    """

    def __init__(self, name: str = "penny", size: int = 5, min_spread: int = 2,
                 limits: RiskLimits | None = None) -> None:
        self.name = name
        self.size = size
        self.min_spread = min_spread
        self.gate = RiskGate(limits or RiskLimits())
        self.om = OrderManager()
        self._mid: float | None = None

    def on_step(self, view: MarketView, gw: Gateway) -> None:
        bids = external_levels(view.bids, view.my_orders, Side.BUY)
        asks = external_levels(view.asks, view.my_orders, Side.SELL)
        if not bids or not asks:
            return
        bb, ba = bids[0].price, asks[0].price
        bid, ask = bb + 1, ba - 1
        if ask - bid < self.min_spread:
            bid, ask = bb, ba
        m = (bb + ba) / 2
        skew = round(view.position / (4 * self.size))  # crude inventory lean
        desired = {Side.BUY: Quote(max(1, bid - max(0, skew)), self.size),
                   Side.SELL: Quote(ask - min(0, skew), self.size)}
        self.om.reconcile(gw, view.my_orders, desired, self.gate, view.position, m)
