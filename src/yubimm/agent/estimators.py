"""Online estimators used by the Sentinel agent.

Every estimator is O(1) per update (EWMA moments or a fixed-size ring buffer), so the
agent's decision latency does not grow with the length of the session.
"""

from __future__ import annotations

import math
from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass

from yubimm.core.types import BookLevel, Fill, OwnOrder, Side, Trade


def ewma(prev: float, x: float, alpha: float) -> float:
    return prev + alpha * (x - prev)


# ---------------------------------------------------------------------------- book
def external_levels(levels: list[BookLevel], mine: list[OwnOrder], side: Side) -> list[BookLevel]:
    """Remove our own resting quantity so we never estimate fair value from our own quotes."""
    own: dict[int, int] = {}
    for o in mine:
        if o.side is side:
            own[o.price] = own.get(o.price, 0) + o.qty
    out = []
    for lv in levels:
        q = lv.qty - own.get(lv.price, 0)
        if q > 0:
            out.append(BookLevel(lv.price, q))
    return out


def robust_microprice(bids: list[BookLevel], asks: list[BookLevel], clip: int) -> float | None:
    """Imbalance-weighted mid with each side's size clipped at ``clip`` lots.

    Plain microprice ``(b*Va + a*Vb)/(Va+Vb)`` can be pushed all the way to the far touch by
    one large non-bona-fide order (spoofing). Clipping bounds that influence to
    ``spread * (clip/(clip+min_size) - 1/2)``: a spoofer can move our fair value by at most
    a fraction of the spread, no matter how large the fake order is.
    """
    if not bids or not asks:
        return None
    b, a = bids[0], asks[0]
    vb, va = min(b.qty, clip), min(a.qty, clip)
    return (b.price * va + a.price * vb) / (va + vb)


class TypicalSize:
    """Rolling median of displayed top-of-book sizes (external liquidity only).

    Used as the microprice clip. A median has a 50% breakdown point: a spoofer must be
    present in more than half of all observations to move it, whereas it can drag a mean
    arbitrarily far with a single huge order. Insertion is O(log n) with ``insort``; the
    window is fixed, so cost does not grow with session length.
    """

    def __init__(self, window: int = 256, init: int = 5) -> None:
        self.window = window
        self._fifo: deque[int] = deque()
        self._sorted: list[int] = []
        self.init = init

    def update(self, bids: list[BookLevel], asks: list[BookLevel]) -> None:
        for levels in (bids, asks):
            if levels:
                q = levels[0].qty
                self._fifo.append(q)
                insort(self._sorted, q)
                if len(self._fifo) > self.window:
                    old = self._fifo.popleft()
                    del self._sorted[bisect_left(self._sorted, old)]

    @property
    def median(self) -> int:
        if not self._sorted:
            return self.init
        return self._sorted[len(self._sorted) // 2]


# ---------------------------------------------------------------------------- flow
class FlowPredictor:
    """Kyle-style order-flow signal: E[m_{t+H} - m_t | OFI_t] = beta * OFI_t.

    OFI is an EWMA of signed aggressor volume. ``beta`` is re-estimated online by an
    exponentially weighted ridge regression of the realised H-step mid change on the OFI
    observed H steps earlier, so it is learned from out-of-sample outcomes only (no
    look-ahead). beta is sign-constrained to >= 0 (Kyle's lambda is non-negative) and capped.
    """

    def __init__(self, horizon: int = 5, alpha_ofi: float = 0.3, alpha_reg: float = 0.01,
                 ridge: float = 4.0, beta_max: float = 0.5) -> None:
        self.h = horizon
        self.a_ofi = alpha_ofi
        self.a_reg = alpha_reg
        self.ridge = ridge
        self.beta_max = beta_max
        self.ofi = 0.0
        self.sxx = 0.0
        self.sxy = 0.0
        self.beta = 0.0
        self._hist: deque[tuple[float, float]] = deque(maxlen=horizon + 1)

    def update(self, tape: list[Trade], mid: float) -> None:
        signed = float(sum(int(t.aggressor) * t.qty for t in tape))
        self.ofi = ewma(self.ofi, signed, self.a_ofi)
        self._hist.append((self.ofi, mid))
        if len(self._hist) == self.h + 1:
            x_old, m_old = self._hist[0]
            y = mid - m_old
            self.sxx = ewma(self.sxx, x_old * x_old, self.a_reg)
            self.sxy = ewma(self.sxy, x_old * y, self.a_reg)
            self.beta = min(self.beta_max, max(0.0, self.sxy / (self.sxx + self.ridge)))

    def predicted_drift(self, cap: float) -> float:
        d = self.beta * self.ofi
        return max(-cap, min(cap, d))


class VolEstimator:
    """Jump-robust EWMA of squared one-step changes (ticks^2/step) with a floor.

    Each squared change is winsorised at ``(clip_sigmas * sigma)^2`` before it enters the
    EWMA. A single 15-tick jump would otherwise inflate sigma for ~1/alpha steps and keep
    spreads needlessly wide long after the jump is over. Jumps are handled separately by
    the jump detector (short defensive window); this estimator tracks diffusive risk.
    """

    def __init__(self, alpha: float = 0.05, floor: float = 0.3, init: float = 1.0,
                 clip_sigmas: float | None = 4.0) -> None:
        self.alpha = alpha
        self.floor = floor
        self.clip = clip_sigmas
        self.var = init * init
        self._last: float | None = None

    def update(self, x: float) -> float:
        if self._last is not None:
            d2 = (x - self._last) ** 2
            if self.clip is not None:
                d2 = min(d2, (self.clip * self.sigma) ** 2)
            self.var = ewma(self.var, d2, self.alpha)
        self._last = x
        return self.sigma

    @property
    def sigma(self) -> float:
        return max(self.floor, math.sqrt(self.var))


class ToxicityMeter:
    """VPIN-style flow imbalance: |B - S| / (B + S) over an EWMA window of aggressor volume."""

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha
        self.buy = 0.0
        self.sell = 0.0

    def update(self, tape: list[Trade]) -> float:
        b = float(sum(t.qty for t in tape if t.aggressor is Side.BUY))
        s = float(sum(t.qty for t in tape if t.aggressor is Side.SELL))
        self.buy = ewma(self.buy, b, self.alpha)
        self.sell = ewma(self.sell, s, self.alpha)
        return self.vpin

    @property
    def vpin(self) -> float:
        tot = self.buy + self.sell
        return abs(self.buy - self.sell) / tot if tot > 1e-9 else 0.0


@dataclass(slots=True)
class _Pending:
    step: int
    side: Side  # our side
    qty: int
    fair_at_fill: float
    price: int


class MarkoutTracker:
    """Measures adverse selection on *our own* fills, per side.

    For every maker fill we wait ``horizon`` steps and record
    ``adverse = -side * (fair_{t+h} - fair_t)`` per lot: how far the market moved against
    the inventory we just acquired. Its EWMA is the empirical adverse-selection cost; the
    Glosten-Milgrom zero-profit condition says the half-spread on that side must exceed it.
    """

    def __init__(self, horizon: int = 10, alpha: float = 0.05, max_pending: int = 4096,
                 clip_sigmas: float = 3.0, idle_decay: float = 0.01) -> None:
        self.h = horizon
        self.alpha = alpha
        self.clip_sigmas = clip_sigmas
        self.idle_decay = idle_decay
        self.cost = {Side.BUY: 0.0, Side.SELL: 0.0}
        # realised edge per lot after h steps, spread included: side * (fair_{t+h} - price)
        self.profit = {Side.BUY: 0.0, Side.SELL: 0.0}
        self.n = {Side.BUY: 0, Side.SELL: 0}
        self._pending: deque[_Pending] = deque(maxlen=max_pending)

    def on_fills(self, fills: list[Fill], me: str, fair: float) -> None:
        for f in fills:
            if f.maker == me:
                side = f.aggressor.opposite
            elif f.taker == me:
                side = f.aggressor
            else:
                continue
            self._pending.append(_Pending(f.step, side, f.qty, fair, f.price))

    def update(self, step: int, fair: float, sigma: float) -> None:
        """Mature fills older than the horizon; otherwise relax the estimate toward zero.

        Two guards against an absorbing state: (1) each observation is clipped at
        ``clip_sigmas * sigma * sqrt(h)`` so one jump cannot dominate the estimate (jumps
        are the jump detector's job); (2) on steps where nothing matures, the cost decays
        toward 0. Without (2) a large cost widens the quote, the wide quote stops getting
        filled, and with no fills the estimate never comes back down.
        """
        cap = self.clip_sigmas * sigma * math.sqrt(self.h)
        matured = set()
        while self._pending and step - self._pending[0].step >= self.h:
            p = self._pending.popleft()
            adverse = max(-cap, min(cap, -int(p.side) * (fair - p.fair_at_fill)))
            # qty-weighted EWMA: apply the update once per lot (bounded)
            w = 1.0 - (1.0 - self.alpha) ** min(p.qty, 50)
            self.cost[p.side] = ewma(self.cost[p.side], adverse, w)
            profit = max(-cap, min(cap, int(p.side) * (fair - p.price)))
            self.profit[p.side] = ewma(self.profit[p.side], profit, w)
            self.n[p.side] += p.qty
            matured.add(p.side)
        for side in (Side.BUY, Side.SELL):
            if side not in matured:
                self.cost[side] *= 1.0 - self.idle_decay


class IntensityEstimator:
    """Fits the fill-intensity curve lambda(delta) = A * exp(-k * delta) online.

    Each step, for each quoted side, we record exposure at the integer distance (ticks) of
    our quote from fair value and whether it was hit. A weighted least-squares fit of
    log(rate) on distance, shrunk toward a prior with pseudo-counts, gives (A, k). k drives
    the GLFT optimal spread, so the agent automatically tightens when the market rewards
    tight quotes and widens when only far quotes get filled safely.
    """

    def __init__(self, max_dist: int = 12, prior_a: float = 0.6, prior_k: float = 0.35,
                 prior_weight: float = 30.0, decay: float = 0.98) -> None:
        self.max_dist = max_dist
        self.prior_a = prior_a
        self.prior_k = prior_k
        self.prior_w = prior_weight
        self.decay = decay
        self.expo = [0.0] * (max_dist + 1)
        self.hits = [0.0] * (max_dist + 1)
        self.A = prior_a
        self.k = prior_k

    def record(self, dist: float, hit: bool) -> None:
        d = int(min(self.max_dist, max(0, round(dist))))
        self.expo[d] += 1.0
        self.hits[d] += 1.0 if hit else 0.0

    def refit(self) -> None:
        xs, ys, ws = [], [], []
        for d in range(1, self.max_dist + 1):
            prior_rate = self.prior_a * math.exp(-self.prior_k * d)
            e = self.expo[d] + self.prior_w
            h = self.hits[d] + self.prior_w * prior_rate
            xs.append(float(d))
            ys.append(math.log(h / e))
            ws.append(e)
        sw = sum(ws)
        mx = sum(w * x for w, x in zip(ws, xs)) / sw
        my = sum(w * y for w, y in zip(ws, ys)) / sw
        sxx = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
        sxy = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys))
        slope = sxy / sxx if sxx > 0 else -self.prior_k
        self.k = min(3.0, max(0.05, -slope))
        self.A = min(5.0, max(0.01, math.exp(my + self.k * mx)))
        # forget per refit so the fit tracks regime changes / new competitors
        self.expo = [e * self.decay for e in self.expo]
        self.hits = [h * self.decay for h in self.hits]
