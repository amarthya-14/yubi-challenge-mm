"""Exogenous market participants. Only these actors see the hidden fair value ``V``.

* ``ValueProcess``   hidden fundamental: diffusion + vol regimes + jumps + meta-order drift
* ``NoiseTraders``   uninformed market orders (the flow a market maker earns from)
* ``Informed``       know V (with noise); hit any quote that is mispriced by > edge
* ``Sniper``         latency arbitrageur: acts *before* market makers can requote after a move
* ``MetaTrader``     hidden parent order that trades persistently in the direction of the drift
* ``Spoofer``        posts large fake size to bend microprice, trades against whoever leans on it
* ``BackgroundLP``   slow, stale liquidity provider that keeps the book populated
"""

from __future__ import annotations

import math

import numpy as np

from yubimm.core.types import Side
from yubimm.exchange.exchange import Exchange
from yubimm.sim.scenarios import Scenario


class ValueProcess:
    def __init__(self, sc: Scenario, rng: np.random.Generator) -> None:
        self.sc = sc
        self.rng = rng
        self.v = sc.v0
        self.high_vol = False
        self.meta_dir = 0
        self.meta_left = 0
        self._jumps = dict(sc.scheduled_jumps)

    def step(self, t: int) -> float:
        sc, rng = self.sc, self.rng
        if sc.regime_switch and rng.random() < sc.regime_switch:
            self.high_vol = not self.high_vol
        sigma = sc.sigma * (sc.vol_mult if self.high_vol else 1.0)
        dv = sigma * rng.standard_normal()
        if sc.jump_prob and rng.random() < sc.jump_prob:
            dv += (1 if rng.random() < 0.5 else -1) * sc.jump_size * (0.5 + rng.random())
        if t in self._jumps:
            dv += self._jumps[t]
        if self.meta_left == 0 and sc.meta_prob and rng.random() < sc.meta_prob:
            self.meta_dir = 1 if rng.random() < 0.5 else -1
            self.meta_left = int(rng.integers(sc.meta_len[0], sc.meta_len[1] + 1))
        if self.meta_left > 0:
            dv += self.meta_dir * sc.meta_drift
            self.meta_left -= 1
            if self.meta_left == 0:
                self.meta_dir = 0
        self.v = max(50.0, self.v + dv)
        return self.v


def _ioc(ex: Exchange, owner: str, side: Side, limit: int, qty: int) -> None:
    if qty > 0 and limit >= 1:
        ex.submit(owner, side, limit, qty, ioc=True)


class NoiseTraders:
    name = "noise"

    def __init__(self, sc: Scenario, rng: np.random.Generator) -> None:
        self.sc, self.rng = sc, rng

    def arrivals(self) -> int:
        return int(self.rng.poisson(self.sc.noise_rate))

    def act(self, ex: Exchange) -> None:
        side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
        best = ex.book.best(side.opposite)
        if best is None:
            return
        qty = int(min(10, self.rng.geometric(0.45)))
        limit = best + self.sc.noise_slip if side is Side.BUY else best - self.sc.noise_slip
        _ioc(ex, self.name, side, limit, qty)


class Informed:
    name = "informed"

    def __init__(self, sc: Scenario, rng: np.random.Generator) -> None:
        self.sc, self.rng = sc, rng

    def arrivals(self) -> int:
        return int(self.rng.poisson(self.sc.informed_rate))

    def act(self, ex: Exchange, v: float) -> None:
        sc = self.sc
        est = v + sc.informed_noise * self.rng.standard_normal()
        ba, bb = ex.book.best(Side.SELL), ex.book.best(Side.BUY)
        if ba is not None and ba <= est - sc.informed_edge:
            _ioc(ex, self.name, Side.BUY, math.floor(est - sc.informed_edge), sc.informed_size)
        elif bb is not None and bb >= est + sc.informed_edge:
            _ioc(ex, self.name, Side.SELL, math.ceil(est + sc.informed_edge), sc.informed_size)


class Sniper:
    name = "sniper"

    def __init__(self, sc: Scenario, rng: np.random.Generator) -> None:
        self.sc, self.rng = sc, rng

    def act(self, ex: Exchange, v: float) -> None:
        sc = self.sc
        if not sc.snipe_prob or self.rng.random() >= sc.snipe_prob:
            return
        ba, bb = ex.book.best(Side.SELL), ex.book.best(Side.BUY)
        if ba is not None and ba <= v - sc.snipe_edge:
            _ioc(ex, self.name, Side.BUY, math.floor(v - sc.snipe_edge), sc.snipe_size)
        if bb is not None and bb >= v + sc.snipe_edge:
            _ioc(ex, self.name, Side.SELL, math.ceil(v + sc.snipe_edge), sc.snipe_size)


class MetaTrader:
    name = "meta"

    def __init__(self, sc: Scenario, rng: np.random.Generator) -> None:
        self.sc, self.rng = sc, rng

    def arrivals(self, value: ValueProcess) -> int:
        if value.meta_dir == 0:
            return 0
        return int(self.rng.poisson(self.sc.meta_rate))

    def act(self, ex: Exchange, value: ValueProcess) -> None:
        side = Side.BUY if value.meta_dir > 0 else Side.SELL
        best = ex.book.best(side.opposite)
        if best is None:
            return
        qty = int(self.rng.integers(1, 4))
        _ioc(ex, self.name, side, best + 1 if side is Side.BUY else best - 1, qty)


class Spoofer:
    """Two-phase manipulation: (1) post a huge non-bona-fide order on side s at the touch;
    (2) next step, trade the *other* way against market makers whose quotes moved toward
    the fake pressure, then pull the spoof."""

    name = "spoofer"

    def __init__(self, sc: Scenario, rng: np.random.Generator) -> None:
        self.sc, self.rng = sc, rng
        self.spoof_oid: int | None = None
        self.spoof_side: Side | None = None

    def act(self, ex: Exchange, v: float) -> None:
        sc = self.sc
        if self.spoof_oid is not None and self.spoof_side is not None:
            # phase 2: exploit then cancel
            if self.spoof_side is Side.BUY:
                bb = ex.book.best(Side.BUY)
                if bb is not None and bb > v:
                    _ioc(ex, self.name, Side.SELL, math.ceil(v), sc.spoof_hit)
            else:
                ba = ex.book.best(Side.SELL)
                if ba is not None and ba < v:
                    _ioc(ex, self.name, Side.BUY, math.floor(v), sc.spoof_hit)
            ex.cancel(self.name, self.spoof_oid)
            self.spoof_oid = self.spoof_side = None
            return
        if not sc.spoof_prob or self.rng.random() >= sc.spoof_prob:
            return
        side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
        best = ex.book.best(side)
        if best is None:
            return
        res = ex.submit(self.name, side, best, sc.spoof_size, post_only=True)
        if res.accepted:
            self.spoof_oid, self.spoof_side = res.oid, side


class BackgroundLP:
    name = "bg_lp"

    def __init__(self, sc: Scenario, rng: np.random.Generator) -> None:
        self.sc, self.rng = sc, rng
        self.anchor = sc.v0

    def act(self, ex: Exchange, v: float) -> None:
        sc = self.sc
        self.anchor += sc.bg_lag * (v - self.anchor)
        a = self.anchor + sc.bg_noise * self.rng.standard_normal()
        ex.cancel_all(self.name)
        bb, ba = ex.book.best(Side.BUY), ex.book.best(Side.SELL)
        for i in range(sc.bg_levels):
            bid = math.floor(a) - sc.bg_half_spread - i
            ask = math.ceil(a) + sc.bg_half_spread + i
            if bid >= 1 and (ba is None or bid < ba):
                ex.submit(self.name, Side.BUY, bid, sc.bg_size, post_only=True)
            if bb is None or ask > bb:
                ex.submit(self.name, Side.SELL, ask, sc.bg_size, post_only=True)
