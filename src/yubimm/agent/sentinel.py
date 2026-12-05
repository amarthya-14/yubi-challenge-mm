"""Sentinel: an adversarially robust market maker.

Decision pipeline, once per step (every stage is O(1) in session length):

    view --> external book (own orders removed)
         --> robust microprice (spoof-resistant)       -> m
         --> order-flow drift (Kyle beta * OFI)        -> fair = m + drift
         --> volatility, VPIN toxicity, jump detector
         --> per-side markout cost (adverse selection actually suffered)
         --> fill-intensity fit (A, k)
         --> GLFT reservation price + half-spread, floored by markout cost, widened by toxicity
         --> RiskGate (hard invariants) --> OrderManager (minimal cancel/replace)

Every number the strategy uses is estimated online from what it observes; there is no
lookup table and no knowledge of the simulator's hidden fair value.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from yubimm.agent.base import Agent, Gateway
from yubimm.agent.estimators import (
    FlowPredictor,
    IntensityEstimator,
    MarkoutTracker,
    ToxicityMeter,
    TypicalSize,
    VolEstimator,
    external_levels,
    robust_microprice,
)
from yubimm.agent.order_manager import OrderManager, Quote
from yubimm.agent.quoting import glft_terms
from yubimm.agent.risk import Mode, RiskGate, RiskLimits
from yubimm.core.types import MarketView, Side


@dataclass(frozen=True, slots=True)
class SentinelParams:
    base_size: int = 5
    gamma: float = 0.01  # CARA risk aversion (selected on 24 training seeds incl. stress; see SUBMISSION.md)
    min_half: float = 0.5  # ticks
    compete_frac: float = 0.0  # never undercut below this fraction of the GLFT model half-spread
    widen_rate: float = 0.02  # profit controller: per-step widening while realised edge is significantly < 0
    widen_max: float = 6.0
    relax_ratio: float = 0.5  # relax speed relative to widen speed
    # False: the controller widens our model spread but never stops us matching a rival at the
    # break-even floor. True re-creates a trap: wider quotes only fill on big adverse moves,
    # measured edge falls, and the controller widens again until we stop trading at all.
    widen_floor: bool = False
    widen_z: float = 3.0  # only widen when realised edge < -widen_z standard errors
    # Glosten-Milgrom style learning from our own fills: each lot an aggressor buys FROM us is
    # evidence that value is above our price (and vice versa). The accumulated offset decays,
    # so it only matters while the evidence keeps arriving.
    fill_kappa: float = 0.3  # ticks of fair-value shift per lot of net aggressor flow against us
    fill_decay: float = 0.05  # per-step decay of that offset
    fill_cap_sigmas: float = 6.0  # |offset| <= fill_cap_sigmas * sigma
    edge: float = 0.25  # extra ticks above measured adverse-selection cost
    micro_clip: int = 15  # lots: hard cap on size counted per side in microprice
    clip_mult: float = 1.0  # adaptive clip = clip_mult * rolling median top-of-book size
    drift_cap_sigmas: float = 3.0
    vpin_free: float = 0.25  # flow imbalance tolerated before widening
    vpin_widen: float = 2.0  # spread multiplier slope above vpin_free
    size_tox: float = 0.6  # size reduction slope with vpin
    jump_sigmas: float = 4.0
    jump_min_ticks: float = 3.0
    jump_cooldown: int = 10
    jump_widen: float = 1.0  # after a jump: halve size; widening measured as no help
    soft_frac: float = 0.6  # of max_position: stop adding on that side
    max_skew: float = 15.0  # ticks
    flatten_frac: float = 0.85  # of max_position: cross the spread to cut inventory
    flatten_slip: int = 3  # max ticks through fair when cutting
    refit_every: int = 50
    compete: bool = True  # join/improve competitors down to the break-even floor
    # ablation switches (benchmark ablations and the live UI); all on in production
    use_flow: bool = True  # Kyle beta * OFI drift in fair value
    use_markout_floor: bool = True  # half-spread >= measured adverse-selection cost + edge
    # Stub-quote defence. A thin book can hold a rival's placeholder quotes (bid 1 / ask
    # 999999). Their midpoint is not a price: trusting it let two agents drag each other's
    # fair value up exponentially until the maths overflowed. A spread wider than this is
    # treated as no two-sided information, and fair value moves at most max_move per step.
    max_spread_ticks: float = 40.0
    max_spread_sigmas: float = 30.0
    max_move_ticks: float = 150.0  # > the 120-tick flash crash, so real jumps pass in one step
    max_move_sigmas: float = 30.0


class Sentinel(Agent):
    def __init__(self, name: str = "sentinel", params: SentinelParams | None = None,
                 limits: RiskLimits | None = None) -> None:
        self.name = name
        self.p = params or SentinelParams()
        self.limits = limits or RiskLimits()
        self.gate = RiskGate(self.limits)
        self.om = OrderManager()
        self.flow = FlowPredictor()
        self.vol = VolEstimator()
        self.tox = ToxicityMeter()
        self.markout = MarkoutTracker()
        self.intensity = IntensityEstimator()
        self.typical = TypicalSize()
        self.fair: float | None = None
        self._last_micro: float | None = None
        self._defensive_until = -1
        self._quoted_dist: dict[Side, float] = {}
        self.widen = {Side.BUY: 1.0, Side.SELL: 1.0}
        self.fill_offset = 0.0
        self.latencies_ns: list[int] = []
        self.diag: dict[str, float] = {}
        self.faults = 0  # steps where _decide raised; must stay 0 (asserted in tests)

    # ------------------------------------------------------------------ main loop
    def on_step(self, view: MarketView, gw: Gateway) -> None:
        t0 = time.perf_counter_ns()
        try:
            self._decide(view, gw)
        except Exception:
            # Last line of defence: a live agent must never die mid-session. Pull every
            # quote (the safe state under I1-I3) and re-anchor on the next snapshot.
            self.faults += 1
            self.fair = None
            self._last_micro = None
            gw.cancel_all()
        finally:
            self.latencies_ns.append(time.perf_counter_ns() - t0)

    def _decide(self, view: MarketView, gw: Gateway) -> None:
        p = self.p
        bids = external_levels(view.bids, view.my_orders, Side.BUY)
        asks = external_levels(view.asks, view.my_orders, Side.SELL)

        self.typical.update(bids, asks)
        clip = max(1, min(p.micro_clip, round(p.clip_mult * self.typical.median)))
        sigma_prev = self.vol.sigma
        micro = None
        if bids and asks and asks[0].price - bids[0].price <= max(p.max_spread_ticks,
                                                                   p.max_spread_sigmas * sigma_prev):
            micro = robust_microprice(bids, asks, clip)
        if micro is None:
            micro = self._fallback_micro(bids, asks, view.reference)
        if micro is None or not math.isfinite(micro):  # nothing known about price: stay out
            if view.my_orders:
                gw.cancel_all()
            return
        if self.fair is not None:
            step_cap = max(p.max_move_ticks, p.max_move_sigmas * sigma_prev)
            micro = max(self.fair - step_cap, min(self.fair + step_cap, micro))

        if self._last_micro is not None:
            jump = abs(micro - self._last_micro)
            if jump > max(p.jump_sigmas * sigma_prev, p.jump_min_ticks):
                self._defensive_until = view.step + p.jump_cooldown
        self._last_micro = micro

        # Fills reported now happened while the previous quotes were live, so they are
        # attributed to the previous fair value.
        prev_fair = self.fair if self.fair is not None else micro
        self.markout.on_fills(view.my_fills, self.name, prev_fair)
        self._record_intensity(view)

        self.flow.update(view.tape, micro)
        drift = self.flow.predicted_drift(p.drift_cap_sigmas * sigma_prev * math.sqrt(self.flow.h)) if p.use_flow else 0.0
        fair = micro + drift + self._fill_learning(view, sigma_prev)
        self.fair = fair
        sigma = self.vol.update(fair)
        vpin = self.tox.update(view.tape)
        self.markout.update(view.step, fair, sigma)
        self._profit_control()
        if view.step % p.refit_every == 0:
            self.intensity.refit()

        pnl = view.cash + view.position * fair
        mode = self.gate.update_pnl(view.step, pnl)

        desired = self._quotes(view, fair, sigma, vpin, mode, bids, asks)
        live = self.om.reconcile(gw, view.my_orders, desired, self.gate, view.position, fair)
        self._maybe_flatten(view, gw, fair, live, bids, asks, mode)

        self._quoted_dist = {
            side: abs(q.price - fair) for side, q in desired.items() if q is not None
        }
        self.diag = {"fair": fair, "sigma": sigma, "vpin": vpin, "beta": self.flow.beta,
                     "k": self.intensity.k, "A": self.intensity.A,
                     "adv_bid": self.markout.cost[Side.BUY], "adv_ask": self.markout.cost[Side.SELL]}

    # ------------------------------------------------------------------ pieces
    def _fill_learning(self, view: MarketView, sigma: float) -> float:
        """Offset from our own fills. Lots bought from us by aggressors push fair value up,
        lots sold to us push it down. This information is independent of the visible book,
        which matters when the book is made only of other market makers' guesses."""
        p = self.p
        if p.fill_kappa <= 0:
            return 0.0
        net = sum(int(f.aggressor) * f.qty for f in view.my_fills if f.maker == self.name)
        cap = p.fill_cap_sigmas * max(sigma, self.vol.floor)
        self.fill_offset = (1 - p.fill_decay) * self.fill_offset + p.fill_kappa * net
        self.fill_offset = max(-cap, min(cap, self.fill_offset))
        return self.fill_offset

    def _profit_control(self) -> None:
        """Integral-style feedback on the real objective. If fills on a side keep losing money
        h steps later (spread included), widen that side a little every step; relax slowly
        once they are profitable. This catches the case the cost floor cannot: behind a tighter
        rival only the toxic flow reaches you, and the further out you quote the more toxic
        it gets, so "floor = measured cost" chases its own tail."""
        p = self.p
        if p.widen_rate <= 0:
            return
        mk = self.markout
        n = mk.n[Side.BUY] + mk.n[Side.SELL]
        if n < 40:
            return
        # one symmetric factor: widening a single side acts as an unintended inventory skew
        edge = (mk.profit[Side.BUY] * mk.n[Side.BUY] + mk.profit[Side.SELL] * mk.n[Side.SELL]) / n
        # standard error of an EWMA mean of h-step markouts: per-fill noise ~ sigma*sqrt(h),
        # effective sample size of an EWMA with weight alpha ~ 2/alpha - 1
        se = self.vol.sigma * math.sqrt(mk.h) / math.sqrt(2.0 / mk.alpha - 1.0)
        w = self.widen[Side.BUY]
        if edge < -p.widen_z * se:
            w = min(p.widen_max, w * (1 + p.widen_rate))
        elif edge > 0:
            w = max(1.0, w * (1 - p.widen_rate * p.relax_ratio))
        self.widen[Side.BUY] = self.widen[Side.SELL] = w

    def _fallback_micro(self, bids, asks, reference: float | None) -> float | None:
        """One-sided or empty book: keep the last fair value, constrained by the side we see.

        Before we have any estimate, fall back to the venue's reference price (last trade or
        opening price). Without this, an agent that waits for a two-sided book would never
        quote in a market that starts empty, and if every participant waits, no market
        ever forms.
        """
        prev = self.fair if self.fair is not None else reference
        if bids and asks:  # two-sided but too wide to price from: value is still inside it
            lo, hi = bids[0].price + 0.5, asks[0].price - 0.5
            return min(max(prev, lo), hi) if prev is not None else None
        if bids and not asks:
            floor = bids[0].price + 0.5
            return max(prev, floor) if prev is not None else floor + 0.5
        if asks and not bids:
            cap = asks[0].price - 0.5
            return min(prev, cap) if prev is not None else cap - 0.5
        return prev

    def _record_intensity(self, view: MarketView) -> None:
        if not self._quoted_dist:
            return
        hit_sides = {f.aggressor.opposite for f in view.my_fills if f.maker == self.name}
        for side, dist in self._quoted_dist.items():
            self.intensity.record(dist, side in hit_sides)

    def _quotes(self, view, fair, sigma, vpin, mode, bids, asks) -> dict[Side, Quote | None]:
        p, lim = self.p, self.limits
        pos = view.position
        q_units = pos / p.base_size
        terms = glft_terms(sigma, p.gamma, self.intensity.k, self.intensity.A)
        skew = max(-p.max_skew, min(p.max_skew, q_units * terms.skew_per_unit))
        r = fair - skew

        mult = 1.0 + p.vpin_widen * max(0.0, vpin - p.vpin_free)
        defensive = view.step < self._defensive_until
        if defensive:
            mult *= p.jump_widen
        # floor: the tightest half-spread that still covers measured adverse selection
        adverse = self.markout.cost if p.use_markout_floor else {Side.BUY: 0.0, Side.SELL: 0.0}
        wf = self.widen if p.widen_floor else {Side.BUY: 1.0, Side.SELL: 1.0}
        floor_half = {s: max(p.min_half, adverse[s] + p.edge) * mult * wf[s] for s in (Side.BUY, Side.SELL)}
        half = {s: max(terms.half_spread * mult * self.widen[s], floor_half[s]) for s in (Side.BUY, Side.SELL)}
        size = max(1, round(p.base_size * max(0.2, 1.0 - p.size_tox * vpin) * (0.5 if defensive else 1.0)))

        bid_px = math.floor(r - half[Side.BUY])
        ask_px = math.ceil(r + half[Side.SELL])
        if p.compete:
            # undercutting rivals is allowed down to the break-even floor, and never below a
            # fraction of the model's own optimal spread (stops being dragged by stale rivals)
            comp_floor = {s: max(floor_half[s], p.compete_frac * half[s]) for s in (Side.BUY, Side.SELL)}
            bid_px, ask_px = self._compete(bid_px, ask_px, r, comp_floor, bids, asks)
        # never cross the external book (post-only would be rejected anyway)
        if asks:
            bid_px = min(bid_px, asks[0].price - 1)
        if bids:
            ask_px = max(ask_px, bids[0].price + 1)
        if bid_px >= ask_px:  # only possible with a locked external book; step back
            bid_px, ask_px = math.floor(fair) - 1, math.ceil(fair) + 1

        out: dict[Side, Quote | None] = {Side.BUY: None, Side.SELL: None}
        if mode is not Mode.NORMAL:
            # reduce-only: one passive order on the reducing side, close to fair
            if pos > 0:
                px = max(math.ceil(fair), (bids[0].price + 1) if bids else 1)
                out[Side.SELL] = Quote(px, min(pos, lim.max_order_qty))
            elif pos < 0:
                px = min(math.floor(fair), (asks[0].price - 1) if asks else math.floor(fair))
                out[Side.BUY] = Quote(max(1, px), min(-pos, lim.max_order_qty))
            return out

        soft = p.soft_frac * lim.max_position
        if pos < soft and bid_px >= 1:
            out[Side.BUY] = Quote(bid_px, size)
        if pos > -soft:
            out[Side.SELL] = Quote(ask_px, size)
        return out

    @staticmethod
    def _compete(bid_px, ask_px, r, floor_half, bids, asks) -> tuple[int, int]:
        """Queue-aware pricing against other liquidity providers.

        If a competitor already shows a better price than our model price, quoting behind
        it earns nothing. Step one tick in front of it, or join it, but never past the
        break-even floor ``r -/+ floor_half``. The floor is what stops a race to zero spread.
        """
        max_bid = math.floor(r - floor_half[Side.BUY])
        min_ask = math.ceil(r + floor_half[Side.SELL])
        ext_bb = bids[0].price if bids else None
        ext_ba = asks[0].price if asks else None
        if ext_bb is not None and ext_bb >= bid_px:
            improve = ext_bb + 1
            if improve <= max_bid and (ext_ba is None or improve < ext_ba):
                bid_px = improve
            elif ext_bb <= max_bid:
                bid_px = ext_bb
        if ext_ba is not None and ext_ba <= ask_px:
            improve = ext_ba - 1
            if improve >= min_ask and (ext_bb is None or improve > ext_bb):
                ask_px = improve
            elif ext_ba >= min_ask:
                ask_px = ext_ba
        return bid_px, ask_px

    def _maybe_flatten(self, view, gw, fair, live, bids, asks, mode) -> None:
        """Inventory emergency: pay the spread to get back under the soft limit."""
        p, lim = self.p, self.limits
        pos = view.position
        trigger = p.flatten_frac * lim.max_position
        if abs(pos) < trigger and mode is not Mode.WIND_DOWN:
            return
        target = int(p.soft_frac * lim.max_position) if mode is Mode.NORMAL else 0
        qty = abs(pos) - target
        if qty <= 0:
            return
        if pos > 0 and bids:
            side, px = Side.SELL, max(1, math.floor(fair) - p.flatten_slip)
            if bids[0].price < px:
                return
        elif pos < 0 and asks:
            side, px = Side.BUY, math.ceil(fair) + p.flatten_slip
            if asks[0].price > px:
                return
        else:
            return
        # Our passive reducing quote on this side would starve the IOC in the gate's
        # worst-case accounting, so cancel it first. Only successfully cancelled orders
        # leave the exposure set the gate sees.
        remaining = []
        for o in live:
            if o.side is side and gw.cancel(o.oid):
                continue
            remaining.append(o)
        allowed = self.gate.allowed_qty(side, px, qty, pos, remaining, fair)
        if allowed > 0:
            gw.place(side, px, allowed, post_only=False, ioc=True)
