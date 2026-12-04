"""Unit + edge-case tests for the agent's estimators, quoting math, risk and order management."""

import math

import numpy as np
import pytest

from yubimm.agent.estimators import (
    FlowPredictor,
    IntensityEstimator,
    MarkoutTracker,
    VolEstimator,
    external_levels,
    robust_microprice,
)
from yubimm.agent.order_manager import OrderManager, Quote
from yubimm.agent.quoting import avellaneda_stoikov, glft_terms
from yubimm.agent.risk import Mode, RiskGate, RiskLimits
from yubimm.agent.sentinel import Sentinel
from yubimm.core.types import BookLevel, Fill, MarketView, OrderResult, OwnOrder, Side, Trade


# ------------------------------------------------------------------ quoting math
def test_glft_matches_closed_form():
    sigma, gamma, k, A = 0.8, 0.1, 0.5, 0.9
    t = glft_terms(sigma, gamma, k, A)
    h = math.log(1 + gamma / k) / gamma
    c = math.sqrt(sigma**2 * gamma / (2 * k * A) * (1 + gamma / k) ** (1 + k / gamma))
    assert t.half_spread == pytest.approx(h + c / 2)
    assert t.skew_per_unit == pytest.approx(c)


def test_glft_comparative_statics():
    base = glft_terms(1.0, 0.05, 0.5, 1.0)
    assert glft_terms(2.0, 0.05, 0.5, 1.0).skew_per_unit > base.skew_per_unit  # more vol, more skew
    assert glft_terms(1.0, 0.05, 1.0, 1.0).half_spread < base.half_spread  # steeper fill decay, tighter
    assert glft_terms(0.0, 0.05, 0.5, 1.0).skew_per_unit == 0.0


def test_glft_no_overflow_for_extreme_ratio():
    t = glft_terms(1.0, 1e-4, 3.0, 1.0)  # k/gamma = 30000 -> naive pow overflows
    assert math.isfinite(t.half_spread) and math.isfinite(t.skew_per_unit)


def test_glft_rejects_invalid():
    with pytest.raises(ValueError):
        glft_terms(1.0, 0.0, 0.5, 1.0)


def test_avellaneda_stoikov_skews_against_inventory():
    b0, a0 = avellaneda_stoikov(100, 0, 1, 0.1, 1.5, 10)
    b1, a1 = avellaneda_stoikov(100, 5, 1, 0.1, 1.5, 10)
    assert b1 < b0 and a1 < a0  # long -> lower both quotes
    assert (a0 - b0) == pytest.approx(a1 - b1)


# ------------------------------------------------------------------ estimators
def test_external_levels_removes_own_quantity():
    levels = [BookLevel(100, 10), BookLevel(99, 4)]
    mine = [OwnOrder(1, Side.BUY, 100, 10), OwnOrder(2, Side.BUY, 99, 1)]
    assert external_levels(levels, mine, Side.BUY) == [BookLevel(99, 3)]


def test_robust_microprice_bounds_spoof_influence():
    bids, asks = [BookLevel(100, 5)], [BookLevel(102, 5)]
    assert robust_microprice(bids, asks, clip=15) == pytest.approx(101.0)
    spoofed = robust_microprice([BookLevel(100, 10_000)], asks, clip=15)
    naive = (100 * 5 + 102 * 10_000) / 10_005
    assert spoofed == pytest.approx(101.5)  # (100*5 + 102*15)/20, vs ~101.999 unclipped
    assert naive - spoofed > 0.45
    assert spoofed <= 100 + 2 * 15 / 20 + 1e-9  # bounded: at most clip/(clip+5) of the spread
    assert robust_microprice([], asks, 15) is None


def test_flow_predictor_learns_kyle_lambda():
    rng = np.random.default_rng(0)
    fp = FlowPredictor(horizon=1, alpha_ofi=1.0, alpha_reg=0.01, ridge=0.1, beta_max=5)
    m = 100.0
    for t in range(5000):
        q = int(rng.integers(-5, 6))
        side = Side.BUY if q >= 0 else Side.SELL
        fp.update([Trade(t, 100, abs(q), side)] if q else [], m)
        m += 0.2 * q + 0.1 * rng.standard_normal()
    assert fp.beta == pytest.approx(0.2, abs=0.03)


def test_flow_predictor_beta_is_sign_constrained():
    fp = FlowPredictor(horizon=1, alpha_ofi=1.0)
    m = 100.0
    for t in range(500):
        fp.update([Trade(t, 100, 3, Side.BUY)], m)
        m -= 1.0  # buying "predicts" falling price: treated as noise
    assert fp.beta == 0.0


def test_vol_estimator_converges_and_resists_single_jump():
    rng = np.random.default_rng(1)
    v = VolEstimator(alpha=0.02)
    x = 0.0
    for _ in range(3000):
        x += 0.8 * rng.standard_normal()
        v.update(x)
    assert v.sigma == pytest.approx(0.8, rel=0.15)
    before = v.sigma
    v.update(x + 50.0)  # one 60-sigma jump
    assert v.sigma < 1.3 * before


def test_markout_recovers_after_shock():
    """Regression (audit log #1): a single huge adverse fill must not freeze the quote forever."""
    mt = MarkoutTracker(horizon=1, alpha=0.5, clip_sigmas=3.0, idle_decay=0.02)
    fill = Fill(1, 0, 100, 5, Side.SELL, "me", "x", 1, 2)  # we bought 5 at 100
    mt.on_fills([fill], "me", fair=100.0)
    mt.update(1, fair=0.0, sigma=1.0)  # price crashed 100 ticks
    assert mt.cost[Side.BUY] <= 3.0 * math.sqrt(1) + 1e-9  # clipped
    for t in range(2, 300):  # no more fills: estimate must relax
        mt.update(t, fair=0.0, sigma=1.0)
    assert mt.cost[Side.BUY] < 0.05


def test_intensity_estimator_recovers_decay_rate():
    rng = np.random.default_rng(2)
    est = IntensityEstimator(prior_weight=5.0, decay=1.0)
    A, k = 0.8, 0.6
    for _ in range(40_000):
        d = int(rng.integers(1, 9))
        est.record(d, rng.random() < A * math.exp(-k * d))
    est.refit()
    assert est.k == pytest.approx(k, rel=0.15)


# ------------------------------------------------------------------ risk + order manager
def test_kill_switch_state_machine():
    gate = RiskGate(RiskLimits(max_drawdown=100, max_loss=500, cooldown=10))
    assert gate.update_pnl(0, 200) is Mode.NORMAL
    assert gate.update_pnl(1, 50) is Mode.REDUCE_ONLY  # 150 drawdown
    assert gate.update_pnl(5, 60) is Mode.REDUCE_ONLY
    assert gate.update_pnl(11, 60) is Mode.NORMAL  # cooldown over, re-armed
    assert gate.update_pnl(12, -600) is Mode.WIND_DOWN
    assert gate.update_pnl(13, 10_000) is Mode.WIND_DOWN  # permanent
    assert RiskGate(RiskLimits()).update_pnl(0, float("nan")) is Mode.WIND_DOWN


def test_gate_price_band_and_bad_fair():
    gate = RiskGate(RiskLimits(price_band=10))
    assert gate.allowed_qty(Side.BUY, 85, 5, 0, [], fair=100.0) == 0
    assert gate.allowed_qty(Side.BUY, 95, 5, 0, [], fair=100.0) == 5
    assert gate.allowed_qty(Side.BUY, 95, 5, 0, [], fair=float("nan")) == 0


class _RejectingGateway:
    def __init__(self):
        self.placed = []

    def place(self, side, price, qty, *, post_only=True, ioc=False):
        self.placed.append((side, price, qty))
        return OrderResult(True, 999)

    def cancel(self, oid):
        return False  # e.g. rate-limited

    def cancel_all(self):
        return 0


def test_rejected_cancel_still_counts_toward_exposure():
    """Regression (audit log #2): an order whose cancel failed may still fill."""
    gate = RiskGate(RiskLimits(max_position=10, max_order_qty=10))
    gw = _RejectingGateway()
    stale = OwnOrder(1, Side.BUY, 99, 8)
    OrderManager().reconcile(gw, [stale], {Side.BUY: Quote(100, 8), Side.SELL: None}, gate, 0, 100.0)
    # the stale 8-lot bid is still live; a new 8-lot bid would allow position 16 > 10
    assert all(not (s is Side.BUY and q > 2) for s, _, q in gw.placed)


def test_order_manager_keeps_queue_priority_when_unchanged():
    gate = RiskGate(RiskLimits())
    gw = _RejectingGateway()
    om = OrderManager()
    live = om.reconcile(gw, [OwnOrder(1, Side.BUY, 99, 5)], {Side.BUY: Quote(99, 5), Side.SELL: None}, gate, 0, 100.0)
    assert gw.placed == [] and [o.oid for o in live] == [1]


# ------------------------------------------------------------------ agent edge cases
class _RecordingGateway(_RejectingGateway):
    def __init__(self):
        super().__init__()
        self.cancels = 0

    def cancel(self, oid):
        self.cancels += 1
        return True

    def cancel_all(self):
        self.cancels += 1
        return 1


def _view(step, bids, asks, position=0, cash=0, orders=None, tape=None):
    return MarketView(step, [BookLevel(*b) for b in bids], [BookLevel(*a) for a in asks],
                      tape or [], [], orders or [], position, cash)


def test_agent_stays_out_of_an_empty_market_without_reference():
    gw = _RecordingGateway()
    Sentinel().on_step(_view(0, [], []), gw)
    assert gw.placed == []


def test_agent_bootstraps_empty_book_from_reference():
    gw = _RecordingGateway()
    v = _view(0, [], [])
    v.reference = 10_000.0
    Sentinel().on_step(v, gw)
    sides = {s for s, _, _ in gw.placed}
    assert sides == {Side.BUY, Side.SELL}
    assert all(abs(p - 10_000) <= 10 for _, p, _ in gw.placed)


def test_agent_quotes_sanely_from_a_one_sided_book():
    agent, gw = Sentinel(), _RecordingGateway()
    agent.on_step(_view(0, [(100, 5)], []), gw)
    for side, price, qty in gw.placed:
        assert price >= 1 and qty >= 1
    asks = [p for s, p, _ in gw.placed if s is Side.SELL]
    assert all(p > 100 for p in asks)


def test_agent_skews_and_stops_adding_when_long():
    agent, gw = Sentinel(), _RecordingGateway()
    soft = int(agent.p.soft_frac * agent.limits.max_position)
    agent.on_step(_view(0, [(99, 5)], [(102, 5)], position=soft + 1, cash=-(soft + 1) * 100), gw)
    assert not any(s is Side.BUY for s, _, _ in gw.placed)
    assert any(s is Side.SELL for s, _, _ in gw.placed)


def test_agent_latency_is_bounded():
    agent, gw = Sentinel(), _RecordingGateway()
    for t in range(2000):
        agent.on_step(_view(t, [(99, 5), (98, 5)], [(101, 5), (102, 5)],
                            tape=[Trade(t, 101, 2, Side.BUY)]), gw)
    p99 = np.percentile(agent.latencies_ns, 99) / 1e3
    assert p99 < 2_000  # microseconds; typically ~30-60us


def test_fill_learning_moves_fair_value_toward_aggressor_flow():
    """Glosten-Milgrom style: buyers repeatedly lifting our ask means value is higher."""
    agent, gw = Sentinel(), _RecordingGateway()
    agent.on_step(_view(0, [(99, 5)], [(101, 5)]), gw)
    base = agent.fair
    for t in range(1, 6):
        v = _view(t, [(99, 5)], [(101, 5)])
        v.my_fills = [Fill(t, t, 101, 3, Side.BUY, agent.name, "x", 1, 2)]  # aggressor bought from us
        agent.on_step(v, gw)
    assert agent.fill_offset > 0 and agent.fair > base


def test_controller_widening_does_not_block_matching_a_rival():
    """Regression (audit log #6): widening must not push us behind a rival whose price still
    covers our break-even floor, or we only ever receive the most toxic residual flow."""
    from dataclasses import replace
    from yubimm.agent.sentinel import SentinelParams
    agent, gw = Sentinel(params=replace(SentinelParams(), widen_floor=False)), _RecordingGateway()
    agent.widen = {Side.BUY: 6.0, Side.SELL: 6.0}
    agent.on_step(_view(0, [(97, 5)], [(103, 5)]), gw)
    bids = [p for s, p, _ in gw.placed if s is Side.BUY]
    asks = [p for s, p, _ in gw.placed if s is Side.SELL]
    assert bids and asks and bids[0] >= 97 and asks[0] <= 103   # still joins/improves the rival
