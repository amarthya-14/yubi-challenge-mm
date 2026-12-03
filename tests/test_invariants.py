"""Property-based invariant tests (Hypothesis generates the adversarial inputs).

Core invariants:
  E1  the book is never crossed after any operation
  E2  zero double-fills: every fill id is unique and no order fills more than its size
  E3  conservation: sum(cash) == 0 and sum(position) == 0 across all accounts, incl. fees
  E4  a cancelled order never trades afterwards
  E5  the exchange's per-owner order index always matches the book
  R1  the agent's |position| never exceeds max_position, for any market and any fills
  R2  every agent order price is >= 1 and within the price band of its fair value
  R3  same seed -> identical session (determinism)
"""

from collections import Counter

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from yubimm.agent.base import SimGateway
from yubimm.agent.risk import RiskGate, RiskLimits
from yubimm.agent.sentinel import Sentinel
from yubimm.core.types import ExchangeRules, OwnOrder, Side
from yubimm.exchange.exchange import EXCHANGE, Exchange
from yubimm.sim.arena import run
from yubimm.sim.scenarios import Scenario, randomized

OWNERS = ["a", "b", "c", "d"]

op = st.one_of(
    st.tuples(st.just("submit"), st.sampled_from(OWNERS), st.sampled_from([Side.BUY, Side.SELL]),
              st.integers(95, 105), st.integers(1, 20), st.booleans(), st.booleans()),
    st.tuples(st.just("cancel"), st.sampled_from(OWNERS), st.integers(1, 200)),
    st.tuples(st.just("cancel_all"), st.sampled_from(OWNERS)),
)


@settings(max_examples=300, deadline=None)
@given(st.lists(op, min_size=1, max_size=120), st.integers(0, 3), st.integers(0, 2))
def test_exchange_invariants_under_random_order_flow(ops, taker_fee, maker_rebate):
    ex = Exchange(ExchangeRules(taker_fee=taker_fee, maker_rebate=maker_rebate, max_msgs_per_step=10_000))
    orig_qty: dict[int, int] = {}
    cancelled_at: dict[int, int] = {}  # oid -> number of fills that existed when it was cancelled
    for o in ops:
        if o[0] == "submit":
            _, owner, side, price, qty, ioc, post_only = o
            res = ex.submit(owner, side, price, qty, ioc=ioc, post_only=post_only)
            if res.accepted:
                orig_qty[res.oid] = qty
        elif o[0] == "cancel":
            _, owner, oid = o
            if ex.cancel(owner, oid):
                cancelled_at[oid] = len(ex.fills)
        else:
            for oo in ex.open_orders(o[1]):
                cancelled_at[oo.oid] = len(ex.fills)
            ex.cancel_all(o[1])

        assert not ex.book.is_crossed()  # E1
        for owner in OWNERS:  # E5
            assert {x.oid for x in ex.open_orders(owner)} == {
                r.oid for r in ex.book.orders() if r.owner == owner}

    ids = [f.fill_id for f in ex.fills]
    assert len(ids) == len(set(ids))  # E2
    per_order: Counter[int] = Counter()
    for f in ex.fills:
        per_order[f.maker_oid] += f.qty
        per_order[f.taker_oid] += f.qty
        assert f.maker != f.taker  # self-trade prevention
    for oid, q in per_order.items():
        assert q <= orig_qty[oid]  # E2
    assert sum(a.cash for a in ex.accounts.values()) == 0  # E3
    assert sum(a.position for n, a in ex.accounts.items() if n != EXCHANGE) == 0  # E3
    for oid, n_before in cancelled_at.items():  # E4
        assert oid not in ex.book
        assert all(oid not in (f.maker_oid, f.taker_oid) for f in ex.fills[n_before:])


@settings(max_examples=500, deadline=None)
@given(
    position=st.integers(-60, 60),
    bids=st.lists(st.integers(1, 20), max_size=3),
    asks=st.lists(st.integers(1, 20), max_size=3),
    side=st.sampled_from([Side.BUY, Side.SELL]),
    qty=st.integers(1, 100),
    mode_dd=st.booleans(),
)
def test_risk_gate_preserves_worst_case_bound(position, bids, asks, side, qty, mode_dd):
    lim = RiskLimits(max_position=60, max_order_qty=20, max_drawdown=10, max_loss=1e9)
    gate = RiskGate(lim)
    if mode_dd:
        gate.update_pnl(0, 100.0)
        gate.update_pnl(1, 0.0)  # drawdown 100 > 10 -> reduce-only
    orders = [OwnOrder(i, Side.BUY, 100, q) for i, q in enumerate(bids)] + \
             [OwnOrder(10 + i, Side.SELL, 101, q) for i, q in enumerate(asks)]
    ob, oa = sum(bids), sum(asks)
    if position + ob > 60 or position - oa < -60:
        return  # precondition: the bound already held before this order
    allowed = gate.allowed_qty(side, 100, qty, position, orders, fair=100.0)
    assert 0 <= allowed <= min(qty, 20)
    if side is Side.BUY:
        assert position + ob + allowed <= 60
    else:
        assert position - oa - allowed >= -60
    if mode_dd and allowed > 0:  # reduce-only: worst case may not grow |position|
        worst = position + ob + allowed if side is Side.BUY else position - oa - allowed
        assert abs(worst) <= abs(position)


scenario_params = st.builds(
    lambda seed: randomized(np.random.default_rng(seed), steps=300),
    st.integers(0, 10_000),
)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(sc=scenario_params, seed=st.integers(0, 10_000), max_pos=st.integers(5, 80))
def test_agent_never_breaches_limits_in_random_markets(sc, seed, max_pos):
    lim = RiskLimits(max_position=max_pos, max_order_qty=10, price_band=40)
    agents = [Sentinel("s1", limits=lim), Sentinel("s2", limits=lim)]
    checked = []

    class Spy(SimGateway):
        def place(self, side, price, qty, *, post_only=True, ioc=False):
            agent = next(a for a in agents if a.name == self.owner)
            assert price >= 1  # R2
            assert abs(price - agent.fair) <= lim.price_band  # R2
            checked.append(price)
            return super().place(side, price, qty, post_only=post_only, ioc=ioc)

    res = run(sc, seed, agents, gateway_factory=Spy)
    for tr in res.agents.values():
        assert np.max(np.abs(tr.position)) <= max_pos  # R1
    assert res.conservation_ok and res.crossed_steps == 0


def test_determinism_same_seed_same_session():
    sc = Scenario(steps=400, jump_prob=0.01, jump_size=8, snipe_prob=0.3, spoof_prob=0.1, meta_prob=0.01, meta_drift=0.3)
    a = run(sc, 42, [Sentinel()])
    b = run(sc, 42, [Sentinel()])
    assert np.array_equal(a.value, b.value)
    assert np.array_equal(a.agents["sentinel"].pnl, b.agents["sentinel"].pnl)
    c = run(sc, 43, [Sentinel()])
    assert not np.array_equal(a.value, c.value)


def test_adding_an_agent_does_not_change_exogenous_market():
    sc = Scenario(steps=300, jump_prob=0.02, jump_size=5)
    solo = run(sc, 7, [Sentinel()])
    duo = run(sc, 7, [Sentinel(), Sentinel("other")])
    assert np.array_equal(solo.value, duo.value)
