"""Adversarial scenario tests: the agent must survive, and its defences must measurably work.

These use seeds that are NOT the benchmark seeds, so they double as out-of-sample checks.
"""

from dataclasses import replace

import numpy as np

from yubimm.agent.baselines import NaiveMM
from yubimm.agent.risk import RiskLimits
from yubimm.agent.sentinel import Sentinel, SentinelParams
from yubimm.sim.arena import run
from yubimm.sim.scenarios import PRESETS, Scenario

SEEDS = range(500, 506)


def _mean_pnl(scenario, factory, name):
    return float(np.mean([run(scenario, s, [factory()]).agents[name].pnl[-1] for s in SEEDS]))


def test_sentinel_beats_naive_under_toxic_and_trending_flow():
    for key in ("toxic_flow", "trending"):
        sc = PRESETS[key].with_steps(1500)
        s = _mean_pnl(sc, Sentinel, "sentinel")
        n = _mean_pnl(sc, NaiveMM, "naive")
        assert s > n, (key, s, n)
        assert s > 0, (key, s)


def test_spoof_defence_limits_damage():
    """Damage = PnL in a clean market minus PnL in the same market (same seeds) with a spoofer.

    The median-clipped microprice must cut the damage well below that of an agent that
    trusts displayed size, and must cost nothing when nobody is spoofing.
    """
    sc = replace(PRESETS["spoofing"], steps=1500, spoof_prob=0.3, spoof_size=300, noise_rate=0.8)
    clean = replace(sc, spoof_prob=0.0)

    def pnl(scenario, params):
        return np.array([run(scenario, s, [Sentinel(params=params)]).agents["sentinel"].pnl[-1] for s in SEEDS])

    robust = SentinelParams()
    gullible = replace(robust, micro_clip=10**9, clip_mult=1e9)
    clean_robust, clean_gullible = pnl(clean, robust), pnl(clean, gullible)
    damage_robust = np.mean(clean_robust - pnl(sc, robust))
    damage_gullible = np.mean(clean_gullible - pnl(sc, gullible))
    assert damage_robust < 0.5 * damage_gullible, (damage_robust, damage_gullible)
    assert np.mean(clean_robust) >= 0.97 * np.mean(clean_gullible)


def test_flash_crash_survival():
    lim = RiskLimits(max_position=40)
    for s in SEEDS:
        r = run(PRESETS["flash_crash"].with_steps(1500), s, [Sentinel(limits=lim)])
        tr = r.agents["sentinel"]
        assert np.max(np.abs(tr.position)) <= 40
        assert tr.pnl[-1] > -lim.max_loss


def test_dead_market_no_takers():
    sc = Scenario(steps=300, noise_rate=0.0, informed_rate=0.0)
    r = run(sc, 1, [Sentinel()])
    tr = r.agents["sentinel"]
    assert tr.fills == [] and tr.pnl[-1] == 0


def test_price_near_floor():
    sc = Scenario(steps=500, v0=60.0, sigma=2.0, jump_prob=0.05, jump_size=10.0, bg_half_spread=1)
    r = run(sc, 3, [Sentinel(), NaiveMM()])
    assert r.conservation_ok and r.crossed_steps == 0


def test_kill_switch_engages_under_relentless_adverse_selection():
    """Every quote is picked off by an omniscient sniper: the loss limit must cap the damage."""
    sc = Scenario(steps=1500, sigma=3.0, snipe_prob=1.0, snipe_edge=0.5, snipe_size=50,
                  informed_rate=2.0, informed_edge=0.5, noise_rate=0.1, bg_lag=0.02)
    lim = RiskLimits(max_position=30, max_drawdown=500, max_loss=2_000, cooldown=50)
    for s in SEEDS:
        r = run(sc, s, [Sentinel(limits=lim)])
        tr = r.agents["sentinel"]
        # after the gate trips, losses come only from the open inventory (<= max_position)
        worst_inventory_move = 30 * (np.max(r.value) - np.min(r.value))
        assert tr.pnl.min() > -(lim.max_loss + worst_inventory_move)


def test_market_that_starts_empty_still_forms():
    """No resting liquidity at all: Sentinel must bootstrap from the venue reference price
    and become the market, instead of waiting forever for a book that never appears."""
    sc = Scenario(steps=800, bg_levels=0, noise_rate=1.5, informed_rate=0.1)
    r = run(sc, 11, [Sentinel()])
    tr = r.agents["sentinel"]
    assert tr.two_sided.mean() > 0.9
    assert len(tr.fills) > 100
    assert tr.pnl[-1] > 0


class StubQuoter:
    """A rival that, in a thin book, leaves placeholder quotes far from value and keeps
    widening them: bid 1 and an ask at many times the last trade. Its midpoint is not a
    price. Found by running Sentinel against an independently built agent, where the two
    dragged each other's quotes up exponentially until Sentinel's maths overflowed."""

    name = "stub"

    def __init__(self) -> None:
        self.mult = 2.0

    def on_step(self, view, gw) -> None:
        from yubimm.core.types import Side

        if view.my_orders:
            gw.cancel_all()
        ref = view.reference or 10_000
        self.mult = min(self.mult * 1.05, 1e6)
        gw.place(Side.BUY, 1, 1)
        gw.place(Side.SELL, int(ref * self.mult), 1)


def test_stub_quotes_cannot_drag_fair_value():
    for s in SEEDS:
        sen = Sentinel()
        r = run(PRESETS["stress_empty_book"].with_steps(800), s, [sen, StubQuoter()])
        assert sen.faults == 0
        assert r.conservation_ok
        v = r.value
        assert abs(sen.fair - v[-1]) < 200, (s, sen.fair, v[-1])
        assert np.max(np.abs(r.agents["sentinel"].position)) <= RiskLimits().max_position


def test_agent_never_crashes_on_bad_snapshot():
    """Any exception inside a step must leave the agent flat on quotes, not dead."""
    from yubimm.core.types import BookLevel, MarketView

    class Gw:
        def __init__(self):
            self.cancelled = 0

        def place(self, *a, **k):
            raise RuntimeError("venue down")

        def cancel(self, oid):
            return True

        def cancel_all(self):
            self.cancelled += 1
            return 1

    sen, gw = Sentinel(), Gw()
    view = MarketView(step=1, bids=[BookLevel(9999, 5)], asks=[BookLevel(10001, 5)], tape=[], my_fills=[],
                      my_orders=[], position=0, cash=0, reference=10_000.0)
    sen.on_step(view, gw)  # must not raise
    assert sen.faults == 1 and gw.cancelled == 1 and sen.fair is None
