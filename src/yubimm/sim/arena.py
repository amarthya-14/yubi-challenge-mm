"""Discrete-event arena: one exchange, exogenous actors, and N competing market makers.

Order of events inside a step (this ordering *is* the latency model):

    1. hidden value V moves (diffusion / regime / jump / meta-order drift)
    2. snipers act first: quotes left from the previous step are now stale
    3. spoofer acts (exploit last step's spoof, or post a new one)
    4. noise / informed / meta-order arrivals, randomly interleaved
    5. background LP refreshes its stale quotes
    6. market makers decide, in a random order each step (no fixed priority)
    7. everyone is marked to the true V for scoring

Each component draws from its own child RNG stream (``SeedSequence.spawn``), so adding a
market maker to the arena does not change the exogenous order flow: head-to-head and
solo runs on the same seed face the *same* arrivals.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from yubimm.agent.base import Agent, SimGateway
from yubimm.core.types import ExchangeRules, Side
from yubimm.exchange.exchange import EXCHANGE, Exchange
from yubimm.sim.actors import (
    BackgroundLP,
    Informed,
    MetaTrader,
    NoiseTraders,
    Sniper,
    Spoofer,
    ValueProcess,
)
from yubimm.sim.scenarios import Scenario


@dataclass(slots=True)
class AgentTrace:
    name: str
    pnl: np.ndarray  # mark-to-true-value PnL per step (ticks*lots)
    position: np.ndarray
    two_sided: np.ndarray  # bool: had both a resting bid and ask at end of step
    fills: list = field(default_factory=list)  # (step, our_side, price, qty, is_maker)
    latencies_ns: list[int] = field(default_factory=list)
    gate_clips: int = 0
    messages: int = 0
    max_position: int = 0


@dataclass(slots=True)
class RunResult:
    scenario: Scenario
    seed: int
    value: np.ndarray
    agents: dict[str, AgentTrace]
    conservation_ok: bool
    crossed_steps: int
    actor_pnl: dict[str, float] = field(default_factory=dict)  # exogenous actors, marked at final V


def run(scenario: Scenario, seed: int, agents: list[Agent], rules: ExchangeRules | None = None,
        gateway_factory: Callable[[Exchange, str], SimGateway] = SimGateway) -> RunResult:
    ss = np.random.SeedSequence(seed)
    (r_val, r_noise, r_inf, r_snipe, r_meta, r_spoof, r_bg, r_order) = (
        np.random.default_rng(s) for s in ss.spawn(8)
    )
    ex = Exchange(rules)
    value = ValueProcess(scenario, r_val)
    noise, informed = NoiseTraders(scenario, r_noise), Informed(scenario, r_inf)
    sniper, meta = Sniper(scenario, r_snipe), MetaTrader(scenario, r_meta)
    spoofer, bg = Spoofer(scenario, r_spoof), BackgroundLP(scenario, r_bg)
    gws = {a.name: gateway_factory(ex, a.name) for a in agents}
    if len(gws) != len(agents):
        raise ValueError("agent names must be unique")

    T = scenario.steps
    vs = np.empty(T)
    pnl = {a.name: np.empty(T) for a in agents}
    pos = {a.name: np.empty(T, dtype=np.int64) for a in agents}
    two = {a.name: np.zeros(T, dtype=bool) for a in agents}
    crossed = 0

    # seed the book so step 0 has a market
    ex.begin_step(0)
    bg.act(ex, scenario.v0)

    for t in range(T):
        ex.begin_step(t)
        v = value.step(t)
        sniper.act(ex, v)
        spoofer.act(ex, v)
        events = (["n"] * noise.arrivals() + ["i"] * informed.arrivals() + ["m"] * meta.arrivals(value))
        r_order.shuffle(events)
        for e in events:
            if e == "n":
                noise.act(ex)
            elif e == "i":
                informed.act(ex, v)
            else:
                meta.act(ex, value)
        bg.act(ex, v)
        for idx in r_order.permutation(len(agents)):
            agent = agents[idx]
            agent.on_step(ex.view(agent.name), gws[agent.name])
        if ex.book.is_crossed():
            crossed += 1
        vs[t] = v
        for a in agents:
            acc = ex.accounts[a.name]
            pnl[a.name][t] = acc.cash + acc.position * v
            pos[a.name][t] = acc.position
            sides = {o.side for o in ex.open_orders(a.name)}
            two[a.name][t] = Side.BUY in sides and Side.SELL in sides

    traces: dict[str, AgentTrace] = {}
    for a in agents:
        tr = AgentTrace(a.name, pnl[a.name], pos[a.name], two[a.name])
        for f in ex.fills:
            if f.maker == a.name:
                tr.fills.append((f.step, f.aggressor.opposite, f.price, f.qty, True))
            elif f.taker == a.name:
                tr.fills.append((f.step, f.aggressor, f.price, f.qty, False))
        tr.latencies_ns = list(getattr(a, "latencies_ns", []))
        gate = getattr(a, "gate", None)
        tr.gate_clips = gate.rejections if gate is not None else 0
        om = getattr(a, "om", None)
        tr.messages = om.messages if om is not None else 0
        tr.max_position = int(np.max(np.abs(pos[a.name]))) if T else 0
        traces[a.name] = tr

    total_cash = sum(acc.cash for acc in ex.accounts.values())
    total_pos = sum(acc.position for name, acc in ex.accounts.items() if name != EXCHANGE)
    final_v = vs[-1] if T else scenario.v0
    actors = {name: acc.mtm(final_v) for name, acc in ex.accounts.items()
              if name not in traces and name != EXCHANGE}
    return RunResult(scenario, seed, vs, traces, total_cash == 0 and total_pos == 0, crossed, actors)
