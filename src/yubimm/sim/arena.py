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


class Arena:
    """Step-wise simulation. ``run`` drives it to completion; the live UI advances it a few
    steps at a time. Both paths execute exactly the same code in the same RNG order."""

    def __init__(self, scenario: Scenario, seed: int, agents: list[Agent], rules: ExchangeRules | None = None,
                 gateway_factory: Callable[[Exchange, str], SimGateway] = SimGateway) -> None:
        self.scenario, self.seed, self.agents = scenario, seed, agents
        ss = np.random.SeedSequence(seed)
        (r_val, r_noise, r_inf, r_snipe, r_meta, r_spoof, r_bg, self._r_order) = (
            np.random.default_rng(s) for s in ss.spawn(8)
        )
        self.ex = ex = Exchange(rules, opening_price=scenario.v0)
        self.value = ValueProcess(scenario, r_val)
        self.noise, self.informed = NoiseTraders(scenario, r_noise), Informed(scenario, r_inf)
        self.sniper, self.meta = Sniper(scenario, r_snipe), MetaTrader(scenario, r_meta)
        self.spoofer, self.bg = Spoofer(scenario, r_spoof), BackgroundLP(scenario, r_bg)
        self.gws = {a.name: gateway_factory(ex, a.name) for a in agents}
        if len(self.gws) != len(agents):
            raise ValueError("agent names must be unique")

        T = scenario.steps
        self.t = 0
        self.vs = np.empty(T)
        self.pnl = {a.name: np.empty(T) for a in agents}
        self.pos = {a.name: np.empty(T, dtype=np.int64) for a in agents}
        self.two = {a.name: np.zeros(T, dtype=bool) for a in agents}
        self.crossed = 0

        # seed the book so step 0 has a market
        ex.begin_step(0)
        self.bg.act(ex, scenario.v0)

    @property
    def done(self) -> bool:
        return self.t >= self.scenario.steps

    def step(self) -> int:
        """Advance one step; returns the step index that was executed."""
        if self.done:
            raise StopIteration("session finished")
        t, ex, agents = self.t, self.ex, self.agents
        ex.begin_step(t)
        v = self.value.step(t)
        self.sniper.act(ex, v)
        self.spoofer.act(ex, v)
        events = (["n"] * self.noise.arrivals() + ["i"] * self.informed.arrivals()
                  + ["m"] * self.meta.arrivals(self.value))
        self._r_order.shuffle(events)
        for e in events:
            if e == "n":
                self.noise.act(ex)
            elif e == "i":
                self.informed.act(ex, v)
            else:
                self.meta.act(ex, self.value)
        self.bg.act(ex, v)
        for idx in self._r_order.permutation(len(agents)):
            agent = agents[idx]
            agent.on_step(ex.view(agent.name), self.gws[agent.name])
        if ex.book.is_crossed():
            self.crossed += 1
        self.vs[t] = v
        for a in agents:
            acc = ex.accounts[a.name]
            self.pnl[a.name][t] = acc.cash + acc.position * v
            self.pos[a.name][t] = acc.position
            sides = {o.side for o in ex.open_orders(a.name)}
            self.two[a.name][t] = Side.BUY in sides and Side.SELL in sides
        self.t += 1
        return t

    def result(self) -> RunResult:
        T, ex = self.t, self.ex
        vs = self.vs[:T]
        traces: dict[str, AgentTrace] = {}
        for a in self.agents:
            pos = self.pos[a.name][:T]
            tr = AgentTrace(a.name, self.pnl[a.name][:T], pos, self.two[a.name][:T])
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
            tr.max_position = int(np.max(np.abs(pos))) if T else 0
            traces[a.name] = tr

        total_cash = sum(acc.cash for acc in ex.accounts.values())
        total_pos = sum(acc.position for name, acc in ex.accounts.items() if name != EXCHANGE)
        final_v = vs[-1] if T else self.scenario.v0
        actors = {name: acc.mtm(final_v) for name, acc in ex.accounts.items()
                  if name not in traces and name != EXCHANGE}
        return RunResult(self.scenario, self.seed, vs, traces, total_cash == 0 and total_pos == 0,
                         self.crossed, actors)


def run(scenario: Scenario, seed: int, agents: list[Agent], rules: ExchangeRules | None = None,
        gateway_factory: Callable[[Exchange, str], SimGateway] = SimGateway) -> RunResult:
    arena = Arena(scenario, seed, agents, rules, gateway_factory)
    while not arena.done:
        arena.step()
    return arena.result()
