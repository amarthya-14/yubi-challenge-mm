"""Benchmark suite: scenarios x seeds x {solo, arena}, run in parallel processes.

* solo:  each agent trades alone against the same seeded market (isolates strategy quality)
* arena: all agents quote in the same book at once (head-to-head, like the tournament)
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from yubimm.agent.base import Agent
from yubimm.agent.baselines import AvellanedaStoikovMM, NaiveMM, PennyJumper
from yubimm.agent.risk import RiskLimits
from yubimm.agent.sentinel import Sentinel
from yubimm.bench.metrics import SessionMetrics, compute
from yubimm.sim.arena import run
from yubimm.sim.scenarios import Scenario, randomized

AGENTS = ("sentinel", "avellaneda", "naive", "penny")
LIMITS = RiskLimits()


def make_agent(name: str) -> Agent:
    if name == "sentinel":
        return Sentinel(limits=LIMITS)
    if name == "avellaneda":
        return AvellanedaStoikovMM(limits=LIMITS)
    if name == "naive":
        return NaiveMM(limits=LIMITS)
    if name == "penny":
        return PennyJumper(limits=LIMITS)
    raise KeyError(name)


@dataclass(frozen=True, slots=True)
class Task:
    scenario: Scenario
    seed: int
    mode: str  # "solo" | "arena"


@dataclass(slots=True)
class TaskResult:
    metrics: list[SessionMetrics]
    conservation_ok: bool
    crossed_steps: int
    position_breaches: int
    pnl_paths: dict[str, list[float]]


def _execute(task: Task) -> TaskResult:
    groups = [[n] for n in AGENTS] if task.mode == "solo" else [list(AGENTS)]
    metrics: list[SessionMetrics] = []
    ok, crossed, breaches = True, 0, 0
    paths: dict[str, list[float]] = {}
    for names in groups:
        res = run(task.scenario, task.seed, [make_agent(n) for n in names])
        ok &= res.conservation_ok
        crossed += res.crossed_steps
        for name, tr in res.agents.items():
            breaches += int(np.sum(np.abs(tr.position) > LIMITS.max_position))
            metrics.append(compute(tr, res.value, task.scenario.name, task.seed, task.mode))
            # downsampled equity curve for the report
            paths[name] = tr.pnl[:: max(1, len(tr.pnl) // 200)].round(1).tolist()
    return TaskResult(metrics, ok, crossed, breaches, paths)


def build_tasks(scenarios: list[Scenario], seeds: list[int], steps: int, n_random: int,
                modes: tuple[str, ...], random_offset: int = 50_000) -> list[Task]:
    tasks = [Task(sc.with_steps(steps), s, m) for sc in scenarios for s in seeds for m in modes]
    # Out-of-sample: every randomized market draws its parameters from its own seed, from a
    # range never used while choosing the agent's parameters.
    for i in range(n_random):
        sc = randomized(np.random.default_rng(random_offset + i), steps)
        for m in modes:
            tasks.append(Task(sc, random_offset + 10_000 + i, m))
    return tasks


def run_suite(tasks: list[Task], workers: int | None = None) -> list[TaskResult]:
    workers = workers or min(8, os.cpu_count() or 1)
    if workers <= 1:
        return [_execute(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_execute, tasks, chunksize=2))
