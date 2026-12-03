"""Per-session performance metrics, all computed against the simulator's hidden true value."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from yubimm.sim.arena import AgentTrace

MARKOUT_H = 10


@dataclass(slots=True)
class SessionMetrics:
    agent: str
    scenario: str
    seed: int
    mode: str
    pnl: float
    sharpe: float  # per-session: mean(dPnL)/std(dPnL)*sqrt(T), not annualised
    max_drawdown: float
    volume: int
    n_fills: int
    maker_share: float
    spread_capture: float  # per lot, side*(V_t - price): edge at the moment of the fill
    markout_10: float  # per lot, side*(V_{t+10} - price): edge after adverse selection
    adverse_10: float  # spread_capture - markout_10: what informed flow took back
    max_abs_position: int
    mean_abs_position: float
    uptime: float  # share of steps with a two-sided quote
    lat_p50_us: float
    lat_p99_us: float
    gate_clips: int
    messages: int

    def to_dict(self) -> dict:
        return asdict(self)


def max_drawdown(series: np.ndarray) -> float:
    if series.size == 0:
        return 0.0
    peak = np.maximum.accumulate(np.concatenate(([0.0], series)))[1:]
    return float(np.max(peak - series))


def compute(tr: AgentTrace, value: np.ndarray, scenario: str, seed: int, mode: str) -> SessionMetrics:
    T = len(value)
    d = np.diff(np.concatenate(([0.0], tr.pnl)))
    sd = float(np.std(d))
    sharpe = float(np.mean(d) / sd * np.sqrt(T)) if sd > 0 else 0.0
    vol = sum(f[3] for f in tr.fills)
    maker = sum(f[3] for f in tr.fills if f[4])
    cap = mk = 0.0
    for step, side, price, qty, _ in tr.fills:
        s = int(side)
        cap += s * (value[step] - price) * qty
        mk += s * (value[min(T - 1, step + MARKOUT_H)] - price) * qty
    per = (lambda x: x / vol) if vol else (lambda x: 0.0)
    lat = np.asarray(tr.latencies_ns, dtype=float) / 1e3
    return SessionMetrics(
        agent=tr.name, scenario=scenario, seed=seed, mode=mode,
        pnl=float(tr.pnl[-1]) if T else 0.0,
        sharpe=sharpe,
        max_drawdown=max_drawdown(tr.pnl),
        volume=vol, n_fills=len(tr.fills),
        maker_share=maker / vol if vol else 0.0,
        spread_capture=per(cap), markout_10=per(mk), adverse_10=per(cap - mk),
        max_abs_position=tr.max_position,
        mean_abs_position=float(np.mean(np.abs(tr.position))) if T else 0.0,
        uptime=float(np.mean(tr.two_sided)) if T else 0.0,
        lat_p50_us=float(np.percentile(lat, 50)) if lat.size else 0.0,
        lat_p99_us=float(np.percentile(lat, 99)) if lat.size else 0.0,
        gate_clips=tr.gate_clips, messages=tr.messages,
    )
