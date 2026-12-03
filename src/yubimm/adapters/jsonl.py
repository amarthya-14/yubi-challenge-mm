"""Venue-agnostic wire adapter: newline-delimited JSON over any byte stream.

The tournament's interface is not published, so the agent is decoupled from it. Any
harness that can send a market snapshot and accept order instructions can drive Sentinel
through this adapter; supporting a specific venue means mapping its messages onto the
two shapes below (usually a few dozen lines).

Inbound, one per decision point::

    {"step": 17,
     "bids": [[10001, 12], [10000, 30]],          # [price_ticks, qty], best first
     "asks": [[10003, 8]],
     "trades": [{"price": 10003, "qty": 2, "aggressor": "buy"}],
     "fills": [{"fill_id": 9, "price": 10001, "qty": 1, "side": "buy", "role": "maker"}],
     "orders": [{"oid": 55, "side": "buy", "price": 10001, "qty": 4}],
     "position": 3, "cash": -30003,
     "reference_price": 10002}                      # optional: last trade / opening price

Outbound, zero or more per snapshot, then ``{"action": "done", "step": 17}``::

    {"action": "place", "side": "sell", "price": 10004, "qty": 5, "post_only": true, "ioc": false, "client_id": 1}
    {"action": "cancel", "oid": 55}
    {"action": "cancel_all"}
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import TextIO

from yubimm.agent.base import Agent
from yubimm.core.types import BookLevel, Fill, MarketView, OrderResult, OwnOrder, Side, Trade

_SIDE = {"buy": Side.BUY, "sell": Side.SELL, "b": Side.BUY, "s": Side.SELL, 1: Side.BUY, -1: Side.SELL}


def _side(x) -> Side:
    try:
        return _SIDE[x.lower() if isinstance(x, str) else x]
    except KeyError as e:
        raise ValueError(f"unknown side {x!r}") from e


def parse_snapshot(msg: dict, me: str) -> MarketView:
    step = int(msg["step"])
    fills = []
    for f in msg.get("fills", []):
        side = _side(f["side"])  # our side
        maker = f.get("role", "maker") == "maker"
        aggressor = side.opposite if maker else side
        fills.append(Fill(int(f.get("fill_id", 0)), int(f.get("step", step)), int(f["price"]), int(f["qty"]),
                          aggressor, me if maker else "venue", "venue" if maker else me, 0, 0))
    return MarketView(
        step=step,
        bids=[BookLevel(int(p), int(q)) for p, q in msg.get("bids", [])],
        asks=[BookLevel(int(p), int(q)) for p, q in msg.get("asks", [])],
        tape=[Trade(step, int(t["price"]), int(t["qty"]), _side(t["aggressor"])) for t in msg.get("trades", [])],
        my_fills=fills,
        my_orders=[OwnOrder(int(o["oid"]), _side(o["side"]), int(o["price"]), int(o["qty"]))
                   for o in msg.get("orders", [])],
        position=int(msg.get("position", 0)),
        cash=int(msg.get("cash", 0)),
        reference=_reference(msg),
    )


def _reference(msg: dict) -> float | None:
    for key in ("reference_price", "last_price", "reference"):
        if msg.get(key) is not None:
            return float(msg[key])
    return None


class JsonlGateway:
    """Collects instructions; acknowledgements arrive asynchronously in the next snapshot."""

    def __init__(self) -> None:
        self.out: list[dict] = []
        self._cid = 0

    def place(self, side: Side, price: int, qty: int, *, post_only: bool = True, ioc: bool = False) -> OrderResult:
        self._cid += 1
        self.out.append({"action": "place", "side": "buy" if side is Side.BUY else "sell", "price": int(price),
                         "qty": int(qty), "post_only": post_only, "ioc": ioc, "client_id": self._cid})
        # Optimistic ack with the client id. Exposure is re-synced from the venue's
        # authoritative order list on the next snapshot.
        return OrderResult(True, -self._cid)

    def cancel(self, oid: int) -> bool:
        if oid < 0:  # never acknowledged by the venue yet
            return False
        self.out.append({"action": "cancel", "oid": int(oid)})
        return True

    def cancel_all(self) -> int:
        self.out.append({"action": "cancel_all"})
        return 1


def drive(agent: Agent, lines: Iterable[str]) -> Iterator[str]:
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        gw = JsonlGateway()
        view = parse_snapshot(msg, agent.name)
        agent.on_step(view, gw)
        for instr in gw.out:
            yield json.dumps(instr, separators=(",", ":"))
        yield json.dumps({"action": "done", "step": view.step}, separators=(",", ":"))


def serve(agent: Agent, inp: TextIO, out: TextIO) -> None:
    for line in drive(agent, inp):
        out.write(line + "\n")
        out.flush()


def record_feed(scenario, seed: int, me: str = "sentinel") -> list[dict]:
    """Produce a sample feed in the wire format by running the simulator with Sentinel."""
    from yubimm.agent.sentinel import Sentinel
    from yubimm.sim.arena import run

    msgs: list[dict] = []

    class Recorder(Sentinel):
        def on_step(self, view: MarketView, gw) -> None:
            msgs.append({
                "step": view.step,
                "bids": [[lv.price, lv.qty] for lv in view.bids],
                "asks": [[lv.price, lv.qty] for lv in view.asks],
                "trades": [{"price": t.price, "qty": t.qty, "aggressor": "buy" if t.aggressor is Side.BUY else "sell"}
                           for t in view.tape],
                "fills": [{"fill_id": f.fill_id, "price": f.price, "qty": f.qty,
                           "side": "buy" if (f.aggressor.opposite if f.maker == me else f.aggressor) is Side.BUY else "sell",
                           "role": "maker" if f.maker == me else "taker"} for f in view.my_fills],
                "orders": [{"oid": o.oid, "side": "buy" if o.side is Side.BUY else "sell", "price": o.price, "qty": o.qty}
                           for o in view.my_orders],
                "position": view.position, "cash": view.cash,
            })
            super().on_step(view, gw)

    run(scenario, seed, [Recorder(me)])
    return msgs
