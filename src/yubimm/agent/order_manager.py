"""Turns desired quotes into the minimal set of cancel/place messages.

Keeping an existing order whose price is unchanged preserves its queue position, which
is worth real money in a crowded book: a re-sent order goes to the back of the queue.
All placements pass through the :class:`RiskGate` *after* cancels have been applied, so
the gate always sees the true remaining exposure.
"""

from __future__ import annotations

from dataclasses import dataclass

from yubimm.agent.base import Gateway
from yubimm.agent.risk import RiskGate
from yubimm.core.types import OwnOrder, Side


@dataclass(frozen=True, slots=True)
class Quote:
    price: int
    qty: int


class OrderManager:
    def __init__(self, keep_ratio: float = 0.5) -> None:
        self.keep_ratio = keep_ratio
        self.messages = 0

    def reconcile(
        self,
        gw: Gateway,
        open_orders: list[OwnOrder],
        desired: dict[Side, Quote | None],
        gate: RiskGate,
        position: int,
        fair: float,
    ) -> list[OwnOrder]:
        live = list(open_orders)
        # 1) cancels first: anything that does not match the target exactly enough
        for side in (Side.BUY, Side.SELL):
            want = desired.get(side)
            kept = False
            for o in [o for o in live if o.side is side]:
                keep = (
                    not kept
                    and want is not None
                    and o.price == want.price
                    and want.qty * self.keep_ratio <= o.qty <= want.qty
                )
                if keep:
                    kept = True
                    continue
                self.messages += 1
                if gw.cancel(o.oid):
                    live.remove(o)
                # A rejected cancel (rate limit, venue error) leaves the order possibly live,
                # so it stays in ``live`` and keeps counting toward worst-case exposure.
                # Over-counting an order that was actually filled is safe; under-counting is not.
        # 2) places, each checked against the post-cancel exposure
        for side in (Side.BUY, Side.SELL):
            want = desired.get(side)
            if want is None or any(o.side is side for o in live):
                continue
            qty = gate.allowed_qty(side, want.price, want.qty, position, live, fair)
            if qty <= 0:
                continue
            res = gw.place(side, want.price, qty, post_only=True)
            self.messages += 1
            if res.accepted and res.oid is not None:
                filled = sum(f.qty for f in res.fills)
                if qty - filled > 0:
                    live.append(OwnOrder(res.oid, side, want.price, qty - filled))
        return live
