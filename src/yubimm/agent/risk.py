"""Hard risk gate: the last thing between the strategy and the venue.

The strategy *proposes* orders; the gate decides. The gate is deliberately dumb and
stateless with respect to alpha so that its guarantees are easy to prove:

Invariant I1 (worst-case inventory). After every accepted order
    position + sum(open bid qty) <= max_position
    position - sum(open ask qty) >= -max_position
Fills only move quantity from "open" to "position" on the same side, so I1 is preserved
by every fill, and therefore |position| <= max_position at all times, no matter how
many of our orders are hit simultaneously, in any order.

Invariant I2 (price sanity). Every order price is >= 1 tick and within
``band`` ticks of the agent's fair value; nothing is sent if fair value is not finite.

Invariant I3 (loss control). Mark-to-fair drawdown from peak beyond ``max_drawdown`` puts
the agent in REDUCE_ONLY for ``cooldown`` steps; total loss beyond ``max_loss`` puts it in
WIND_DOWN permanently. In both modes only orders that reduce |position| pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from yubimm.core.types import OwnOrder, Side


class Mode(str, Enum):
    NORMAL = "normal"
    REDUCE_ONLY = "reduce_only"
    WIND_DOWN = "wind_down"


@dataclass(frozen=True, slots=True)
class RiskLimits:
    max_position: int = 60
    max_order_qty: int = 20
    price_band: int = 40  # ticks from fair
    max_drawdown: float = 6_000.0  # tick*lots
    max_loss: float = 25_000.0
    cooldown: int = 150  # steps


class RiskGate:
    def __init__(self, limits: RiskLimits) -> None:
        self.lim = limits
        self.mode = Mode.NORMAL
        self.peak = 0.0
        self._cool_until = -1
        self.rejections = 0

    # -------------------------------------------------------------- loss control
    def update_pnl(self, step: int, pnl: float) -> Mode:
        if not math.isfinite(pnl):
            self.mode = Mode.WIND_DOWN
            return self.mode
        if self.mode is Mode.WIND_DOWN:
            return self.mode
        if pnl <= -self.lim.max_loss:
            self.mode = Mode.WIND_DOWN
            return self.mode
        self.peak = max(self.peak, pnl)
        if self.mode is Mode.REDUCE_ONLY and step >= self._cool_until:
            self.mode = Mode.NORMAL
            self.peak = pnl  # re-arm from the current level
        elif self.mode is Mode.NORMAL and self.peak - pnl > self.lim.max_drawdown:
            self.mode = Mode.REDUCE_ONLY
            self._cool_until = step + self.lim.cooldown
        return self.mode

    # -------------------------------------------------------------- order checks
    def allowed_qty(self, side: Side, price: int, qty: int, position: int,
                    open_orders: list[OwnOrder], fair: float) -> int:
        """Largest quantity <= qty that keeps I1-I3. 0 means reject."""
        if qty <= 0 or not math.isfinite(fair) or price < 1:
            return 0
        if abs(price - fair) > self.lim.price_band:
            self.rejections += 1
            return 0
        qty = min(qty, self.lim.max_order_qty)
        open_same = sum(o.qty for o in open_orders if o.side is side)
        if side is Side.BUY:
            room = self.lim.max_position - position - open_same
        else:
            room = self.lim.max_position + position - open_same
        if self.mode is not Mode.NORMAL:
            # reduce-only: the worst case after this order may not increase |position|
            reducing = (side is Side.SELL and position > 0) or (side is Side.BUY and position < 0)
            if not reducing:
                return 0
            room = min(room, abs(position) - open_same)
        out = max(0, min(qty, room))
        if out < qty:
            self.rejections += 1
        return out
