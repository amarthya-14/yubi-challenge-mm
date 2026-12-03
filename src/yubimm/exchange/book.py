"""Price-time priority limit order book.

Data structure choice: each side keeps ``dict[price -> deque[RestingOrder]]`` for O(1)
FIFO access inside a level, plus a sorted list of active prices maintained with
``bisect`` so the best price is O(1) and inserting/removing a level is O(L) in the
number of *levels* (tens), not orders. An ``oid -> order`` index gives O(1) cancel
lookup; the deque removal on cancel is O(n_level), which is fine at the depths a
market-making simulation produces and keeps matching (the hot path) allocation-free.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass, field

from yubimm.core.types import BookLevel, RestingOrder, Side


@dataclass(slots=True)
class MatchStep:
    """One maker hit during matching (internal to the exchange)."""

    maker: RestingOrder
    qty: int
    price: int


@dataclass(slots=True)
class MatchOutcome:
    hits: list[MatchStep] = field(default_factory=list)
    stp_cancelled: list[RestingOrder] = field(default_factory=list)
    remaining: int = 0


class OrderBook:
    def __init__(self) -> None:
        self._levels: dict[Side, dict[int, deque[RestingOrder]]] = {Side.BUY: {}, Side.SELL: {}}
        # ascending price lists; best bid is last, best ask is first
        self._prices: dict[Side, list[int]] = {Side.BUY: [], Side.SELL: []}
        self._index: dict[int, RestingOrder] = {}

    # ------------------------------------------------------------------ queries
    def best(self, side: Side) -> int | None:
        prices = self._prices[side]
        if not prices:
            return None
        return prices[-1] if side is Side.BUY else prices[0]

    def get(self, oid: int) -> RestingOrder | None:
        return self._index.get(oid)

    def __contains__(self, oid: int) -> bool:
        return oid in self._index

    def __len__(self) -> int:
        return len(self._index)

    def depth(self, side: Side, n: int) -> list[BookLevel]:
        prices = self._prices[side]
        ordered = reversed(prices) if side is Side.BUY else iter(prices)
        out: list[BookLevel] = []
        for p in ordered:
            out.append(BookLevel(p, sum(o.qty for o in self._levels[side][p])))
            if len(out) >= n:
                break
        return out

    def depth_by_owner(self, side: Side, n: int) -> list[tuple[int, dict[str, int]]]:
        """Top ``n`` levels with resting quantity broken down by owner (simulator/UI only:
        a real venue's book is anonymous, and agents never see this)."""
        prices = self._prices[side]
        ordered = reversed(prices) if side is Side.BUY else iter(prices)
        out: list[tuple[int, dict[str, int]]] = []
        for p in ordered:
            owners: dict[str, int] = {}
            for o in self._levels[side][p]:
                owners[o.owner] = owners.get(o.owner, 0) + o.qty
            out.append((p, owners))
            if len(out) >= n:
                break
        return out

    def orders(self) -> list[RestingOrder]:
        return list(self._index.values())

    def is_crossed(self) -> bool:
        bb, ba = self.best(Side.BUY), self.best(Side.SELL)
        return bb is not None and ba is not None and bb >= ba

    # ------------------------------------------------------------------ mutation
    def match(self, owner: str, side: Side, limit: int, qty: int, stp: bool) -> MatchOutcome:
        """Consume liquidity on the opposite side up to ``limit``. Does not rest anything."""
        out = MatchOutcome(remaining=qty)
        opp = side.opposite
        levels = self._levels[opp]
        prices = self._prices[opp]
        while out.remaining > 0 and prices:
            best = prices[0] if opp is Side.SELL else prices[-1]
            if (side is Side.BUY and best > limit) or (side is Side.SELL and best < limit):
                break
            queue = levels[best]
            while out.remaining > 0 and queue:
                maker = queue[0]
                if stp and maker.owner == owner:
                    queue.popleft()
                    del self._index[maker.oid]
                    out.stp_cancelled.append(maker)
                    continue
                q = min(out.remaining, maker.qty)
                maker.qty -= q
                out.remaining -= q
                out.hits.append(MatchStep(maker, q, best))
                if maker.qty == 0:
                    queue.popleft()
                    del self._index[maker.oid]
            if not queue:
                del levels[best]
                prices.pop(0 if opp is Side.SELL else -1)
        return out

    def rest(self, order: RestingOrder) -> None:
        if order.oid in self._index:
            raise ValueError(f"duplicate oid {order.oid}")
        if order.qty <= 0:
            raise ValueError("cannot rest an empty order")
        levels = self._levels[order.side]
        queue = levels.get(order.price)
        if queue is None:
            queue = deque()
            levels[order.price] = queue
            insort(self._prices[order.side], order.price)
        queue.append(order)
        self._index[order.oid] = order

    def cancel(self, oid: int) -> RestingOrder | None:
        order = self._index.pop(oid, None)
        if order is None:
            return None
        levels = self._levels[order.side]
        queue = levels[order.price]
        queue.remove(order)
        if not queue:
            del levels[order.price]
            prices = self._prices[order.side]
            prices.pop(bisect_left(prices, order.price))
        return order
