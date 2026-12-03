"""Exchange: validation, matching, exact integer ledger and fill/tape fan-out.

The exchange is the single source of truth for positions and cash. Agents never
update their own ledger; they read it from the exchange. This makes "zero double
fills" and "conservation of cash and inventory" properties of one small module that
the invariant tests can hammer directly.
"""

from __future__ import annotations

from collections import defaultdict

from yubimm.core.types import (
    Account,
    ExchangeRules,
    Fill,
    MarketView,
    OrderResult,
    OwnOrder,
    RestingOrder,
    Side,
    Trade,
)
from yubimm.exchange.book import OrderBook

EXCHANGE = "__exchange__"


class Exchange:
    def __init__(self, rules: ExchangeRules | None = None, opening_price: float | None = None) -> None:
        self.rules = rules or ExchangeRules()
        self.opening_price = opening_price  # published reference before the first trade
        self.book = OrderBook()
        self.accounts: dict[str, Account] = defaultdict(Account)
        self.step = 0
        self._next_oid = 1
        self._next_fill = 1
        self._seq = 0
        self._msgs: dict[str, int] = defaultdict(int)
        self._owner_orders: dict[str, set[int]] = defaultdict(set)
        self.tape: list[Trade] = []
        self.fills: list[Fill] = []
        # per-owner cursors so each participant sees fills/trades exactly once
        self._fill_cursor: dict[str, int] = defaultdict(int)
        self._owner_fills: dict[str, list[Fill]] = defaultdict(list)
        self._tape_cursor: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------ clock
    def begin_step(self, step: int) -> None:
        self.step = step
        self._msgs.clear()

    # ------------------------------------------------------------------ order entry
    def _charge_msg(self, owner: str) -> bool:
        if self._msgs[owner] >= self.rules.max_msgs_per_step:
            return False
        self._msgs[owner] += 1
        return True

    def submit(
        self,
        owner: str,
        side: Side,
        price: int,
        qty: int,
        *,
        ioc: bool = False,
        post_only: bool = False,
    ) -> OrderResult:
        if owner == EXCHANGE:
            return OrderResult(False, None, reason="reserved owner")
        if not self._charge_msg(owner):
            return OrderResult(False, None, reason="rate limit")
        if not isinstance(price, int) or not isinstance(qty, int):
            return OrderResult(False, None, reason="non-integer price/qty")
        if qty <= 0 or qty > self.rules.max_order_qty:
            return OrderResult(False, None, reason="bad qty")
        if price < self.rules.tick_floor:
            return OrderResult(False, None, reason="bad price")
        side = Side(side)
        opp_best = self.book.best(side.opposite)
        crosses = opp_best is not None and (
            (side is Side.BUY and price >= opp_best) or (side is Side.SELL and price <= opp_best)
        )
        if post_only and crosses:
            return OrderResult(False, None, reason="post-only would cross")

        oid = self._next_oid
        self._next_oid += 1
        fills: list[Fill] = []
        remaining = qty
        if crosses:
            outcome = self.book.match(owner, side, price, qty, self.rules.stp)
            for cancelled in outcome.stp_cancelled:
                self._owner_orders[cancelled.owner].discard(cancelled.oid)
            for hit in outcome.hits:
                fills.append(self._settle(owner, side, oid, hit.maker, hit.qty, hit.price))
            remaining = outcome.remaining
        if remaining > 0 and not ioc:
            self._seq += 1
            self.book.rest(RestingOrder(oid, owner, side, price, remaining, qty, self._seq))
            self._owner_orders[owner].add(oid)
        return OrderResult(True, oid, tuple(fills))

    def cancel(self, owner: str, oid: int) -> bool:
        if not self._charge_msg(owner):
            return False
        order = self.book.get(oid)
        if order is None or order.owner != owner:
            return False
        self.book.cancel(oid)
        self._owner_orders[owner].discard(oid)
        return True

    def cancel_all(self, owner: str) -> int:
        """Mass cancel counts as a single message (as on most venues)."""
        if not self._charge_msg(owner):
            return 0
        n = 0
        for oid in list(self._owner_orders[owner]):
            if self.book.cancel(oid) is not None:
                n += 1
        self._owner_orders[owner].clear()
        return n

    # ------------------------------------------------------------------ settlement
    def _settle(self, taker: str, side: Side, taker_oid: int, maker: RestingOrder, qty: int, price: int) -> Fill:
        if maker.qty == 0:
            self._owner_orders[maker.owner].discard(maker.oid)
        fill = Fill(self._next_fill, self.step, price, qty, side, maker.owner, taker, maker.oid, taker_oid)
        self._next_fill += 1
        notional = price * qty
        buyer, seller = (taker, maker.owner) if side is Side.BUY else (maker.owner, taker)
        b, s = self.accounts[buyer], self.accounts[seller]
        b.position += qty
        b.cash -= notional
        s.position -= qty
        s.cash += notional
        ex = self.accounts[EXCHANGE]
        t_acc, m_acc = self.accounts[taker], self.accounts[maker.owner]
        tf, mr = self.rules.taker_fee * qty, self.rules.maker_rebate * qty
        t_acc.cash -= tf
        t_acc.fees_paid += tf
        m_acc.cash += mr
        m_acc.fees_paid -= mr
        ex.cash += tf - mr
        for acc in (t_acc, m_acc):
            acc.volume += qty
            acc.n_fills += 1
        self.fills.append(fill)
        self._owner_fills[taker].append(fill)
        self._owner_fills[maker.owner].append(fill)
        self.tape.append(Trade(self.step, price, qty, side))
        return fill

    # ------------------------------------------------------------------ views
    def open_orders(self, owner: str) -> list[OwnOrder]:
        out = []
        for oid in self._owner_orders[owner]:
            o = self.book.get(oid)
            if o is not None:
                out.append(OwnOrder(o.oid, o.side, o.price, o.qty))
        out.sort(key=lambda o: o.oid)
        return out

    def view(self, owner: str, depth: int = 5) -> MarketView:
        fills = self._owner_fills[owner]
        fc = self._fill_cursor[owner]
        tc = self._tape_cursor[owner]
        self._fill_cursor[owner] = len(fills)
        self._tape_cursor[owner] = len(self.tape)
        acc = self.accounts[owner]
        return MarketView(
            step=self.step,
            bids=self.book.depth(Side.BUY, depth),
            asks=self.book.depth(Side.SELL, depth),
            tape=self.tape[tc:],
            my_fills=fills[fc:],
            my_orders=self.open_orders(owner),
            position=acc.position,
            cash=acc.cash,
            reference=float(self.tape[-1].price) if self.tape else self.opening_price,
        )

    def mid(self) -> float | None:
        bb, ba = self.book.best(Side.BUY), self.book.best(Side.SELL)
        if bb is None or ba is None:
            return None
        return (bb + ba) / 2
