"""Core value types shared by the exchange, the simulator and the agents.

All prices are integer ticks and all quantities are integer lots, so every piece of
accounting (cash, position, fees) is exact integer arithmetic. Floats only appear in
estimators (fair value, volatility), never in the ledger.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Side(IntEnum):
    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


@dataclass(slots=True)
class RestingOrder:
    """A live order inside the book. Mutable only through the book."""

    oid: int
    owner: str
    side: Side
    price: int
    qty: int  # remaining
    orig_qty: int
    seq: int  # global arrival sequence -> time priority


@dataclass(frozen=True, slots=True)
class Fill:
    fill_id: int
    step: int
    price: int
    qty: int
    aggressor: Side  # side of the taker
    maker: str
    taker: str
    maker_oid: int
    taker_oid: int


@dataclass(frozen=True, slots=True)
class Trade:
    """Public tape record (anonymous)."""

    step: int
    price: int
    qty: int
    aggressor: Side


@dataclass(frozen=True, slots=True)
class OwnOrder:
    oid: int
    side: Side
    price: int
    qty: int


@dataclass(frozen=True, slots=True)
class BookLevel:
    price: int
    qty: int


@dataclass(slots=True)
class MarketView:
    """Everything an agent is allowed to see at a decision point. No hidden fair value."""

    step: int
    bids: list[BookLevel]  # best first, aggregated over all participants (incl. self)
    asks: list[BookLevel]
    tape: list[Trade]  # public trades since the agent's previous decision
    my_fills: list[Fill]  # own fills since previous decision
    my_orders: list[OwnOrder]
    position: int
    cash: int  # in tick*lot units
    reference: float | None = None  # venue reference price: last trade, else opening price

    @property
    def best_bid(self) -> int | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> int | None:
        return self.asks[0].price if self.asks else None


@dataclass(frozen=True, slots=True)
class OrderResult:
    accepted: bool
    oid: int | None
    fills: tuple[Fill, ...] = ()
    reason: str = ""


@dataclass(slots=True)
class Account:
    cash: int = 0
    position: int = 0
    fees_paid: int = 0
    volume: int = 0
    n_fills: int = 0

    def mtm(self, mark: float) -> float:
        return self.cash + self.position * mark


@dataclass(slots=True)
class ExchangeRules:
    tick_floor: int = 1  # lowest valid price
    max_order_qty: int = 1_000
    max_msgs_per_step: int = 50  # per participant
    taker_fee: int = 0  # ticks per lot, paid to the exchange account
    maker_rebate: int = 0  # ticks per lot, paid by the exchange account
    stp: bool = True  # self-trade prevention (cancel resting)
