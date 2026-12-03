"""Agent / venue boundary.

Every strategy talks to the outside world through exactly two things:

* a :class:`MarketView` (read-only snapshot: book, tape, own fills/orders/ledger), and
* a :class:`Gateway` (place / cancel / cancel_all).

The simulator provides :class:`SimGateway`; a live venue or tournament harness only needs
a different ``Gateway`` + a function that builds a ``MarketView`` (see
``yubimm.adapters.jsonl`` for a reference wire adapter). The strategy code is unchanged.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol

from yubimm.core.types import MarketView, OrderResult, Side
from yubimm.exchange.exchange import Exchange


class Gateway(Protocol):
    def place(self, side: Side, price: int, qty: int, *, post_only: bool = True, ioc: bool = False) -> OrderResult: ...

    def cancel(self, oid: int) -> bool: ...

    def cancel_all(self) -> int: ...


class SimGateway:
    def __init__(self, exchange: Exchange, owner: str) -> None:
        self._ex = exchange
        self.owner = owner

    def place(self, side: Side, price: int, qty: int, *, post_only: bool = True, ioc: bool = False) -> OrderResult:
        return self._ex.submit(self.owner, side, price, qty, post_only=post_only, ioc=ioc)

    def cancel(self, oid: int) -> bool:
        return self._ex.cancel(self.owner, oid)

    def cancel_all(self) -> int:
        return self._ex.cancel_all(self.owner)


class Agent(ABC):
    """A participant that decides once per simulation step."""

    name: str = "agent"

    @abstractmethod
    def on_step(self, view: MarketView, gw: Gateway) -> None: ...
