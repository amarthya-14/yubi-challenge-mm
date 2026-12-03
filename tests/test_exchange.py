"""Unit tests: matching engine semantics and exchange validation."""

from yubimm.core.types import ExchangeRules, Side
from yubimm.exchange.exchange import EXCHANGE, Exchange


def test_price_priority_then_time_priority():
    ex = Exchange()
    ex.submit("a", Side.SELL, 101, 5)
    ex.submit("b", Side.SELL, 100, 5)  # better price, later
    ex.submit("c", Side.SELL, 100, 5)  # same price, even later
    res = ex.submit("t", Side.BUY, 101, 12)
    makers = [(f.maker, f.price, f.qty) for f in res.fills]
    assert makers == [("b", 100, 5), ("c", 100, 5), ("a", 101, 2)]
    assert ex.book.get(1).qty == 3  # a's order partially consumed


def test_trade_prints_at_maker_price():
    ex = Exchange()
    ex.submit("m", Side.BUY, 99, 3)
    res = ex.submit("t", Side.SELL, 90, 3)
    assert [f.price for f in res.fills] == [99]


def test_ioc_never_rests_and_limit_respected():
    ex = Exchange()
    ex.submit("m", Side.SELL, 105, 5)
    res = ex.submit("t", Side.BUY, 104, 5, ioc=True)
    assert res.accepted and not res.fills
    assert len(ex.book) == 1


def test_post_only_rejected_when_crossing():
    ex = Exchange()
    ex.submit("m", Side.SELL, 100, 5)
    res = ex.submit("x", Side.BUY, 100, 1, post_only=True)
    assert not res.accepted and "post-only" in res.reason


def test_cancel_removes_and_cancelled_order_cannot_fill():
    ex = Exchange()
    oid = ex.submit("m", Side.SELL, 100, 5).oid
    assert ex.cancel("m", oid)
    assert not ex.cancel("m", oid)  # double cancel is a no-op
    res = ex.submit("t", Side.BUY, 100, 5)
    assert not res.fills


def test_cannot_cancel_someone_elses_order():
    ex = Exchange()
    oid = ex.submit("m", Side.SELL, 100, 5).oid
    assert not ex.cancel("intruder", oid)
    assert oid in ex.book


def test_self_trade_prevention_cancels_resting():
    ex = Exchange()
    ex.submit("a", Side.SELL, 100, 5)
    ex.submit("b", Side.SELL, 101, 5)
    res = ex.submit("a", Side.BUY, 101, 5)
    assert [f.maker for f in res.fills] == ["b"]
    assert ex.accounts["a"].position == 5
    assert ex.open_orders("a") == []


def test_validation_rejects_bad_orders():
    ex = Exchange(ExchangeRules(max_order_qty=10))
    assert not ex.submit("a", Side.BUY, 0, 1).accepted
    assert not ex.submit("a", Side.BUY, 100, 0).accepted
    assert not ex.submit("a", Side.BUY, 100, 11).accepted
    assert not ex.submit("a", Side.BUY, 100.5, 1).accepted  # type: ignore[arg-type]
    assert not ex.submit(EXCHANGE, Side.BUY, 100, 1).accepted


def test_rate_limit_per_step():
    ex = Exchange(ExchangeRules(max_msgs_per_step=3))
    ex.begin_step(0)
    results = [ex.submit("a", Side.BUY, 100 - i, 1).accepted for i in range(5)]
    assert results == [True, True, True, False, False]
    ex.begin_step(1)
    assert ex.submit("a", Side.BUY, 50, 1).accepted


def test_fees_are_conserved():
    ex = Exchange(ExchangeRules(taker_fee=2, maker_rebate=1))
    ex.submit("m", Side.SELL, 100, 4)
    ex.submit("t", Side.BUY, 100, 4)
    assert ex.accounts["t"].cash == -400 - 8
    assert ex.accounts["m"].cash == 400 + 4
    assert ex.accounts[EXCHANGE].cash == 4
    assert sum(a.cash for a in ex.accounts.values()) == 0


def test_views_deliver_each_fill_exactly_once():
    ex = Exchange()
    ex.submit("m", Side.SELL, 100, 2)
    ex.submit("t", Side.BUY, 100, 1)
    assert len(ex.view("m").my_fills) == 1
    assert ex.view("m").my_fills == []
    ex.submit("t", Side.BUY, 100, 1)
    assert len(ex.view("m").my_fills) == 1


def test_depth_aggregates_levels():
    ex = Exchange()
    ex.submit("a", Side.BUY, 99, 2)
    ex.submit("b", Side.BUY, 99, 3)
    ex.submit("c", Side.BUY, 98, 1)
    levels = ex.book.depth(Side.BUY, 5)
    assert [(lv.price, lv.qty) for lv in levels] == [(99, 5), (98, 1)]
