"""The wire adapter must round-trip the simulator's view and emit only well-formed instructions."""

import json
from pathlib import Path

import pytest

from yubimm.adapters.jsonl import drive, parse_snapshot, record_feed
from yubimm.agent.sentinel import Sentinel
from yubimm.core.types import Side
from yubimm.sim.scenarios import PRESETS

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_feed.jsonl"


def test_parse_snapshot_maps_fill_roles_and_sides():
    v = parse_snapshot({
        "step": 3, "bids": [[100, 5]], "asks": [[102, 4]],
        "trades": [{"price": 102, "qty": 1, "aggressor": "buy"}],
        "fills": [{"price": 100, "qty": 2, "side": "buy", "role": "maker"},
                  {"price": 102, "qty": 1, "side": "buy", "role": "taker"}],
        "orders": [{"oid": 9, "side": "sell", "price": 103, "qty": 3}], "position": 3, "cash": -302,
    }, "me")
    maker, taker = v.my_fills
    assert maker.maker == "me" and maker.aggressor is Side.SELL  # someone sold into our bid
    assert taker.taker == "me" and taker.aggressor is Side.BUY
    assert v.best_bid == 100 and v.my_orders[0].side is Side.SELL


def test_unknown_side_rejected():
    with pytest.raises(ValueError):
        parse_snapshot({"step": 0, "trades": [{"price": 1, "qty": 1, "aggressor": "up"}]}, "me")


def test_replay_emits_valid_instructions():
    lines = SAMPLE.read_text().splitlines()[:200]
    out = [json.loads(x) for x in drive(Sentinel(), lines)]
    assert sum(1 for m in out if m["action"] == "done") == len(lines)
    for m in out:
        assert m["action"] in {"place", "cancel", "cancel_all", "done"}
        if m["action"] == "place":
            assert m["side"] in {"buy", "sell"} and m["price"] >= 1 and m["qty"] >= 1


def test_recorded_feed_is_reproducible():
    sc = PRESETS["calm"].with_steps(50)
    assert record_feed(sc, 3) == record_feed(sc, 3)
