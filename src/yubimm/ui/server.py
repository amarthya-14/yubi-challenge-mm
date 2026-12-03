"""Live dashboard: watch Sentinel trade against the adversaries, step by step.

Standard library only (``http.server``), so the pinned dependency set is unchanged.

    GET  /                               the single-page dashboard
    GET  /api/config                     scenarios, opponents, defences, limits
    POST /api/session                    {scenario, seed, steps, opponents[], defenses{}} -> {id, meta}
    GET  /api/session/<id>/advance?n=K   run K more steps -> {frames[], done}

The browser pulls frames at its own pace (play / pause / speed are client-side), so the
server never streams faster than the page can draw.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlparse

import numpy as np

from yubimm.agent.risk import Mode
from yubimm.agent.sentinel import Sentinel, SentinelParams
from yubimm.bench.runner import LIMITS, make_agent
from yubimm.core.types import Side
from yubimm.sim.arena import Arena
from yubimm.sim.scenarios import PRESETS, randomized

SCENARIO_NOTES = {
    "calm": "Low volatility, mostly uninformed flow. Spread capture is easy.",
    "volatile": "Volatility regimes switch between calm and 3x.",
    "toxic_flow": "Many informed traders plus hidden meta-orders that move the price.",
    "jumps_snipers": "Random price jumps; latency snipers hit stale quotes first.",
    "trending": "Long hidden meta-orders create persistent trends.",
    "spoofing": "A spoofer posts huge fake orders to bend the microprice.",
    "flash_crash": "A -120 tick crash at step 900, partial rebound at 960.",
    "stress_vol_x5": "Stress: 5x the volatility, with toxic flow.",
    "stress_vol_x15": "Stress: 15x the volatility. Almost everyone loses money here.",
    "stress_big_jumps": "Stress: 60-tick jumps with snipers.",
    "stress_thin_book": "Stress: almost no background liquidity, toxic flow.",
    "stress_empty_book": "Stress: the book starts empty. Someone has to make the market.",
    "randomized": "Every market parameter drawn at random (out-of-sample).",
}
OPPONENTS = {"avellaneda": "Avellaneda-Stoikov", "naive": "Naive fixed-spread", "penny": "Penny-jumper"}
DEFENSES = {
    "spoof_shield": "Spoof shield (median-clipped microprice)",
    "flow_signal": "Order-flow signal (Kyle beta x OFI)",
    "adverse_floor": "Adverse-selection floor (markouts)",
    "toxicity": "Toxicity response (VPIN)",
    "inventory_skew": "Inventory skew (GLFT)",
}
MAX_SESSIONS = 16
MAX_STEPS = 20_000


def params_for(defenses: dict[str, bool]) -> SentinelParams:
    p = SentinelParams()
    if not defenses.get("spoof_shield", True):
        p = replace(p, micro_clip=10**9, clip_mult=1e9)
    if not defenses.get("flow_signal", True):
        p = replace(p, use_flow=False)
    if not defenses.get("adverse_floor", True):
        p = replace(p, use_markout_floor=False)
    if not defenses.get("toxicity", True):
        p = replace(p, vpin_widen=0.0, size_tox=0.0)
    if not defenses.get("inventory_skew", True):
        p = replace(p, max_skew=0.0)
    return p


def _owner_class(name: str) -> str:
    if name in ("sentinel", "spoofer") or name in OPPONENTS:
        return name
    if name == "bg_lp":
        return "background"
    return "other"


class LiveSession:
    def __init__(self, scenario_name: str, seed: int, steps: int, opponents: list[str],
                 defenses: dict[str, bool]) -> None:
        if scenario_name == "randomized":
            scenario = randomized(np.random.default_rng(seed), steps)
        else:
            scenario = PRESETS[scenario_name].with_steps(steps)
        self.sentinel = Sentinel(params=params_for(defenses), limits=LIMITS)
        self.arena = Arena(scenario, seed, [self.sentinel] + [make_agent(o) for o in opponents])
        self.lock = threading.Lock()
        self.touched = time.monotonic()
        self._fill_idx = 0
        self._mode = Mode.NORMAL
        self._high_vol = False
        self._meta_dir = 0
        self._spoof_oid: int | None = None
        self._defensive = False
        self._prev_v = scenario.v0
        self.meta = {
            "scenario": scenario_name, "seed": seed, "steps": steps,
            "agents": [a.name for a in self.arena.agents],
            "max_position": LIMITS.max_position,
            "soft_position": int(self.sentinel.p.soft_frac * LIMITS.max_position),
            "max_drawdown": LIMITS.max_drawdown, "max_loss": LIMITS.max_loss,
        }

    def advance(self, n: int) -> list[dict]:
        frames = []
        with self.lock:
            self.touched = time.monotonic()
            for _ in range(n):
                if self.arena.done:
                    break
                frames.append(self._frame(self.arena.step()))
        return frames

    # --------------------------------------------------------------------- frame
    def _frame(self, t: int) -> dict:
        ar, ex, s = self.arena, self.arena.ex, self.sentinel
        v = float(ar.vs[t])
        events: list[dict] = []

        def ev(kind: str, text: str) -> None:
            events.append({"kind": kind, "text": text})

        dv = v - self._prev_v
        self._prev_v = v
        if abs(dv) >= max(6.0, 6 * ar.scenario.sigma):
            ev("market", f"Value jumped {dv:+.0f} ticks")
        if ar.value.high_vol != self._high_vol:
            self._high_vol = ar.value.high_vol
            ev("market", "Volatility regime: HIGH" if self._high_vol else "Volatility regime: normal")
        if ar.value.meta_dir != self._meta_dir:
            if ar.value.meta_dir:
                ev("adversary", f"Hidden meta-order started ({'buying' if ar.value.meta_dir > 0 else 'selling'})")
            self._meta_dir = ar.value.meta_dir
        sp = ar.spoofer
        if sp.spoof_oid is not None and sp.spoof_oid != self._spoof_oid:
            ev("adversary", f"Spoofer posted {ar.scenario.spoof_size} fake lots on the "
                            f"{'bid' if sp.spoof_side is Side.BUY else 'ask'}")
        self._spoof_oid = sp.spoof_oid

        fills = ex.fills[self._fill_idx:]
        self._fill_idx = len(ex.fills)
        sniped = sum(f.qty for f in fills if f.taker == "sniper")
        sniped_me = sum(f.qty for f in fills if f.taker == "sniper" and f.maker == s.name)
        if sniped:
            ev("adversary", f"Sniper swept {sniped} lots" + (f", {sniped_me} from Sentinel" if sniped_me else ""))
        cut = sum(f.qty for f in fills if f.taker == s.name)
        if cut:
            ev("sentinel", f"Sentinel crossed the spread to cut inventory ({cut} lots)")
        defensive = t < s._defensive_until
        if defensive and not self._defensive:
            ev("sentinel", "Sentinel detected a jump: quote size halved")
        self._defensive = defensive
        if s.gate.mode is not self._mode:
            ev("sentinel" if s.gate.mode is Mode.NORMAL else "risk",
               f"Risk gate: {self._mode.value.upper()} -> {s.gate.mode.value.upper()}")
            self._mode = s.gate.mode

        my_orders = ex.open_orders(s.name)
        bids = [o.price for o in my_orders if o.side is Side.BUY]
        asks = [o.price for o in my_orders if o.side is Side.SELL]
        d = s.diag
        return {
            "t": t,
            "v": round(v, 2),
            "fair": round(d.get("fair", v), 2),
            "bid": max(bids) if bids else None,
            "ask": min(asks) if asks else None,
            "book": {
                "bids": [[p, {_owner_class(k): q for k, q in own.items()}] for p, own in ex.book.depth_by_owner(Side.BUY, 12)],
                "asks": [[p, {_owner_class(k): q for k, q in own.items()}] for p, own in ex.book.depth_by_owner(Side.SELL, 12)],
            },
            "trades": [{"p": f.price, "q": f.qty, "a": int(f.aggressor), "m": _owner_class(f.maker),
                        "k": _owner_class(f.taker)} for f in fills[-40:]],
            "agents": {a.name: {"pnl": round(float(ar.pnl[a.name][t]), 1), "pos": int(ar.pos[a.name][t])}
                       for a in ar.agents},
            "brain": {
                "sigma": round(d.get("sigma", 0.0), 3), "vpin": round(d.get("vpin", 0.0), 3),
                "beta": round(d.get("beta", 0.0), 4), "k": round(d.get("k", 0.0), 3), "A": round(d.get("A", 0.0), 3),
                "adv_bid": round(d.get("adv_bid", 0.0), 3), "adv_ask": round(d.get("adv_ask", 0.0), 3),
                "mode": s.gate.mode.value, "defensive": defensive,
                "lat_us": round(s.latencies_ns[-1] / 1e3, 1) if s.latencies_ns else 0.0,
            },
            "events": events,
        }


class SessionStore:
    def __init__(self) -> None:
        self._s: dict[str, LiveSession] = {}
        self._lock = threading.Lock()

    def create(self, **kw) -> tuple[str, LiveSession]:
        sess = LiveSession(**kw)
        sid = uuid.uuid4().hex[:12]
        with self._lock:
            if len(self._s) >= MAX_SESSIONS:
                oldest = min(self._s, key=lambda k: self._s[k].touched)
                del self._s[oldest]
            self._s[sid] = sess
        return sid, sess

    def get(self, sid: str) -> LiveSession | None:
        with self._lock:
            return self._s.get(sid)


def _validate(body: dict) -> dict:
    scenario = body.get("scenario", "toxic_flow")
    if scenario not in SCENARIO_NOTES:
        raise ValueError("unknown scenario")
    seed = int(body.get("seed", 1))
    steps = int(body.get("steps", 2000))
    if not (0 <= seed < 2**31) or not (10 <= steps <= MAX_STEPS):
        raise ValueError("seed or steps out of range")
    opponents = body.get("opponents", [])
    if not isinstance(opponents, list) or any(o not in OPPONENTS for o in opponents) or len(set(opponents)) != len(opponents):
        raise ValueError("bad opponents")
    defenses = body.get("defenses", {})
    if not isinstance(defenses, dict) or any(k not in DEFENSES or not isinstance(v, bool) for k, v in defenses.items()):
        raise ValueError("bad defenses")
    return {"scenario_name": scenario, "seed": seed, "steps": steps, "opponents": opponents, "defenses": defenses}


def make_handler(store: SessionStore):
    page = resources.files("yubimm.ui").joinpath("static/index.html").read_bytes()
    advance_re = re.compile(r"^/api/session/([0-9a-f]{12})/advance$")

    class Handler(BaseHTTPRequestHandler):
        server_version = "yubimm-ui"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, separators=(",", ":")).encode(), "application/json")

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if url.path == "/api/config":
                return self._json({"scenarios": SCENARIO_NOTES, "opponents": OPPONENTS, "defenses": DEFENSES,
                                   "limits": {"max_position": LIMITS.max_position}})
            m = advance_re.match(url.path)
            if m:
                sess = store.get(m.group(1))
                if sess is None:
                    return self._json({"error": "session expired"}, HTTPStatus.NOT_FOUND)
                try:
                    n = int(parse_qs(url.query).get("n", ["1"])[0])
                except ValueError:
                    return self._json({"error": "bad n"}, HTTPStatus.BAD_REQUEST)
                frames = sess.advance(max(1, min(n, 200)))
                return self._json({"frames": frames, "done": sess.arena.done})
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/api/session":
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 10_000:
                    raise ValueError("body too large")
                body = json.loads(self.rfile.read(length) or b"{}")
                kw = _validate(body)
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            sid, sess = store.create(**kw)
            self._json({"id": sid, "meta": sess.meta})

    return Handler


def serve_ui(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(SessionStore()))
