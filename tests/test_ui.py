"""Live dashboard API: serves the page, validates input, and streams consistent frames."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from yubimm.ui.server import LiveSession, params_for, serve_ui


@pytest.fixture(scope="module")
def base_url():
    httpd = serve_ui("127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.read()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def test_page_and_config(base_url):
    status, html = _get(base_url + "/")
    assert status == 200 and b"Sentinel" in html
    cfg = json.loads(_get(base_url + "/api/config")[1])
    assert "flash_crash" in cfg["scenarios"] and "penny" in cfg["opponents"]


def test_session_streams_frames(base_url):
    js = _post(base_url + "/api/session", {"scenario": "spoofing", "seed": 2, "steps": 120,
                                           "opponents": ["penny", "naive"], "defenses": {"spoof_shield": False}})
    sid, meta = js["id"], js["meta"]
    assert meta["agents"] == ["sentinel", "penny", "naive"]
    frames, done = [], False
    while not done:
        d = json.loads(_get(f"{base_url}/api/session/{sid}/advance?n=50")[1])
        frames += d["frames"]
        done = d["done"]
    assert [f["t"] for f in frames] == list(range(120))
    for f in frames:
        assert abs(f["agents"]["sentinel"]["pos"]) <= meta["max_position"]
        if f["bid"] is not None and f["ask"] is not None:
            assert f["bid"] < f["ask"]


def test_rejects_bad_input(base_url):
    for body in ({"scenario": "nope"}, {"steps": 10**7}, {"opponents": ["ghost"]}, {"defenses": {"x": True}}):
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(base_url + "/api/session", body)
        assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(base_url + "/api/session/000000000000/advance")
    assert e.value.code == 404


def test_ui_session_matches_batch_run():
    """The dashboard must show exactly the session the benchmark would score."""
    from yubimm.agent.sentinel import Sentinel
    from yubimm.bench.runner import LIMITS
    from yubimm.sim.arena import run
    from yubimm.sim.scenarios import PRESETS

    live = LiveSession("toxic_flow", 5, 300, [], {})
    frames = live.advance(300)
    batch = run(PRESETS["toxic_flow"].with_steps(300), 5, [Sentinel(params=params_for({}), limits=LIMITS)])
    assert frames[-1]["agents"]["sentinel"]["pnl"] == round(float(batch.agents["sentinel"].pnl[-1]), 1)
