"""Command line entry point: ``python -m yubimm <command>``.

    bench   held-out benchmark -> results/summary.md, report.html, metrics.json   (default)
    serve   run Sentinel as a JSON-lines agent on stdin/stdout (venue adapter)
    replay  feed a recorded JSON-lines market file through the agent and print its orders
    record  write a sample feed in the wire format from the simulator
    ui      live dashboard at http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from yubimm.adapters.jsonl import drive, record_feed, serve
from yubimm.agent.sentinel import Sentinel
from yubimm.bench.report import environment, summarise, write_reports
from yubimm.bench.runner import AGENTS, build_tasks, run_suite
from yubimm.sim.scenarios import PRESETS, load_scenarios


def _bench(a: argparse.Namespace) -> int:
    scenarios = load_scenarios(Path(a.scenarios)) if a.scenarios else list(PRESETS.values())
    seeds = list(range(a.seed_from, a.seed_from + a.seeds))
    modes = tuple(a.modes.split(","))
    workers = a.workers or min(8, os.cpu_count() or 1)
    tasks = build_tasks(scenarios, seeds, a.steps, a.random, modes)
    n_sessions = sum(1 if t.mode == "arena" else len(AGENTS) for t in tasks)
    print(f"[yubimm] {len(tasks)} tasks / {n_sessions} sessions: {len(scenarios)} scenarios x {len(seeds)} held-out seeds "
          f"+ {a.random} randomized markets, {a.steps} steps, modes={','.join(modes)}, workers={workers}", flush=True)
    t0 = time.perf_counter()
    results = run_suite(tasks, workers)
    wall = time.perf_counter() - t0
    summary = summarise(results, environment(seeds, a.steps, a.random, modes, workers, wall))
    paths = write_reports(summary, Path(a.out))
    print(paths["markdown"].read_text())
    print(f"[yubimm] reports: {', '.join(str(p) for p in paths.values())}  ({wall:.1f}s)")
    inv = summary.invariants
    ok = inv["conservation_ok"] and inv["crossed_book_steps"] == 0 and inv["position_limit_breaches"] == 0
    return 0 if ok else 2


def _serve(_: argparse.Namespace) -> int:
    serve(Sentinel(), sys.stdin, sys.stdout)
    return 0


def _replay(a: argparse.Namespace) -> int:
    agent = Sentinel()
    n = 0
    with open(a.file) as fh:
        for line in drive(agent, fh):
            n += 1
            if not a.quiet:
                print(line)
    lat = sorted(agent.latencies_ns)
    if lat:
        print(f"[yubimm] replayed {len(lat)} snapshots, {n} messages; decision latency "
              f"p50={lat[len(lat) // 2] / 1e3:.0f}us p99={lat[int(len(lat) * 0.99)] / 1e3:.0f}us", file=sys.stderr)
    return 0


def _record(a: argparse.Namespace) -> int:
    msgs = record_feed(PRESETS[a.scenario].with_steps(a.steps), a.seed)
    Path(a.out).write_text("\n".join(json.dumps(m, separators=(",", ":")) for m in msgs) + "\n")
    print(f"[yubimm] wrote {len(msgs)} snapshots to {a.out}")
    return 0


def _ui(a: argparse.Namespace) -> int:
    from yubimm.ui.server import serve_ui

    httpd = serve_ui(a.host, a.port)
    url = f"http://{'localhost' if a.host in ('0.0.0.0', '127.0.0.1') else a.host}:{a.port}"
    print(f"[yubimm] live dashboard on {url}  (Ctrl+C to stop)", flush=True)
    if a.open:
        import webbrowser

        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="yubimm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("bench", help="held-out benchmark")
    b.add_argument("--scenarios", default="data/scenarios.json", help="scenario file ('' = built-in presets)")
    b.add_argument("--seeds", type=int, default=8, help="held-out seeds per scenario (8 arena-only fits the 3-minute budget)")
    b.add_argument("--seed-from", type=int, default=1_000, help="first held-out seed (tuning used seeds 1-6)")
    b.add_argument("--steps", type=int, default=2_000)
    b.add_argument("--random", type=int, default=16, help="randomized out-of-sample markets")
    b.add_argument("--modes", default="arena", help="arena (head-to-head, the tournament format) and/or solo")
    b.add_argument("--workers", type=int, default=0)
    b.add_argument("--out", default="results")
    b.set_defaults(fn=_bench)
    sub.add_parser("serve", help="JSON-lines agent on stdin/stdout").set_defaults(fn=_serve)
    r = sub.add_parser("replay", help="replay a JSON-lines market file")
    r.add_argument("file")
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(fn=_replay)
    rc = sub.add_parser("record", help="record a sample feed from the simulator")
    rc.add_argument("--scenario", default="toxic_flow", choices=sorted(PRESETS))
    rc.add_argument("--seed", type=int, default=7)
    rc.add_argument("--steps", type=int, default=300)
    rc.add_argument("--out", default="data/sample_feed.jsonl")
    rc.set_defaults(fn=_record)
    u = sub.add_parser("ui", help="live dashboard")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=8000)
    u.add_argument("--open", action="store_true", help="open a browser tab")
    u.set_defaults(fn=_ui)
    args = ap.parse_args(argv if argv is not None else (sys.argv[1:] or ["bench"]))
    if not getattr(args, "fn", None):
        ap.print_help()
        return 1
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
