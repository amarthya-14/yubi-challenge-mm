# Sentinel: an adversarially robust market maker

Yubi Engineering Campus Challenge, **Problem 3: Adversarial Market-Making Agent**.

Sentinel quotes two-sided markets and stays profitable when part of the order flow is trying to
exploit it: informed traders, latency snipers, spoofers and hidden meta-orders. This repo
contains the agent, the exchange simulator and adversaries used to attack it, a test suite that
proves the safety invariants, and a held-out benchmark with statistical confidence intervals.

## One command

```bash
make run
```

This builds the image (base image pinned by digest, every dependency pinned by version **and**
hash), runs the 54-test suite, then runs the held-out head-to-head benchmark: 13 markets (8 regular +
5 stress) × 8 held-out seeds + 16 randomised out-of-sample markets. It prints the results and writes
`results/summary.md`, `results/report.html` (charts) and `results/metrics.json`. Measured run time,
excluding the image build: **~16 s on 8 cores, 51 s on 2 CPUs, 1 min 40 s on 1 CPU** (limit: 3 min).
It builds and passes on both `linux/arm64` and `linux/amd64`.

Without `make`: `docker build -t yubi-challenge-mm . && docker run --rm -v "$PWD/results:/app/results" yubi-challenge-mm`

| Command | What it does |
|---|---|
| `make run` | build, then tests, then benchmark (the evaluation run) |
| `make bench-full` | the full benchmark quoted in SUBMISSION.md: arena + solo, 12 seeds, 24 random markets |
| `make ui` | **live dashboard** at http://localhost:8000 (see below) |
| `make test` | test suite only (in Docker) |
| `make quick` | ~10 s smoke benchmark |
| `docker run --rm yubi-challenge-mm bench --seeds 30 --random 60` | larger benchmark |
| `docker run --rm -i yubi-challenge-mm serve` | Sentinel as a live JSON-lines agent on stdin/stdout |
| `docker run --rm yubi-challenge-mm replay data/sample_feed.jsonl` | replay the sample feed through the agent |
| `make local-test` / `make local-run` / `make local-ui` | same, without Docker (needs [uv](https://docs.astral.sh/uv/)) |

## Live dashboard

```bash
make ui        # then open http://localhost:8000   (or: make local-ui)
```

![Sentinel live dashboard during the flash-crash scenario](docs/dashboard.png)

Pick a market (calm, toxic flow, spoofing, flash crash, randomised and others), a seed and rival market makers,
then press **Play** (space bar) and watch Sentinel trade step by step:

- **Price:** the hidden true value against Sentinel's fair-value estimate, its live bid–ask band and its fills.
- **Order book:** who rests at each level. Only the simulator knows owners, so you can see the spoofer's fake size.
- **PnL and inventory:** for every agent, with the hard position limit drawn in.
- **Inside Sentinel:** volatility, VPIN toxicity, Kyle β, fill intensity, per-side adverse-selection cost and the risk-gate mode.
- **Event log:** jumps, sniper sweeps, spoofs and meta-orders, and how Sentinel reacted to each.

Every defence can be switched off. Same seed means same market, so **switching a defence off and pressing Restart
shows exactly what that defence is worth**. The risk gate is locked on, because it's a hard invariant.
`+100` fast-forwards, and URL parameters make demos repeatable, e.g.
`http://localhost:8000/?scenario=flash_crash&seed=4&at=880&autoplay=1` starts just before the crash.

The server uses only the Python standard library (no extra dependencies), and the browser pulls frames
at its own pace. A test checks that what the dashboard shows is bit-identical to what the benchmark scores.

## Headline results (held-out seeds, from `make bench-full`)

13 markets including 5 stress workloads, 12 held-out seeds + 24 randomised markets, 840 sessions.

| Head-to-head arena | Mean PnL | % sessions profitable | Sentinel − baseline (95% CI) | Max abs position |
|---|---:|---:|---:|---:|
| **Sentinel** | **1,020** | **58%** | – | 40 / 60 |
| Avellaneda-Stoikov | -288 | 33% | +1,308 [+789, +1,868] | 23 / 60 |
| Penny-jumper | -3,677 | 45% | +4,697 [+3,388, +6,117] | 60 / 60 |
| Naive fixed spread | -7,838 | 29% | +8,858 [+6,931, +11,018] | 60 / 60 |

Head-to-head, Sentinel beats every baseline with 95% paired-bootstrap confidence intervals that exclude zero.
Every session had **0** crossed-book steps, **0** position-limit breaches, and exact cash and inventory
conservation. Decision latency is about 30 µs p50.
The full tables are in [`results/summary.md`](results/summary.md) after a run. Where Sentinel loses
(benign markets against a penny-jumper; extreme volatility, where every agent loses) is covered in [SUBMISSION.md](SUBMISSION.md).

## Architecture and execution flow

```mermaid
flowchart LR
    subgraph SIM["Simulator (sim/)"]
        V[Hidden value V<br/>diffusion · regimes · jumps · meta-order drift]
        A1[Snipers] --> EX
        A2[Spoofer] --> EX
        A3[Noise · Informed · Meta-orders] --> EX
        A4[Stale background LP] --> EX
        V -.only actors see V.-> A1 & A2 & A3 & A4
    end
    EX[(Exchange<br/>price-time LOB<br/>exact integer ledger)]
    EX -- MarketView --> S
    subgraph S["Sentinel (agent/)"]
        direction TB
        B[External book<br/>own orders removed] --> M[Median-clipped microprice]
        M --> F[+ Kyle beta × OFI drift = fair]
        F --> E[Vol · VPIN · jump detector<br/>per-side markout cost · fill intensity A,k]
        E --> Q[GLFT reservation price + spread<br/>floored by adverse-selection cost<br/>queue-aware vs competitors]
        Q --> G{{RiskGate<br/>hard invariants}}
        G --> O[OrderManager<br/>minimal cancel/replace]
    end
    O -- Gateway --> EX
```

One step of the arena (this order *is* the latency model): **V moves → snipers hit stale quotes →
spoofer acts → noise/informed/meta orders arrive (shuffled) → background LP refreshes → market
makers decide (random order) → everyone is marked to true V.** Each actor draws from its own RNG
stream, so a solo run and a head-to-head run on the same seed face identical order flow, and
comparisons are paired.

The agent sees only a `MarketView` (book, anonymous tape, its own fills, orders and ledger) and acts only
through a `Gateway` (`place / cancel / cancel_all`). To plug it into a different venue or
tournament harness you only write a new gateway. `adapters/jsonl.py` is a reference wire
adapter, and its message format is documented in the module docstring.

## Repository layout

```
src/yubimm/
  core/types.py          integer-tick value types (prices, fills, views)
  exchange/book.py       price-time priority order book
  exchange/exchange.py   validation, matching, self-trade prevention, rate limits, ledger, fees
  sim/actors.py          hidden value process + adversarial participants
  sim/scenarios.py       named scenarios + randomised out-of-sample generator
  sim/arena.py           event loop and per-step scoring
  agent/sentinel.py      the strategy
  agent/estimators.py    microprice, flow, vol, VPIN, markout, intensity, typical size
  agent/quoting.py       GLFT and Avellaneda-Stoikov closed forms
  agent/risk.py          RiskGate: worst-case inventory, price band, kill switch
  agent/order_manager.py minimal-message reconciliation with queue-priority preservation
  agent/baselines.py     naive, Avellaneda-Stoikov, penny-jumper
  bench/                 runner (parallel), metrics, paired bootstrap, reports
  adapters/jsonl.py      venue-agnostic JSON-lines adapter
  ui/                    live dashboard (stdlib HTTP server + single-page canvas UI)
tests/                   unit, edge-case, property-based invariant and adversarial tests
data/scenarios.json      evaluation scenario set (edit to add your own)
data/sample_feed.jsonl   300-step sample market feed in the wire format
docs/AI_AUDIT_LOG.md     AI assistance log with real defects found and fixed
```

## Tests

`make test` runs 54 tests in about 10 s:

- **Exchange invariants (Hypothesis, 300 random order streams):** the book is never crossed,
  there are zero double fills, no order fills beyond its size, cancelled orders never trade, cash and
  inventory are zero-sum including fees, and the per-owner order index always matches the book.
- **Risk invariants:** a property test of the worst-case inventory bound, plus 25 randomised
  markets with two Sentinels and random position limits, in which |position| never exceeds the
  limit and every order price is within the band of fair value.
- **Adversarial:** Sentinel beats naive under toxic and trending flow, the spoof defence cuts
  spoofing damage by more than half at no cost in clean markets, it survives a flash crash, the
  kill switch caps losses against an omniscient sniper, and it handles dead markets and prices near the tick floor.
- **Regression tests** for the defects listed in `docs/AI_AUDIT_LOG.md`.
- **Determinism:** the same seed gives an identical session, and adding an agent doesn't change exogenous flow.
- **Empty market:** with no resting liquidity, Sentinel bootstraps from the reference price and makes the market.
- **Dashboard API:** input validation, frame consistency, and parity with the batch benchmark.
