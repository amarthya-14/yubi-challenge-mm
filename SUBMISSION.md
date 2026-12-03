**Submission Header:** Problem 3 – Adversarial Market-Making Agent
**Candidate Name:** Jonnalagadda Sai Amarthya
**Institution & Roll Identifier:** VIT-AP University | 23BCE20299
**GitHub Repository Link:** https://github.com/amarthya-14/yubi-challenge-mm
**Target Commit Hash:** `8de5ddbc84f2ff37d8ca321c2453cf35499557cf` (code freeze; the next commit only fills in this line)

## 1. Problem Definition
A market maker earns the spread from uninformed flow but loses to snipers hitting stale quotes,
spoofers bending the book and hidden meta-orders. The goal is to
quote profitably while pricing that toxicity, never breaching risk limits, and generalising to unseen markets.

## 2. Solution Approach
1. Each step: a snapshot comes in and quotes go out through a `Gateway`.
2. Estimate fair value, volatility and flow toxicity.
3. Quote around a risk-adjusted price: tighter when flow is benign, wider when fills get picked off.
4. A hard risk gate approves every order. Breaching a limit switches to reduce-only.

**Trade-offs:** a closed-form model with online estimators instead of RL, because it is auditable, needs no
training data and can't overfit a simulator. The spread floor is *measured* adverse selection. Safety is a
separate gate the strategy can't bypass.

## 3. User Interface
**Live dashboard** (`make ui`): pick a market, rivals and defences, then watch true value against Sentinel's beliefs, its quotes, the owner-labelled
book, PnL and risk gate step by step. Switching a defence off on the same seed shows its value. Also a CLI and `results/report.html`.

## 4. System Architecture & Technical Approach
- **Fair value:** microprice from the external book, with size clipped at the rolling **median** top-of-book
  size, which has a 50% breakdown point and so bounds spoofing. On top sits a Kyle drift `β·OFI`, with β learned online by ridge regression.
- **Quoting:** Guéant–Lehalle–Fernandez-Tapia infinite-horizon solution (no terminal time): reservation
  price `r = fair − q·c` and half-spread `h + c/2`, with intensity `A·e^(−kδ)` fitted online from our fills.
- **Adverse selection:** per-side 10-step markouts of our fills. Following Glosten–Milgrom, each half-spread is at least
  `cost + edge`. Against competitors the agent joins or improves the best quote, but never past that floor.
- **Toxicity:** VPIN imbalance widens spreads and cuts size, and a jump detector halves size.
- **Engine:** price-time book (`dict[price→deque]` + bisect levels), exact integer ledger, O(1)-per-step estimators.

## 5. Invariants, Concurrency & Edge Conditions
- **I1 worst-case inventory:** `pos + Σopen_bids ≤ max` and `pos − Σopen_asks ≥ −max` hold after every accepted
  order, and fills preserve them, so |position| ≤ max under *any* fill sequence.
- **I2:** prices are ≥ 1 tick and within a band of fair value, and nothing is sent if fair value is non-finite.
- **I3:** drawdown triggers reduce-only for a cooldown, and the loss limit triggers permanent wind-down.
- **Exchange:** never crossed, zero double fills, cancelled orders never trade, cash and inventory zero-sum including fees.

These are proven by Hypothesis property tests and re-checked on every benchmark session. Edge cases: one-sided or empty books, dead markets,
the tick floor, flash crashes, omniscient snipers, rate-limited cancels.

## 6. Empirical Benchmarks
Held-out seeds 1000–1011, 7 scenarios plus 24 randomised markets, 2,000 steps, 540 sessions,
Docker (Python 3.12.8, numpy 2.2.6, 8 processes, 16.5 s). Parameters were chosen on seeds 1–6 only.

| Arena (head-to-head) | Mean PnL | Profitable | Sentinel − baseline, 95% CI |
|---|---:|---:|---:|
| **Sentinel** | **1,675** | **81%** | – |
| Avellaneda-Stoikov | −178 | 31% | +1,853 [+1,445, +2,297] |
| Penny-jumper | −340 | 62% | +2,016 [+1,059, +3,054] |
| Naive | −4,667 | 40% | +6,342 [+4,509, +8,428] |

Solo: 10,935 against 8,980 for the best baseline, with 99% of sessions profitable. Latency is 29 µs p50 and about 250 µs p99. **Limitation:**
in benign markets the penny-jumper out-earns Sentinel by stepping in front of it, but it collapses under informed flow
(trending −7,563 against Sentinel's +6,519). Sentinel's floor refuses that race.

## 7. Trade-Offs & Scalability
- The explainable model trades some peak PnL for robustness. The median clip and markout floor are slower but resist manipulation.
- **At 10× load** the bottlenecks are the single-threaded Python loop with full snapshots, O(n) `deque.remove` on cancels, and the GIL.
  The remediation is incremental L2 diffs, a Rust matching core with O(1) cancel, sharding by symbol across processes, and an async gateway.

## 8. AI Assistance Audit Log
**Tool:** Claude Code (Claude Opus 5.5). Details are in `docs/AI_AUDIT_LOG.md`.
- **Absorbing state:** the AI's markout estimator updated only on fills. One crash fill widened the bid until it
  never filled again, so it never recovered (PnL 3.3k). Fixed with winsorising and idle decay, which brought PnL to 8.2k, with a regression test.
- **Safety:** the AI's order manager released exposure on *rejected* cancels, which broke I1. Fixed and tested.
- **Rejected:** the AI's "trade-through bounds" halved Sharpe in testing, so I removed them instead of tuning them.
