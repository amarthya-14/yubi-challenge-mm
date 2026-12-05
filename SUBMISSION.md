**Submission Header:** Problem 3 – Adversarial Market-Making Agent
**Candidate Name:** Jonnalagadda Sai Amarthya
**Institution & Roll Identifier:** VIT-AP University | 23BCE20299
**GitHub Repository Link:** https://github.com/amarthya-14/yubi-challenge-mm
**Target Commit Hash:** `b115e37b0ae5cc06ae8725bdaa7b557cfbd271c7` (code freeze)

## 1. Problem Definition
A market maker earns the spread from uninformed flow but loses to snipers hitting stale quotes,
spoofers bending the book and hidden meta-orders. The goal:
quote profitably while pricing that toxicity, never breaching risk limits, and generalising to unseen markets.

## 2. Solution Approach
1. Each step a snapshot arrives; quotes leave through a `Gateway`.
2. Estimate fair value, volatility and flow toxicity.
3. Quote around a risk-adjusted price: tighter when flow is benign, wider when fills get picked off.
4. A hard risk gate approves every order. Breaching a limit switches to reduce-only.

**Trade-offs:** closed-form model with online estimators, not RL: auditable, and it can't overfit a simulator. Safety is a separate gate.

## 3. User Interface
**Live dashboard** (`make ui`): watch true value against Sentinel's beliefs, its quotes, the owner-labelled
book, PnL and risk gate step by step, in any market. Toggling a defence on the same seed shows its value; also a CLI and `results/report.html`.

## 4. System Architecture & Technical Approach
- **Fair value:** microprice from the external book, with size clipped at the rolling **median** top-of-book
  size (50% breakdown point, so spoofing is bounded). On top sits a Kyle drift `β·OFI`, with β learned online by ridge regression.
- **Quoting:** Guéant–Lehalle–Fernandez-Tapia infinite-horizon solution: reservation
  price `r = fair − q·c` and half-spread `h + c/2`, with intensity `A·e^(−kδ)` fitted online from our fills.
- **Adverse selection:** per-side 10-step markouts of our fills. Following Glosten–Milgrom, each half-spread is at least
  `cost + edge`. It joins or improves rivals' best quote, never past that floor.
- **Toxicity:** VPIN widens spreads, a jump detector halves size, and a profit controller widens only when realised edge per fill is
  >3 standard errors negative. Fair value also learns from our own fills (Glosten–Milgrom).
- **Engine:** price-time book (`dict[price→deque]` + bisect levels), exact integer ledger, O(1)-per-step estimators.

## 5. Invariants, Concurrency & Edge Conditions
- **I1 worst-case inventory:** `pos + Σopen_bids ≤ max` and `pos − Σopen_asks ≥ −max` hold after every accepted
  order, and fills preserve them, so |position| ≤ max under *any* fill sequence.
- **I2:** prices are ≥ 1 tick and within a band of fair value, and nothing is sent if fair value is non-finite.
- **I3:** drawdown triggers reduce-only for a cooldown, and the loss limit triggers permanent wind-down.
- **Exchange:** never crossed, zero double fills, cancelled orders never trade, cash and inventory zero-sum including fees.

Proven by Hypothesis property tests; re-checked every benchmark session. Edge cases: empty books, stub quotes (bid 1 / ask 10⁶), the tick floor, flash crashes, omniscient snipers, rate-limited cancels.

## 6. Empirical Benchmarks
`make bench-full`: held-out seeds 1000–1011, 13 markets (including 5 stress: ×5 and ×15 volatility, 60-tick jumps, thin and empty books) plus 24
randomised, 840 sessions. Parameters chosen on training seeds 1–24 only.

| Arena (head-to-head) | Mean PnL | Profitable | Sentinel − baseline, 95% CI |
|---|---:|---:|---:|
| **Sentinel** | **724** | **61%** | – |
| Avellaneda-Stoikov | −391 | 27% | +1,115 [+732, +1,520] |
| Penny-jumper | −4,576 | 42% | +5,299 [+4,040, +6,667] |
| Naive | −8,296 | 33% | +9,020 [+7,103, +11,125] |

Latency is about 35 µs p50. **Limitation:** in benign markets the penny-jumper out-earns Sentinel, but it collapses under
informed flow (trending −8,038 against +7,344). In extreme volatility all agents lose: Sentinel −3,188, A-S −802.

## 7. Trade-Offs & Scalability
- Explainability and robustness over peak PnL. The median clip and markout floor are slower but resist manipulation.
- **At 10× load** the bottlenecks are the single-threaded Python loop with full snapshots, O(n) cancels, and the GIL.
  Remediation: incremental L2 diffs, a Rust matching core with O(1) cancel, sharding by symbol, an async gateway.

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Claude Opus 5.5); Google Antigravity (independent test rival only). Details: `docs/AI_AUDIT_LOG.md`.
- **Absorbing state:** the AI's markout estimator updated only on fills, so one crash fill froze the bid forever. Fixed with
  winsorising and idle decay (PnL 3.3k → 8.2k); regression-tested.
- **Safety:** the AI's order manager released exposure on *rejected* cancels, which broke I1. Fixed and tested.
- **Crash:** the independent rival's stub quotes in an empty book dragged the AI's fair value until it overflowed and the process died. Fixed: spread-credibility rule, per-step move cap, never-crash guard (held-out PnL 693 → 724).
- **Rejected:** the AI's "trade-through bounds" halved Sharpe, so I removed them.
- **Method / trap:** the AI tuned on 6 noisy seeds (reselected on 24); its profit controller also widened the competitive floor, leaving only toxic flow. Both fixed and tested.
