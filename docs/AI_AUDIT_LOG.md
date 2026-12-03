# AI Assistance Audit Log

Tools used: **Claude Code (Anthropic, Claude Opus 5.5)** as a pair-programming assistant for
scaffolding, simulator code, tests and documentation. Every design decision below was
reviewed, benchmarked and, where noted, corrected by hand.

The entries are real defects found during construction, each with its diagnosis and fix.
The commit history shows each one.

## 1. Absorbing state in the adverse-selection estimator (logic flaw)

**What the AI generated.** `MarkoutTracker` kept an EWMA of per-fill adverse price moves,
updated *only when a fill matured*. The quote floor was `half_spread >= cost + edge`.

**Symptom.** In the `flash_crash` scenario Sentinel's average bid distance was **28 ticks**
for the rest of the session (`adv_b = 25.0`), and solo PnL was 3.3k against 9.7k for a naive quoter.

**Diagnosis.** One crash fill produced a ~120-tick adverse observation, so the bid-side cost
became huge. That widened the bid until it never filled, and with no fills the estimate was
never updated again: a self-sustaining absorbing state. The estimator assumed
observations keep arriving, but the policy it controls is what stops them arriving.

**Fix.** (a) Winsorise each observation at `3·σ·√h`, since jumps belong to the jump detector,
not to the spread floor. (b) Decay the cost toward 0 on steps with no matured fills, so the
agent re-explores. Result: `flash_crash` solo PnL 3.3k → 8.2k, `jumps_snipers` 4.4k → 8.7k,
with no loss in other scenarios. A regression test (`test_markout_recovers_after_shock`) pins this.

## 2. Exposure under-counted when a cancel is rejected (safety flaw)

**What the AI generated.** `OrderManager.reconcile` removed an order from its local
"live" list whenever it *tried* to cancel it, with a comment that a failed cancel meant
"already filled".

**Diagnosis.** A cancel can also fail because of the venue's per-step message rate limit.
The order is then still resting, but the risk gate no longer counted it, so the gate
could approve a new order and break the worst-case inventory bound
`position + open_bids <= max_position`.

**Fix.** Remove an order from the exposure set only when the cancel is *acknowledged*.
Over-counting a filled order is safe; under-counting a live one is not. The same rule
was applied to the emergency-flatten path. Test: `test_rejected_cancel_still_counts_toward_exposure`.

## 3. "Trade-through bounds" (plausible idea, rejected by measurement)

**What the AI proposed.** After a value jump the resting book is stale, so the AI suggested
using sweeps as information: if aggressive buys traded up to price P in one step, treat P as
a lower bound on fair value for 15 steps.

**Result on training seeds.** Solo PnL 11.7k → 9.8k, arena Sharpe 6.4 → 3.3, drawdown nearly
doubled. **Diagnosis:** noise traders also sweep (marketable limits with slippage), and the
largest traded price over-shoots value by up to the slippage. The bound dragged fair value
to the far touch, so the agent bought high and sold low. The logic only holds for informed
sweepers, and they cannot be told apart from noise on an anonymous tape.

**Fix.** Removed entirely instead of tuning thresholds until it looked good on this
simulator, which would be exactly the over-fitting the challenge disqualifies.

## 4. Jump-inflated volatility (modelling weakness, partially effective)

The first version used a plain EWMA of squared mid changes. A single 15-tick jump inflated σ,
and with it the GLFT spread, for around 20 steps. The AI's first hypothesis was that this caused
Sentinel's under-performance in jumpy markets. Winsorising at 4σ was implemented, but the
benchmark showed almost **no** effect. A PnL decomposition (near-jump vs elsewhere, and
inventory vs trading PnL) disproved the hypothesis and led to finding defect #1 instead. The
winsorised estimator was kept because it is the correct estimator for the GLFT diffusion term,
but it is recorded here as a case where the AI's first diagnosis was wrong and only
measurement settled the question.
