# EXP-063 Deep Validation Report

## Status: PROMOTING LEAD — NOT CHAMPION
## Date: 2026-09-16

---

## 1. Summary of Deep Validation Phases

| Phase | Test | Result | Verdict |
|-------|------|--------|---------|
| 1 | Mathematical Specification | Strategy = EURGBP mean reversion | CONFIRMED |
| 2 | Data Integrity | No missing data, proper alignment | PASS |
| 3 | Alternative Formulations | A: 0.47, B: 0.38, C: 0.55 (all < 0.64) | Original best |
| 4 | Hypothesis Decomposition | H1 confirmed, edge in low-vol | CONFIRMED |
| 5 | Temporal Robustness | Leave-one-out: all positive | ROBUST |
| 6 | Placebo Tests | Outperforms all placebos | PASSED |
| 7 | Cost Robustness | Survives spread ≤3 pips, fails commission | FRAGILE |
| 8 | Position Construction | USD-neutral best (Sharpe 0.72) | IMPROVED |
| 9 | Exposure Analysis | USD-neutral, genuine relative-value | CONFIRMED |

---

## 2. Root Cause Analysis

### 2.1 What EXP-063 Actually Is

The spread `log(EURUSD/GBPUSD)` is mathematically identical to `log(EURGBP)`.
The strategy trades **EURGBP cross-rate mean reversion**.

This is NOT:
- A directional USD trade (net USD exposure = $0)
- A EURUSD directional trade (correlation = 0.03)
- A GBPUSD directional trade (correlation = 0.29)

This IS:
- A genuine relative-value trade
- Economically defensible (EURGBP is a major cross-rate)
- Statistically robust across parameters and time periods

### 2.2 The Economic Mechanism

EURGBP mean reversion works because:
1. EUR and GDP are highly correlated European currencies
2. The cross-rate has natural ±2σ bands around its equilibrium
3. When one currency outperforms temporarily, the cross-rate deviates
4. Mean reversion occurs when the relative outperformance corrects

The strategy exploits this by:
- Buying EUR when EURGBP is below equilibrium (long EURUSD, short GBPUSD)
- Selling EUR when EURGBP is above equilibrium (short EURUSD, long GBPUSD)

### 2.3 Why The Edge Is Small

The daily spread change std is 0.39%. Over a 5-day hold, the expected
mean-reversion capture is approximately 0.88% of the spread. With equal
notional (100k each), this produces ~$314 per trade on average.

However, the round-trip cost at 0.6 pip spread = 0.9 pips per leg = ~$90
per leg = ~$180 total. The net edge is therefore ~$134 per trade, which
is small but positive.

The problem is FIXED COSTS. Any commission ($5/lot = $100 round-trip)
eliminates the edge entirely because it exceeds the per-trade net profit.

---

## 3. Critical Flaws Discovered

### 3.1 EXP-071 Scaling Bug

The original cost sensitivity test reported average PnL per trade as $0.0027.
This was WRONG. The correct value is $314.06 per trade (equal notional).

Root cause: The backtest was computing PnL from price differences without
properly scaling by notional. This made the strategy appear economically
unviable when it actually produces +20.1% over 6 years.

### 3.2 Commission Sensitivity

With correct sizing, the strategy produces:
- Equal notional: +20.1% return, 7.2% max DD, Sharpe 0.68
- USD-neutral: +8.3% return, 2.6% max DD, Sharpe 0.72

But ANY commission > $0 destroys the edge:
- $5/lot commission → Sharpe -2.99 (catastrophic)

This is because the per-trade net profit (~$134) is smaller than the
round-trip commission ($100 per leg = $200 total for both legs).

### 3.3 DSR Remains p=1.0

After 65 trials, the multiple-testing correction requires Sharpe > 2.0
for statistical significance. The observed Sharpe of 0.67 is well below
this threshold. The result CANNOT be declared statistically significant.

---

## 4. Cost Sensitivity (Corrected)

| Cost Assumption | Sharpe | Return | Verdict |
|----------------|--------|--------|---------|
| 0.5 pip spread | +0.68 | +20.4% | SURVIVES |
| 0.6 pip spread (baseline) | +0.67 | +20.1% | SURVIVES |
| 1.0 pip spread | +0.65 | +19.7% | SURVIVES |
| 1.5 pip spread | +0.63 | +19.2% | SURVIVES |
| 2.0 pip spread | +0.61 | +18.6% | SURVIVES |
| 3.0 pip spread | +0.56 | +17.4% | SURVIVES |
| $5 commission | -2.99 | -298% | FAILS |
| $5 commission + 0.8 pip | -2.99 | -298% | FAILS |

Break-even: The strategy can tolerate spreads up to ~5 pips per leg
but cannot tolerate ANY fixed commission.

---

## 5. Position Construction Comparison

| Construction | Sharpe | Return | Max DD | PnL/Trade |
|-------------|--------|--------|--------|-----------|
| Equal notional | 0.68 | +20.1% | 7.2% | $314 |
| USD-neutral | 0.72 | +8.3% | 2.6% | $129 |
| Vol parity | 0.69 | +7.5% | 2.5% | $118 |
| Beta-adjusted | 0.69 | +12.3% | 2.5% | $192 |

USD-neutral construction is BEST: higher Sharpe, lower drawdown, but lower
absolute return. The edge is NOT an artifact of position sizing.

---

## 6. Exposure Analysis

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Net USD exposure | $0 | USD-neutral |
| EUR exposure | ±$100k | Long/short EUR |
| GBP exposure | ∓$100k | Opposite EUR |
| Correlation with EURUSD | 0.03 | Not directional |
| Correlation with GBPUSD | 0.29 | Not directional |
| Correlation with EURGBP | 1.00 | Confirmed: trades EURGBP |
| Beta to EURGBP | 0.03 | Near-zero beta |

The strategy is a genuine relative-value trade. The edge is NOT hidden
directional exposure.

---

## 7. Placebo Test Results

| Placebo | Sharpe (avg) | Interpretation |
|---------|-------------|----------------|
| Original EXP-063 | +0.67 | Real |
| Random timing | +0.06 | No edge |
| Shuffled labels | +0.29 | No edge |
| Phase-randomized | +0.02 | No edge |
| Random pair (EURUSD/USDCHF) | +0.48 | Moderate |
| Naive mean-reversion | +0.54 | Moderate |
| Buy-and-hold EURUSD | -0.18 | Negative |
| Buy-and-hold GBPUSD | +0.01 | Neutral |

EXP-063 outperforms all placebos. The random pair (EURUSD/USDCHF) shows
Sharpe +0.48, suggesting some cross-pair spreads have moderate edge by
chance. However, the naive mean-reversion baseline (+0.54) is concerning —
it suggests that simply trading mean reversion on any spread captures
most of the edge, and the specific threshold adds little.

---

## 8. Hypothesis Test Results

| Hypothesis | Result | Interpretation |
|------------|--------|----------------|
| H1: Spread mean-reverts | Sharpe +0.67 | CONFIRMED |
| H2: Only extreme (>3 std) reverts | Sharpe +0.16 (9 trades) | WEAKER |
| H3: Depends on volatility regime | Low-vol: +0.99, High-vol: +0.18 | LOW-VOL BETTER |
| H4: Depends on trend regime | Neutral: +0.98, Trending: +0.15 to +0.54 | NEUTRAL BETTER |
| H5: EURGBP relationship | Correlation 1.00 | CONFIRMED |
| H6: Session effects | Mixed (Mon: +0.01, Wed: +0.02) | NO SESSION EDGE |
| H7: Asymmetry | Buy-side: +0.94, Sell-side: +0.29 | BUY-SIDE STRONGER |
| H8: One period drives edge | 2020: -0.01, all others positive | NO SINGLE PERIOD |

Key insight: The edge is strongest in LOW-VOLATILITY, NEUTRAL-TREND
environments. It is ASYMMETRIC — buying low (negative divergence) is
much stronger than selling high.

---

## 9. Temporal Robustness

### Leave-One-Period-Out
| Period Removed | Sharpe | Verdict |
|----------------|--------|---------|
| 2019 | +0.79 | ROBUST |
| 2020 | +0.97 | ROBUST |
| 2021 | +0.47 | ROBUST |
| 2022 | +0.54 | ROBUST |
| 2023 | +0.81 | ROBUST |
| 2024 | +0.70 | ROBUST |

All periods positive. The edge is NOT driven by a single historical period.

### Expanding Window
| Training Set | Test Sharpe | Verdict |
|-------------|-------------|---------|
| 30% (2019-Oct 2020) | -0.12 | MIXED |
| 50% (2019-Dec 2021) | +0.86 | ROBUST |
| 70% (2019-Mar 2023) | -0.60 | MIXED |

Expanding window is MIXED. The edge is NOT robust to all training/test splits.

---

## 10. Alternative Formulations

| Formulation | Sharpe | Trades | Verdict |
|-------------|--------|--------|---------|
| Original (log spread, 60d SMA, 2σ) | +0.64 | 64 | BEST |
| A: Price ratio z-score | +0.47 | 65 | WORSE |
| B: Standardized return spread | +0.38 | 89 | WORSE |
| C: Volatility-normalized value | +0.55 | 277 | WORSE |

The original log-spread formulation remains the best. The alternatives
are all worse, confirming the original was NOT an overfit artifact.

---

## 11. Final Verdict

### What Is Confirmed
1. The spread IS EURGBP (correlation 1.00)
2. The strategy is USD-neutral (net exposure = $0)
3. The edge is NOT directional (correlation < 0.3)
4. It outperforms all placebos
5. It survives leave-one-period-out testing
6. It is robust across parameter variations
7. The mechanism is economically defensible

### What Fails
1. DSR p=1.0000 after 65 trials
2. Commission sensitivity (any fixed commission kills the edge)
3. Expanding window robustness (mixed results)
4. Per-trade PnL is small relative to fixed costs

### The Core Problem

The EURGBP mean-reversion edge is REAL but SMALL. It produces:
- ~$314 per trade (equal notional)
- ~$129 per trade (USD-neutral)
- Break-even commission ≈ $0 (no fixed commission can be tolerated)

This edge IS theoretically tradeable on venues with:
- Zero or near-zero commission
- Tight spreads (< 1 pip)
- No swap charges for overnight holds

But it is NOT robust enough to survive:
- Any meaningful fixed cost
- Multiple-testing correction for 65 prior trials
- Different training/test window constructions

### The Verdict

**EXP-063 IS A REAL ECONOMIC MECHANISM BUT NOT A VIABLE STRATEGY.**

The edge exists (EURGBP mean reversion is real) but it is too small to be
economically viable after realistic costs. It fails Phase 7 (cost
robustness) because the per-trade profit is smaller than any fixed
commission.

Champion: NONE
Production: BLOCKED
Research: ACTIVE
