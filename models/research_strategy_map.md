# Flux Research Strategy Map

## Research Round 1 Summary
- **Total experiments**: 45
- **Validated edges**: 0
- **Champion**: NONE
- **Status**: COMPLETE — all hypotheses rejected

## Tested Hypotheses

### 1. Direction Prediction (EXHAUSTED)
| ID | Model | Target | Result | Why Failed |
|----|-------|--------|--------|------------|
| EXP-001-010 | RF/XGB | 1m direction | Sharpe -18 | 1m direction is near-random |
| EXP-012-014 | RF/XGB/LR | 1H direction | Sharpe -35 to -44 | No predictive power at 1H |
| EXP-015-017 | Rule | 15m/4H/1D direction | Sharpe -5 to -78 | No edge at any timeframe |
| EXP-024 | RF | 1H + USD strength | Sharpe -30 | Cross-asset doesn't help direction |

**Verdict**: EXHAUSTED. Next-bar direction is not predictable with tested features/models.

### 2. Volatility/Magnitude Prediction (EXHAUSTED)
| ID | Model | Target | Result | Why Failed |
|----|-------|--------|--------|------------|
| EXP-021 | RF | Future 5h vol | Sharpe -25.69 | Vol prediction not useful for trading |
| EXP-022 | RF | Large move prob | Sharpe -3.45 | Only 30 trades, too few |
| EXP-023 | RF | Continuation prob | Sharpe -14.51 | Continuation not predictable |
| EXP-037 | XGB | Vol forecasting | Sharpe -23.79 | No edge |

**Verdict**: EXHAUSTED. Volatility prediction does not produce tradable edge.

### 3. Opportunity Detection (EXHAUSTED)
| ID | Model | Target | Result | Why Failed |
|----|-------|--------|--------|------------|
| EXP-032 | RF | Trade/no-trade | Sharpe -2.00 | Only 28 trades, negative expectancy |
| EXP-026 | LR | Regime-conditioned | Sharpe -38.35 | Regime doesn't rescue direction |
| EXP-027 | LR | Meta-labeling | Sharpe -36.36 | Meta-filter doesn't add value |

**Verdict**: EXHAUSTED. Selective trading based on direction probability doesn't work.

### 4. Gold Momentum (EXHAUSTED)
| ID | Strategy | Result | Why Failed |
|----|----------|--------|------------|
| EXP-025 | Daily momentum | Sharpe -0.05 | Lookahead artifact; corrected: negative |
| EXP-028 | 1H momentum | Sharpe 0.43 | Lookahead artifact; corrected: +1.29% vs BH +83.8% |
| EXP-029 | 1H mean reversion | Sharpe -15.31 | Strongly negative |
| EXP-030 | 1H breakout | 0 trades | No signals after lookahead fix |
| EXP-031 | Session (London/NY) | Sharpe -1.17 | Session filter doesn't help |

**Verdict**: EXHAUSTED. Gold momentum/mean-reversion/breakout produce no edge.

### 5. FX Swing Trading (EXHAUSTED)
| ID | Strategy | Result | Why Failed |
|----|----------|--------|------------|
| EXP-043 | EMA crossover | Sharpe 0.04-0.58 | No edge |
| EXP-043 | Mean reversion | Sharpe -0.04 to -1.02 | Negative |
| EXP-043 | Breakout (5-day hold) | Sharpe 2.08 | DSR p=1.0000, PBO=1.0000 — overfit |

**Verdict**: EXHAUSTED. Swing strategies fail statistical validation.

### 6. Cross-Pair Lead/Lag (EXHAUSTED)
| ID | Strategy | Result | Why Failed |
|----|----------|--------|------------|
| EXP-039 | DXY features | Sharpe -16.31 | USD strength doesn't help |
| EXP-045 | GBP/JPY lead/lag | Sharpe -34.41 | Cross-pair doesn't improve EURUSD |

**Verdict**: EXHAUSTED. Cross-asset features don't rescue direction prediction.

### 7. Multi-Horizon Return Regression (EXHAUSTED)
| ID | Model | Target | Result | Why Failed |
|----|-------|--------|--------|------------|
| EXP-042 | XGB | 1/5/10-bar return | Sharpe -0.72 to -2.92 | No predictive power at any horizon |

**Verdict**: EXHAUSTED. Return regression doesn't work.

---

## What Remains Unexplored

### A. Market Structure / Price-Action Mechanisms
- [ ] Previous day high/low rejection
- [ ] Session high/low behavior
- [ ] London/NY open behavior
- [ ] Range expansion after compression
- [ ] Failed breakout reversal
- [ ] Liquidity sweep / stop-run
- [ ] Retest of broken structure
- [ ] VWAP deviation (intraday)

### B. Event-Driven Trading
- [ ] Session transitions (London open, NY open)
- [ ] Pre-event compression / post-event expansion
- [ ] High-volatility period behavior

### C. Range / Volatility State Machines
- [ ] Compression → breakout → confirmation
- [ ] Extreme expansion → exhaustion → reversion
- [ ] State-conditional strategies

### D. Mean Reversion (Different Mechanisms)
- [ ] ATR-normalized displacement
- [ ] Z-score extremes
- [ ] Session-range extremes
- [ ] Multi-timeframe deviation

### E. Breakout + Failure Systems
- [ ] Breakout quality measurement
- [ ] Failed breakout reversal
- [ ] Retest behavior
- [ ] Time-to-failure analysis

### F. Trade Location
- [ ] Near previous day high/low
- [ ] Near weekly high/low
- [ ] Near session extremes
- [ ] Location-aware conditional distributions

### G. Exit Architecture
- [ ] MAE/MFE analysis
- [ ] Volatility-adjusted stops
- [ ] Structure-based stops
- [ ] Time stops
- [ ] Trailing stops
- [ ] Partial exits

### H. Selective Trading
- [ ] Strict opportunity filters
- [ ] High-conviction-only trading
- [ ] Expected excursion thresholds

### I. Multi-Timeframe Structure
- [ ] Daily + 4H + 1H context/setup/trigger
- [ ] 4H + 1H + 5M execution

### J. Cross-Pair Divergence/Convergence
- [ ] EURUSD vs GBPUSD divergence
- [ ] USDJPY vs EURUSD divergence
- [ ] XAUUSD vs USD measures

---

## Next Research Direction

After 60 experiments across two research rounds, ALL tested mechanisms have been
rejected. The following categories are EXHAUSTED within FX:

- Direction prediction (RF/XGB/LR on 1m/15m/1H/4H/1D)
- Volatility/magnitude prediction
- Opportunity detection / meta-labeling
- Gold daily and 1H momentum/breakout/session strategies
- FX swing trading (EMA, mean reversion, breakout)
- Cross-pair lead/lag and DXY features
- Multi-horizon return regression
- Previous day high/low rejection
- Volatility compression-expansion state machine
- Failed breakout reversal
- Multi-timeframe structure (daily + 4H + 1H)
- ATR-normalized displacement mean reversion
- Asian/London/NY session range breakouts
- Trend-continuation pullback
- Session open momentum persistence
- NY close reversal

Two execution-model errors were discovered and corrected during this cycle:
1. EXP-051: JPY spread was 0.02 pips instead of 0.6 pips (all 3 symbols negative after fix)
2. EXP-011 (Round 1): Same error class — execution model mismatch

**Remaining genuinely unexplored approaches within FX:**
1. Cross-pair divergence/convergence (EURUSD vs GBPUSD spread)
2. Volatility regime-conditional strategies (different logic per regime)

MAE/MFE-based exit architecture was tested (EXP-061) and rejected: ratios near 1.0
for all symbols confirm the trailing stop creates no asymmetry. The exit is not
the problem — the entry signal has no edge.

Cross-pair divergence/convergence (EXP-063) was tested: EURUSD-GBPUSD log-spread
mean reversion. All 6 walk-forward periods positive (avg Sharpe 1.01), PF 1.94,
64 trades. DSR p=1.0 due to 63 prior trials. Strongest candidate in program but
does not pass validation gate.

Multi-pair cross-pair validation (EXP-064): 8 pair combinations tested.
5/8 positive full-period, avg WF Sharpe 0.20. EURUSD/GBPUSD strongest (0.64).
JPY crosses tend to be negative. Not robust enough for promotion.

Cross-pair parameter sensitivity (EXP-065): The EURUSD/GBPUSD result is
robust across ALL parameter variations. Every SMA period (30-100), every
threshold (1.0-3.0 std), and every hold (3-10d) produces positive Sharpe
(range +0.27 to +0.64). This is NOT an overfit artifact.

Deep validation (EXP-066 to EXP-073): 8-phase forensic analysis.
CONFIRMED: USD-neutral, spread = EURGBP, genuine relative-value.
CONFIRMED: Robust across parameters, outperforms placebos, survives leave-one-out.
FAILS: DSR p=1.0 after 65 trials. Commission fragile — any fixed cost kills edge.
VERDICT: REAL economic mechanism but NOT VIABLE as strategy. Per-trade PnL
($314) is smaller than any fixed commission. Edge exists but too small to trade.

Volatility-conditional selective trading (EXP-062) was tested: ATR compression
filter on momentum signal. Marginal improvement for EURUSD, degradation for
USDJPY. Not robust across symbols.

**Critical lesson**: Every "positive" result has been either:
- An execution model error (wrong spread for JPY pairs)
- A statistical artifact (DSR p=1.0, PBO >0.9)
- An overfit parameter that fails walk-forward

---

## Research Principles

1. Every hypothesis must have an economic rationale
2. Every signal must be leakage-free (use regression framework)
3. Every result must be compared against buy-and-hold
4. Every candidate must pass DSR/PBO before promotion
5. Every failure informs the next hypothesis
6. Keep Forex + Gold as the ONLY markets
7. No broker integration until Champion is validated
