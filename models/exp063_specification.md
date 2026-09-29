# EXP-063 Mathematical Specification

## Strategy Identity

**Name**: EURUSD/GBPUSD Cross-Pair Spread Mean Reversion
**Type**: Relative-value pairs trading
**Markets**: EURUSD, GBPUSD (both Forex)
**Timeframe**: Daily bars

## Mathematical Definition

### Data Requirements

- EURUSD daily OHLC time series: `{open_t, high_t, low_t, close_t}` for t = 1, ..., T
- GBPUSD daily OHLC time series: `{open_t, high_t, low_t, close_t}` for t = 1, ..., T
- Both series must share the same timestamp index (UTC dates)

### Step 1: Timestamp Alignment

Let `I` be the set of dates where BOTH EURUSD and GBPUSD have valid daily bars.

For each `t in I`:
- Drop any date where either instrument has missing or zero OHLC values
- The aligned series have length `T = |I|`

### Step 2: Spread Definition

The log-spread at time `t` is:

```
spread_t = log(close_t^EURUSD / close_t^GBPUSD)
```

This is equivalent to `log(EURGBP)` — the EUR/GBP cross-rate.

### Step 3: Rolling Equilibrium

The rolling mean and standard deviation:

```
SMA_t = (1/N) * spread_i   for i in [t-N+1, t]   (rolling mean, window N=60)
STD_t = sqrt( (1/(N-1)) * sum( (spread_i - SMA_t)^2 ) )   for i in [t-N+1, t]
```

where `N = 60` (60-day rolling window).

### Step 4: Signal Generation

The signal at time `t` (determined at the CLOSE of bar t):

```
if spread_t > SMA_t + k * STD_t:
    signal_t = -1   (SELL spread: short EURUSD, long GBPUSD)

elif spread_t < SMA_t - k * STD_t:
    signal_t = +1   (BUY spread: long EURUSD, short GBPUSD)

else:
    signal_t = 0    (no signal)
```

where `k = 2.0` (threshold parameter).

### Step 5: Entry Execution

Entry occurs at the OPEN of bar `t+1` (the bar AFTER the signal is generated):

- If `signal_t = +1`: BUY 1 lot EURUSD, SELL 1 lot GBPUSD
  - EURUSD entry price: `open_{t+1}^EURUSD + spread_EUR/2 + slippage_EUR`
  - GBPUSD entry price: `open_{t+1}^GBPUSD - spread_GBP/2 - slippage_GBP`

- If `signal_t = -1`: SELL 1 lot EURUSD, BUY 1 lot GBPUSD
  - EURUSD entry price: `open_{t+1}^EURUSD - spread_EUR/2 - slippage_EUR`
  - GBPUSD entry price: `open_{t+1}^GBPUSD + spread_GBP/2 + slippage_GBP`

No future information is used: the signal at time t uses only data through close of bar t.

### Step 6: Exit Execution

Position is held for exactly `H = 5` trading days, then exited at the OPEN of the exit bar.

Exit bar index: `t_entry + H`

- If `signal_t = +1` (was long spread): SELL EURUSD, BUY GBPUSD
- If `signal_t = -1` (was short spread): BUY EURUSD, SELL GBPUSD

Exit prices include spread/2 + slippage on both legs.

### Step 7: Position Sizing

Equal notional construction: 1 standard lot of each instrument.
- 1 lot EURUSD = 100,000 EUR
- 1 lot GBPUSD = 100,000 GBP
- Net USD exposure is NOT zero (the strategy has directional USD exposure).

### Step 8: P&L Calculation

For each trade:
```
PnL_EURUSD = (exit_EURUSD - entry_EURUSD) * direction_EURUSD
PnL_GBPUSD = (exit_GBPUSD - entry_GBPUSD) * direction_GBPUSD

Total_PnL = PnL_EURUSD + PnL_GBPUSD (in USD)
```

Direction:
- BUY spread (`signal=+1`): direction_EURUSD=+1, direction_GBPUSD=-1
- SELL spread (`signal=-1`): direction_EURUSD=-1, direction_GBPUSD=+1

### Step 9: Costs

Per round-trip (entry + exit):
- EURUSD: spread 0.6 pips (0.00006) + slippage 0.3 pips (0.00003) = 0.9 pips
- GBPUSD: spread 0.6 pips (0.00006) + slippage 0.3 pips (0.00003) = 0.9 pips

Total round-trip cost: 1.8 pips equivalent.

### Step 10: Performance Metrics

- Sharpe = mean(returns) / std(returns) * sqrt(252)
- Profit Factor = gross profit / gross loss
- Expectancy = mean(trade PnL)

## Critical Interpretation

The spread `log(EURUSD/GBPUSD)` is mathematically equivalent to `log(EURGBP)`,
the EUR/GBP cross-rate. Therefore, this strategy is fundamentally:

**EURGBP cross-rate mean reversion.**

The "pairs trading" construction (long one, short the other) is simply the
market-standard way to trade EURGBP without a dedicated EURGBP data feed.

## No-Lookahead Proof

1. Signal at bar t uses only data through close_t
2. Entry at bar t+1 uses open_{t+1} (the next bar's open)
3. Exit at bar t+H uses open_{t+H} (H days later)
4. No information from bar t+1, t+2, ..., t+H-1 is used in the decision
5. The signal is not modified during the holding period

Therefore: information flows causally from past to future.

## Parameters

| Parameter | Symbol | Default | Tested Range |
|-----------|--------|---------|--------------|
| SMA window | N | 60 | 30–100 |
| Threshold | k | 2.0 | 1.0–3.0 |
| Hold period | H | 5 | 3–10 |

## Baselines

The strategy is compared against:
1. Buy-and-hold EURUSD
2. Buy-and-hold GBPUSD
3. Random entry timing with same frequency

## Data Requirements

- EURUSD daily bars from Dukascopy (M1 resampled to D): 2019-01-01 to 2024-12-31
- GBPUSD daily bars from Dukascopy (M1 resampled to D): 2019-01-01 to 2024-12-31
- Aligned timestamp index (intersection of both date sets)
- Total common bars: TBD on execution
