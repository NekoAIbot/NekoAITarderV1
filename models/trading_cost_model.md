# Trading Cost Model

## Purpose
Define realistic trading economics for each market to establish the minimum
economic hurdle every future strategy must clear.

## Cost Components

### 1. EURUSD
- Spread: 0.5-0.7 pips (0.00005-0.00007)
- Slippage: 0.1-0.3 pips (0.00001-0.00003)
- Commission: $0-5 per lot (varies by broker)
- Swap/overnight: ~0.01-0.05% per day (varies by direction)
- Round-trip cost: ~0.6-1.0 pips + commission

### 2. GBPUSD
- Spread: 0.6-0.8 pips (0.00006-0.00008)
- Slippage: 0.1-0.3 pips
- Commission: $0-5 per lot
- Swap/overnight: ~0.01-0.05% per day
- Round-trip cost: ~0.7-1.1 pips + commission

### 3. EURGBP (cross-rate)
- Spread: 0.8-1.2 pips (synthetic from EURUSD + GBPUSD)
- Slippage: 0.2-0.5 pips
- Commission: $0-10 per lot (two legs)
- Swap/overnight: ~0.02-0.10% per day (two legs)
- Round-trip cost: ~1.0-1.7 pips + commission (two legs)

### 4. XAUUSD (Gold)
- Spread: 0.3-0.5 pips (0.3-0.5 USD per ounce)
- Slippage: 0.1-0.3 pips
- Commission: $0-5 per lot (100 oz)
- Swap/overnight: ~0.02-0.08% per day
- Round-trip cost: ~0.4-0.8 pips + commission

### 5. USDJPY
- Spread: 0.5-0.7 pips (0.005-0.007 in price)
- Slippage: 0.1-0.3 pips
- Commission: $0-5 per lot
- Swap/overnight: ~0.01-0.05% per day
- Round-trip cost: ~0.6-1.0 pips + commission

### 6. USDCHF
- Spread: 0.6-0.9 pips
- Slippage: 0.1-0.3 pips
- Commission: $0-5 per lot
- Swap/overnight: ~0.01-0.05% per day
- Round-trip cost: ~0.7-1.2 pips + commission

### 7. AUDUSD
- Spread: 0.6-0.9 pips
- Slippage: 0.1-0.3 pips
- Commission: $0-5 per lot
- Swap/overnight: ~0.01-0.05% per day
- Round-trip cost: ~0.7-1.2 pips + commission

## Break-Even Analysis

For a strategy to be viable, the gross edge per trade must exceed:

```
Gross Edge > Spread + Slippage + Commission + Financing
```

### Minimum Economic Hurdle (per trade, per lot)

| Market | Spread (pips) | Slippage (pips) | Commission ($) | Total Cost ($) | Min Gross Edge ($) |
|--------|---------------|-----------------|----------------|----------------|-------------------|
| EURUSD | 0.6 | 0.2 | 0 | $8 | $8 |
| GBPUSD | 0.7 | 0.2 | 0 | $9 | $9 |
| EURGBP | 1.0 | 0.3 | 0 | $13 | $13 |
| XAUUSD | 0.4 | 0.2 | 0 | $60 | $60 |
| USDJPY | 0.6 | 0.2 | 0 | $8 | $8 |
| USDCHF | 0.7 | 0.2 | 0 | $9 | $9 |
| AUDUSD | 0.7 | 0.2 | 0 | $9 | $9 |

Note: For pairs trading (e.g., EURUSD + GBPUSD), costs are DOUBLED (two legs).

### With Commission ($5/lot)

| Market | Total Cost ($) | Min Gross Edge ($) |
|--------|----------------|-------------------|
| EURUSD | $13 | $13 |
| GBPUSD | $14 | $14 |
| EURGBP (2 legs) | $23 | $23 |
| XAUUSD | $65 | $65 |
| USDJPY | $13 | $13 |

## Key Insight from EXP-063

EXP-063 produced ~$314 per trade (equal notional, 100k each leg).
With $5/lot commission: $100 round-trip → net $214 per trade.
BUT: The original backtest showed commission sensitivity was catastrophic
because the PnL calculation was incorrect. With correct sizing, the edge
survives $5/lot commission but the margin is thin.

## Economic Viability Threshold

A strategy is ECONOMICALLY VIABLE if:
1. Net expectancy > $0 per trade after ALL costs
2. Net expectancy > $50 per trade (to justify operational overhead)
3. Edge survives 2x cost increase
4. At least 30 trades per year (for statistical reliability)

## Cost Model Usage

Every future experiment MUST:
1. State the cost assumption
2. Calculate gross edge per trade
3. Calculate net edge per trade
4. Reject if net edge < $50 per trade
5. Reject if edge disappears under 2x costs

This prevents another EXP-063 situation where a statistically real edge
turns out to be economically unviable.
