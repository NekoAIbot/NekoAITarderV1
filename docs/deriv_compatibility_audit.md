# Deriv DEMO Compatibility Audit

## Broker: Deriv
## Date: 2026-09-20
## Status: DEMO ONLY — No live account connected

---

## 1. Authentication & Authorization

| Capability | Status | Notes |
|------------|--------|-------|
| PAT (Personal Access Token) | Available | Create at developers.deriv.com |
| OAuth 2.0 | Available | client_id + client_secret + redirect_uri |
| WebSocket Connection | Available | wss://frontend.binaryws.com/websockets/v3 |
| Demo Account | Available | Automatic with demo account ID |
| Account Switching | Available | Via API |

**Python Library**: `python-deriv-api` (pip install python_deriv_api)
- Requires Python 3.9.6+
- MIT License
- Official Deriv library

---

## 2. Available Instruments

### Forex (CFDs)
| Symbol | Contract Size | Min Size | Min Spread | Leverage | Margin |
|--------|--------------|----------|------------|----------|--------|
| EURUSD | 100,000 EUR | 0.01 | 0.44 pips | 1:1000 | 0.10% |
| GBPUSD | 100,000 GBP | 0.01 | 1.4 pips | 1:1000 | 0.10% |
| AUDUSD | 100,000 AUD | 0.01 | 0.16 pips | 1:1000 | 0.10% |
| USDCHF | 100,000 USD | 0.01 | ~0.5 pips | 1:1000 | 0.10% |

### Commodities (Metals)
| Symbol | Contract Size | Min Size | Min Spread | Leverage | Margin |
|--------|--------------|----------|------------|----------|--------|
| XAUUSD | 100 XAU (oz) | 0.01 | 0.16 (16 cents) | 1:800 | 0.13% |
| XAGUSD | 5,000 XAG (oz) | 0.01 | 0.037 | 1:800 | 0.13% |

**All 5 Flux symbols are available on Deriv.**

---

## 3. Contract Specifications

### Forex CFDs
- **Contract Size**: 100,000 units of base currency
- **Minimum Trade Size**: 0.01 lots = 1,000 units
- **Pip Value**: $10 per 1.0 lot (0.01 lots = $0.10/pip)
- **Spread**: 0.44-1.4 pips (variable, market-dependent)
- **Commission**: None
- **Swap**: Applied for overnight positions

### Gold CFDs
- **Contract Size**: 100 troy ounces
- **Minimum Trade Size**: 0.01 lots = 1 ounce
- **Point Value**: $1 per 1.0 lot (0.01 lots = $0.01/point)
- **Spread**: ~16 cents (variable)
- **Commission**: None
- **Swap**: Applied for overnight positions

---

## 4. Trading Constraints

### Minimum Deposit
- **$5 USD** (or equivalent in account currency)
- This is a HARD broker requirement
- $1 accounts are NOT possible

### Leverage & Margin
- **Max Leverage**: 1:1000 (Forex), 1:800 (Gold)
- **Margin Required**: 0.10% (Forex), 0.13% (Gold)
- **Margin for 0.01 lot EURUSD**: ~$1.00 (with 1:1000 leverage)
- **Margin for 0.01 lot XAUUSD**: ~$3.40 (with 1:800 leverage, at $2,600/oz)

### Position Limits
- **Vol Limit**: Maximum aggregate open volume per instrument
- **EURUSD**: 40 lots
- **XAUUSD**: 30 lots

---

## 5. Order Types & Execution

| Feature | Available | Notes |
|---------|-----------|-------|
| Market Orders | Yes | Immediate execution |
| Stop Loss | Yes | Attached to position |
| Take Profit | Yes | Attached to position |
| Trailing Stop | Yes | Via contract_update |
| Partial Close | Yes | Via sell contract_update |
| Order Cancellation | Yes | Via cancel |

---

## 6. Market Data

| Feature | Available | Notes |
|---------|-----------|-------|
| Tick Data | Yes | Real-time via WebSocket |
| Candles | Yes | Multiple timeframes |
| Bid/Ask | Yes | Real-time quotes |
| Spread | Yes | Variable, market-dependent |
| Trading Hours | Yes | Sun 22:10 - Fri 20:45 GMT (Gold) |

---

## 7. Account Management

| Feature | Available | Notes |
|---------|-----------|-------|
| Balance | Yes | Real-time |
| Equity | Yes | Balance + floating P&L |
| Margin | Yes | Used margin |
| Open Positions | Yes | Real-time |
| Transaction History | Yes | Complete log |
| Account Status | Yes | Including trading permissions |

---

## 8. Critical Findings for Flux

### ✅ Compatible
1. All 5 symbols available (EURUSD, GBPUSD, AUDUSD, USDCHF, XAUUSD)
2. Python API library available
3. Demo account available for testing
4. Stop loss and take profit supported
5. Real-time market data available
6. Order management (place, cancel, update) supported

### ⚠️ Constraints
1. **Minimum deposit: $5** — $1 accounts NOT possible
2. **Minimum trade size: 0.01 lots** — limits small-account flexibility
3. **Variable spreads** — research assumed fixed spreads
4. **Swap charges** — overnight positions incur costs not in research
5. **Margin requirements** — must be accounted for in position sizing

### ❌ Not Available
1. **$1 accounts** — Below minimum deposit
2. **Fractional lot sizes below 0.01** — Cannot trade smaller than 0.01 lots
3. **Guaranteed stops** — Slippage can exceed stop distance in volatile markets

---

## 9. Research vs Deriv Specification Differences

| Parameter | Research Assumption | Deriv Actual | Impact |
|-----------|---------------------|--------------|--------|
| Spread (EURUSD) | 0.0002 (2 pips) | 0.44-1.4 pips | Research overestimates cost |
| Spread (XAUUSD) | $0.50 | $0.16 | Research overestimates cost |
| Slippage | 0.0001 / $0.25 | Variable | Unknown, must measure |
| Commission | None | None | Match |
| Min Trade Size | Not considered | 0.01 lots | Critical for small accounts |
| Leverage | Not considered | 1:1000 | Enables small accounts |
| Swap | Not considered | Applied | Overnight cost not in research |
| Min Deposit | Not considered | $5 | $1 not possible |

---

## 10. Next Steps

1. Install `python-deriv-api` in Debian container
2. Create Deriv DEMO account (free, no deposit required)
3. Connect to WebSocket and verify market data
4. Measure actual spreads on demo account
5. Build account simulator with real Deriv constraints
6. Test small-account feasibility ($5, $10, $20, ₦2,000, etc.)
