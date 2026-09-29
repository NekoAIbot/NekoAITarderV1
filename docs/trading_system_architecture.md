# Flux Trading System Architecture

## Model vs Trading System — Clear Separation

### MODEL (Flux RF Barrier v1.0)
- **Purpose**: Predicts probability that +0.5R barrier is reached before -1R barrier
- **Input**: Price-only features (ret1, ret5)
- **Output**: Probability score (0-1)
- **Does NOT**: Place orders, manage risk, or determine position size
- **Artifact**: `models/flux_rf_barrier_v1.0.joblib`

### TRADE INTELLIGENCE
- **Purpose**: Determines whether a model prediction represents an actionable opportunity
- **Responsibilities**:
  - Market state assessment (trend filter, volatility regime)
  - Cost analysis (spread, slippage, fees)
  - Expected value calculation
  - Existing position check
  - Portfolio constraint validation
  - Signal qualification/rejection with reason
- **Output**: Qualified signal with entry, SL, TP, position size, risk assessment

### RISK ENGINE
- **Purpose**: Final authority over trade permission and position sizing
- **Responsibilities**:
  - Position size calculation from account equity
  - Maximum risk per trade (percentage and absolute)
  - Maximum exposure and simultaneous positions
  - Daily/weekly loss limits
  - Margin requirement verification
  - Account constraint enforcement
  - Emergency stop / kill switch
- **Authority**: Can override Trade Intelligence. If risk check fails, trade is rejected.

### EXECUTION
- **Purpose**: Translates approved decisions into broker orders
- **Responsibilities**:
  - Order placement via Deriv API
  - Order status monitoring
  - Fill confirmation
  - Rejection handling
  - Timeout management
  - Reconciliation (order state, position state, balance)
- **Fail-closed**: If broker state is unknown, DO NOT TRADE

### BROKER (Deriv)
- **Purpose**: Authoritative source for account state and order execution
- **Responsibilities**:
  - Account balance and equity
  - Position state
  - Order execution and fills
  - Transaction history
  - Broker-side P&L
  - Instrument specifications
  - Margin requirements
- **Authority**: Broker state is ground truth. Flux must reconcile with broker before trading.

## Data Flow

```
MARKET DATA → FEATURES → MODEL → PROBABILITY
                                    ↓
                            TRADE INTELLIGENCE
                            (market state, costs, EV)
                                    ↓
                              RISK ENGINE
                    (position size, exposure, limits)
                                    ↓
                              EXECUTION
                        (order placement, monitoring)
                                    ↓
                                BROKER
                    (account, positions, fills, P&L)
                                    ↓
                            RECONCILIATION
                    (verify state, update records)
```

## Key Principles

1. **Model NEVER places orders** — only produces probability scores
2. **Risk Engine has final authority** — can reject any signal
3. **Broker is ground truth** — all state reconciled with Deriv
4. **Fail-closed** — unknown state = no trade
5. **No fixed dollar sizing** — position size derived from account equity
6. **Small accounts rejected** — if below minimum viable size, trade is rejected with reason
