# app/backtester.py
"""Event-driven backtester for Flux.

Includes fees, spread, and slippage for realistic simulation.
"""
import numpy as np
from app.market_data import fetch_market_data
from app.trade_logger import log_trade

# Realistic execution costs
DEFAULT_FEE_PER_TRADE = 0.0001  # 1 pip spread for forex
DEFAULT_SLIPPAGE = 0.00005       # half-pip slippage


def backtest_symbol(symbol, model, fee_per_trade=DEFAULT_FEE_PER_TRADE,
                    min_confidence=0.0, spread_pips=1.0):
    """
    Run a next-bar backtest on historical data for `symbol`.

    Args:
        symbol: Trading pair
        model: Model with predict(df, news) -> dict interface
        fee_per_trade: Cost per trade (default: 1 pip spread)
        min_confidence: Minimum confidence threshold (0-1 scale)
        spread_pips: Spread in pips

    Returns:
        numpy array of trade profits/losses
    """
    try:
        df = fetch_market_data(symbol)
    except Exception as e:
        print(f"⚠️ Backtest data fetch failed for {symbol}: {e}")
        return np.array([])

    # P9: Validate data before use
    if df is None or df.empty:
        print(f"⚠️ Backtest: no data for {symbol}")
        return np.array([])

    required_cols = {"open", "high", "low", "close", "volume"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        print(f"⚠️ Backtest: missing columns {missing} for {symbol}")
        return np.array([])

    opens = df["open"].values
    closes = df["close"].values
    profits = []

    # Use only the last N bars where we have enough history
    lookback = getattr(model, 'lookback', 20)

    for t in range(lookback, len(df) - 2):
        window = df.iloc[:t + 1]
        out = model.predict(window, news=0.0)
        sig = out["signal"]
        conf = out["confidence"] / 100.0

        if sig == "HOLD" or conf < min_confidence:
            continue

        entry = opens[t + 1]
        exit_ = opens[t + 2]
        direction = 1 if sig == "BUY" else -1

        # Apply spread and slippage
        spread_cost = spread_pips * (0.01 if symbol.endswith("JPY") else 0.0001)
        slippage = DEFAULT_SLIPPAGE

        # Total cost = spread + slippage
        total_cost = spread_cost + slippage + fee_per_trade

        raw_pl = direction * (exit_ - entry)
        profit = raw_pl - total_cost
        is_win = profit > 0

        log_trade(
            symbol=symbol,
            signal=sig,
            volume=1.0,
            entry_price=entry,
            exit_price=exit_,
            profit=profit,
            win=is_win,
        )

        profits.append(profit)

    return np.array(profits)
