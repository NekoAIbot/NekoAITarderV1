#!/usr/bin/env python3
"""Multi-formulation research for Flux.

Tests different problem formulations:
- Multi-horizon return prediction
- Regime classification
- Mean reversion
- Session effects
- Volatility prediction
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


def load_data(symbol: str, timeframe: str = "1h") -> pd.DataFrame:
    """Load and prepare data."""
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    
    if timeframe == "1h":
        df = df.resample("1h").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }).dropna()
    
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create comprehensive feature set."""
    df = df.copy()
    
    # Returns at multiple horizons
    for h in [1, 2, 3, 5, 10, 20]:
        df[f"ret_{h}"] = df["close"].pct_change(h)
    
    # Volatility
    for w in [5, 10, 20, 50]:
        df[f"vol_{w}"] = df["ret_1"].rolling(w).std()
    
    # Momentum
    for w in [5, 10, 20, 50]:
        df[f"mom_{w}"] = df["close"] / df["close"].shift(w) - 1
    
    # RSI
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["rsi_14"] = 100 - (100 / (1 + rs))
    
    # ATR
    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    
    # Price position
    df["close_position"] = (df["close"] - df["low"]) / (df["high"] - df["low"])
    
    # Session (hour of day)
    df["hour"] = df.index.hour
    
    # Day of week
    df["dayofweek"] = df.index.dayofweek
    
    # Gap
    df["gap"] = df["open"] / df["close"].shift(1) - 1
    
    return df


def test_mean_reversion(df: pd.DataFrame, lookback: int = 20, threshold: float = 1.0) -> dict:
    """Test mean reversion strategy.
    
    If price deviates too far from moving average, trade toward the mean.
    """
    df = df.copy()
    df["sma"] = df["close"].rolling(lookback).mean()
    df["deviation"] = (df["close"] - df["sma"]) / df["sma"]
    
    # Signal: if deviation > threshold, expect reversion
    # Short if price is above SMA, Long if below
    signals = np.where(df["deviation"] > threshold * df["vol_20"], -1,
                       np.where(df["deviation"] < -threshold * df["vol_20"], 1, 0))
    
    # Run backtest
    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    
    for i in range(len(df) - 1):
        signal = signals[i]
        open_price = df.iloc[i]["open"]
        
        # Close existing position
        if position is not None:
            exit_mid = df.iloc[i + 1]["open"]
            exit_side = Side.SELL if position == Side.BUY else Side.BUY
            exit_price = DEFAULT_FX_EXECUTION.get_fill_price(exit_mid, exit_side, is_entry=False)
            
            if position == Side.BUY:
                pnl = (exit_price - entry_price) * 1.0
            else:
                pnl = (entry_price - exit_price) * 1.0
            
            capital += pnl
            trades.append(pnl)
            position = None
        
        # Enter new position
        if signal != 0 and position is None:
            side = Side.BUY if signal == 1 else Side.SELL
            entry_price = DEFAULT_FX_EXECUTION.get_fill_price(open_price, side, is_entry=True)
            position = side
    
    # Calculate metrics
    if not trades:
        return {"total_return": 0, "sharpe": 0, "win_rate": 0, "n_trades": 0}
    
    pnls = np.array(trades)
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    sharpe = np.mean(pnls) / np.std(pnls) * np.sqrt(24 * 252) if np.std(pnls) > 0 else 0
    
    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "n_trades": len(trades),
        "strategy": "mean_reversion",
    }


def test_session_strategy(df: pd.DataFrame) -> dict:
    """Test session-based strategy.
    
    Trade only during specific hours (London/NY overlap).
    """
    df = df.copy()
    
    # Only trade during 08:00-16:00 GMT (London/NY overlap)
    london_ny = (df.index.hour >= 8) & (df.index.hour < 16)
    
    # Simple momentum during these hours
    # FIXED: Use close[t-1] vs close[t-2] to avoid lookahead
    # Signal at bar t uses information available at open[t]
    signals = np.where(london_ny, 
                       np.where(df["close"].shift(1) > df["close"].shift(2), 1, -1),
                       0)
    
    # Run backtest
    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    
    for i in range(len(df) - 1):
        signal = signals[i]
        open_price = df.iloc[i]["open"]
        
        # Close existing position
        if position is not None:
            exit_mid = df.iloc[i + 1]["open"]
            exit_side = Side.SELL if position == Side.BUY else Side.BUY
            exit_price = DEFAULT_FX_EXECUTION.get_fill_price(exit_mid, exit_side, is_entry=False)
            
            if position == Side.BUY:
                pnl = (exit_price - entry_price) * 1.0
            else:
                pnl = (entry_price - exit_price) * 1.0
            
            capital += pnl
            trades.append(pnl)
            position = None
        
        # Enter new position
        if signal != 0 and position is None:
            side = Side.BUY if signal == 1 else Side.SELL
            entry_price = DEFAULT_FX_EXECUTION.get_fill_price(open_price, side, is_entry=True)
            position = side
    
    # Calculate metrics
    if not trades:
        return {"total_return": 0, "sharpe": 0, "win_rate": 0, "n_trades": 0}
    
    pnls = np.array(trades)
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    sharpe = np.mean(pnls) / np.std(pnls) * np.sqrt(24 * 252) if np.std(pnls) > 0 else 0
    
    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "n_trades": len(trades),
        "strategy": "session_momentum",
    }


def test_volatility_regime(df: pd.DataFrame) -> dict:
    """Test volatility regime strategy.
    
    Trade only when volatility is in a specific range.
    """
    df = df.copy()
    
    # Calculate volatility
    df["vol"] = df["ret_1"].rolling(20).std()
    df["vol_ma"] = df["vol"].rolling(50).mean()
    
    # Trade when volatility is near its mean (not too high, not too low)
    vol_ratio = df["vol"] / df["vol_ma"]
    
    # Only trade when vol_ratio is between 0.8 and 1.2
    tradeable = (vol_ratio > 0.8) & (vol_ratio < 1.2)
    
    # Simple momentum - FIXED: use close[t-1] vs close[t-2] to avoid lookahead
    signals = np.where(tradeable,
                       np.where(df["close"].shift(1) > df["close"].shift(2), 1, -1),
                       0)
    
    # Run backtest
    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    
    for i in range(len(df) - 1):
        signal = signals[i]
        open_price = df.iloc[i]["open"]
        
        # Close existing position
        if position is not None:
            exit_mid = df.iloc[i + 1]["open"]
            exit_side = Side.SELL if position == Side.BUY else Side.BUY
            exit_price = DEFAULT_FX_EXECUTION.get_fill_price(exit_mid, exit_side, is_entry=False)
            
            if position == Side.BUY:
                pnl = (exit_price - entry_price) * 1.0
            else:
                pnl = (entry_price - exit_price) * 1.0
            
            capital += pnl
            trades.append(pnl)
            position = None
        
        # Enter new position
        if signal != 0 and position is None:
            side = Side.BUY if signal == 1 else Side.SELL
            entry_price = DEFAULT_FX_EXECUTION.get_fill_price(open_price, side, is_entry=True)
            position = side
    
    # Calculate metrics
    if not trades:
        return {"total_return": 0, "sharpe": 0, "win_rate": 0, "n_trades": 0}
    
    pnls = np.array(trades)
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    sharpe = np.mean(pnls) / np.std(pnls) * np.sqrt(24 * 252) if np.std(pnls) > 0 else 0
    
    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "n_trades": len(trades),
        "strategy": "volatility_regime",
    }


def test_multi_horizon(df: pd.DataFrame, horizon: int = 5) -> dict:
    """Test multi-horizon momentum.
    
    If price has been trending, expect continuation over horizon.
    """
    df = df.copy()
    
    # Calculate momentum over horizon
    df["momentum"] = df["close"] / df["close"].shift(horizon) - 1
    
    # Signal: if momentum > 0, buy; if < 0, sell
    signals = np.where(df["momentum"] > 0, 1, -1)
    
    # Run backtest
    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    
    for i in range(len(df) - horizon):
        signal = signals[i]
        open_price = df.iloc[i]["open"]
        
        # Close existing position
        if position is not None:
            exit_mid = df.iloc[i + 1]["open"]
            exit_side = Side.SELL if position == Side.BUY else Side.BUY
            exit_price = DEFAULT_FX_EXECUTION.get_fill_price(exit_mid, exit_side, is_entry=False)
            
            if position == Side.BUY:
                pnl = (exit_price - entry_price) * 1.0
            else:
                pnl = (entry_price - exit_price) * 1.0
            
            capital += pnl
            trades.append(pnl)
            position = None
        
        # Enter new position
        if signal != 0 and position is None:
            side = Side.BUY if signal == 1 else Side.SELL
            entry_price = DEFAULT_FX_EXECUTION.get_fill_price(open_price, side, is_entry=True)
            position = side
    
    # Calculate metrics
    if not trades:
        return {"total_return": 0, "sharpe": 0, "win_rate": 0, "n_trades": 0}
    
    pnls = np.array(trades)
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    sharpe = np.mean(pnls) / np.std(pnls) * np.sqrt(24 * 252) if np.std(pnls) > 0 else 0
    
    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "n_trades": len(trades),
        "strategy": f"multi_horizon_{horizon}",
    }


def main():
    print("=" * 70)
    print("MULTI-FORMULATION RESEARCH")
    print("=" * 70)
    
    symbol = "EURUSD"
    df = load_data(symbol, "1h")
    df = create_features(df)
    
    # Filter to OOS period
    df = df[df.index >= "2020-01-01"]
    df = df[df.index <= "2024-12-31"]
    
    print(f"\nDataset: {len(df)} 1H bars")
    print(f"Period: {df.index[0]} to {df.index[-1]}")
    
    # Test different strategies
    strategies = [
        ("Mean Reversion", test_mean_reversion),
        ("Session Momentum", test_session_strategy),
        ("Volatility Regime", test_volatility_regime),
        ("Multi-Horizon 5", lambda df: test_multi_horizon(df, 5)),
        ("Multi-Horizon 10", lambda df: test_multi_horizon(df, 10)),
        ("Multi-Horizon 20", lambda df: test_multi_horizon(df, 20)),
    ]
    
    results = []
    for name, func in strategies:
        print(f"\nTesting {name}...")
        try:
            result = func(df)
            results.append({
                "name": name,
                **result,
            })
            print(f"  Total Return: {result['total_return']:.4f}")
            print(f"  Sharpe: {result['sharpe']:.4f}")
            print(f"  Win Rate: {result['win_rate']:.4f}")
            print(f"  N Trades: {result['n_trades']}")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    # Save results
    output_file = Path("models/multi_formulation_results.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")
    
    # Find best result
    if results:
        best = max(results, key=lambda x: x.get("sharpe", -999))
        print(f"\nBest by Sharpe: {best['name']} (Sharpe: {best['sharpe']:.4f})")


if __name__ == "__main__":
    main()
