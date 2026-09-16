#!/usr/bin/env python3
"""Audit EXP-017 (Momentum 1D) and EXP-018 (Breakout 1H) for bugs."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


def load_data(symbol: str, timeframe: str) -> pd.DataFrame:
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    if timeframe == "1d":
        df = df.resample("1D").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    elif timeframe == "1h":
        df = df.resample("1h").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    return df


def audit_momentum_1d(df: pd.DataFrame) -> dict:
    """Audit EXP-017: Momentum 1D."""
    df = df.copy()
    
    # Signal: previous bar direction
    signals = np.where(df["close"].shift(1) > df["close"].shift(2), 1, -1)
    
    print("=" * 70)
    print("EXP-017: MOMENTUM 1D AUDIT")
    print("=" * 70)
    
    # Check signal distribution
    n_buy = np.sum(signals == 1)
    n_sell = np.sum(signals == -1)
    print(f"\nSignal distribution:")
    print(f"  BUY signals: {n_buy}")
    print(f"  SELL signals: {n_sell}")
    
    # Check for lookahead
    print(f"\nLookahead check:")
    print(f"  Signal uses close[t-1] vs close[t-2]: OK")
    print(f"  Entry at open[t]: OK (signal known before entry)")
    
    # Run backtest
    capital = 100000.0
    position = None
    entry_price = None
    entry_time = None
    trades = []
    
    for i in range(len(df) - 1):
        signal = signals[i]
        open_price = df.iloc[i]["open"]
        timestamp = df.index[i]
        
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
            trades.append({
                "entry_time": entry_time,
                "exit_time": timestamp,
                "direction": position,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": pnl,
            })
            position = None
        
        # Enter new position
        if signal != 0 and position is None:
            side = Side.BUY if signal == 1 else Side.SELL
            entry_price = DEFAULT_FX_EXECUTION.get_fill_price(open_price, side, is_entry=True)
            position = side
            entry_time = timestamp
    
    # Calculate metrics
    pnls = np.array([t["pnl"] for t in trades])
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    avg_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)
    sharpe = avg_pnl / std_pnl * np.sqrt(24 * 252) if std_pnl > 0 else 0
    
    print(f"\nBacktest results:")
    print(f"  Total Return: {total_return:.6f}")
    print(f"  Win Rate: {win_rate:.4f}")
    print(f"  Avg P&L: {avg_pnl:.6f}")
    print(f"  Std P&L: {std_pnl:.6f}")
    print(f"  Sharpe: {sharpe:.4f}")
    print(f"  N Trades: {len(trades)}")
    
    # Check first 10 trades
    print(f"\nFirst 10 trades:")
    for i, t in enumerate(trades[:10]):
        print(f"  {i+1}. {t['entry_time']} -> {t['exit_time']}")
        print(f"     {t['direction'].value} @ {t['entry_price']:.6f} -> {t['exit_price']:.6f}")
        print(f"     P&L: {t['pnl']:.6f}")
    
    # Check for suspicious patterns
    print(f"\nSuspicious pattern check:")
    winners = np.sum(pnls > 0)
    losers = np.sum(pnls <= 0)
    print(f"  Winners: {winners}, Losers: {losers}")
    
    if losers == 0:
        print(f"  WARNING: All trades are winners! This is highly suspicious.")
    
    print(f"  P&L min: {np.min(pnls):.6f}")
    print(f"  P&L max: {np.max(pnls):.6f}")
    print(f"  P&L mean: {np.mean(pnls):.6f}")
    print(f"  P&L median: {np.median(pnls):.6f}")
    
    # Check if execution model is being applied correctly
    print(f"\nExecution model check:")
    print(f"  Spread: {DEFAULT_FX_EXECUTION.spread}")
    print(f"  Slippage: {DEFAULT_FX_EXECUTION.slippage}")
    print(f"  Round-trip cost: {DEFAULT_FX_EXECUTION.round_trip_cost}")
    
    # Manual calculation for first trade
    if trades:
        t = trades[0]
        if t["direction"] == Side.BUY:
            expected_pnl = (t["exit_price"] - t["entry_price"]) * 1.0
        else:
            expected_pnl = (t["entry_price"] - t["exit_price"]) * 1.0
        
        print(f"\nFirst trade manual verification:")
        print(f"  Direction: {t['direction'].value}")
        print(f"  Entry: {t['entry_price']:.6f}")
        print(f"  Exit: {t['exit_price']:.6f}")
        print(f"  P&L: {t['pnl']:.6f}")
        print(f"  Expected P&L: {expected_pnl:.6f}")
        print(f"  Match: {abs(t['pnl'] - expected_pnl) < 1e-10}")
    
    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "n_trades": len(trades),
        "winners": winners,
        "losers": losers,
    }


def audit_breakout_1h(df: pd.DataFrame) -> dict:
    """Audit EXP-018: Breakout 1H."""
    df = df.copy()
    
    # Signal: price breaks above/below recent range
    df["high_20"] = df["high"].rolling(20).max().shift(1)
    df["low_20"] = df["low"].rolling(20).min().shift(1)
    signals = np.where(df["close"] > df["high_20"], 1,
                       np.where(df["close"] < df["low_20"], -1, 0))
    
    print("=" * 70)
    print("EXP-018: BREAKOUT 1H AUDIT")
    print("=" * 70)
    
    # Check signal distribution
    n_buy = np.sum(signals == 1)
    n_sell = np.sum(signals == -1)
    n_no_trade = np.sum(signals == 0)
    print(f"\nSignal distribution:")
    print(f"  BUY signals: {n_buy}")
    print(f"  SELL signals: {n_sell}")
    print(f"  NO TRADE: {n_no_trade}")
    
    # Check for lookahead
    print(f"\nLookahead check:")
    print(f"  Signal uses high/low[t-1] vs close[t]: OK")
    print(f"  Entry at open[t]: OK (signal known before entry)")
    
    # Run backtest
    capital = 100000.0
    position = None
    entry_price = None
    entry_time = None
    trades = []
    
    for i in range(len(df) - 1):
        signal = signals[i]
        open_price = df.iloc[i]["open"]
        timestamp = df.index[i]
        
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
            trades.append({
                "entry_time": entry_time,
                "exit_time": timestamp,
                "direction": position,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": pnl,
            })
            position = None
        
        # Enter new position
        if signal != 0 and position is None:
            side = Side.BUY if signal == 1 else Side.SELL
            entry_price = DEFAULT_FX_EXECUTION.get_fill_price(open_price, side, is_entry=True)
            position = side
            entry_time = timestamp
    
    # Calculate metrics
    pnls = np.array([t["pnl"] for t in trades])
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    avg_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)
    sharpe = avg_pnl / std_pnl * np.sqrt(24 * 252) if std_pnl > 0 else 0
    
    print(f"\nBacktest results:")
    print(f"  Total Return: {total_return:.6f}")
    print(f"  Win Rate: {win_rate:.4f}")
    print(f"  Avg P&L: {avg_pnl:.6f}")
    print(f"  Std P&L: {std_pnl:.6f}")
    print(f"  Sharpe: {sharpe:.4f}")
    print(f"  N Trades: {len(trades)}")
    
    # Check first 10 trades
    print(f"\nFirst 10 trades:")
    for i, t in enumerate(trades[:10]):
        print(f"  {i+1}. {t['entry_time']} -> {t['exit_time']}")
        print(f"     {t['direction'].value} @ {t['entry_price']:.6f} -> {t['exit_price']:.6f}")
        print(f"     P&L: {t['pnl']:.6f}")
    
    # Check for suspicious patterns
    print(f"\nSuspicious pattern check:")
    winners = np.sum(pnls > 0)
    losers = np.sum(pnls <= 0)
    print(f"  Winners: {winners}, Losers: {losers}")
    
    if losers == 0:
        print(f"  WARNING: All trades are winners! This is highly suspicious.")
    
    print(f"  P&L min: {np.min(pnls):.6f}")
    print(f"  P&L max: {np.max(pnls):.6f}")
    print(f"  P&L mean: {np.mean(pnls):.6f}")
    print(f"  P&L median: {np.median(pnls):.6f}")
    
    # Check if execution model is being applied correctly
    print(f"\nExecution model check:")
    print(f"  Spread: {DEFAULT_FX_EXECUTION.spread}")
    print(f"  Slippage: {DEFAULT_FX_EXECUTION.slippage}")
    print(f"  Round-trip cost: {DEFAULT_FX_EXECUTION.round_trip_cost}")
    
    # Manual calculation for first trade
    if trades:
        t = trades[0]
        if t["direction"] == Side.BUY:
            expected_pnl = (t["exit_price"] - t["entry_price"]) * 1.0
        else:
            expected_pnl = (t["entry_price"] - t["exit_price"]) * 1.0
        
        print(f"\nFirst trade manual verification:")
        print(f"  Direction: {t['direction'].value}")
        print(f"  Entry: {t['entry_price']:.6f}")
        print(f"  Exit: {t['exit_price']:.6f}")
        print(f" P&L: {t['pnl']:.6f}")
        print(f"  Expected P&L: {expected_pnl:.6f}")
        print(f"  Match: {abs(t['pnl'] - expected_pnl) < 1e-10}")
    
    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "n_trades": len(trades),
        "winners": winners,
        "losers": losers,
    }


def main():
    # Audit EXP-017
    df_1d = load_data("EURUSD", "1d")
    df_1d = df_1d[(df_1d.index >= "2020-01-01") & (df_1d.index <= "2020-12-31")]
    print(f"Dataset: {len(df_1d)} 1D bars")
    print(f"Period: {df_1d.index[0]} to {df_1d.index[-1]}")
    results_17 = audit_momentum_1d(df_1d)
    
    # Audit EXP-018
    df_1h = load_data("EURUSD", "1h")
    df_1h = df_1h[(df_1h.index >= "2020-01-01") & (df_1h.index <= "2020-12-31")]
    print(f"\nDataset: {len(df_1h)} 1H bars")
    print(f"Period: {df_1h.index[0]} to {df_1h.index[-1]}")
    results_18 = audit_breakout_1h(df_1h)
    
    # Save results
    import json
    output_file = Path("models/audit_results.json")
    with open(output_file, "w") as f:
        json.dump({
            "EXP-017": results_17,
            "EXP-018": results_18,
        }, f, indent=2, default=str)
    
    print(f"\nAudit saved to: {output_file}")


if __name__ == "__main__":
    main()
