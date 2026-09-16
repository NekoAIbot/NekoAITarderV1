#!/usr/bin/env python3
"""Walk-forward validation for Flux research.

Tests strategies across multiple time periods to check stability.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


def load_data(symbol: str = "EURUSD", timeframe: str = "1h") -> pd.DataFrame:
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    if timeframe == "1h":
        df = df.resample("1h").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    return df


def run_strategy(df: pd.DataFrame, strategy: str, execution_model: ExecutionModel) -> dict:
    """Run a strategy and return results."""
    df = df.copy()
    
    if strategy == "momentum_1h":
        # Previous bar direction, enter at open, exit at next open
        signals = np.where(df["close"].shift(1) > df["close"].shift(2), 1, -1)
    elif strategy == "mean_reversion":
        # If price deviates from SMA, trade toward mean
        df["sma"] = df["close"].rolling(20).mean()
        df["deviation"] = (df["close"] - df["sma"]) / df["sma"]
        signals = np.where(df["deviation"] > 0.001, -1,
                           np.where(df["deviation"] < -0.001, 1, 0))
    elif strategy == "session_momentum":
        # Only trade during London/NY overlap
        london_ny = (df.index.hour >= 8) & (df.index.hour < 16)
        signals = np.where(london_ny,
                           np.where(df["close"].shift(1) > df["close"].shift(2), 1, -1),
                           0)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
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
            exit_price = execution_model.get_fill_price(exit_mid, exit_side, is_entry=False)
            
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
            entry_price = execution_model.get_fill_price(open_price, side, is_entry=True)
            position = side
    
    # Calculate metrics
    if not trades:
        return {"total_return": 0, "sharpe": 0, "win_rate": 0, "n_trades": 0}
    
    pnls = np.array(trades)
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    avg_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)
    sharpe = avg_pnl / std_pnl * np.sqrt(24 * 252) if std_pnl > 0 else 0
    
    # Max drawdown
    cumulative = np.cumsum(pnls)
    peak = np.maximum.accumulate(cumulative)
    drawdown = peak - cumulative
    max_dd = np.max(drawdown) if len(drawdown) > 0 else 0
    
    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "n_trades": len(trades),
        "max_drawdown": max_dd,
        "avg_pnl": avg_pnl,
    }


def walk_forward(df: pd.DataFrame, strategy: str, execution_model: ExecutionModel, 
                 n_periods: int = 6) -> list:
    """Run walk-forward validation.
    
    Split data into n_periods and test each period.
    """
    period_size = len(df) // n_periods
    results = []
    
    for i in range(n_periods):
        start_idx = i * period_size
        end_idx = (i + 1) * period_size if i < n_periods - 1 else len(df)
        
        period_df = df.iloc[start_idx:end_idx]
        result = run_strategy(period_df, strategy, execution_model)
        result["period"] = i + 1
        result["start_date"] = str(period_df.index[0])
        result["end_date"] = str(period_df.index[-1])
        results.append(result)
    
    return results


def cost_sensitivity(df: pd.DataFrame, strategy: str, 
                     spreads: list, slippages: list) -> list:
    """Test strategy under different cost assumptions."""
    results = []
    
    for spread in spreads:
        for slippage in slippages:
            exec_model = ExecutionModel(spread=spread, slippage=slippage, commission_pct=0.0)
            result = run_strategy(df, strategy, exec_model)
            result["spread"] = spread
            result["slippage"] = slippage
            result["round_trip_cost"] = exec_model.round_trip_cost
            results.append(result)
    
    return results


def main():
    print("=" * 70)
    print("WALK-FORWARD VALIDATION")
    print("=" * 70)
    
    df = load_data("EURUSD", "1h")
    df = df[df.index >= "2019-01-01"]
    df = df[df.index <= "2024-12-31"]
    
    print(f"\nDataset: {len(df)} 1H bars")
    print(f"Period: {df.index[0]} to {df.index[-1]}")
    
    strategies = ["momentum_1h", "mean_reversion", "session_momentum"]
    
    all_results = {}
    for strategy in strategies:
        print(f"\n{'='*70}")
        print(f"Strategy: {strategy}")
        print(f"{'='*70}")
        
        # Walk-forward
        wf_results = walk_forward(df, strategy, DEFAULT_FX_EXECUTION, n_periods=6)
        
        print(f"\nWalk-forward results:")
        for r in wf_results:
            print(f"  Period {r['period']}: {r['start_date'][:10]} to {r['end_date'][:10]}")
            print(f"    Return: {r['total_return']:.6f}, Sharpe: {r['sharpe']:.4f}, "
                  f"Win Rate: {r['win_rate']:.4f}, Trades: {r['n_trades']}")
        
        # Summary
        returns = [r["total_return"] for r in wf_results]
        sharpes = [r["sharpe"] for r in wf_results]
        
        print(f"\nSummary:")
        print(f"  Avg Return: {np.mean(returns):.6f}")
        print(f"  Avg Sharpe: {np.mean(sharpes):.4f}")
        print(f"  Min Sharpe: {np.min(sharpes):.4f}")
        print(f"  Max Sharpe: {np.max(sharpes):.4f}")
        print(f"  Positive periods: {sum(1 for s in sharpes if s > 0)}/{len(sharpes)}")
        
        all_results[strategy] = {
            "walk_forward": wf_results,
            "summary": {
                "avg_return": float(np.mean(returns)),
                "avg_sharpe": float(np.mean(sharpes)),
                "min_sharpe": float(np.min(sharpes)),
                "max_sharpe": float(np.max(sharpes)),
                "positive_periods": sum(1 for s in sharpes if s > 0),
                "total_periods": len(sharpes),
            }
        }
    
    # Cost sensitivity for best strategy
    print(f"\n{'='*70}")
    print("COST SENSITIVITY")
    print(f"{'='*70}")
    
    spreads = [0.0001, 0.0002]
    slippages = [0.0001]
    
    for strategy in strategies:
        print(f"\n{strategy}:")
        cs_results = cost_sensitivity(df, strategy, spreads, slippages)
        
        for r in cs_results:
            print(f"  spread={r['spread']:.4f}, slippage={r['slippage']:.4f}, "
                  f"cost={r['round_trip_cost']:.4f}: return={r['total_return']:.6f}, "
                  f"sharpe={r['sharpe']:.4f}")
    
    # Save results
    output_file = Path("models/walk_forward_results.json")
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
