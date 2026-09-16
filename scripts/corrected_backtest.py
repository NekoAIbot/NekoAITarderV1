#!/usr/bin/env python3
"""Corrected EXP-011 backtest using canonical execution model."""
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


@dataclass
class Trade:
    """Single trade record."""
    entry_time: datetime
    exit_time: datetime
    direction: Side
    entry_price: float
    exit_price: float
    size: float
    gross_pnl: float
    net_pnl: float
    return_pct: float


def run_corrected_backtest(
    df,
    symbol: str = "EURUSD",
    execution_model: ExecutionModel = DEFAULT_FX_EXECUTION,
) -> list[Trade]:
    """Run EXP-011 backtest with correct execution modeling.
    
    Strategy:
    - If previous 1H bar closed up → BUY at open of next bar
    - If previous 1H bar closed down → SELL at open of next bar
    - Exit at open of bar after entry (1-bar hold)
    
    Execution:
    - Entry fill: mid + spread/2 + slippage (BUY) or mid - spread/2 - slippage (SELL)
    - Exit fill: mid - spread/2 - slippage (BUY) or mid + spread/2 + slippage (SELL)
    """
    trades = []
    
    for i in range(1, len(df) - 1):
        # Signal: previous bar direction
        prev_bar = df.iloc[i - 1]
        prev_direction = 1 if prev_bar["close"] > prev_bar["open"] else -1
        
        # Entry at open of current bar
        entry_mid = df.iloc[i]["open"]
        entry_time = df.index[i]
        
        # Exit at open of next bar
        exit_mid = df.iloc[i + 1]["open"]
        exit_time = df.index[i + 1]
        
        # Determine side
        side = Side.BUY if prev_direction > 0 else Side.SELL
        
        # Calculate fill prices using canonical execution model
        # Exit uses opposite side: BUY position closed with SELL, SELL position closed with BUY
        entry_price = execution_model.get_fill_price(entry_mid, side, is_entry=True)
        exit_side = Side.SELL if side == Side.BUY else Side.BUY
        exit_price = execution_model.get_fill_price(exit_mid, exit_side, is_entry=False)
        
        # Position sizing
        size = 1.0
        
        # Calculate P&L
        gross_pnl = execution_model.calculate_pnl(entry_price, exit_price, side, size)
        
        # Net P&L (execution model already includes spread/slippage in fill prices)
        net_pnl = gross_pnl
        
        trades.append(Trade(
            entry_time=entry_time,
            exit_time=exit_time,
            direction=side,
            entry_price=entry_price,
            exit_price=exit_price,
            size=size,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            return_pct=net_pnl / entry_price,
        ))
    
    return trades


def calculate_metrics(trades: list[Trade]) -> dict:
    """Calculate comprehensive trading metrics."""
    if not trades:
        return {}
    
    pnls = [t.net_pnl for t in trades]
    returns = [t.return_pct for t in trades]
    
    total_pnl = sum(pnls)
    avg_pnl = total_pnl / len(trades)
    
    winners = [t for t in trades if t.net_pnl > 0]
    losers = [t for t in trades if t.net_pnl <= 0]
    
    win_rate = len(winners) / len(trades)
    
    avg_win = sum(t.net_pnl for t in winners) / len(winners) if winners else 0
    avg_loss = sum(t.net_pnl for t in losers) / len(losers) if losers else 0
    
    # Profit factor
    gross_profit = sum(t.net_pnl for t in winners)
    gross_loss = abs(sum(t.net_pnl for t in losers))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    # Expectancy
    expectancy = avg_pnl
    
    # Sharpe (annualized, assuming 1H bars)
    import numpy as np
    returns_arr = np.array(returns)
    sharpe = np.mean(returns_arr) / np.std(returns_arr) * np.sqrt(24 * 252) if np.std(returns_arr) > 0 else 0
    
    # Sortino
    downside_returns = returns_arr[returns_arr < 0]
    sortino = np.mean(returns_arr) / np.std(downside_returns) * np.sqrt(24 * 252) if len(downside_returns) > 0 and np.std(downside_returns) > 0 else 0
    
    # Max drawdown
    cumulative = np.cumsum(returns_arr)
    peak = np.maximum.accumulate(cumulative)
    drawdown = peak - cumulative
    max_dd = np.max(drawdown) if len(drawdown) > 0 else 0
    
    # Consecutive losses
    max_consec_losses = 0
    consec_losses = 0
    for t in trades:
        if t.net_pnl <= 0:
            consec_losses += 1
            max_consec_losses = max(max_consec_losses, consec_losses)
        else:
            consec_losses = 0
    
    return {
        "total_trades": len(trades),
        "total_pnl": total_pnl,
        "avg_pnl": avg_pnl,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "max_consecutive_losses": max_consec_losses,
        "winners": len(winners),
        "losers": len(losers),
    }


def main():
    print("=" * 70)
    print("CORRECTED EXP-011 BACKTEST")
    print("=" * 70)
    
    # Load data
    data_file = Path("data/FX_DATA/PARQUET/EURUSD.parquet")
    df = pd.read_parquet(data_file)
    
    # Resample to 1H
    df_1h = df.resample("1h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna()
    
    # Filter to OOS period
    df_1h = df_1h[df_1h.index >= "2019-01-01"]
    df_1h = df_1h[df_1h.index <= "2024-12-31"]
    
    print(f"Dataset: {len(df_1h)} 1H bars")
    print(f"Period: {df_1h.index[0]} to {df_1h.index[-1]}")
    
    # Run corrected backtest
    trades = run_corrected_backtest(df_1h)
    
    # Calculate metrics
    metrics = calculate_metrics(trades)
    
    print("\n" + "=" * 70)
    print("CORRECTED RESULTS")
    print("=" * 70)
    print(f"Total Trades: {metrics['total_trades']}")
    print(f"Total P&L: {metrics['total_pnl']:.2f}")
    print(f"Avg P&L: {metrics['avg_pnl']:.6f}")
    print(f"Win Rate: {metrics['win_rate']:.4f}")
    print(f"Avg Win: {metrics['avg_win']:.6f}")
    print(f"Avg Loss: {metrics['avg_loss']:.6f}")
    print(f"Profit Factor: {metrics['profit_factor']:.4f}")
    print(f"Expectancy: {metrics['expectancy']:.6f}")
    print(f"Sharpe: {metrics['sharpe']:.4f}")
    print(f"Sortino: {metrics['sortino']:.4f}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.4f}")
    print(f"Max Consecutive Losses: {metrics['max_consecutive_losses']}")
    
    # Save results
    results = {
        "timestamp": datetime.utcnow().isoformat(),
        "strategy": "EXP-011-Corrected",
        "symbol": "EURUSD",
        "period": "2019-01-01 to 2024-12-31",
        "execution_model": {
            "spread": DEFAULT_FX_EXECUTION.spread,
            "slippage": DEFAULT_FX_EXECUTION.slippage,
            "commission_pct": DEFAULT_FX_EXECUTION.commission_pct,
            "round_trip_cost": DEFAULT_FX_EXECUTION.round_trip_cost,
        },
        "metrics": metrics,
    }
    
    output_file = Path("models/corrected_backtest_results.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
