#!/usr/bin/env python3
"""Forensic audit of EXP-011 backtest vs paper trading discrepancy.

This script reproduces the exact backtest logic and compares it
with the paper-trading simulation to identify where they diverge.
"""
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class BacktestTrade:
    """Single trade from the original backtest."""
    entry_time: datetime
    exit_time: datetime
    direction: Side
    entry_price: float
    exit_price: float
    size: float
    gross_pnl: float
    cost: float
    net_pnl: float
    return_pct: float


@dataclass
class PaperTrade:
    """Single trade from the paper trading simulation."""
    entry_time: datetime
    exit_time: datetime
    direction: Side
    entry_price: float
    exit_price: float
    size: float
    gross_pnl: float
    entry_cost: float
    exit_cost: float
    total_cost: float
    net_pnl: float


def run_original_backtest(df, symbol="EURUSD", cost=0.0005):
    """Replicate the original EXP-011 backtest logic exactly."""
    trades = []
    
    for i in range(1, len(df) - 1):
        # Signal: previous bar direction
        prev_direction = 1 if df.iloc[i-1]["close"] > df.iloc[i-1]["open"] else -1
        
        # Entry at open of current bar
        entry_price = df.iloc[i]["open"]
        entry_time = df.index[i]
        
        # Exit at open of next bar
        exit_price = df.iloc[i+1]["open"]
        exit_time = df.index[i+1]
        
        # Position sizing
        size = 1.0
        
        # Calculate P&L
        if prev_direction > 0:  # BUY
            gross_pnl = (exit_price - entry_price) * size
        else:  # SELL
            gross_pnl = (entry_price - exit_price) * size
        
        # Original backtest: cost subtracted once per trade
        net_pnl = gross_pnl - cost
        
        trades.append(BacktestTrade(
            entry_time=entry_time,
            exit_time=exit_time,
            direction=Side.BUY if prev_direction > 0 else Side.SELL,
            entry_price=entry_price,
            exit_price=exit_price,
            size=size,
            gross_pnl=gross_pnl,
            cost=cost,
            net_pnl=net_pnl,
            return_pct=net_pnl / entry_price,
        ))
    
    return trades


def run_paper_simulation(df, symbol="EURUSD", spread=0.0002, slippage=0.0001):
    """Replicate the paper-trading simulation logic exactly."""
    trades = []
    position = None
    entry_price = None
    entry_time = None
    
    for i in range(1, len(df)):
        timestamp = df.index[i]
        open_price = df.iloc[i]["open"]
        close_price = df.iloc[i]["close"]
        
        # EXP-011 signal: previous bar direction
        prev_bar = df.iloc[i-1]
        prev_direction = 1 if prev_bar["close"] > prev_bar["open"] else -1
        
        # Check if we have an open position to close
        if position is not None:
            # Exit at open of bar after entry
            exit_side = Side.SELL if position == Side.BUY else Side.BUY
            exit_price = open_price - slippage - spread / 2 if exit_side == Side.BUY else open_price + slippage + spread / 2
            
            if position == Side.BUY:
                gross_pnl = (exit_price - entry_price) * 1.0
            else:
                gross_pnl = (entry_price - exit_price) * 1.0
            
            entry_cost = slippage + spread / 2
            exit_cost = slippage + spread / 2
            total_cost = entry_cost + exit_cost
            net_pnl = gross_pnl - total_cost
            
            trades.append(PaperTrade(
                entry_time=entry_time,
                exit_time=timestamp,
                direction=Side.BUY if position == Side.BUY else Side.SELL,
                entry_price=entry_price,
                exit_price=exit_price,
                size=1.0,
                gross_pnl=gross_pnl,
                entry_cost=entry_cost,
                exit_cost=exit_cost,
                total_cost=total_cost,
                net_pnl=net_pnl,
            ))
            
            position = None
            entry_price = None
            entry_time = None
        
        # Enter new position
        if position is None:
            side = Side.BUY if prev_direction > 0 else Side.SELL
            position = side
            entry_price = open_price + slippage + spread / 2 if side == Side.BUY else open_price - slippage - spread / 2
            entry_time = timestamp
    
    return trades


def compare_trades(backtest_trades, paper_trades, max_compare=20):
    """Compare trades between backtest and paper simulation."""
    print("=" * 80)
    print("TRADE-BY-TRADE COMPARISON")
    print("=" * 80)
    
    min_len = min(len(backtest_trades), len(paper_trades), max_compare)
    
    for i in range(min_len):
        bt = backtest_trades[i]
        pt = paper_trades[i]
        
        print(f"\n--- Trade {i+1} ---")
        print(f"Backtest:")
        print(f"  Entry: {bt.entry_time} @ {bt.entry_price:.6f} ({bt.direction.value})")
        print(f"  Exit:  {bt.exit_time} @ {bt.exit_price:.6f}")
        print(f"  Gross P&L: {bt.gross_pnl:.6f}")
        print(f"  Cost: {bt.cost:.6f}")
        print(f"  Net P&L: {bt.net_pnl:.6f}")
        print(f"  Return: {bt.return_pct:.6f}")
        
        print(f"Paper Trading:")
        print(f"  Entry: {pt.entry_time} @ {pt.entry_price:.6f} ({pt.direction.value})")
        print(f"  Exit:  {pt.exit_time} @ {pt.exit_price:.6f}")
        print(f"  Gross P&L: {pt.gross_pnl:.6f}")
        print(f"  Entry Cost: {pt.entry_cost:.6f}")
        print(f"  Exit Cost: {pt.exit_cost:.6f}")
        print(f"  Total Cost: {pt.total_cost:.6f}")
        print(f"  Net P&L: {pt.net_pnl:.6f}")
        
        # Check for divergence
        if abs(bt.entry_price - pt.entry_price) > 0.000001:
            print(f"  >>> DIVERGENCE: Entry price differs by {abs(bt.entry_price - pt.entry_price):.6f}")
        if abs(bt.exit_price - pt.exit_price) > 0.000001:
            print(f"  >>> DIVERGENCE: Exit price differs by {abs(bt.exit_price - pt.exit_price):.6f}")
        if abs(bt.net_pnl - pt.net_pnl) > 0.0001:
            print(f"  >>> DIVERGENCE: Net P&L differs by {abs(bt.net_pnl - pt.net_pnl):.6f}")


def main():
    print("=" * 80)
    print("EXP-011 FORENSIC AUDIT")
    print("=" * 80)
    
    # Load data
    data_file = Path("data/FX_DATA/PARQUET/EURUSD.parquet")
    import pandas as pd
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
    
    print(f"\nDataset: {len(df_1h)} 1H bars")
    print(f"Period: {df_1h.index[0]} to {df_1h.index[-1]}")
    
    # Run backtest
    print("\n" + "=" * 80)
    print("RUNNING BACKTEST")
    print("=" * 80)
    backtest_trades = run_original_backtest(df_1h)
    print(f"Backtest trades: {len(backtest_trades)}")
    
    # Run paper simulation
    print("\n" + "=" * 80)
    print("RUNNING PAPER SIMULATION")
    print("=" * 80)
    paper_trades = run_paper_simulation(df_1h)
    print(f"Paper trades: {len(paper_trades)}")
    
    # Compare first 20 trades
    compare_trades(backtest_trades, paper_trades, max_compare=20)
    
    # Calculate aggregate metrics
    print("\n" + "=" * 80)
    print("AGGREGATE METRICS COMPARISON")
    print("=" * 80)
    
    bt_total_gross = sum(t.gross_pnl for t in backtest_trades)
    bt_total_cost = sum(t.cost for t in backtest_trades)
    bt_total_net = sum(t.net_pnl for t in backtest_trades)
    bt_winners = sum(1 for t in backtest_trades if t.net_pnl > 0)
    bt_losers = sum(1 for t in backtest_trades if t.net_pnl <= 0)
    
    pt_total_gross = sum(t.gross_pnl for t in paper_trades)
    pt_total_cost = sum(t.total_cost for t in paper_trades)
    pt_total_net = sum(t.net_pnl for t in paper_trades)
    pt_winners = sum(1 for t in paper_trades if t.net_pnl > 0)
    pt_losers = sum(1 for t in paper_trades if t.net_pnl <= 0)
    
    print(f"\nBacktest:")
    print(f"  Total Gross P&L: {bt_total_gross:.2f}")
    print(f"  Total Cost: {bt_total_cost:.2f}")
    print(f"  Total Net P&L: {bt_total_net:.2f}")
    print(f"  Winners: {bt_winners}, Losers: {bt_losers}")
    print(f"  Win Rate: {bt_winners / len(backtest_trades):.4f}")
    
    print(f"\nPaper Trading:")
    print(f"  Total Gross P&L: {pt_total_gross:.2f}")
    print(f"  Total Cost: {pt_total_cost:.2f}")
    print(f"  Total Net P&L: {pt_total_net:.2f}")
    print(f"  Winners: {pt_winners}, Losers: {pt_losers}")
    print(f"  Win Rate: {pt_winners / len(paper_trades):.4f}")
    
    # Save detailed comparison
    comparison = {
        "backtest": {
            "total_trades": len(backtest_trades),
            "total_gross_pnl": bt_total_gross,
            "total_cost": bt_total_cost,
            "total_net_pnl": bt_total_net,
            "win_rate": bt_winners / len(backtest_trades),
        },
        "paper": {
            "total_trades": len(paper_trades),
            "total_gross_pnl": pt_total_gross,
            "total_cost": pt_total_cost,
            "total_net_pnl": pt_total_net,
            "win_rate": pt_winners / len(paper_trades),
        },
    }
    
    output_file = Path("models/forensic_comparison.json")
    with open(output_file, "w") as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\nComparison saved to: {output_file}")


if __name__ == "__main__":
    main()
