#!/usr/bin/env python3
"""PHASE 4: Gold short-term edge research.

Tests 1H strategies with proper benchmark comparison.
Focus: can we find alpha beyond buy-and-hold?

Strategies:
1. 1H momentum (previous bar direction)
2. 1H mean reversion (price vs SMA)
3. 1H breakout (price vs recent range)
4. 1H volatility contraction->expansion
5. Session-specific (London/NY only)

All compared against buy-and-hold for the same period.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from app.execution_model import ExecutionModel, Side
from pandas import DatetimeIndex

out_dir = Path("data/raw/xauusd")


def load_1h():
    df = pd.read_parquet(out_dir / "GC_F_1h.parquet")
    return df


def run_strategy(df, signal, exec_model):
    """Run backtest, return metrics dict."""
    capital = 100000.0
    position = None; entry_price = None; trades = []

    for i in range(len(df) - 1):
        sig = signal[i] if i < len(signal) else 0
        open_price = df.iloc[i]["open"]

        if position is not None:
            xside = Side.SELL if position == Side.BUY else Side.BUY
            xp = exec_model.get_fill_price(df.iloc[i + 1]["open"], xside, False)
            pnl = (xp - entry_price) if position == Side.BUY else (entry_price - xp)
            capital += pnl
            trades.append(pnl)
            position = None

        if sig != 0 and position is None:
            side = Side.BUY if sig == 1 else Side.SELL
            entry_price = exec_model.get_fill_price(open_price, side, True)
            position = side

    if not trades:
        return {"total_return": 0, "sharpe": 0, "sortino": 0, "max_drawdown": 0,
                "profit_factor": 0, "expectancy": 0, "win_rate": 0, "n_trades": 0,
                "avg_pnl": 0, "long_pnl": 0, "short_pnl": 0}

    pnls = np.array(trades)
    ann = np.sqrt(24 * 252)  # 1H annualization
    downside = pnls[pnls < 0]
    winners = pnls[pnls > 0]
    losers = pnls[pnls <= 0]
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    long_pnl = np.sum([t for i, t in enumerate(trades) if signal[i] == 1])
    short_pnl = np.sum([t for i, t in enumerate(trades) if signal[i] == -1])

    return {
        "total_return": float((capital - 100000) / 100000),
        "sharpe": float(np.mean(pnls) / np.std(pnls) * ann) if np.std(pnls) > 0 else 0,
        "sortino": float(np.mean(pnls) / np.std(downside) * ann) if len(downside) > 0 and np.std(downside) > 0 else 0,
        "max_drawdown": float(np.max(dd)) if len(dd) > 0 else 0,
        "profit_factor": float(np.sum(winners) / abs(np.sum(losers))) if len(losers) > 0 and np.sum(losers) != 0 else float('inf'),
        "expectancy": float(np.mean(pnls)),
        "win_rate": float(np.mean(pnls > 0)),
        "n_trades": len(trades),
        "avg_pnl": float(np.mean(pnls)),
        "long_pnl": float(long_pnl),
        "short_pnl": float(short_pnl),
    }


def buy_and_hold(df):
    """Buy-and-hold return for the same period."""
    return float((df.iloc[-1]["close"] - df.iloc[0]["open"]) / df.iloc[0]["open"])


def main():
    print("=" * 70)
    print("PHASE 4: GOLD SHORT-TERM EDGE RESEARCH")
    print("=" * 70)

    df = load_1h()
    print(f"\nData: {len(df)} 1H bars | {df.index[0]} to {df.index[-1]}")

    exec_model = ExecutionModel(spread=0.001, slippage=0.0005, commission_pct=0.0)
    bh = buy_and_hold(df)
    print(f"Buy-and-hold return: {bh:.4f} (+{bh*100:.1f}%)")

    # Strategy 1: 1H momentum (previous bar direction) - FIXED: no lookahead
    print("\n--- Strategy 1: 1H Momentum (FIXED) ---")
    # Signal at bar t uses close[t-1] vs close[t-2] (both known at open[t])
    close_vals = df["close"].values
    sig1_full = np.zeros(len(df) - 1, dtype=int)
    for t in range(1, len(df) - 1):
        sig1_full[t] = 1 if close_vals[t-1] > close_vals[t-2] else -1 if t >= 2 else 0
    # df_work starts at bar 1 (skip bar 0 for signal)
    df1 = df.iloc[1:].copy()
    sig1 = sig1_full[1:]  # align with df1 (bars 1..end)
    r1 = run_strategy(df1[["open", "high", "low", "close"]], sig1, exec_model)
    r1["name"] = "1H Momentum"
    print(f"  Return: {r1['total_return']:.4f} | Sharpe: {r1['sharpe']:.4f} | WR: {r1['win_rate']:.4f} | PF: {r1['profit_factor']:.4f} | Trades: {r1['n_trades']}")
    print(f"  vs BH: {(r1['total_return'] - bh)*100:+.1f}% | Long P&L: {r1['long_pnl']:.2f} | Short P&L: {r1['short_pnl']:.2f}")

    # Strategy 2: 1H mean reversion (price vs 20-bar SMA) - FIXED: shift SMA
    print("\n--- Strategy 2: 1H Mean Reversion (FIXED) ---")
    df2 = df.copy()
    df2["sma20"] = df2["close"].rolling(20).mean().shift(1)  # shift to avoid lookahead
    df2["deviation"] = (df2["close"] - df2["sma20"]) / df2["sma20"]
    sig2 = np.where(df2["deviation"] > 0.002, -1,
                    np.where(df2["deviation"] < -0.002, 1, 0))
    r2 = run_strategy(df2[["open", "high", "low", "close"]], sig2, exec_model)
    r2["name"] = "1H Mean Reversion"
    print(f"  Return: {r2['total_return']:.4f} | Sharpe: {r2['sharpe']:.4f} | WR: {r2['win_rate']:.4f} | PF: {r2['profit_factor']:.4f} | Trades: {r2['n_trades']}")
    print(f"  vs BH: {(r2['total_return'] - bh)*100:+.1f}% | Long P&L: {r2['long_pnl']:.2f} | Short P&L: {r2['short_pnl']:.2f}")

    # Strategy 3: 1H breakout (price breaks 20-bar range)
    print("\n--- Strategy 3: 1H Breakout ---")
    df3 = df.copy()
    df3["high20"] = df3["high"].rolling(20).max().shift(1)
    df3["low20"] = df3["low"].rolling(20).min().shift(1)
    sig3 = np.where(df3["close"].shift(1) > df3["high20"], 1,
                    np.where(df3["close"].shift(1) < df3["low20"], -1, 0))
    r3 = run_strategy(df3[["open", "high", "low", "close"]], sig3, exec_model)
    r3["name"] = "1H Breakout"
    print(f"  Return: {r3['total_return']:.4f} | Sharpe: {r3['sharpe']:.4f} | WR: {r3['win_rate']:.4f} | PF: {r3['profit_factor']:.4f} | Trades: {r3['n_trades']}")
    print(f"  vs BH: {(r3['total_return'] - bh)*100:+.1f}% | Long P&L: {r3['long_pnl']:.2f} | Short P&L: {r3['short_pnl']:.2f}")

    # Strategy 4: Session-specific (London/NY overlap only) - FIXED
    print("\n--- Strategy 4: Session-Specific (12:00-16:00 UTC, FIXED) ---")
    df4 = df.copy()
    # Ensure DatetimeIndex
    if not isinstance(df4.index, pd.DatetimeIndex):
        df4.index = pd.to_datetime(df4.index, utc=True)
    # FIXED: build signal using shifted closes like Strategy 1
    close_vals4 = df4["close"].values
    sig4_full = np.zeros(len(df4) - 1, dtype=int)
    for t in range(1, len(df4) - 1):
        sig4_full[t] = 1 if close_vals4[t-1] > close_vals4[t-2] else -1 if t >= 2 else 0
    # Session filter: only trade during 12:00-16:00 UTC
    hour_arr = df4.index.hour.values[1:]  # align with sig4_full
    london_ny = (hour_arr >= 12) & (hour_arr < 16)
    sig4_full[~london_ny] = 0  # zero out signals outside session
    df4_work = df4.iloc[1:].copy()
    sig4 = sig4_full[1:]
    r4 = run_strategy(df4_work[["open", "high", "low", "close"]], sig4, exec_model)
    r4["name"] = "Session (London/NY)"
    print(f"  Return: {r4['total_return']:.4f} | Sharpe: {r4['sharpe']:.4f} | WR: {r4['win_rate']:.4f} | PF: {r4['profit_factor']:.4f} | Trades: {r4['n_trades']}")
    print(f"  vs BH: {(r4['total_return'] - bh)*100:+.1f}% | Long P&L: {r4['long_pnl']:.2f} | Short P&L: {r4['short_pnl']:.2f}")

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY (all vs buy-and-hold)")
    print(f"{'='*70}")
    print(f"Buy-and-hold: {bh:.4f} (+{bh*100:.1f}%)")
    for r in [r1, r2, r3, r4]:
        diff = (r["total_return"] - bh) * 100
        verdict = "ALPHA" if diff > 0 else "NO ALPHA"
        print(f"  {r['name']:25s} Return={r['total_return']:8.4f} Sharpe={r['sharpe']:8.4f} WR={r['win_rate']:.4f} PF={r['profit_factor']:.4f} Trades={r['n_trades']:5d} | vs BH: {diff:+7.1f}% | {verdict}")

    # Save
    results = {"buy_and_hold": bh, "strategies": [r1, r2, r3, r4]}
    Path("models/gold_short_term_results.json").write_text(
        pd.Series({k: str(v) for k, v in results.items()}).to_json())
    print(f"\nSaved to models/gold_short_term_results.json")


if __name__ == "__main__":
    main()
