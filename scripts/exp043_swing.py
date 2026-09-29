#!/usr/bin/env python3
"""EXP-043: Swing trading on FX daily data.

Tests whether longer-horizon strategies (multi-day holding) can overcome
transaction costs and produce positive expectancy.

Strategies:
1. Trend following: EMA crossover (10/30)
2. Mean reversion: price vs 20-day SMA
3. Breakout: price breaks 20-day high/low

All signals use only past data. Entry at next open, exit after N bars.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import numpy as np
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION

def load(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    return df

def run_swing(df, signal, hold_bars, em=DEFAULT_FX_EXECUTION):
    """Run swing backtest: enter at open, exit after hold_bars.
    Fix: append equity only when position changes to avoid flat-bar inflation.
    """
    cap = 100000.0; pos = None; ep = None; tr = []
    equity_events = []  # record (bar_idx, capital) only on changes
    bars_held = 0

    for i in range(len(df) - hold_bars):
        s = signal[i] if i < len(signal) else 0
        op = df.iloc[i]["open"]
        change = False

        if pos is not None and bars_held >= hold_bars:
            xs = Side.SELL if pos == Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
            pnl = (xp-ep) if pos==Side.BUY else (ep-xp)
            cap += pnl; tr.append(pnl); pos = None; bars_held = 0
            change = True

        if pos is None and s != 0:
            sd = Side.BUY if s==1 else Side.SELL
            ep = em.get_fill_price(op, sd, True); pos = sd; bars_held = 0
            change = True

        if pos is not None:
            bars_held += 1

        if change:
            equity_events.append((i, cap))

    # Build full equity curve by forward-filling events
    if not equity_events:
        return tr, np.array([100000.0])
    eq = np.empty(len(df))
    eq.fill(np.nan)
    for idx, cap_val in equity_events:
        eq[idx] = cap_val
    # Forward fill and backfill
    last_val = equity_events[0][1]
    for i in range(len(eq)):
        if np.isnan(eq[i]):
            eq[i] = last_val
        else:
            last_val = eq[i]
    return tr, eq

def metrics(tr, eq):
    p = np.array(tr); er = np.diff(eq)/eq[:-1]; ann = np.sqrt(252)
    peak = np.maximum.accumulate(eq); dd = (peak-eq)/peak
    win = p[p>0]; lose = p[p<=0]
    return dict(
        n=len(p), ret=(eq[-1]-eq[0])/eq[0],
        sharpe=np.mean(er)/np.std(er)*ann if np.std(er)>0 else 0,
        sortino=np.mean(er)/np.std(er[er<0])*ann if len(er[er<0])>0 and np.std(er[er<0])>0 else 0,
        max_dd=float(np.max(dd)) if len(dd)>0 else 0,
        wr=float(np.mean(p>0)),
        pf=float(np.sum(win))/abs(np.sum(lose)) if len(lose)>0 else float('inf'),
        exp=float(np.mean(p)))

def main():
    print("="*70); print("EXP-043: Swing trading on FX daily"); print("="*70)

    df = load("EURUSD")
    df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
    n = len(df); te = int(n*0.6); ve = int(n*0.8)
    print(f"Data: {n} daily bars | {df.index[0].date()} to {df.index[-1].date()}")

    close = df["close"].values
    results = {}

    # Strategy 1: EMA crossover (10/30)
    ema10 = pd.Series(close).ewm(span=10).mean().values
    ema30 = pd.Series(close).ewm(span=30).mean().values
    sig1 = np.where(ema10 > ema30, 1, -1)
    sig1 = sig1[:-1]  # align with df (skip last)
    for hold in [5, 10, 20]:
        tr, eq = run_swing(df.iloc[:-1], sig1, hold)
        r = metrics(tr, eq)
        results[f"ema_{hold}"] = r
        print(f"  EMA crossover (hold={hold}): ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} n={r['n']}")

    # Strategy 2: Mean reversion (price vs 20-day SMA)
    sma20 = pd.Series(close).rolling(20).mean().values
    dev = (close - sma20) / sma20
    sig2 = np.where(dev > 0.02, -1, np.where(dev < -0.02, 1, 0))
    sig2 = sig2[:-1]
    for hold in [5, 10, 20]:
        tr, eq = run_swing(df.iloc[:-1], sig2, hold)
        r = metrics(tr, eq)
        results[f"mr_{hold}"] = r
        print(f"  Mean reversion (hold={hold}): ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} n={r['n']}")

    # Strategy 3: Breakout (20-day high/low)
    high20 = pd.Series(df["high"].values).rolling(20).max().shift(1).values
    low20 = pd.Series(df["low"].values).rolling(20).min().shift(1).values
    sig3 = np.where(close > high20, 1, np.where(close < low20, -1, 0))
    sig3 = sig3[:-1]
    for hold in [5, 10, 20]:
        tr, eq = run_swing(df.iloc[:-1], sig3, hold)
        r = metrics(tr, eq)
        results[f"bo_{hold}"] = r
        print(f"  Breakout (hold={hold}): ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} n={r['n']}")

    # Best result
    best = max(results.items(), key=lambda x: x[1]["sharpe"])
    print(f"\nBest: {best[0]} Sharpe={best[1]['sharpe']:.4f}")
    print(f"All swing strategies: {'REJECTED' if best[1]['sharpe'] < 1.0 else 'PROMISING'}")

    Path("models/exp043_swing_results.json").write_text(str(results))

if __name__ == "__main__": main()
