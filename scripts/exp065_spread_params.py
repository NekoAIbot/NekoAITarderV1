#!/usr/bin/env python3
"""EXP-065: Cross-Pair Spread Parameter Sensitivity.

EXP-063 showed the strongest candidate (EURUSD/GBPUSD): all 6 WF periods
positive, PF 1.94. This experiment tests whether the result is robust to
parameter changes or whether it is an overfit artifact.

Tests variations of the SAME hypothesis (cross-pair EURUSD/GBPUSD spread mean
reversion), not the same parameters on different pairs (that's overfitting).
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side

JPY_SYMBOLS = {"USDJPY", "EURJPY", "GBPJPY"}
def get_exec(symbol):
    if symbol in JPY_SYMBOLS:
        return ExecutionModel(spread=0.006, slippage=0.003)
    return ExecutionModel(spread=0.00006, slippage=0.00003)

def load_fx_daily(symbol="EURUSD", start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    df = df[(df.index >= start) & (df.index <= end)].dropna()
    return df

def compute_spread(df1, df2):
    common_idx = df1.index.intersection(df2.index)
    s = np.log(df1.loc[common_idx, "close"] / df2.loc[common_idx, "close"])
    return s, common_idx, df1.loc[common_idx], df2.loc[common_idx]

def spread_signals_param(spread, sma_period, threshold):
    sma = spread.rolling(sma_period).mean()
    std = spread.rolling(sma_period).std()
    sig = np.zeros(len(spread), dtype=int)
    for i in range(sma_period, len(spread)):
        if np.isnan(sma.iloc[i]) or np.isnan(std.iloc[i]) or std.iloc[i] == 0:
            continue
        if spread.iloc[i] > sma.iloc[i] + threshold * std.iloc[i]:
            sig[i] = -1
        elif spread.iloc[i] < sma.iloc[i] - threshold * std.iloc[i]:
            sig[i] = 1
    return sig

def run_pair_bt(df1, df2, sig, hold_bars, em1, em2):
    cap = 100000.0
    pos = 0
    ep1 = ep2 = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0
    n = min(len(df1), len(df2), len(sig))

    for i in range(n - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        ch = False

        if pos != 0 and bh >= hold_bars:
            op1 = df1.iloc[i]["open"]
            op2 = df2.iloc[i]["open"]
            if pos == 1:
                xp1 = em1.get_fill_price(op1, Side.SELL, False)
                xp2 = em2.get_fill_price(op2, Side.BUY, False)
                pnl = (xp1 - ep1) + (ep2 - xp2)
            else:
                xp1 = em1.get_fill_price(op1, Side.BUY, False)
                xp2 = em2.get_fill_price(op2, Side.SELL, False)
                pnl = (ep1 - xp1) + (xp2 - ep2)
            cap += pnl
            tr.append(pnl)
            pos = 0; bh = 0; ch = True

        if pos == 0 and s != 0:
            op1 = df1.iloc[i]["open"]
            op2 = df2.iloc[i]["open"]
            if s == 1:
                ep1 = em1.get_fill_price(op1, Side.BUY, True)
                ep2 = em2.get_fill_price(op2, Side.SELL, True)
            else:
                ep1 = em1.get_fill_price(op1, Side.SELL, True)
                ep2 = em2.get_fill_price(op2, Side.BUY, True)
            pos = s; bh = 0; ch = True

        if pos != 0:
            bh += 1

        if ch:
            eq_points.append((i, cap))

    eq = np.empty(n)
    eq.fill(np.nan)
    for idx, cv in eq_points:
        if idx < n:
            eq[idx] = cv
    last = eq_points[0][1]
    for i in range(len(eq)):
        if np.isnan(eq[i]): eq[i] = last
        else: last = eq[i]
    return tr, eq, n

def metrics(tr_list, eq):
    pnls = np.array(tr_list) if tr_list else np.array([0])
    equity = np.array(eq)
    er = np.diff(equity) / equity[:-1]
    ann = np.sqrt(252)
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / peak
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    sharpe = np.mean(er) / np.std(er) * ann if np.std(er) > 0 and len(er) > 1 else 0
    return dict(
        n=len(pnls), ret=(equity[-1]-equity[0])/equity[0], sharpe=sharpe,
        wr=float(np.mean(pnls>0)),
        pf=float(wins.sum())/abs(losses.sum()) if len(losses)>0 and losses.sum()!=0 else float('inf'),
        exp=float(np.mean(pnls)), max_dd=float(np.max(dd)) if len(dd)>0 else 0,
    )

def main():
    print("=" * 70)
    print("EXP-065: Cross-Pair Spread Parameter Sensitivity (EURUSD/GBPUSD)")
    print("=" * 70)

    df1 = load_fx_daily("EURUSD")
    df2 = load_fx_daily("GBPUSD")
    spread, common_idx, df1a, df2a = compute_spread(df1, df2)

    em1 = get_exec("EURUSD")
    em2 = get_exec("GBPUSD")

    # Test grid
    sma_periods = [30, 40, 50, 60, 80, 100]
    thresholds = [1.0, 1.5, 2.0, 2.5, 3.0]
    hold_bars_options = [3, 5, 8, 10]

    # Baseline: EXP-063 parameters
    print("\nBaseline (sma=60, threshold=2.0, hold=5):")
    sig = spread_signals_param(spread, 60, 2.0)
    tr, eq, n = run_pair_bt(df1a, df2a, sig, 5, em1, em2)
    r = metrics(tr, eq)
    print(f"  Trades={r['n']} Sharpe={r['sharpe']:.4f} PF={r['pf']:.4f} WR={r['wr']:.4f}")

    # SMA period sensitivity
    print("\n\n=== SMA Period Sensitivity (threshold=2.0) ===")
    sma_results = {}
    for sma in sma_periods:
        sig = spread_signals_param(spread, sma, 2.0)
        nsig = np.sum(sig != 0)
        if nsig < 5:
            print(f"  SMA {sma}: {nsig} signals — too few")
            continue
        tr, eq, n = run_pair_bt(df1a, df2a, sig, 5, em1, em2)
        r = metrics(tr, eq)
        sma_results[sma] = {'trades': r['n'], 'sharpe': r['sharpe'], 'pf': r['pf'], 'wr': r['wr']}
        print(f"  SMA {sma:3d}: trades={r['n']:3d} sharpe={r['sharpe']:+.4f} PF={r['pf']:+.4f} WR={r['wr']:.3f}")

    # Threshold sensitivity
    print("\n\n=== Threshold Sensitivity (SMA=60) ===")
    thr_results = {}
    for thr in thresholds:
        sig = spread_signals_param(spread, 60, thr)
        nsig = np.sum(sig != 0)
        if nsig < 5:
            print(f"  Thr {thr}: {nsig} signals — too few")
            continue
        tr, eq, n = run_pair_bt(df1a, df2a, sig, 5, em1, em2)
        r = metrics(tr, eq)
        thr_results[thr] = {'trades': r['n'], 'sharpe': r['sharpe'], 'pf': r['pf'], 'wr': r['wr']}
        print(f"  Thr {thr:4.1f}: trades={r['n']:3d} sharpe={r['sharpe']:+.4f} PF={r['pf']:+.4f} WR={r['wr']:.3f}")

    # Hold period sensitivity
    print("\n\n=== Hold Period Sensitivity (SMA=60, threshold=2.0) ===")
    sig_base = spread_signals_param(spread, 60, 2.0)
    nsig = np.sum(sig_base != 0)
    print(f"  Signals: {nsig}")
    for hb in [3, 5, 8, 10]:
        tr, eq, n = run_pair_bt(df1a, df2a, sig_base, hb, em1, em2)
        r = metrics(tr, eq)
        print(f"  Hold {hb:2d}d: trades={r['n']:3d} sharpe={r['sharpe']:+.4f} PF={r['pf']:+.4f} WR={r['wr']:.3f}")

    # Joint sensitivity: SMA x threshold
    print("\n\n=== Joint Sensitivity: SMA x Threshold (mean Sharpe across params) ===")
    for sma in [30, 60, 100]:
        row = []
        for thr in [1.5, 2.0, 2.5]:
            sig = spread_signals_param(spread, sma, thr)
            nsig = np.sum(sig != 0)
            if nsig >= 5:
                tr, eq, n = run_pair_bt(df1a, df2a, sig, 5, em1, em2)
                r = metrics(tr, eq)
                row.append(f"{thr}: {r['sharpe']:+.3f}({r['n']:2d})")
            else:
                row.append(f"{thr}: N/A")
        print(f"  SMA {sma:3d} | {' | '.join(row)}")

    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)

    # Check if result is robust across parameters
    if sma_results and thr_results:
        sma_sharpes = [r['sharpe'] for r in sma_results.values()]
        thr_sharpes = [r['sharpe'] for r in thr_results.values()]
        print(f"\nSMA range: {min(sma_sharpes):+.4f} to {max(sma_sharpes):+.4f}")
        print(f"Threshold range: {min(thr_sharpes):+.4f} to {max(thr_sharpes):+.4f}")

        if all(s > 0 for s in sma_sharpes) and all(s > 0 for s in thr_sharpes):
            print("*** RESULT IS ROBUST ACROSS PARAMETER VARIATIONS ***")
        elif all(s > -0.5 for s in sma_sharpes):
            print("Result is marginally robust but not strongly positive")
        else:
            print("Result is parameter-sensitive (overfitting concern)")

    print("=" * 70)

if __name__ == "__main__":
    main()
