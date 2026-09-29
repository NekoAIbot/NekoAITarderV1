#!/usr/bin/env python3
"""EXP-082: Lower Threshold Frequency Analysis for EURUSD/USDJPY.

Tests whether lower dislocation thresholds (2.5, 2.0, 1.5 std) produce
more trades while maintaining economic viability.

Pre-declared parameters (NOT optimized):
- Pair: EURUSD/USDJPY
- Thresholds: 1.5, 2.0, 2.5, 3.0 std
- SMA window: 60 days
- Hold: 3 days
- Costs: realistic per market

Economic question:
Does a lower threshold produce enough additional trades to justify
the lower per-trade edge?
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

def generate_signals(spread, threshold, sma_period=60):
    sma = spread.rolling(sma_period).mean()
    std = spread.rolling(sma_period).std()
    z = (spread - sma) / std
    sig = np.zeros(len(spread), dtype=int)
    sig[z > threshold] = -1
    sig[z < -threshold] = 1
    return sig

def run_pair_bt(e, g, sig, hold_bars=3, em_e=None, em_g=None):
    if em_e is None:
        em_e = get_exec("EURUSD")
    if em_g is None:
        em_g = get_exec("USDJPY")
    cap = 100000.0
    pos = 0
    tr = []
    eq_points = [(0, cap)]
    bh = 0
    n = min(len(e), len(g), len(sig))
    for i in range(n - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        ch = False
        if pos != 0 and bh >= hold_bars:
            op_e = e.iloc[i]["open"]
            op_g = g.iloc[i]["open"]
            if pos == 1:
                xp_e = em_e.get_fill_price(op_e, Side.SELL, False)
                xp_g = em_g.get_fill_price(op_g, Side.BUY, False)
                pnl = (xp_e - entry_e) * 100000 + (entry_g - xp_g) * 100000 / xp_g
            else:
                xp_e = em_e.get_fill_price(op_e, Side.BUY, False)
                xp_g = em_g.get_fill_price(op_g, Side.SELL, False)
                pnl = (entry_e - xp_e) * 100000 + (xp_g - entry_g) * 100000 / xp_g
            cap += pnl; tr.append(pnl)
            pos = 0; bh = 0; ch = True
        if pos == 0 and s != 0:
            op_e = e.iloc[i]["open"]
            op_g = g.iloc[i]["open"]
            if s == 1:
                entry_e = em_e.get_fill_price(op_e, Side.BUY, True)
                entry_g = em_g.get_fill_price(op_g, Side.SELL, True)
            else:
                entry_e = em_e.get_fill_price(op_e, Side.SELL, True)
                entry_g = em_g.get_fill_price(op_g, Side.BUY, True)
            pos = s; bh = 0; ch = True
        if pos != 0: bh += 1
        if ch: eq_points.append((i, cap))
    eq = np.empty(n); eq.fill(np.nan)
    for idx, cv in eq_points:
        if idx < n: eq[idx] = cv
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
    wins = pnls[pnls > 0]; losses = pnls[pnls <= 0]
    sharpe = np.mean(er) / np.std(er) * ann if np.std(er) > 0 and len(er) > 1 else 0
    return dict(
        n=len(pnls), ret=(equity[-1]-equity[0])/equity[0], sharpe=sharpe,
        wr=float(np.mean(pnls>0)),
        pf=float(wins.sum())/abs(losses.sum()) if len(losses)>0 and losses.sum()!=0 else float('inf'),
        exp=float(np.mean(pnls)), max_dd=float(np.max(dd)) if len(dd)>0 else 0,
    )

def main():
    print("=" * 70)
    print("EXP-082: Lower Threshold Frequency Analysis")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")
    spread, common_idx, e, g = compute_spread(eurusd, usdjpy)
    n = len(spread)

    em_e = get_exec("EURUSD")
    em_g = get_exec("USDJPY")

    thresholds = [1.5, 2.0, 2.5, 3.0]

    print(f"\nData: {n} daily bars")
    print(f"\n{'Threshold':>10} | {'Trades':>6} | {'Sharpe':>8} | {'Exp($)':>10} | {'WR':>6} | {'MaxDD':>8}")
    print(f"{'-'*10}-+-{'-'*6}-+-{'-'*8}-+-{'-'*10}-+-{'-'*6}-+-{'-'*8}")

    for thr in thresholds:
        sig = generate_signals(spread, threshold=thr)
        n_signals = np.sum(sig != 0)
        if n_signals < 3:
            print(f"{thr:>10.1f} | {n_signals:>6} | {'N/A':>8} | {'N/A':>10} | {'N/A':>6} | {'N/A':>8}")
            continue

        tr, eq, _ = run_pair_bt(e, g, sig, hold_bars=3, em_e=em_e, em_g=em_g)
        if len(tr) < 2:
            print(f"{thr:>10.1f} | {len(tr):>6} | {'N/A':>8} | {'N/A':>10} | {'N/A':>6} | {'N/A':>8}")
            continue

        r = metrics(tr, eq)
        print(f"{thr:>10.1f} | {r['n']:>6} | {r['sharpe']:>+8.4f} | {r['exp']:>10.2f} | {r['wr']:>6.3f} | {r['max_dd']:>8.4f}")

    # Walk-forward for 2.5 std
    print("\n" + "=" * 70)
    print("WALK-FORWARD: 2.5 std")
    print("=" * 70)
    sig_25 = generate_signals(spread, threshold=2.5)
    ps = n // 6
    wf_sharpes = []
    for p in range(6):
        s = p * ps
        e_end = (p + 1) * ps if p < 5 else n
        period_e = e.iloc[s:e_end]
        period_g = g.iloc[s:e_end]
        period_spread = np.log(period_e["close"] / period_g["close"])
        sig_p = generate_signals(period_spread, threshold=2.5)
        tr_p, eq_p, _ = run_pair_bt(period_e, period_g, sig_p, hold_bars=3, em_e=em_e, em_g=em_g)
        if len(tr_p) >= 1:
            r_p = metrics(tr_p, eq_p)
            print(f"  P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:+.4f} exp=${r_p['exp']:.2f}")
            wf_sharpes.append(r_p['sharpe'])
        else:
            print(f"  P{p+1}: 0 trades")
    if wf_sharpes:
        print(f"  WF avg: {np.mean(wf_sharpes):.4f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
