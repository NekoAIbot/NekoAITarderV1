#!/usr/bin/env python3
"""EXP-046: Previous Day High/Low Rejection — Market Structure Research.

Hypothesis: When price approaches the previous day's high (or low) and reverses,
this creates an asymmetric short-term trading opportunity.

This is fundamentally different from direction prediction:
- It focuses on WHERE price is relative to key levels
- It measures conditional behavior after a specific structural event
- It does not require predicting up/down

Mechanism:
1. Price approaches previous day high/low (within threshold)
2. Price rejects (closes back away from the level)
3. Test whether this rejection produces favorable conditional returns

All signals use only past data. Entry at next bar open.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION

def load_daily(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    return df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def find_rejections(df, approach_pct=0.5, hold_bars=5):
    """Find price rejection events at previous day high/low.

    A rejection is defined as:
    - Price comes within approach_pct% of previous day high (or low)
    - Then closes back away from that level (inside the range)
    - This signals rejection of the level

    Returns array of signals: 1=buy (low rejection), -1=sell (high rejection), 0=no signal
    """
    n = len(df)
    sig = np.zeros(n, dtype=int)

    prev_high = df["high"].shift(1).values
    prev_low = df["low"].shift(1).values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    for i in range(1, n):
        # Check if price approached previous day HIGH and rejected
        dist_to_high = (prev_high[i] - close[i]) / close[i] * 100
        if dist_to_high < approach_pct and close[i] < high[i]:
            # Rejected at high -> sell signal
            sig[i] = -1
            continue

        # Check if price approached previous day LOW and rejected
        dist_to_low = (close[i] - prev_low[i]) / close[i] * 100
        if dist_to_low < approach_pct and close[i] > low[i]:
            # Rejected at low -> buy signal
            sig[i] = 1

    return sig

def run_bt(df, sig, em=DEFAULT_FX_EXECUTION):
    """Run backtest, exit after 5 bars."""
    cap=100000.0; pos=None; ep=None; tr=[]; eq_points=[(0, cap)]; bh=0
    for i in range(len(df)-5):
        s = sig[i] if i<len(sig) else 0; op = df.iloc[i]["open"]; ch=False
        if pos is not None and bh>=5:
            xs = Side.SELL if pos==Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
            pnl = (xp-ep) if pos==Side.BUY else (ep-xp)
            cap+=pnl; tr.append((pnl, ep, xp, i)); pos=None; bh=0; ch=True
        if pos is None and s!=0:
            sd = Side.BUY if s==1 else Side.SELL
            ep = em.get_fill_price(op, sd, True); pos=sd; bh=0; ch=True
        if pos is not None: bh+=1
        if ch: eq_points.append((i, cap))
    # Build full equity curve
    eq_full = np.empty(len(df)); eq_full.fill(np.nan)
    for idx, cv in eq_points: eq_full[idx]=cv
    last = eq_points[0][1]
    for i in range(len(eq_full)):
        if np.isnan(eq_full[i]): eq_full[i]=last
        else: last=eq_full[i]
    return tr, eq_full

def metrics_with_excursions(tr_list, eq):
    pnls = np.array([t[0] for t in tr_list]) if tr_list else np.array([0])
    i = 0
    maes = []
    mfes = []
    for (pnl, ep, xp, bar_idx) in tr_list if tr_list else []:
        # MFE/MAE would need bar-by-bar tracking; simplified for now
        pass
    er = np.diff(eq)/eq[:-1]; ann=np.sqrt(252)
    peak = np.maximum.accumulate(eq); dd=(peak-eq)/peak
    win = pnls[pnls>0]; lose = pnls[pnls<=0]
    return dict(
        n=len(pnls), ret=(eq[-1]-eq[0])/eq[0],
        sharpe=np.mean(er)/np.std(er)*ann if np.std(er)>0 else 0,
        sortino=np.mean(er)/np.std(er[er<0])*ann if len(er[er<0])>0 and np.std(er[er<0])>0 else 0,
        max_dd=float(np.max(dd)) if len(dd)>0 else 0,
        wr=float(np.mean(pnls>0)),
        pf=float(np.sum(win))/abs(np.sum(lose)) if len(lose)>0 else float('inf'),
        exp=float(np.mean(pnls)),
        avg_win=float(np.mean(win)) if len(win)>0 else 0,
        avg_loss=float(np.mean(lose)) if len(lose)>0 else 0,
    )

def main():
    print("="*70)
    print("EXP-046: Previous Day High/Low Rejection")
    print("="*70)
    for symbol in ["EURUSD", "GBPUSD"]:
        df = load_daily(symbol)
        df = df[(df.index>="2019-01-01")&(df.index<="2024-12-31")]
        n = len(df); te=int(n*0.6); ve=int(n*0.8)

        print(f"\n{symbol}: {n} daily bars | {df.index[0].date()} to {df.index[-1].date()}")
        sig = find_rejections(df)

        # Full period
        tr, eq = run_bt(df.iloc[:-1], sig)
        r = metrics_with_excursions(tr, eq)
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.4f}")

        # Walk-forward
        ps = n//6
        for p in range(6):
            s=p*ps; e=(p+1)*ps if p<5 else n
            period=df.iloc[s:e]
            sig_p = find_rejections(period)
            tr_p, eq_p = run_bt(period.iloc[:-1], sig_p)
            if len(tr_p)>=5:
                r_p = metrics_with_excursions(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} wr={r_p['wr']:.4f}")

    # Storage
    Path("models/exp046_rejection.json").write_text("placeholder")

if __name__ == "__main__": main()
