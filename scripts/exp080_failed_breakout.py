#!/usr/bin/env python3
"""EXP-080: Failed Breakout Structure Research.

Tests whether failed breakouts in FX create asymmetric opportunities.
A failed breakout is defined as:
1. Price breaks above previous N-day high (or below N-day low)
2. Price fails to hold that level (closes back inside)
3. This signals a failed breakout -> reversal opportunity

Pre-declared parameters (NOT optimized):
- Lookback: 20 days
- Failure confirmation: close back inside range
- Hold: 3 days
- Costs: realistic per market

Economic rationale:
- Breakout traders enter on the breach
- When price fails to hold, stop losses are triggered
- This creates a cascade that pushes price back inside the range
- The failed breakout becomes a reversal signal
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

def failed_breakout_signals(df, lookback=20, hold_bars=3):
    """Generate failed breakout signals.

    A failed breakout is:
    1. High[t-1] > max(high[t-2:t-lookback-1])  (broke above previous high)
    2. Close[t] < max(high[t-2:t-lookback-1])   (closed back below)

    Signal: BUY (price failed to break up -> reversal down -> buy the dip)
    """
    n = len(df)
    sig = np.zeros(n, dtype=int)
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    for i in range(lookback + 1, n):
        # Previous lookback-day high/low (not including current bar)
        prev_high = np.max(high[i - lookback - 1:i - 1])
        prev_low = np.min(low[i - lookback - 1:i - 1])

        # Check for failed upside breakout
        if high[i - 1] > prev_high and close[i] < prev_high:
            sig[i] = 1  # Buy: failed breakout up -> reversal down -> buy

        # Check for failed downside breakout
        elif low[i - 1] < prev_low and close[i] > prev_low:
            sig[i] = -1  # Sell: failed breakout down -> reversal up -> sell

    return sig

def run_bt(df, sig, hold_bars=3, em=None):
    if em is None:
        em = get_exec("EURUSD")
    cap = 100000.0
    pos = None
    ep = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0

    for i in range(len(df) - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        op = df.iloc[i]["open"]
        ch = False

        if pos is not None and bh >= hold_bars:
            xs = Side.SELL if pos == Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
            pnl = (xp - ep) * 100000 if pos == Side.BUY else (ep - xp) * 100000
            cap += pnl
            tr.append(pnl)
            pos = None
            bh = 0
            ch = True

        if pos is None and s != 0:
            sd = Side.BUY if s == 1 else Side.SELL
            ep = em.get_fill_price(op, sd, True)
            pos = sd
            bh = 0
            ch = True

        if pos is not None:
            bh += 1

        if ch:
            eq_points.append((i, cap))

    eq = np.empty(len(df))
    eq.fill(np.nan)
    for idx, cv in eq_points:
        eq[idx] = cv
    last = eq_points[0][1]
    for i in range(len(eq)):
        if np.isnan(eq[i]):
            eq[i] = last
        else:
            last = eq[i]
    return tr, eq

def metrics(tr_list, eq):
    pnls = np.array(tr_list) if tr_list else np.array([0])
    er = np.diff(eq) / eq[:-1]
    ann = np.sqrt(252)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / peak
    wins = pnls[pnls > 0]; losses = pnls[pnls <= 0]
    sharpe = np.mean(er) / np.std(er) * ann if np.std(er) > 0 and len(er) > 1 else 0
    return dict(
        n=len(pnls), ret=(eq[-1]-eq[0])/eq[0], sharpe=sharpe,
        wr=float(np.mean(pnls>0)),
        pf=float(wins.sum())/abs(losses.sum()) if len(losses)>0 and losses.sum()!=0 else float('inf'),
        exp=float(np.mean(pnls)), max_dd=float(np.max(dd)) if len(dd)>0 else 0,
    )

def main():
    print("=" * 70)
    print("EXP-080: Failed Breakout Structure Research")
    print("=" * 70)

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_daily(symbol)
        n = len(df)
        print(f"\n{symbol}: {n} daily bars")

        sig = failed_breakout_signals(df, lookback=20, hold_bars=3)
        n_signals = np.sum(sig != 0)
        print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

        if n_signals < 5:
            print("  Too few signals")
            continue

        em = get_exec(symbol)
        tr, eq = run_bt(df, sig, hold_bars=3, em=em)
        if len(tr) < 3:
            print("  Too few completed trades")
            continue

        r = metrics(tr, eq)
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp=${r['exp']:.2f} maxdd={r['max_dd']:.4f}")

        # Walk-forward
        ps = n // 6
        wf_sharpes = []
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p = failed_breakout_signals(period, lookback=20, hold_bars=3)
            tr_p, eq_p = run_bt(period, sig_p, hold_bars=3, em=em)
            if len(tr_p) >= 2:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} exp=${r_p['exp']:.2f}")
                wf_sharpes.append(r_p['sharpe'])

        if wf_sharpes:
            print(f"  WF avg: {np.mean(wf_sharpes):.4f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
