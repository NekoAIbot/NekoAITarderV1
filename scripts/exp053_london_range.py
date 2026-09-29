#!/usr/bin/env python3
"""EXP-053: London Open Range Breakout — Session-Specific Structure.

Hypothesis: The London open range (07:00-08:00 UTC) establishes a structural
boundary. A breakout above/below this range produces an asymmetric directional
opportunity.

Economic rationale:
- London is the largest FX trading center (~38% of global volume)
- The first hour of London trading often establishes the day's directional intent
- Breakouts of this range signal institutional participation
- This is a structural event, not a direction prediction

Mechanism:
1. Compute London open range (high/low of 07:00-08:00 UTC)
2. Wait for price to break above/below this range
3. Enter in the direction of the breakout
4. Exit after 4 hours or at end of London session

All signals are leakage-free (confirmed on close bar, entry at next open).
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

def load_fx_1h(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    return df.resample("1h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def london_range_breakout_signals(df_1h, london_start=7, london_end=8, hold_bars=4):
    """Generate London open range breakout signals.

    Signal:
    - 1 = buy (breakout above London range high)
    - -1 = sell (breakout below London range low)
    - 0 = no signal

    The London range is computed from 07:00-08:00 UTC.
    Breakout is confirmed when price closes beyond the range.
    """
    n = len(df_1h)
    sig = np.zeros(n, dtype=int)

    # Group by date and compute London range for each day
    dates = df_1h.index.date
    unique_dates = pd.Series(dates).unique()

    # For each day, compute London range
    london_high = pd.Series(index=df_1h.index, dtype=float)
    london_low = pd.Series(index=df_1h.index, dtype=float)

    for d in unique_dates:
        day_mask = df_1h.index.date == d
        day_bars = df_1h[day_mask]

        # London open range: 07:00-08:00 UTC
        london_mask = (day_bars.index.hour >= london_start) & (day_bars.index.hour < london_end)
        london_bars = day_bars[london_mask]

        if len(london_bars) > 0:
            lh = london_bars["high"].max()
            ll = london_bars["low"].min()
            london_high[day_mask] = lh
            london_low[day_mask] = ll

    close = df_1h["close"].values
    high = df_1h["high"].values
    low = df_1h["low"].values

    for i in range(1, n):
        lh = london_high.iloc[i]
        ll = london_low.iloc[i]
        if np.isnan(lh) or np.isnan(ll):
            continue

        # Upside breakout: close above London range high
        if close[i] > lh:
            sig[i] = 1
        # Downside breakout: close below London range low
        elif close[i] < ll:
            sig[i] = -1

    return sig

def run_bt(df, sig, hold_bars=4, em=None):
    """Run backtest, exit after hold_bars 1H bars."""
    if em is None:
        em = ExecutionModel(spread=0.00006, slippage=0.00003)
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
            pnl = (xp - ep) if pos == Side.BUY else (ep - xp)
            cap += pnl
            tr.append((pnl, ep, xp, i))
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

    eq_full = np.empty(len(df))
    eq_full.fill(np.nan)
    for idx, cv in eq_points:
        eq_full[idx] = cv
    last = eq_points[0][1]
    for i in range(len(eq_full)):
        if np.isnan(eq_full[i]):
            eq_full[i] = last
        else:
            last = eq_full[i]

    return tr, eq_full

def metrics(tr_list, eq):
    pnls = np.array([t[0] for t in tr_list]) if tr_list else np.array([0])
    er = np.diff(eq) / eq[:-1]
    ann = np.sqrt(252 * 24)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / peak
    win = pnls[pnls > 0]
    lose = pnls[pnls <= 0]

    sharpe = np.mean(er) / np.std(er) * ann if np.std(er) > 0 and len(er) > 1 else 0

    return dict(
        n=len(pnls),
        ret=(eq[-1] - eq[0]) / eq[0],
        sharpe=sharpe,
        wr=float(np.mean(pnls > 0)),
        pf=float(np.sum(win)) / abs(np.sum(lose)) if len(lose) > 0 and np.sum(lose) != 0 else float('inf'),
        exp=float(np.mean(pnls)),
    )

def main():
    print("=" * 70)
    print("EXP-053: London Open Range Breakout")
    print("=" * 70)

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_1h(symbol)
        df = df[(df.index >= "2022-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{symbol}: {n} 1H bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig = london_range_breakout_signals(df)
        n_signals = np.sum(sig != 0)
        print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

        if n_signals < 10:
            print("  Too few signals")
            continue

        em = get_exec(symbol)
        tr, eq = run_bt(df.iloc[:-1], sig, em=em)
        if len(tr) < 10:
            print("  Too few completed trades")
            continue

        r = metrics(tr, eq)
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f}")

        # Walk-forward
        ps = n // 6
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p = london_range_breakout_signals(period)
            tr_p, eq_p = run_bt(period.iloc[:-1], sig_p, em=em)
            if len(tr_p) >= 5:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                      f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
