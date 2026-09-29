#!/usr/bin/env python3
"""EXP-048: Failed Breakout Reversal — Market Structure Mechanism.

Hypothesis: When price breaks above a previous high (or below a previous low) but
then fails to hold that level, this creates an asymmetric reversal opportunity.

Key difference from EXP-046 (approach-and-reject):
- EXP-046: Price approaches the level and reverses WITHOUT breaking it
- EXP-048: Price BREAKS the level, then FAILS to hold it (closes back)

A failed breakout is a stronger signal because:
- It traps breakout traders on the wrong side
- It represents a transfer of liquidity
- Stop runs above/below the broken level fuel the reversal

Mechanism:
1. Price breaks above previous N-day high
2. Within M bars, price closes back below the breakout level
3. Enter short (reversal)
4. Measure conditional return distribution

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

def find_failed_breakouts(df, breakout_bars=5, fail_bars=3):
    """Find failed breakout events.

    A failed breakout is defined as:
    1. Price breaks above the previous breakout_bars-day high (or below the low)
    2. Within fail_bars bars AFTER the breakout, price closes back below (or above)
       the breakout level

    Signal:
    - 1 = failed upside breakout -> buy (bull trap reversed = price faked out bears)
    - -1 = failed downside breakout -> sell (bear trap reversed = price faked out bulls)
    - 0 = no signal

    IMPORTANT: The signal is generated on the confirmation bar.
    Entry is at the NEXT bar's open.
    """
    n = len(df)
    sig = np.zeros(n, dtype=int)

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    for i in range(breakout_bars + fail_bars, n):
        # Previous breakout_bars-day high/low (bars i-breakout_bars-1 to i-1)
        prev_high = np.max(high[i - breakout_bars - 1:i - 1])
        prev_low = np.min(low[i - breakout_bars - 1:i - 1])

        # Check for failed UPSIDE breakout: high[i-1] > prev_high AND close[i] < prev_high
        if high[i - 1] > prev_high and close[i] < prev_high:
            sig[i] = 1  # Buy: bull trap reversed
            continue

        # Check for failed DOWNSIDE breakout: low[i-1] < prev_low AND close[i] > prev_low
        if low[i - 1] < prev_low and close[i] > prev_low:
            sig[i] = -1  # Sell: bear trap reversed

    return sig

def run_bt(df, sig, hold_bars=5, em=DEFAULT_FX_EXECUTION):
    """Run backtest, exit after hold_bars days."""
    cap = 100000.0
    pos = None
    ep = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0

    for i in range(len(df) - hold_bars):
        # Signal from previous bar (entry at current open)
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

    # Build full equity curve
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
    ann = np.sqrt(252)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / peak
    win = pnls[pnls > 0]
    lose = pnls[pnls <= 0]

    return dict(
        n=len(pnls),
        ret=(eq[-1] - eq[0]) / eq[0],
        sharpe=np.mean(er) / np.std(er) * ann if np.std(er) > 0 else 0,
        max_dd=float(np.max(dd)) if len(dd) > 0 else 0,
        wr=float(np.mean(pnls > 0)),
        pf=float(np.sum(win)) / abs(np.sum(lose)) if len(lose) > 0 else float('inf'),
        exp=float(np.mean(pnls)),
        avg_win=float(np.mean(win)) if len(win) > 0 else 0,
        avg_loss=float(np.mean(lose)) if len(lose) > 0 else 0,
    )

def main():
    print("=" * 70)
    print("EXP-048: Failed Breakout Reversal")
    print("=" * 70)

    results = {}

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_daily(symbol)
        df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        ps = n // 6

        print(f"\n{symbol}: {n} daily bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig = find_failed_breakouts(df)
        n_signals = np.sum(sig != 0)
        print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

        if n_signals < 10:
            print("  Skipping — too few signals")
            continue

        # Full period
        tr, eq = run_bt(df.iloc[:-1], sig)
        r = metrics(tr, eq)
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f}")

        # Walk-forward
        wf_sharpes = []
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p = find_failed_breakouts(period)
            tr_p, eq_p = run_bt(period.iloc[:-1], sig_p)
            if len(tr_p) >= 5:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                      f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")
                wf_sharpes.append(r_p['sharpe'])

        results[symbol] = r
        if wf_sharpes:
            print(f"  WF avg: {np.mean(wf_sharpes):.4f}")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for sym, r in results.items():
        print(f"  {sym}: trades={r['n']} sharpe={r['sharpe']:.4f} exp={r['exp']:.6f} "
              f"wr={r['wr']:.4f}")

if __name__ == "__main__":
    main()
