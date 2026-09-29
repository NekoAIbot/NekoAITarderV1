#!/usr/bin/env python3
"""EXP-059: New York Close Reversal — End-of-Day Position Squaring.

Hypothesis: The New York close (16:00 UTC) triggers end-of-day position squaring.
Price extremes formed during the NY session tend to reverse in the final hour
as traders close positions.

Economic rationale:
- Institutional traders square positions before the day ends
- Stop runs and liquidity sweeps near the close create temporary extremes
- These extremes tend to revert as positions are closed
- This is a structural event, not a direction prediction

Mechanism:
1. Identify NY session high/low (13:00-16:00 UTC)
2. In the final hour (15:00-16:00 UTC), check if price is near the session extreme
3. If near the high: SELL (expect reversal down)
4. If near the low: BUY (expect reversal up)
5. Exit at end of day or after 2 bars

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
    return df.resample("1h").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()

def ny_close_reversal_signals(df_1h, ny_start=13, ny_end=16, reversal_bars=2):
    """Generate NY close reversal signals.

    For each day:
    1. Compute NY session high/low (13:00-16:00 UTC)
    2. In the final hour (15:00-16:00 UTC), check if price is near the extreme
    3. Signal reversal: near high -> SELL, near low -> BUY
    4. Enter at next bar open, exit after reversal_bars
    """
    n = len(df_1h)
    sig = np.zeros(n, dtype=int)

    dates = df_1h.index.date
    unique_dates = pd.Series(dates).unique()

    for d in unique_dates:
        day_mask = df_1h.index.date == d
        day_bars = df_1h[day_mask]

        # NY session: 13:00-16:00 UTC
        ny_mask = (day_bars.index.hour >= ny_start) & (day_bars.index.hour < ny_end)
        ny_bars = day_bars[ny_mask]

        if len(ny_bars) < 2:
            continue

        ny_high = ny_bars["high"].max()
        ny_low = ny_bars["low"].min()

        # Check bars in the final hour (15:00-16:00 UTC)
        final_mask = (day_bars.index.hour >= ny_end - 1) & (day_bars.index.hour < ny_end)
        final_bars = day_bars[final_mask]

        for idx, bar in final_bars.iterrows():
            # Near NY high -> SELL
            if bar["close"] > ny_high * 0.999:
                sig[df_1h.index.get_loc(idx)] = -1
            # Near NY low -> BUY
            elif bar["close"] < ny_low * 1.001:
                sig[df_1h.index.get_loc(idx)] = 1

    return sig

def run_bt(df, sig, hold_bars=2, em=None):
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
    sortino = np.mean(er) / np.std(er[er < 0]) * ann if len(er[er < 0]) > 0 and np.std(er[er < 0]) > 0 else 0

    return dict(
        n=len(pnls),
        ret=(eq[-1] - eq[0]) / eq[0],
        sharpe=sharpe,
        sortino=sortino,
        max_dd=float(np.max(dd)) if len(dd) > 0 else 0,
        wr=float(np.mean(pnls > 0)),
        pf=float(np.sum(win)) / abs(np.sum(lose)) if len(lose) > 0 and np.sum(lose) != 0 else float('inf'),
        exp=float(np.mean(pnls)),
    )

def main():
    print("=" * 70)
    print("EXP-059: New York Close Reversal")
    print("=" * 70)

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_1h(symbol)
        df = df[(df.index >= "2022-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{symbol}: {n} 1H bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig = ny_close_reversal_signals(df)
        n_signals = np.sum(sig != 0)
        print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

        if n_signals < 5:
            print("  Too few signals")
            continue

        em = get_exec(symbol)
        tr, eq = run_bt(df.iloc[:-1], sig, em=em)
        if len(tr) < 5:
            print("  Too few completed trades")
            continue

        r = metrics(tr, eq)
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f}")

        # Walk-forward
        ps = n // 6
        wf_sharpes = []
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p = ny_close_reversal_signals(period)
            tr_p, eq_p = run_bt(period.iloc[:-1], sig_p, em=em)
            if len(tr_p) >= 3:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                      f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")
                wf_sharpes.append(r_p['sharpe'])

        if wf_sharpes:
            print(f"  WF avg: {np.mean(wf_sharpes):.4f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
