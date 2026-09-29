#!/usr/bin/env python3
"""EXP-049: Gold 1H — Daily Range Breakout and Reversal.

Hypothesis: On 1H timeframe, a breakout beyond the previous day's high/low
produces an asymmetric opportunity.

Tests TWO fundamentally different strategies:
A. Breakout momentum: price breaks above prev day high -> BUY continuation
B. Breakout failure: price breaks above prev day high but fails to hold -> SELL reversal

All signals are leakage-free (confirmed on close bar, entry at next open).
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION

def load_gold_1h():
    p = Path("data/raw/xauusd/GC=F_1h_yfinance.csv")
    df = pd.read_csv(p, parse_dates=["Datetime"])
    df = df.rename(columns={"Datetime": "timestamp"})
    df = df.set_index("timestamp").sort_index()
    # Resample to clean 1H
    df = df.resample("1h").agg({"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}).dropna()
    return df

def compute_daily_levels(df_1h):
    """Compute previous day high/low from 1H data."""
    daily = df_1h.resample("1D").agg({"High":"max","Low":"min","Close":"last","Open":"first"}).dropna()
    prev_high = daily["High"].shift(1)
    prev_low = daily["Low"].shift(1)
    return prev_high, prev_low, daily

def breakout_signals(df_1h, hold_bars=4):
    """Generate breakout momentum and reversal signals.

    Strategy A (Momentum): Price breaks above prev day high -> BUY
    Strategy B (Reversal/Failure): Price breaks above prev day high but closes below -> SELL

    Returns:
        sig_momentum: array of 1 (buy) / -1 (sell) / 0 (no signal) for momentum strategy
        sig_reversal: array of 1 (buy) / -1 (sell) / 0 (no signal) for reversal strategy
    """
    prev_high, prev_low, daily = compute_daily_levels(df_1h)

    # Map daily levels to 1H timestamps
    # Each 1H bar belongs to a trading day; use the prior COMPLETED day's high/low
    dates = df_1h.index.date
    unique_dates = pd.Series(dates).unique()

    # For each 1h bar, find the previous completed trading day
    prev_day_map = {}
    for i in range(1, len(unique_dates)):
        prev_day_map[unique_dates[i]] = unique_dates[i-1]

    # Create series of prev day high/low for each 1h bar
    ph_series = pd.Series(index=df_1h.index, dtype=float)
    pl_series = pd.Series(index=df_1h.index, dtype=float)
    for d, prev_d in prev_day_map.items():
        if prev_d in daily.index.date:
            ph = daily.loc[daily.index.date == prev_d, "High"].values[0]
            pl = daily.loc[daily.index.date == prev_d, "Low"].values[0]
            mask = df_1h.index.date == d
            ph_series[mask] = ph
            pl_series[mask] = pl

    sig_mom = np.zeros(len(df_1h), dtype=int)
    sig_rev = np.zeros(len(df_1h), dtype=int)

    close = df_1h["Close"].values
    high = df_1h["High"].values
    low = df_1h["Low"].values

    for i in range(1, len(df_1h)):
        if np.isnan(ph_series.iloc[i]):
            continue

        ph = ph_series.iloc[i]
        pl = pl_series.iloc[i]

        # Upside breakout
        if high[i] > ph:
            if close[i] > ph:
                # Momentum: breakout holds -> BUY
                sig_mom[i] = 1
            else:
                # Reversal: breakout failed -> SELL
                sig_rev[i] = -1

        # Downside breakout
        if low[i] < pl:
            if close[i] < pl:
                # Momentum: breakout holds -> SELL
                sig_mom[i] = -1
            else:
                # Reversal: breakout failed -> BUY
                sig_rev[i] = 1

    return sig_mom, sig_rev

def run_bt(df, sig, hold_bars=4, em=DEFAULT_FX_EXECUTION):
    """Run backtest, exit after hold_bars 1H bars."""
    cap = 100000.0
    pos = None
    ep = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0

    for i in range(len(df) - hold_bars):
        # Signal from previous bar (entry at current open)
        s = sig[i - 1] if i > 0 else 0
        op = df.iloc[i]["Open"]
        ch = False

        if pos is not None and bh >= hold_bars:
            xs = Side.SELL if pos == Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i]["Open"], xs, False)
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
    ann = np.sqrt(252 * 24)  # 1H annualization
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
        avg_win=float(np.mean(win)) if len(win) > 0 else 0,
        avg_loss=float(np.mean(lose)) if len(lose) > 0 else 0,
    )

def main():
    print("=" * 70)
    print("EXP-049: Gold 1H Daily Range Breakout")
    print("=" * 70)

    df = load_gold_1h()
    df = df[(df.index >= "2024-01-01") & (df.index <= "2025-06-30")]
    n = len(df)
    print(f"Data: {n} 1H bars | {df.index[0]} to {df.index[-1]}")

    sig_mom, sig_rev = breakout_signals(df)
    print(f"Momentum signals: {np.sum(sig_mom != 0)}")
    print(f"Reversal signals: {np.sum(sig_rev != 0)}")

    # Test both strategies
    for name, sig in [("MOMENTUM", sig_mom), ("REVERSAL", sig_rev)]:
        print(f"\n--- {name} ---")
        tr, eq = run_bt(df.iloc[:-1], sig)
        if len(tr) < 10:
            print("  Too few trades")
            continue
        r = metrics(tr, eq)
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.4f} maxdd={r['max_dd']:.4f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
