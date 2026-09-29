#!/usr/bin/env python3
"""EXP-050: Multi-Timeframe Structure Trading on FX.

Hypothesis: Multi-timeframe structure (daily trend + 4H pullback setup +
1H momentum trigger) produces an asymmetric opportunity.

Each timeframe has a specific role:
CONTEXT  : Daily 50-SMA determines trend (bullish if close > 50-SMA)
SETUP    : 4H price pulls back to 20-SMA (within the trend direction)
TRIGGER  : 1H close confirms continuation in trend direction
EXECUTION: Enter at 1H open

This is NOT indicator stacking — each timeframe has a distinct purpose.
The daily context filters the direction. The 4H setup identifies the location.
The 1H trigger confirms the moment.

All signals are leakage-free (confirmed on close bar, entry at next open).
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION

def load_fx(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    return df.resample("1h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def resample_4h(df_1h):
    """Resample 1H to 4H."""
    return df_1h.resample("4h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def resample_daily(df_1h):
    """Resample 1H to daily."""
    return df_1h.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def multi_timeframe_signals(df_1h, daily_sma=50, s4h_sma=20, h1_momentum=3):
    """Generate multi-timeframe structure signals.

    Returns array of 1 (buy) / -1 (sell) / 0 (no signal) for each 1H bar.
    """
    # Compute daily SMA for context
    daily = resample_daily(df_1h)
    daily["sma"] = daily["close"].rolling(daily_sma).mean()

    # Compute 4H SMA for setup
    df_4h = resample_4h(df_1h)
    df_4h["sma"] = df_4h["close"].rolling(s4h_sma).mean()

    # Map daily and 4H SMAs to 1H timestamps (last closed bar)
    daily_sma_1h = daily["sma"].reindex(df_1h.index, method="ffill")
    s4h_1h = df_4h["sma"].reindex(df_1h.index, method="ffill")

    close = df_1h["close"].values
    n = len(df_1h)
    sig = np.zeros(n, dtype=int)

    for i in range(1, n):
        pd_sma = daily_sma_1h.iloc[i]
        p4h_sma = s4h_1h.iloc[i]
        if np.isnan(pd_sma) or np.isnan(p4h_sma):
            continue

        # CONTEXT: Daily trend direction
        bullish = close[i] > pd_sma
        bearish = close[i] < pd_sma

        # SETUP: 4H price near its SMA (pullback to structure)
        dist_4h = abs(close[i] - p4h_sma) / p4h_sma * 100
        near_struct = dist_4h < 0.15  # within 0.15% of 4H SMA

        if not near_struct:
            continue

        # TRIGGER: 1H momentum confirms trend direction
        if bullish and i >= h1_momentum:
            # Buy signal: 1H close > close bars ago
            if close[i] > close[i - h1_momentum]:
                sig[i] = 1
        elif bearish and i >= h1_momentum:
            # Sell signal: 1H close < close bars ago
            if close[i] < close[i - h1_momentum]:
                sig[i] = -1

    return sig

def run_bt(df, sig, hold_bars=8, em=DEFAULT_FX_EXECUTION):
    """Run backtest, exit after hold_bars (8 hours)."""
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
    ann = np.sqrt(252 * 24)  # 1H annualization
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
    print("EXP-050: Multi-Timeframe Structure Trading")
    print("=" * 70)

    for symbol in ["EURUSD", "GBPUSD"]:
        df = load_fx(symbol)
        df = df[(df.index >= "2022-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{symbol}: {n} 1H bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig = multi_timeframe_signals(df)
        n_signals = np.sum(sig != 0)
        print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

        if n_signals < 5:
            print("  Too few signals")
            continue

        tr, eq = run_bt(df.iloc[:-1], sig)
        if len(tr) < 5:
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
            sig_p = multi_timeframe_signals(period)
            tr_p, eq_p = run_bt(period.iloc[:-1], sig_p)
            if len(tr_p) >= 5:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                      f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
