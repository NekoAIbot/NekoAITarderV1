#!/usr/bin/env python3
"""EXP-051: Mean Reversion with ATR-Normalized Displacement.

Hypothesis: When price moves > 2 ATR away from its 20-bar SMA,
the subsequent return distribution favors reversion.

Key design:
- 15m timeframe (intraday focus)
- Displacement = (close - SMA(20)) / ATR(14)
- Trade only when |displacement| > 2.0 (extreme displacement)
- Mean reversion: +2 ATR -> SELL, -2 ATR -> BUY
- Entry at next open, exit after 8 bars (~2 hours)

This is NOT RSI or generic indicator stacking. It measures:
"After THIS specific type of abnormal displacement, what happens next?"
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side

# JPY pairs: 1 pip = 0.01, so 0.5 pip spread = 0.005
# Non-JPY pairs: 1 pip = 0.0001, so 0.5 pip spread = 0.00005
JPY_SYMBOLS = {"USDJPY", "EURJPY", "GBPJPY"}
def get_exec(symbol):
    if symbol in JPY_SYMBOLS:
        return ExecutionModel(spread=0.006, slippage=0.003)  # 0.6 pip spread + 0.3 pip slippage
    return ExecutionModel(spread=0.00006, slippage=0.00003)  # 0.6 pip spread + 0.3 pip slippage

def load_fx_15m(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    return df.resample("15min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def atr_normalized_displacement(df, sma_period=20, atr_period=14):
    """Compute ATR-normalized displacement from SMA.

    displacement = (close - SMA(sma_period)) / ATR(atr_period)
    """
    sma = df["close"].rolling(sma_period).mean()
    tr = pd.concat([
        df["high"] - df["low"],
        abs(df["high"] - df["close"].shift(1)),
        abs(df["low"] - df["close"].shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()
    disp = (df["close"] - sma) / atr
    return disp, sma, atr

def mean_reversion_signals(df, threshold=2.0):
    """Generate mean reversion signals based on ATR displacement.

    Signal:
    - 1 = buy (displacement < -threshold, expect reversion up)
    - -1 = sell (displacement > threshold, expect reversion down)
    - 0 = no signal
    """
    disp, _, _ = atr_normalized_displacement(df)
    n = len(df)
    sig = np.zeros(n, dtype=int)

    for i in range(1, n):
        d = disp.iloc[i]
        if np.isnan(d):
            continue
        if d > threshold:
            sig[i] = -1  # Sell: expect reversion down
        elif d < -threshold:
            sig[i] = 1  # Buy: expect reversion up

    return sig

def run_bt(df, sig, hold_bars=8, em=None):
    """Run backtest, exit after hold_bars 15m bars."""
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
    ann = np.sqrt(252 * 96)  # 15m annualization (96 bars/day)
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
    print("EXP-051: Mean Reversion with ATR-Normalized Displacement")
    print("=" * 70)

    results = {}
    timers = []

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_15m(symbol)
        # Use recent 2 years
        df = df[(df.index >= "2023-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{symbol}: {n} 15m bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig = mean_reversion_signals(df)
        n_signals = np.sum(sig != 0)
        print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

        if n_signals < 20:
            print("  Too few signals")
            continue

        em = get_exec(symbol)
        tr, eq = run_bt(df.iloc[:-1], sig, em=em)
        if len(tr) < 10:
            print("  Too few completed trades")
            continue

        r = metrics(tr, eq)
        results[symbol] = r
        print(f"  Full: trades={r['n']} ret={r['ret']:.6f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f}")

        # Walk-forward
        ps = n // 6
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p = mean_reversion_signals(period)
            tr_p, eq_p = run_bt(period.iloc[:-1], sig_p, em=em)
            if len(tr_p) >= 5:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                      f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for sym, r in results.items():
        print(f"  {sym}: trades={r['n']} sharpe={r['sharpe']:.4f} exp={r['exp']:.6f} "
              f"wr={r['wr']:.4f}")

if __name__ == "__main__":
    main()
