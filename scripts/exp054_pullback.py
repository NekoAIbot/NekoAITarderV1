#!/usr/bin/env python3
"""EXP-054: Trend-Continuation Pullback Strategy.

Hypothesis: Price pullbacks within a sustained trend create asymmetric continuation
opportunities. Instead of predicting direction, enter only when price pulls back
to a moving average in the direction of the higher timeframe trend.

Economic rationale:
- FX markets trend for prolonged periods due to fundamental flows
- Pullbacks within trends occur when short-term traders take profit
- Entering on pullback provides better entry price than chasing trend
- No direction prediction needed — only trend state + pullback location

Mechanism:
1. Detect trend: daily close vs 20-SMA
2. Detect pullback: close < 10-SMA in uptrend (or > 10-SMA in downtrend)
3. Confirm: close > previous close (momentum resuming)
4. Enter at next open
5. Exit after 5 bars or if trend reverses

Selectivity is strict: ALL 3 conditions must be met. This means few trades
but potentially high-quality setups.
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

def load_fx_daily(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    return df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def pullback_signals(df, fast_sma=10, slow_sma=20, pullback_bars=5):
    """Generate trend-continuation pullback signals.

    Signal:
    - 1 = buy: uptrend + pullback close < fast_sMA + confirmation close > prev
    - -1 = sell: downtrend + pullback close > fast_SMA + confirmation close < prev
    - 0 = no signal

    ALL 3 conditions must be met:
    1. Trend: close > slow_sma (uptrend)
    2. Pullback: close < fast_sma (pulled back in uptrend)
    3. Confirm: close > previous close (momentum resuming)
    """
    close = df["close"].values
    n = len(df)
    sig = np.zeros(n, dtype=int)

    fast_ma = df["close"].rolling(fast_sma).mean().values
    slow_ma = df["close"].rolling(slow_sma).mean().values

    for i in range(1, n):
        if np.isnan(fast_ma[i]) or np.isnan(slow_ma[i]):
            continue

        # Uptrend + pullback + confirmation
        if close[i] > slow_ma[i] and close[i] < fast_ma[i] and close[i] > close[i - 1]:
            sig[i] = 1  # Buy pullback in uptrend
        # Downtrend + pullback + confirmation
        elif close[i] < slow_ma[i] and close[i] > fast_ma[i] and close[i] < close[i - 1]:
            sig[i] = -1  # Sell pullback in downtrend

    return sig

def run_bt(df, sig, hold_bars=5, em=None):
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
    ann = np.sqrt(252)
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
    print("EXP-054: Trend-Continuation Pullback Strategy")
    print("=" * 70)

    results = {}

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_daily(symbol)
        df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{symbol}: {n} daily bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig = pullback_signals(df)
        n_signals = np.sum(sig != 0)
        print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

        if n_signals < 5:
            print("  Too few signals")
            continue

        em = get_exec(symbol)
        tr, eq = run_bt(df.iloc[:-1], sig, em=em)
        if len(tr) < 3:
            print("  Too few completed trades")
            continue

        r = metrics(tr, eq)
        results[symbol] = r
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f}")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for sym, r in results.items():
        print(f"  {sym}: trades={r['n']} sharpe={r['sharpe']:.4f} exp={r['exp']:.6f} "
              f"wr={r['wr']:.4f}")

if __name__ == "__main__":
    main()
