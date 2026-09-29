#!/usr/bin/env python3
"""EXP-084: Volatility Compression -> Expansion Research.

Tests whether unusually compressed volatility contains information about
the magnitude or timing of the subsequent move.

Pre-declared parameters (NOT optimized):
- Markets: EURUSD, GBPUSD, USDJPY
- Compression: ATR(14) < 0.5 * ATR(50)
- Expansion: ATR(14) > 1.5 * ATR(50)
- Trade: enter at breakout from compression zone
- Hold: 3 days
- Costs: realistic per market

Economic rationale:
- Volatility compression reflects order-flow imbalance building up
- When compression breaks, the subsequent move tends to be larger
- This is NOT a generic Bollinger strategy — it measures whether
  compression predicts expansion magnitude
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

def compute_atr(df, period=14):
    tr = pd.concat([
        df["high"] - df["low"],
        abs(df["high"] - df["close"].shift(1)),
        abs(df["low"] - df["close"].shift(1))
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def compression_signals(df, hold_bars=3):
    """Generate volatility compression breakout signals.

    Compression: ATR(14) < 0.5 * ATR(50)
    Signal: enter when price breaks out of compression zone
    """
    atr14 = compute_atr(df, 14)
    atr50 = compute_atr(df, 50)
    compression = atr14 < 0.5 * atr50

    n = len(df)
    sig = np.zeros(n, dtype=int)

    for i in range(1, n):
        if compression.iloc[i-1]:
            # Price breaks above recent high
            if df["close"].iloc[i] > df["high"].iloc[i-1]:
                sig[i] = 1  # Buy
            # Price breaks below recent low
            elif df["close"].iloc[i] < df["low"].iloc[i-1]:
                sig[i] = -1  # Sell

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
    print("EXP-084: Volatility Compression -> Expansion")
    print("=" * 70)

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_daily(symbol)
        n = len(df)
        print(f"\n{symbol}: {n} daily bars")

        sig = compression_signals(df, hold_bars=3)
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
            sig_p = compression_signals(period, hold_bars=3)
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
