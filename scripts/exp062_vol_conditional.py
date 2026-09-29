#!/usr/bin/env python3
"""EXP-062: Volatility-Conditional Selective Trading.

Hypothesis: A base momentum entry signal produces trades with different
expected outcomes depending on the volatility regime. By selecting only trades
that occur after volatility compression, the overall expectancy improves beyond
the base signal alone.

Economic rationale:
- Volatility compression reflects order-flow imbalance building up
- After compression, price tends to move with purpose
- Filtering trades to post-compression environments selects for setups
  with better momentum characteristics
- This is NOT regime classification with different models — it's a simple
  ONE-bit filter on a base signal.

Mechanism:
1. Base signal: 20-period SMA slope positive -> BUY, negative -> SELL
2. Volatility compression: ATR(14) is in bottom 30% of 100-period range
3. Trade only when BOTH conditions: momentum signal AND prior compression
4. Entry at next open, exit after 5 days

Selectivity is key. This tests whether filtering improves a weak entry.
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
    return df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()

def compute_atr(df, period=14):
    tr = pd.concat([
        df["high"] - df["low"],
        abs(df["high"] - df["close"].shift(1)),
        abs(df["low"] - df["close"].shift(1))
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def vol_conditional_signals(df, atr_period=14, vol_lookback=100, compression_pct=0.30, mom_period=20):
    """Generate volatility-conditional momentum signals.

    Base signal: SMA(20) slope positive -> BUY, negative -> SELL
    Volatility filter: ATR(14) in bottom compression_pct of vol_lookback range

    Trade only when BOTH conditions are met.
    """
    close = df["close"]
    atr = compute_atr(df, atr_period)

    # Base momentum signal
    sma = close.rolling(mom_period).mean()
    sma_slope = sma.diff()
    base_sig = np.zeros(len(df), dtype=int)
    base_sig[sma_slope > 0] = 1
    base_sig[sma_slope < 0] = -1

    # Volatility compression filter (ONE bit: compressed or not)
    vol_low = atr.rolling(vol_lookback).min()
    vol_high = atr.rolling(vol_lookback).max()
    vol_range = vol_high - vol_low
    vol_pct = (atr - vol_low) / vol_range
    compressed = vol_pct < compression_pct

    # Combined signal: base momentum AND prior volatility compression
    sig = np.zeros(len(df), dtype=int)
    for i in range(1, len(df)):
        if base_sig[i] != 0 and compressed.iloc[i]:
            sig[i] = base_sig[i]

    return sig, base_sig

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
    )

def main():
    print("=" * 70)
    print("EXP-062: Volatility-Conditional Selective Trading")
    print("=" * 70)

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_daily(symbol)
        df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{symbol}: {n} daily bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig, base_sig = vol_conditional_signals(df)
        n_base = np.sum(base_sig != 0)
        n_selective = np.sum(sig != 0)
        print(f"  Base signals: {n_base} | After vol filter: {n_selective}")

        em = get_exec(symbol)

        # Base (unfiltered) backtest
        tr_base, eq_base = run_bt(df.iloc[:-1], base_sig, em=em)
        if len(tr_base) >= 5:
            r_base = metrics(tr_base, eq_base)
            print(f"  BASE: trades={r_base['n']} sharpe={r_base['sharpe']:.4f} "
                  f"wr={r_base['wr']:.4f} pf={r_base['pf']:.4f} exp={r_base['exp']:.6f}")
        else:
            print(f"  BASE: only {len(tr_base)} trades — too few")
            r_base = None

        # Filtered backtest
        tr, eq = run_bt(df.iloc[:-1], sig, em=em)
        if len(tr) >= 3:
            r = metrics(tr, eq)
            print(f"  FILTERED: trades={r['n']} sharpe={r['sharpe']:.4f} "
                  f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f}")

            # Improvement
            if r_base and r_base['n'] >= 5:
                print(f"  Improvement: trades {r_base['n']}->{r['n']} "
                      f"sharpe {r_base['sharpe']:.4f}->{r['sharpe']:.4f} "
                      f"wr {r_base['wr']:.4f}->{r['wr']:.4f} "
                      f"pf {r_base['pf']:.4f}->{r['pf']:.4f}")
        else:
            print(f"  FILTERED: only {len(tr)} trades — too few")
            r = None

        # Walk-forward for filtered
        ps = n // 6
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p, _ = vol_conditional_signals(period)
            tr_p, eq_p = run_bt(period.iloc[:-1], sig_p, em=em)
            if len(tr_p) >= 2:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                      f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
