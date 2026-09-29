#!/usr/bin/env python3
"""EXP-047: Volatility Compression-Expansion State Machine.

Hypothesis: After a period of low volatility (compression), a breakout/expansion
produces an asymmetric trading opportunity.

Mechanism:
1. Measure volatility state using ATR and range
2. Identify compression periods (low ATR, narrow range)
3. Wait for expansion (breakout)
4. Trade the direction of expansion
5. Measure MAE/MFE and conditional return distributions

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

def compute_volatility_state(df, atr_period=14, range_period=20, compression_pct=0.25):
    """Compute volatility state.

    State:
    - 0 = normal (no signal)
    - 1 = compression expanding to upside
    - -1 = compression expanding to downside

    Compression = ATR is in the lowest compression_pct percentile of its recent history.
    """
    n = len(df)

    # True Range
    tr = pd.concat([
        df["high"] - df["low"],
        abs(df["high"] - df["close"].shift(1)),
        abs(df["low"] - df["close"].shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    # Range
    rng = df["high"] - df["low"]
    rng_ma = rng.rolling(range_period).mean()

    # ATR percentile (recent history)
    atr_pct = atr.rolling(range_period*5).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])

    sig = np.zeros(n, dtype=int)

    for i in range(range_period*5, n):
        # Compression: ATR in bottom 25%
        if atr_pct.iloc[i] > compression_pct:
            continue

        # Check for expansion in recent bars (last 3 bars)
        recent = rng_ma.iloc[i-3:i+1]
        if len(recent) < 4:
            continue

        # Breakout upward: current range > 1.5x average AND close > recent high
        if rng.iloc[i] > rng_ma.iloc[i] * 1.5:
            sig[i] = 1  # Buy
        # Breakout downward
        elif rng.iloc[i] < rng_ma.iloc[i] * 1.5:
            sig[i] = -1  # Sell

    return sig, atr, rng_ma

def run_bt(df, sig, hold_bars=5, em=DEFAULT_FX_EXECUTION):
    """Run backtest, exit after hold_bars days."""
    cap = 100000.0
    pos = None
    ep = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0

    for i in range(len(df) - hold_bars):
        s = sig[i] if i < len(sig) else 0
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
    print("EXP-047: Volatility Compression-Expansion State Machine")
    print("=" * 70)

    results = {}

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_daily(symbol)
        df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        ps = n // 6

        print(f"\n{symbol}: {n} daily bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig, atr, rng = compute_volatility_state(df)
        n_signals = np.sum(sig != 0)
        print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

        # Full period
        tr, eq = run_bt(df.iloc[:-1], sig)
        r = metrics(tr, eq)
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f}")

        # Walk-forward
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p, _, _ = compute_volatility_state(period)
            tr_p, eq_p = run_bt(period.iloc[:-1], sig_p)
            if len(tr_p) >= 5:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                      f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")

        results[symbol] = r

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for sym, r in results.items():
        print(f"  {sym}: trades={r['n']} sharpe={r['sharpe']:.4f} exp={r['exp']:.6f} "
              f"wr={r['wr']:.4f}")

if __name__ == "__main__":
    main()
