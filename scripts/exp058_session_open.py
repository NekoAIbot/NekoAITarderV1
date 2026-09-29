#!/usr/bin/env python3
"""EXP-058: Session Open Momentum Persistence — Event-Driven Structure.

Hypothesis: The first 30 minutes of London and New York session opens establish
a directional impulse that persists for 2-3 hours. This is a structural event, not
a direction prediction.

Economic rationale:
- London and NY opens concentrate institutional order flow
- The first 30 minutes establish the session's directional intent
- This bias tends to persist during active trading hours
- Algorithmic execution patterns cluster around session opens

Mechanism:
1. London impulse (07:00-07:30 UTC): close vs open
2. NY impulse (13:00-13:30 UTC): close vs open
3. If impulse is positive: BUY at session open + 30min, hold 2 hours
4. If impulse is negative: SELL at session open + 30min, hold 2 hours

No lookahead. No indicator stacking. Pure event-driven structural analysis.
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

def session_open_signals(df_1h, impulse_bars=2, hold_bars=2):
    """Generate session open momentum persistence signals.

    London open impulse: bars at hours 7-8 (07:00-08:00 UTC)
    NY open impulse: bars at hours 13-14 (13:00-14:00 UTC)

    Signal logic:
    - If close[impulse_end] > open[impulse_start]: BUY (upward momentum)
    - If close[impulse_end] < open[impulse_start]: SELL (downward momentum)
    - Enter at the bar AFTER impulse is measured
    - Exit after hold_bars

    All signals are leakage-free: impulse measured on prior bars, entry at next open.
    """
    n = len(df_1h)
    sig = np.zeros(n, dtype=int)

    for i in range(impulse_bars, n):
        hour = df_1h.index[i].hour

        # London open: impulse from hour 7 to 8
        if hour == impulse_bars + 7:  # ~09:00 UTC (after 07:00-08:00 impulse)
            open_val = df_1h.iloc[i - impulse_bars]["open"]
            close_val = df_1h.iloc[i - 1]["close"]
            if close_val > open_val:
                sig[i] = 1  # Buy
            elif close_val < open_val:
                sig[i] = -1  # Sell

        # NY open: impulse from hour 13 to 14
        elif hour == impulse_bars + 13:  # ~15:00 UTC (after 13:00-14:00 impulse)
            open_val = df_1h.iloc[i - impulse_bars]["open"]
            close_val = df_1h.iloc[i - 1]["close"]
            if close_val > open_val:
                sig[i] = 1  # Buy
            elif close_val < open_val:
                sig[i] = -1  # Sell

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
    print("EXP-058: Session Open Momentum Persistence")
    print("=" * 70)

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_1h(symbol)
        df = df[(df.index >= "2022-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{symbol}: {n} 1H bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig = session_open_signals(df)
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
            sig_p = session_open_signals(period)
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
