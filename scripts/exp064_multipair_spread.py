#!/usr/bin/env python3
"""EXP-064: Cross-Pair Spread Mean Reversion — Multi-Pair Validation.

Tests the EXP-063 cross-pair spread methodology across all available FX pair
combinations to determine whether the edge is specific to EURUSD/GBPUSD or
a broader phenomenon.

Pairs tested:
- EURUSD/GBPUSD (repeat for consistency check)
- EURUSD/USDCHF
- GBPUSD/USDCHF
- AUDUSD/EURUSD
- USDCHF/USDJPY (JPY cross)

If multiple pairs show consistent walk-forward performance, the edge is
robust. If only EURUSD/GBPUSD shows it, the result is likely overfit.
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

def compute_spread(df1, df2):
    """Compute log spread: log(close1 / close2)"""
    common_idx = df1.index.intersection(df2.index)
    s = np.log(df1.loc[common_idx, "close"] / df2.loc[common_idx, "close"])
    return s, common_idx

def spread_signals(spread, sma_period=60, threshold=2.0):
    """Generate spread mean-reversion signals."""
    sma = spread.rolling(sma_period).mean()
    std = spread.rolling(sma_period).std()
    sig = np.zeros(len(spread), dtype=int)
    for i in range(sma_period, len(spread)):
        if np.isnan(sma.iloc[i]) or np.isnan(std.iloc[i]) or std.iloc[i] == 0:
            continue
        if spread.iloc[i] > sma.iloc[i] + threshold * std.iloc[i]:
            sig[i] = -1
        elif spread.iloc[i] < sma.iloc[i] - threshold * std.iloc[i]:
            sig[i] = 1
    return sig

def run_pair_bt(df1, df2, sig, hold_bars=5, em1=None, em2=None):
    """Run pairs backtest with equal capital allocation per leg."""
    if em1 is None:
        em1 = get_exec("EURUSD")
    if em2 is None:
        em2 = get_exec("GBPUSD")

    cap = 100000.0
    pos = 0  # 0=no position, 1=buy spread, -1=sell spread
    ep1 = ep2 = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0
    n = min(len(df1), len(df2), len(sig))

    for i in range(n - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        ch = False

        if pos != 0 and bh >= hold_bars:
            op1 = df1.iloc[i]["open"]
            op2 = df2.iloc[i]["open"]
            if pos == 1:  # Was long spread: long df1, short df2
                xp1 = em1.get_fill_price(op1, Side.SELL, False)
                xp2 = em2.get_fill_price(op2, Side.BUY, False)
                pnl = (xp1 - ep1) + (ep2 - xp2)
            else:  # Was short spread: short df1, long df2
                xp1 = em1.get_fill_price(op1, Side.BUY, False)
                xp2 = em2.get_fill_price(op2, Side.SELL, False)
                pnl = (ep1 - xp1) + (xp2 - ep2)
            cap += pnl
            tr.append(pnl)
            pos = 0; bh = 0; ch = True

        if pos == 0 and s != 0:
            op1 = df1.iloc[i]["open"]
            op2 = df2.iloc[i]["open"]
            if s == 1:  # Buy spread: long df1, short df2
                ep1 = em1.get_fill_price(op1, Side.BUY, True)
                ep2 = em2.get_fill_price(op2, Side.SELL, True)
            else:  # Sell spread
                ep1 = em1.get_fill_price(op1, Side.SELL, True)
                ep2 = em2.get_fill_price(op2, Side.BUY, True)
            pos = s; bh = 0; ch = True

        if pos != 0:
            bh += 1

        if ch:
            eq_points.append((i, cap))

    eq = np.empty(n)
    eq.fill(np.nan)
    for idx, cv in eq_points:
        if idx < n:
            eq[idx] = cv
    last = eq_points[0][1]
    for i in range(len(eq)):
        if np.isnan(eq[i]):
            eq[i] = last
        else:
            last = eq[i]
    return tr, eq, n

def metrics(tr_list, eq):
    pnls = np.array(tr_list) if tr_list else np.array([0])
    equity = np.array(eq)
    er = np.diff(equity) / equity[:-1]
    ann = np.sqrt(252)
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / peak
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]

    sharpe = np.mean(er) / np.std(er) * ann if np.std(er) > 0 and len(er) > 1 else 0
    return dict(
        n=len(pnls),
        ret=(equity[-1] - equity[0]) / equity[0],
        sharpe=sharpe,
        wr=float(np.mean(pnls > 0)),
        pf=float(wins.sum()) / abs(losses.sum()) if len(losses) > 0 and losses.sum() != 0 else float('inf'),
        exp=float(np.mean(pnls)),
        max_dd=float(np.max(dd)) if len(dd) > 0 else 0,
    )

def test_pair(sym1, sym2):
    """Test a single pair combination."""
    df1 = load_fx_daily(sym1)
    df2 = load_fx_daily(sym2)

    # Align
    common_idx = df1.index.intersection(df2.index)
    if len(common_idx) < 500:
        return None

    df1 = df1.loc[common_idx]
    df2 = df2.loc[common_idx]

    spread, _ = compute_spread(df1, df2)
    sig = spread_signals(spread)
    n_signals = np.sum(sig != 0)
    if n_signals < 5:
        return None

    em1 = get_exec(sym1)
    em2 = get_exec(sym2)
    tr, eq, n = run_pair_bt(df1, df2, sig, em1=em1, em2=em2)
    if len(tr) < 3:
        return None

    r = metrics(tr, eq)

    # Walk-forward
    ps = n // 6
    wf_sharpes = []
    for p in range(6):
        s = p * ps
        e = (p + 1) * ps if p < 5 else n
        period_df1 = df1.iloc[s:e]
        period_df2 = df2.iloc[s:e]
        period_spread, _ = compute_spread(period_df1, period_df2)
        sig_p = spread_signals(period_spread)
        tr_p, eq_p, n_p = run_pair_bt(period_df1, period_df2, sig_p, em1=em1, em2=em2)
        if len(tr_p) >= 2:
            r_p = metrics(tr_p, eq_p)
            wf_sharpes.append(r_p['sharpe'])

    r['wf_avg'] = np.mean(wf_sharpes) if wf_sharpes else 0
    r['wf_sharpes'] = wf_sharpes
    r['n_signals'] = n_signals
    return r

def main():
    print("=" * 70)
    print("EXP-064: Cross-Pair Spread Mean Reversion — Multi-Pair Validation")
    print("=" * 70)

    pairs = [
        ("EURUSD", "GBPUSD"),
        ("EURUSD", "USDCHF"),
        ("GBPUSD", "USDCHF"),
        ("EURUSD", "USDJPY"),
        ("GBPUSD", "USDJPY"),
        ("USDCHF", "USDJPY"),
        ("AUDUSD", "EURUSD"),
        ("AUDUSD", "GBPUSD"),
    ]

    results = {}
    for sym1, sym2 in pairs:
        print(f"\n{sym1}/{sym2}:")
        r = test_pair(sym1, sym2)
        if r is None:
            print(f"  Insufficient data or signals")
            continue

        results[f"{sym1}/{sym2}"] = r
        print(f"  Signals: {r['n_signals']} | Trades: {r['n']}")
        print(f"  Full: ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f}")
        print(f"  WF avg: {r['wf_avg']:.4f} | WF sharpes: {[round(s,2) for s in r['wf_sharpes']]}")
        print(f"  Max DD: {r['max_dd']:.4f}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if results:
        n_positive = sum(1 for r in results.values() if r['sharpe'] > 0)
        n_total = len(results)
        avg_sharpe = np.mean([r['sharpe'] for r in results.values()])
        avg_wf = np.mean([r['wf_avg'] for r in results.values()])
        print(f" Pairs tested: {n_total}")
        print(f" Positive full-period Sharpe: {n_positive}/{n_total}")
        print(f" Avg full-period Sharpe: {avg_sharpe:.4f}")
        print(f" Avg walk-forward Sharpe: {avg_wf:.4f}")

        for name, r in results.items():
            status = "POSITIVE" if r['sharpe'] > 0 else "NEGATIVE"
            print(f"  {name}: {status} (Sharpe={r['sharpe']:.4f}, WF={r['wf_avg']:.4f})")
    else:
        print(" No pairs produced sufficient results.")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
