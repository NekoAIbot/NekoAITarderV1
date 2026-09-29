#!/usr/bin/env python3
"""EXP-075: Walk-Forward Validation of EURUSD/USDJPY 3.0 Std Dislocation.

Tests whether the large edge discovered in EXP-074 survives:
- Walk-forward validation (6 periods)
- Cost sensitivity
- Placebo tests
- Time-to-mean-reversion analysis
- Asymmetry analysis

Pre-declared parameters (NOT optimized):
- Pair: EURUSD/USDJPY
- Threshold: 3.0 std
- SMA window: 60 days
- Hold: 5 days
- Costs: realistic per market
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
    common_idx = df1.index.intersection(df2.index)
    s = np.log(df1.loc[common_idx, "close"] / df2.loc[common_idx, "close"])
    return s, common_idx, df1.loc[common_idx], df2.loc[common_idx]

def generate_signals(spread, threshold=3.0, sma_period=60):
    sma = spread.rolling(sma_period).mean()
    std = spread.rolling(sma_period).std()
    z = (spread - sma) / std
    sig = np.zeros(len(spread), dtype=int)
    sig[z > threshold] = -1
    sig[z < -threshold] = 1
    return sig

def run_pair_bt(e, g, sig, hold_bars=5, em_e=None, em_g=None):
    if em_e is None:
        em_e = get_exec("EURUSD")
    if em_g is None:
        em_g = get_exec("USDJPY")

    cap = 100000.0
    pos = 0
    tr = []
    eq_points = [(0, cap)]
    bh = 0
    n = min(len(e), len(g), len(sig))

    for i in range(n - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        ch = False

        if pos != 0 and bh >= hold_bars:
            op_e = e.iloc[i]["open"]
            op_g = g.iloc[i]["open"]
            if pos == 1:
                xp_e = em_e.get_fill_price(op_e, Side.SELL, False)
                xp_g = em_g.get_fill_price(op_g, Side.BUY, False)
                # EURUSD PnL in USD: (price_change) * notional
                pnl_e = (xp_e - entry_e) * 100000
                # USDJPY PnL in USD: (price_change) * notional / exit_price
                pnl_g = (entry_g - xp_g) * 100000 / xp_g
                pnl = pnl_e + pnl_g
            else:
                xp_e = em_e.get_fill_price(op_e, Side.BUY, False)
                xp_g = em_g.get_fill_price(op_g, Side.SELL, False)
                pnl_e = (entry_e - xp_e) * 100000
                pnl_g = (xp_g - entry_g) * 100000 / xp_g
                pnl = pnl_e + pnl_g
            cap += pnl
            tr.append(pnl)
            pos = 0; bh = 0; ch = True

        if pos == 0 and s != 0:
            op_e = e.iloc[i]["open"]
            op_g = g.iloc[i]["open"]
            if s == 1:
                entry_e = em_e.get_fill_price(op_e, Side.BUY, True)
                entry_g = em_g.get_fill_price(op_g, Side.SELL, True)
            else:
                entry_e = em_e.get_fill_price(op_e, Side.SELL, True)
                entry_g = em_g.get_fill_price(op_g, Side.BUY, True)
            pos = s; bh = 0; ch = True

        if pos != 0: bh += 1
        if ch: eq_points.append((i, cap))

    eq = np.empty(n); eq.fill(np.nan)
    for idx, cv in eq_points:
        if idx < n: eq[idx] = cv
    last = eq_points[0][1]
    for i in range(len(eq)):
        if np.isnan(eq[i]): eq[i] = last
        else: last = eq[i]
    return tr, eq, n

def metrics(tr_list, eq):
    pnls = np.array(tr_list) if tr_list else np.array([0])
    equity = np.array(eq)
    er = np.diff(equity) / equity[:-1]
    ann = np.sqrt(252)
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / peak
    wins = pnls[pnls > 0]; losses = pnls[pnls <= 0]
    sharpe = np.mean(er) / np.std(er) * ann if np.std(er) > 0 and len(er) > 1 else 0
    return dict(
        n=len(pnls), ret=(equity[-1]-equity[0])/equity[0], sharpe=sharpe,
        wr=float(np.mean(pnls>0)),
        pf=float(wins.sum())/abs(losses.sum()) if len(losses)>0 and losses.sum()!=0 else float('inf'),
        exp=float(np.mean(pnls)), max_dd=float(np.max(dd)) if len(dd)>0 else 0,
    )

def main():
    print("=" * 70)
    print("EXP-075: Walk-Forward Validation EURUSD/USDJPY 3.0 Std")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")
    spread, common_idx, e, g = compute_spread(eurusd, usdjpy)
    n = len(spread)

    print(f"\nData: {n} daily bars | {common_idx[0].date()} to {common_idx[-1].date()}")

    # Full period
    sig = generate_signals(spread, threshold=3.0)
    n_signals = np.sum(sig != 0)
    print(f"Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

    em_e = get_exec("EURUSD")
    em_g = get_exec("USDJPY")

    tr, eq, n_trades = run_pair_bt(e, g, sig, em_e=em_e, em_g=em_g)
    r = metrics(tr, eq)
    print(f"\nFull: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
          f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp=${r['exp']:.2f} maxdd={r['max_dd']:.4f}")

    # Walk-forward
    print("\n" + "=" * 70)
    print("WALK-FORWARD VALIDATION")
    print("=" * 70)
    ps = n // 6
    wf_sharpes = []
    for p in range(6):
        s = p * ps
        e_end = (p + 1) * ps if p < 5 else n
        period_e = e.iloc[s:e_end]
        period_g = g.iloc[s:e_end]
        period_spread = np.log(period_e["close"] / period_g["close"])
        sig_p = generate_signals(period_spread, threshold=3.0)
        tr_p, eq_p, n_p = run_pair_bt(period_e, period_g, sig_p, em_e=em_e, em_g=em_g)
        if len(tr_p) >= 1:
            r_p = metrics(tr_p, eq_p)
            print(f"  P{p+1} ({period_e.index[0].date()} to {period_e.index[-1].date()}): "
                  f"trades={r_p['n']} sharpe={r_p['sharpe']:+.4f} exp=${r_p['exp']:.2f}")
            wf_sharpes.append(r_p['sharpe'])
        else:
            print(f"  P{p+1}: 0 trades")

    if wf_sharpes:
        print(f"\n  WF avg: {np.mean(wf_sharpes):.4f}")
        print(f"  WF min: {np.min(wf_sharpes):.4f}")
        print(f"  WF max: {np.max(wf_sharpes):.4f}")

    # Cost sensitivity
    print("\n" + "=" * 70)
    print("COST SENSITIVITY")
    print("=" * 70)
    for spread_pips in [0.5, 0.6, 0.7, 1.0, 1.5, 2.0]:
        em_e_s = ExecutionModel(spread=spread_pips * 0.0001, slippage=spread_pips * 0.00005)
        em_g_s = ExecutionModel(spread=spread_pips * 0.01, slippage=spread_pips * 0.005)
        tr_s, eq_s, _ = run_pair_bt(e, g, sig, em_e=em_e_s, em_g=em_g_s)
        if len(tr_s) >= 1:
            r_s = metrics(tr_s, eq_s)
            print(f"  Spread {spread_pips:.1f} pips: trades={r_s['n']} sharpe={r_s['sharpe']:+.4f} exp=${r_s['exp']:.2f}")

    # Placebo: random timing
    print("\n" + "=" * 70)
    print("PLACEBO: Random Entry Timing")
    print("=" * 70)
    np.random.seed(42)
    for trial in range(5):
        sig_p = np.zeros(n, dtype=int)
        signal_indices = np.random.choice(np.arange(60, n-5), size=n_signals, replace=False)
        for idx in signal_indices:
            sig_p[idx] = np.random.choice([-1, 1])
        tr_p, eq_p, _ = run_pair_bt(e, g, sig_p, em_e=em_e, em_g=em_g)
        if len(tr_p) >= 1:
            r_p = metrics(tr_p, eq_p)
            print(f"  Trial {trial+1}: trades={r_p['n']} sharpe={r_p['sharpe']:+.4f} exp=${r_p['exp']:.2f}")

    # Asymmetry analysis
    print("\n" + "=" * 70)
    print("ASYMMETRY ANALYSIS")
    print("=" * 70)
    sig_pos = np.zeros(n, dtype=int)
    sig_pos[sig == -1] = -1  # sell spread (positive divergence)
    sig_neg = np.zeros(n, dtype=int)
    sig_neg[sig == 1] = 1   # buy spread (negative divergence)

    r_pos = metrics(*run_pair_bt(e, g, sig_pos, em_e=em_e, em_g=em_g)[:2])
    r_neg = metrics(*run_pair_bt(e, g, sig_neg, em_e=em_e, em_g=em_g)[:2])
    print(f"  Positive divergence (sell): trades={r_pos['n']} sharpe={r_pos['sharpe']:+.4f} exp=${r_pos['exp']:.2f}")
    print(f"  Negative divergence (buy):  trades={r_neg['n']} sharpe={r_neg['sharpe']:+.4f} exp=${r_neg['exp']:.2f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
