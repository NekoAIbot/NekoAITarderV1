#!/usr/bin/env python3
"""EXP-077: Time-to-Mean-Reversion and Volatility Transition Analysis.

For the EURUSD/USDJPY 3.0 std dislocation strategy:
1. Measure time-to-convergence distribution
2. Test whether volatility transitions predict larger edges
3. Test whether the edge is regime-dependent

Pre-declared parameters (NOT optimized):
- Pair: EURUSD/USDJPY
- Threshold: 3.0 std
- SMA window: 60 days
- Hold: 5 days (but measure actual convergence time)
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

def time_to_convergence(spread, sig, max_hold=20):
    """Measure how many days until spread returns to mean."""
    sma = spread.rolling(60).mean()
    convergence_days = []
    for i in range(len(sig)):
        if sig[i] != 0:
            # Find when spread crosses back to mean
            for j in range(i+1, min(i+max_hold+1, len(spread))):
                if sig[i] == 1 and spread.iloc[j] >= sma.iloc[j]:
                    convergence_days.append(j - i)
                    break
                elif sig[i] == -1 and spread.iloc[j] <= sma.iloc[j]:
                    convergence_days.append(j - i)
                    break
            else:
                convergence_days.append(max_hold)  # Did not converge
    return np.array(convergence_days)

def run_pair_bt_with_hold(e, g, sig, hold_bars=5, em_e=None, em_g=None):
    """Run backtest with configurable hold period."""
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
                pnl_e = (xp_e - entry_e) * 100000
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
    print("EXP-077: Time-to-Convergence and Volatility Transitions")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")
    spread, common_idx, e, g = compute_spread(eurusd, usdjpy)
    n = len(spread)

    sig = generate_signals(spread, threshold=3.0)
    n_signals = np.sum(sig != 0)
    print(f"\nSignals: {n_signals}")

    # Time-to-convergence analysis
    print("\n" + "=" * 70)
    print("TIME-TO-CONVERGENCE ANALYSIS")
    print("=" * 70)
    conv_days = time_to_convergence(spread, sig, max_hold=20)
    if len(conv_days) > 0:
        print(f"  Trades with convergence data: {len(conv_days)}")
        print(f"  Mean convergence time: {conv_days.mean():.1f} days")
        print(f"  Median convergence time: {np.median(conv_days):.1f} days")
        print(f"  Min: {conv_days.min()} days, Max: {conv_days.max()} days")
        for days in [1, 2, 3, 5, 10, 15, 20]:
            pct = (conv_days <= days).sum() / len(conv_days) * 100
            print(f"  Converged within {days:2d} days: {pct:.1f}%")

    # Hold period sensitivity
    print("\n" + "=" * 70)
    print("HOLD PERIOD SENSITIVITY")
    print("=" * 70)
    for hold in [1, 2, 3, 5, 8, 10, 15, 20]:
        tr, eq, n_trades = run_pair_bt_with_hold(e, g, sig, hold_bars=hold)
        if len(tr) >= 1:
            r = metrics(tr, eq)
            print(f"  Hold {hold:2d}d: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Volatility transition analysis
    print("\n" + "=" * 70)
    print("VOLATILITY TRANSITION ANALYSIS")
    print("=" * 70)
    eurusd_ret = eurusd["close"].pct_change()
    usdjpy_ret = usdjpy["close"].pct_change()
    spread_ret = spread.diff()
    spread_vol = spread_ret.rolling(60).std()
    spread_vol_pct = spread_vol.rank(pct=True)

    # Test: does volatility compression predict larger edge?
    print("\n  Volatility regime at signal time:")
    for vol_label, vol_mask in [("Low Vol (<30%)", spread_vol_pct < 0.30),
                                ("Mid Vol (30-70%)", (spread_vol_pct >= 0.30) & (spread_vol_pct < 0.70)),
                                ("High Vol (>70%)", spread_vol_pct > 0.70)]:
        sig_vol = np.zeros(n, dtype=int)
        for i in range(n):
            if sig[i] != 0 and vol_mask.iloc[i]:
                sig_vol[i] = sig[i]
        tr, eq, _ = run_pair_bt_with_hold(e, g, sig_vol, hold_bars=5)
        if len(tr) >= 1:
            r = metrics(tr, eq)
            print(f"    {vol_label}: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Test: does volatility expansion after signal predict larger edge?
    print("\n  Volatility change during holding period:")
    for change_label, change_mask in [("Vol Expansion", spread_vol.pct_change() > 0.1),
                                       ("Vol Contraction", spread_vol.pct_change() < -0.1),
                                       ("Vol Stable", (spread_vol.pct_change() >= -0.1) & (spread_vol.pct_change() <= 0.1))]:
        sig_change = np.zeros(n, dtype=int)
        for i in range(n):
            if sig[i] != 0 and i < len(spread_vol) and change_mask.iloc[i]:
                sig_change[i] = sig[i]
        tr, eq, _ = run_pair_bt_with_hold(e, g, sig_change, hold_bars=5)
        if len(tr) >= 1:
            r = metrics(tr, eq)
            print(f"    {change_label}: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
