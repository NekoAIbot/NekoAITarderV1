#!/usr/bin/env python3
"""EXP-086: Volatility Expansion Filter for EURUSD/USDJPY."""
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
    return df[(df.index >= start) & (df.index <= end)].dropna()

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

def run_pair_bt(e, g, sig, hold_bars=3, em_e=None, em_g=None):
    if em_e is None: em_e = get_exec("EURUSD")
    if em_g is None: em_g = get_exec("USDJPY")
    cap = 100000.0; pos = 0; tr = []; eq_points = [(0, cap)]; bh = 0
    n = min(len(e), len(g), len(sig))
    for i in range(n - hold_bars):
        s = sig[i - 1] if i > 0 else 0; ch = False
        if pos != 0 and bh >= hold_bars:
            op_e = e.iloc[i]["open"]; op_g = g.iloc[i]["open"]
            if pos == 1:
                xp_e = em_e.get_fill_price(op_e, Side.SELL, False)
                xp_g = em_g.get_fill_price(op_g, Side.BUY, False)
                pnl = (xp_e - entry_e) * 100000 + (entry_g - xp_g) * 100000 / xp_g
            else:
                xp_e = em_e.get_fill_price(op_e, Side.BUY, False)
                xp_g = em_g.get_fill_price(op_g, Side.SELL, False)
                pnl = (entry_e - xp_e) * 100000 + (xp_g - entry_g) * 100000 / xp_g
            cap += pnl; tr.append(pnl); pos = 0; bh = 0; ch = True
        if pos == 0 and s != 0:
            op_e = e.iloc[i]["open"]; op_g = g.iloc[i]["open"]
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
    er = np.diff(eq) / eq[:-1]; ann = np.sqrt(252)
    peak = np.maximum.accumulate(eq); dd = (peak - eq) / peak
    wins = pnls[pnls > 0]; losses = pnls[pnls <= 0]
    sharpe = np.mean(er) / np.std(er) * ann if np.std(er) > 0 and len(er) > 1 else 0
    return dict(n=len(pnls), ret=(eq[-1]-eq[0])/eq[0], sharpe=sharpe,
        wr=float(np.mean(pnls>0)),
        pf=float(wins.sum())/abs(losses.sum()) if len(losses)>0 and losses.sum()!=0 else float('inf'),
        exp=float(np.mean(pnls)), max_dd=float(np.max(dd)) if len(dd)>0 else 0)

def main():
    print("=" * 70)
    print("EXP-086: Volatility Expansion Filter EURUSD/USDJPY")
    print("=" * 70)
    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")
    spread, common_idx, e, g = compute_spread(eurusd, usdjpy)
    n = len(spread)
    sig = generate_signals(spread, threshold=3.0)
    em_e = get_exec("EURUSD"); em_g = get_exec("USDJPY")

    # Volatility expansion filter
    spread_vol = spread.diff().rolling(60).std()
    vol_change = spread_vol.pct_change()

    print(f"\nSignals: {np.sum(sig != 0)}")

    # No filter
    tr, eq, _ = run_pair_bt(e, g, sig, em_e=em_e, em_g=em_g)
    r = metrics(tr, eq)
    print(f"\nNo filter: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Vol expansion filter
    for thresh in [0.05, 0.10, 0.15, 0.20]:
        sig_f = sig.copy()
        sig_f[vol_change < thresh] = 0
        if np.sum(sig_f != 0) == 0:
            print(f"Vol expansion {thresh:.0%}: 0 signals after filter")
            continue
        tr, eq, _ = run_pair_bt(e, g, sig_f, em_e=em_e, em_g=em_g)
        if len(tr) >= 1:
            r = metrics(tr, eq)
            print(f"Vol expansion {thresh:.0%}: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Combined: vol expansion + larger threshold
    print("\nCombined filters:")
    for thr_std in [2.5, 3.0, 3.5]:
        for vol_thresh in [0.0, 0.10]:
            sig_c = generate_signals(spread, threshold=thr_std)
            if vol_thresh > 0:
                sig_c[vol_change < vol_thresh] = 0
            if np.sum(sig_c != 0) == 0:
                continue
            tr, eq, _ = run_pair_bt(e, g, sig_c, em_e=em_e, em_g=em_g)
            if len(tr) >= 1:
                r = metrics(tr, eq)
                label = f"std={thr_std:.1f}"
                if vol_thresh > 0: label += f"+vol>{vol_thresh:.0%}"
                print(f"  {label}: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    print("\nDONE")

if __name__ == "__main__":
    main()
