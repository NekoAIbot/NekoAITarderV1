#!/usr/bin/env python3
"""EXP-072: Phase 8 — Position Construction Analysis

EXP-071 showed average PnL/trade is only $0.0027 — essentially zero.
This suggests the position sizing may be incorrect.

The issue: equal notional (1 lot each) in a log-spread trade creates
dollar amounts that nearly cancel. The PnL is computed from log-spread
changes applied to separate notionals, but log-spreads don't add linearly.

Tests alternative constructions:
- Equal notional (baseline): 1 lot EURUSD + 1 lot GBPUSD
- Volatility parity: weight by inverse volatility
- Beta-adjusted: weight by regression beta
- Dollar-neutral: equal USD value at entry
- EURGBP-neutral: match EUR and GBP exposure

All use the same signal (EXP-063 specification).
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

def run_construction_bt(e, g, sig, construction="equal_notional", hold_bars=5):
    """Run backtest with different position constructions."""
    n = min(len(e), len(g), len(sig))
    em_e = get_exec("EURUSD")
    em_g = get_exec("GBPUSD")
    tr = []
    cap = 100000.0
    eq_points = [(0, cap)]
    pos = 0
    bh = 0
    entry_e = entry_g = None
    weight_e = weight_g = None

    for i in range(n - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        ch = False

        if pos != 0 and bh >= hold_bars:
            # Exit at close
            exit_e = e.iloc[i]["close"]
            exit_g = g.iloc[i]["close"]
            if pos == 1:  # buy spread: long EURUSD, short GBPUSD
                pnl_e = (exit_e - entry_e) * weight_e
                pnl_g = (entry_g - exit_g) * weight_g
            else:  # sell spread
                pnl_e = (entry_e - exit_e) * weight_e
                pnl_g = (exit_g - entry_g) * weight_g
            pnl = pnl_e + pnl_g
            cap += pnl
            tr.append(pnl)
            pos = 0; bh = 0; ch = True

        if pos == 0 and s != 0:
            if construction == "equal_notional":
                weight_e = 100000
                weight_g = 100000
            elif construction == "usd_neutral":
                # Allocate equal USD value: 50k USD each
                # EURUSD PnL = (exit - entry) * (50000 / entry) [units of EUR]
                # Then convert to USD at exit
                usd_per_eur = 50000.0 / e.iloc[i]["open"]
                usd_per_gbp = 50000.0 / g.iloc[i]["open"]
                weight_e = usd_per_eur
                weight_g = usd_per_gbp  # opposite sign handled below
            elif construction == "vol_parity":
                vol_e = e["close"].pct_change().rolling(60).std().iloc[i]
                vol_g = g["close"].pct_change().rolling(60).std().iloc[i]
                inv_vol_e = 1.0 / vol_e if vol_e > 0 else 1.0
                inv_vol_g = 1.0 / vol_g if vol_g > 0 else 1.0
                total_inv = inv_vol_e + inv_vol_g
                weight_e = 100000 * inv_vol_e / total_inv
                weight_g = 100000 * inv_vol_g / total_inv
            elif construction == "beta_adjusted":
                # Beta of EURUSD returns vs GBPUSD returns
                ret_e = e["close"].pct_change().iloc[max(0,i-60):i]
                ret_g = g["close"].pct_change().iloc[max(0,i-60):i]
                if len(ret_e) > 10 and ret_g.std() > 0:
                    beta = np.cov(ret_e, ret_g)[0,1] / np.var(ret_g)
                else:
                    beta = 1.0
                weight_e = 100000
                weight_g = 100000 * abs(beta)
            else:
                weight_e = 100000
                weight_g = 100000

            entry_e = e.iloc[i]["close"]
            entry_g = g.iloc[i]["close"]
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

    pnls = np.array(tr) if tr else np.array([0])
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

def generate_signals(spread, sma_period=60, threshold=2.0):
    sma = spread.rolling(sma_period).mean()
    std = spread.rolling(sma_period).std()
    z = (spread - sma) / std
    sig = np.zeros(len(spread), dtype=int)
    sig[z > threshold] = -1
    sig[z < -threshold] = 1
    return sig

def main():
    print("=" * 70)
    print("EXP-072: Position Construction Analysis")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    gbpusd = load_fx_daily("GBPUSD")
    common_idx = eurusd.index.intersection(gbpusd.index)
    e = eurusd.loc[common_idx]
    g = gbpusd.loc[common_idx]
    spread = np.log(e["close"] / g["close"])
    sig = generate_signals(spread)

    constructions = [
        ("equal_notional (1 lot each)", "equal_notional"),
        ("usd_neutral (50k USD each)", "usd_neutral"),
        ("vol_parity (inverse vol weighting)", "vol_parity"),
        ("beta_adjusted (GBP weight = beta)", "beta_adjusted"),
    ]

    results = {}
    for name, method in constructions:
        r = run_construction_bt(e, g, sig, construction=method)
        results[name] = r
        print(f"\n  {name}:")
        print(f"    Trades={r['n']} Sharpe={r['sharpe']:+.4f} PF={r['pf']:.4f} Exp=${r['exp']:.4f}")
        print(f"    Return={r['ret']*100:.4f}% MaxDD={r['max_dd']*100:.4f}%")

    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)

    # The key question: which construction produces the most economically meaningful result?
    best = max(results.items(), key=lambda x: x[1]['sharpe'])
    print(f"\n  Best construction: {best[0]}")
    print(f"  Sharpe: {best[1]['sharpe']:+.4f}")

    # Root cause analysis
    print(f"\n  Root cause of low PnL:")
    print(f"  The spread is log(EURUSD/GBPUSD) — a dimensionless ratio.")
    print(f"  Daily spread change std: {spread.diff().std():.6f}")
    print(f"  Over 5-day hold, spread change ≈ {spread.diff().std() * np.sqrt(5):.6f}")
    print(f"  With 100k notional each, PnL ≈ 100000 * {spread.diff().std() * np.sqrt(5):.6f} = ${100000 * spread.diff().std() * np.sqrt(5):.2f} per leg")
    print(f"  But legs are opposite signs, so net PnL is the DIFFERENCE, not the sum")
    print(f"  The difference is what mean reversion captures — and it is small")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
