#!/usr/bin/env python3
"""EXP-067: Phase 3 — Three Conceptually Different Formulations.

Each formulation has a frozen mathematical definition BEFORE testing.
No parameter optimization until definitions are frozen.

A. PRICE-SPREAD MODEL (Normalized Price Ratio)
   Uses normalized price levels rather than log spread.
   Definition: z-score of EURUSD/GBPUSD ratio from rolling mean.

B. RETURN-SPREAD MODEL
   Uses standardized returns rather than price levels.
   Definition: difference between rolling mean-adjusted returns.

C. VOLATILITY-NORMALIZED RELATIVE VALUE
   Normalizes spread displacement by current volatility regime.
   Definition: ratio of spread displacement to rolling ATR.

All three are tested on EURUSD/GBPUSD only (the scope of EXP-063).
Parameters are PRE-DECLARED and NOT optimized.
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

# ============================================================
# FORMULATION A: Normalized Price Ratio Z-Score
# ============================================================
def formulation_A(eurusd, gbpusd):
    """Price-spread model using normalized ratio z-score.

    ratio_t = close_EURUSD_t / close_GBPUSD_t
    SMA_t = SMA(ratio, 60)
    STD_t = rolling STD(ratio, 60)
    z_t = (ratio_t - SMA_t) / STD_t

    Signal:
    z > 2.0 -> SELL spread (short EURUSD, long GBPUSD)
    z < -2.0 -> BUY spread (long EURUSD, short GBPUSD)

    Entry: next bar open. Exit: 5 days later.
    """
    common_idx = eurusd.index.intersection(gbpusd.index)
    e = eurusd.loc[common_idx]
    g = gbpusd.loc[common_idx]

    ratio = e["close"] / g["close"]
    sma = ratio.rolling(60).mean()
    std = ratio.rolling(60).std()
    z = (ratio - sma) / std

    sig = np.zeros(len(z), dtype=int)
    sig[z > 2.0] = -1
    sig[z < -2.0] = 1
    return sig, e, g

# ============================================================
# FORMULATION B: Standardized Return Spread
# ============================================================
def formulation_B(eurusd, gbpusd):
    """Return-spread model using standardized return difference.

    r_EURUSD_t = log return of EURUSD
    r_GBPUSD_t = log return of GBPUSD

    mean_EUR = rolling mean(r_EURUSD, 60)
    mean_GBP = rolling mean(r_GBPUSD, 60)
    std_EUR = rolling std(r_EURUSD, 60)
    std_GBP = rolling std(r_GBPUSD, 60)

    spread_ret_t = (r_EURUSD_t - mean_EUR) / std_EUR - (r_GBPUSD_t - mean_GBP) / std_GBP
    SMA_t = SMA(spread_ret, 60)
    STD_t = rolling STD(spread_ret, 60)

    z_t = (spread_ret_t - SMA_t) / STD_t

    Signal:
    z > 2.0 -> SELL spread
    z < -2.0 -> BUY spread

    Entry: next bar open. Exit: 5 days later.
    """
    common_idx = eurusd.index.intersection(gbpusd.index)
    e = eurusd.loc[common_idx]
    g = gbpusd.loc[common_idx]

    r_e = np.log(e["close"] / e["close"].shift(1))
    r_g = np.log(g["close"] / g["close"].shift(1))

    mean_e = r_e.rolling(60).mean()
    mean_g = r_g.rolling(60).mean()
    std_e = r_e.rolling(60).std()
    std_g = r_g.rolling(60).std()

    # Standardized return spread
    spread_ret = (r_e - mean_e) / std_e - (r_g - mean_g) / std_g
    sma = spread_ret.rolling(60).mean()
    std = spread_ret.rolling(60).std()
    z = (spread_ret - sma) / std

    sig = np.zeros(len(z), dtype=int)
    sig[z > 2.0] = -1
    sig[z < -2.0] = 1
    return sig, e, g

# ============================================================
# FORMULATION C: Volatility-Normalized Relative Value
# ============================================================
def formulation_C(eurusd, gbpusd):
    """Volatility-normalized relative value.

    ratio_t = close_EURUSD_t / close_GBPUSD_t
    SMA_t = SMA(ratio, 120)
    displacement_t = ratio_t - SMA_t

    ATR_t = rolling ATR of ratio (14-day)
    norm_t = displacement_t / ATR_t

    Signal:
    norm > 3.0 -> SELL spread
    norm < -3.0 -> BUY spread

    Entry: next bar open. Exit: 5 days later.
    """
    common_idx = eurusd.index.intersection(gbpusd.index)
    e = eurusd.loc[common_idx]
    g = gbpusd.loc[common_idx]

    ratio = e["close"] / g["close"]
    sma = ratio.rolling(120).mean()
    displacement = ratio - sma

    # ATR of the ratio
    tr = pd.concat([
        ratio.rolling(2).max() - ratio.rolling(2).min(),
        abs(ratio - ratio.shift(1)),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    norm = displacement / atr

    sig = np.zeros(len(norm), dtype=int)
    sig[norm > 3.0] = -1
    sig[norm < -3.0] = 1
    return sig, e, g

def close_to_close_bt(e, g, sig, hold_bars=5):
    """Simplified close-to-close backtest for formulation comparison.

    Uses close prices for both entry and exit to avoid execution model
    complexity. This tests the SIGNAL QUALITY, not the execution.
    """
    n = min(len(e), len(g), len(sig))
    tr = []
    cap = 100000.0
    eq_points = [(0, cap)]
    pos = 0
    bh = 0
    entry_e = entry_g = None

    for i in range(n - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        ch = False

        if pos != 0 and bh >= hold_bars:
            exit_e = e.iloc[i]["close"]
            exit_g = g.iloc[i]["close"]
            if pos == 1:  # long spread
                pnl = (exit_e - entry_e) + (entry_g - exit_g)
            else:  # short spread
                pnl = (entry_e - exit_e) + (exit_g - entry_g)
            cap += pnl
            tr.append(pnl)
            pos = 0; bh = 0; ch = True

        if pos == 0 and s != 0:
            entry_e = e.iloc[i]["close"]
            entry_g = g.iloc[i]["close"]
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
        n=len(pnls), ret=(equity[-1]-equity[0])/equity[0], sharpe=sharpe,
        wr=float(np.mean(pnls>0)),
        pf=float(wins.sum())/abs(losses.sum()) if len(losses)>0 and losses.sum()!=0 else float('inf'),
        exp=float(np.mean(pnls)), max_dd=float(np.max(dd)) if len(dd)>0 else 0,
    )

def main():
    print("=" * 70)
    print("EXP-067: Three Conceptually Different Formulations")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    gbpusd = load_fx_daily("GBPUSD")

    formulations = [
        ("A: Price Ratio Z-Score", formulation_A),
        ("B: Standardized Return Spread", formulation_B),
        ("C: Volatility-Normalized Relative Value", formulation_C),
    ]

    results = {}
    for name, func in formulations:
        print(f"\n{'='*60}")
        print(f"Formulation {name}")
        print(f"{'='*60}")

        sig, e, g = func(eurusd, gbpusd)
        n_signals = np.sum(sig != 0)
        print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

        if n_signals < 5:
            print(f"  Too few signals — skipping")
            continue

        # Close-to-close backtest (signal quality test)
        tr, eq, n = close_to_close_bt(e, g, sig)
        print(f"  Completed trades: {len(tr)}")

        if len(tr) < 3:
            print(f"  Too few trades — skipping")
            continue

        r = metrics(tr, eq)
        results[name] = r
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f}")

        # Walk-forward
        ps = n // 6
        wf_sharpes = []
        for p in range(6):
            s = p * ps
            e_end = (p + 1) * ps if p < 5 else n
            period_e = e.iloc[s:e_end]
            period_g = g.iloc[s:e_end]
            # Recompute signal for period
            if name.startswith("A"):
                sig_p, _, _ = formulation_A(period_e, period_g)
            elif name.startswith("B"):
                sig_p, _, _ = formulation_B(period_e, period_g)
            else:
                sig_p, _, _ = formulation_C(period_e, period_g)
            tr_p, eq_p, n_p = close_to_close_bt(period_e, period_g, sig_p)
            if len(tr_p) >= 2:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                      f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")
                wf_sharpes.append(r_p['sharpe'])

        if wf_sharpes:
            print(f"  WF avg: {np.mean(wf_sharpes):.4f}")

    # Comparison
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)

    # Reference: original EXP-063
    print(f"\nReference (EXP-063 price-spread):")
    print(f"  Sharpe: +0.64 | PF: 1.94 | Trades: 64 | WF avg: 1.01")

    for name, r in results.items():
        status = "BETTER" if r['sharpe'] > 0.64 else "WORSE"
        print(f"\n  {name}:")
        print(f"    Trades: {r['n']} | Sharpe: {r['sharpe']:+.4f} | PF: {r['pf']:+.4f}")
        print(f"    vs EXP-063: {status}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
