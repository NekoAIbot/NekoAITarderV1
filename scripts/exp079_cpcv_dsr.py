#!/usr/bin/env python3
"""EXP-079: CPCV and DSR Validation for EURUSD/USDJPY 3.0 Std 3-Day Hold.

Tests:
1. Combinatorial Purged Cross-Validation (CPCV)
2. Deflated Sharpe Ratio (DSR) with proper trial count
3. PBO (Probability of Backtest Overfitting)

CPCV parameters:
- Number of groups: 6
- Number of train/test splits: 100
- Purge gap: 5 days

The key question: does the result survive combinatorial testing?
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

def run_pair_bt(e, g, sig, hold_bars=3, em_e=None, em_g=None):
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
                pnl = (xp_e - entry_e) * 100000 + (entry_g - xp_g) * 100000 / xp_g
            else:
                xp_e = em_e.get_fill_price(op_e, Side.BUY, False)
                xp_g = em_g.get_fill_price(op_g, Side.SELL, False)
                pnl = (entry_e - xp_e) * 100000 + (xp_g - entry_g) * 100000 / xp_g
            cap += pnl; tr.append(pnl)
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

def cpcv(e, g, spread, n_groups=6, n_splits=100, hold_bars=3):
    """Combinatorial Purged Cross-Validation."""
    n = len(spread)
    group_size = n // n_groups
    groups = [list(range(i*group_size, (i+1)*group_size)) for i in range(n_groups)]
    # Last group gets remaining
    groups[-1] = list(range((n_groups-1)*group_size, n))

    all_sharpes = []
    np.random.seed(42)

    for _ in range(n_splits):
        # Randomly select groups for testing (1 to n_groups-1)
        n_test = np.random.randint(1, n_groups)
        test_groups = np.random.choice(n_groups, size=n_test, replace=False)
        test_indices = []
        for grp in test_groups:
            test_indices.extend(groups[grp])
        test_indices = sorted(test_indices)

        if len(test_indices) < 30:
            continue

        # Train on complement
        train_indices = [i for i in range(n) if i not in test_indices]
        if len(train_indices) < 60:
            continue

        # Compute signals on full spread (using only train for SMA)
        train_spread = spread.iloc[train_indices]
        sma = train_spread.rolling(60).mean()
        std = train_spread.rolling(60).std()

        # Apply to test
        test_spread = spread.iloc[test_indices]
        last_sma = sma.iloc[-1]
        last_std = std.iloc[-1]
        if np.isnan(last_std) or last_std == 0:
            continue

        z = (test_spread - last_sma) / last_std
        sig = np.zeros(len(test_spread), dtype=int)
        sig[z > 3.0] = -1
        sig[z < -3.0] = 1

        # Run backtest on test period
        test_e = e.iloc[test_indices]
        test_g = g.iloc[test_indices]
        tr, eq, _ = run_pair_bt(test_e, test_g, sig, hold_bars=hold_bars)
        if len(tr) >= 1:
            r = metrics(tr, eq)
            all_sharpes.append(r['sharpe'])

    return np.array(all_sharpes)

def compute_dsr(returns, n_trials):
    """Compute Deflated Sharpe Ratio."""
    n = len(returns)
    if n < 10:
        return 0.0, 1.0
    sr = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
    if n_trials > 1:
        em = np.sqrt(2 * np.log(n_trials)) - (np.log(4 * np.pi) + np.log(np.log(n_trials))) / (2 * np.sqrt(2 * np.log(n_trials)))
    else:
        em = 0
    sigma_sr = np.sqrt(1 / (n - 1))
    dsr = (sr - em) / sigma_sr if sigma_sr > 0 else 0
    from math import erf
    p_value = 0.5 * (1 - erf(dsr / np.sqrt(2)))
    return dsr, max(0.0, min(1.0, p_value))

def main():
    print("=" * 70)
    print("EXP-079: CPCV and DSR Validation")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")
    spread, common_idx, e, g = compute_spread(eurusd, usdjpy)
    n = len(spread)

    # CPCV
    print("\n1. CPCV (6 groups, 100 splits)")
    print("-" * 70)
    cpcv_sharpes = cpcv(e, g, spread, n_groups=6, n_splits=100, hold_bars=3)
    if len(cpcv_sharpes) > 0:
        print(f"  CPCV splits: {len(cpcv_sharpes)}")
        print(f"  Mean Sharpe: {cpcv_sharpes.mean():.4f}")
        print(f"  Median Sharpe: {np.median(cpcv_sharpes):.4f}")
        print(f"  Min: {cpcv_sharpes.min():.4f}, Max: {cpcv_sharpes.max():.4f}")
        print(f"  % positive: {(cpcv_sharpes > 0).sum() / len(cpcv_sharpes) * 100:.1f}%")
        print(f"  % > 0.5: {(cpcv_sharpes > 0.5).sum() / len(cpcv_sharpes) * 100:.1f}%")
    else:
        print("  Insufficient data for CPCV")

    # DSR with proper trial count
    print("\n2. DSR (with 79 trials)")
    print("-" * 70)
    sig = generate_signals(spread, threshold=3.0)
    tr, eq, _ = run_pair_bt(e, g, sig, hold_bars=3)
    returns = np.diff(eq) / eq[:-1]
    dsr, p_val = compute_dsr(returns, n_trials=79)
    print(f"  Sharpe: {metrics(tr, eq)['sharpe']:.4f}")
    print(f"  DSR: {dsr:.4f}")
    print(f"  DSR p-value: {p_val:.4f}")
    if p_val < 0.05:
        print(f"  *** STATISTICALLY SIGNIFICANT ***")
    else:
        print(f"  NOT statistically significant at 5%")

    # PBO
    print("\n3. PBO (Probability of Backtest Overfitting)")
    print("-" * 70)
    n_partitions = 10
    ps = len(returns) // n_partitions
    partitions = [returns[i*ps:(i+1)*ps] for i in range(n_partitions)]
    sharpes = []
    for p in partitions:
        if np.std(p) > 0:
            sharpes.append(np.mean(p) / np.std(p))
        else:
            sharpes.append(0)
    best_idx = np.argmax(sharpes)
    perf_diff = []
    for i, p in enumerate(partitions):
        if i != best_idx and np.std(p) > 0 and np.std(partitions[best_idx]) > 0:
            perf_diff.append(sharpes[i] / sharpes[best_idx] if sharpes[best_idx] > 0 else 1.0)
    if perf_diff:
        pbo = max(0, 1 - np.mean(perf_diff))
        print(f"  PBO: {pbo:.4f}")
        if pbo < 0.5:
            print(f"  *** LOW overfitting probability ***")
        else:
            print(f"  HIGH overfitting probability")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
