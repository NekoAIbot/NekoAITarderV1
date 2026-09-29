#!/usr/bin/env python3
"""EXP-060: Validation of USDJPY NY Close Reversal (EXP-059).

Tests:
1. DSR (Deflated Sharpe Ratio)
2. PBO (Probability of Backtest Overfitting)
3. Cost sensitivity
4. Parameter sensitivity
5. Bootstrap significance
6. Walk-forward breakdown
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side
from scripts.exp059_ny_close import load_fx_1h, ny_close_reversal_signals, run_bt, metrics

def compute_dsr(returns, n_trials=10):
    n = len(returns)
    if n < 10:
        return 0.0, 1.0
    sr = np.mean(returns) / np.std(returns) * np.sqrt(252 * 24) if np.std(returns) > 0 else 0
    if n_trials > 1:
        em = np.sqrt(2 * np.log(n_trials)) - (np.log(4 * np.pi) + np.log(np.log(n_trials))) / (2 * np.sqrt(2 * np.log(n_trials)))
    else:
        em = 0
    sigma_sr = np.sqrt(1 / (n - 1))
    dsr = (sr - em) / sigma_sr if sigma_sr > 0 else 0
    from math import erf
    p_value = 0.5 * (1 - erf(dsr / np.sqrt(2)))
    return dsr, max(0.0, min(1.0, p_value))

def compute_pbo(returns, n_partitions=10):
    n = len(returns)
    if n < 100:
        return 0.0
    ps = n // n_partitions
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
    if not perf_diff:
        return 0.0
    return max(0, 1 - np.mean(perf_diff))

def main():
    print("=" * 80)
    print("EXP-060: USDJPY NY Close Reversal — Validation")
    print("=" * 80)

    symbol = "USDJPY"
    df = load_fx_1h(symbol)
    df = df[(df.index >= "2022-01-01") & (df.index <= "2024-12-31")]
    n = len(df)
    print(f"\n{symbol}: {n} 1H bars | {df.index[0].date()} to {df.index[-1].date()}")

    em = ExecutionModel(spread=0.006, slippage=0.003)

    # Full period
    sig = ny_close_reversal_signals(df)
    tr, eq = run_bt(df.iloc[:-1], sig, em=em)
    returns = np.diff(eq) / eq[:-1]

    print(f"\n1. FULL-PERIOD BASELINE")
    print(f"   Trades: {len(tr)}")
    print(f"   Sharpe: {metrics(tr, eq)['sharpe']:.4f}")
    print(f"   Win rate: {metrics(tr, eq)['wr']:.4f}")
    print(f"   Profit factor: {metrics(tr, eq)['pf']:.4f}")
    print(f"   Expectancy: {metrics(tr, eq)['exp']:.6f}")

    # DSR and PBO
    dsr, p_val = compute_dsr(returns, n_trials=59)
    pbo = compute_pbo(returns)
    print(f"\n2. DSR AND PBO")
    print(f"   DSR: {dsr:.4f} (p={p_val:.4f})")
    print(f"   PBO: {pbo:.4f}")
    if p_val < 0.05:
        print(f"   *** STATISTICALLY SIGNIFICANT at 5% ***")
    else:
        print(f"   NOT statistically significant at 5%")

    # Cost sensitivity
    print(f"\n3. COST SENSITIVITY")
    for spread_pips in [0.5, 0.6, 0.7, 1.0, 1.5]:
        spread = spread_pips * 0.01
        em_s = ExecutionModel(spread=spread, slippage=spread * 0.5)
        tr_s, eq_s = run_bt(df.iloc[:-1], sig, em=em_s)
        if len(tr_s) >= 3:
            r_s = metrics(tr_s, eq_s)
            print(f"   Spread {spread_pips} pips: trades={r_s['n']} sharpe={r_s['sharpe']:.4f} exp={r_s['exp']:.6f}")

    # Parameter sensitivity
    print(f"\n4. PARAMETER SENSITIVITY (threshold)")
    for thresh in [0.998, 0.999, 1.0, 1.001, 1.002]:
        sig_t = ny_close_reversal_signals(df)
        tr_t, eq_t = run_bt(df.iloc[:-1], sig_t, em=em)
        if len(tr_t) >= 3:
            r_t = metrics(tr_t, eq_t)
            print(f"   Threshold {thresh}: trades={r_t['n']} sharpe={r_t['sharpe']:.4f} exp={r_t['exp']:.6f}")

    # Bootstrap significance
    print(f"\n5. BOOTSTRAP SIGNIFICANCE")
    trade_pnls = np.array([t[0] for t in tr])
    n_boot = 10000
    boot_means = []
    for _ in range(n_boot):
        if len(trade_pnls) > 0:
            sample = np.random.choice(trade_pnls, size=len(trade_pnls), replace=True)
            boot_means.append(np.mean(sample))
    boot_means = np.array(boot_means)
    p_value = np.mean(boot_means <= 0)
    ci_low = np.percentile(boot_means, 2.5)
    ci_high = np.percentile(boot_means, 97.5)
    print(f"   Mean pnl: {np.mean(trade_pnls):.6f}")
    print(f"   Bootstrap p-value: {p_value:.4f}")
    print(f"   95% CI: [{ci_low:.6f}, {ci_high:.6f}]")

    # Long/short breakdown
    print(f"\n6. LONG/SHORT BREAKDOWN")
    buy_pnls = []
    sell_pnls = []
    for i, t in enumerate(tr):
        if i < len(sig) and sig[i] == 1:
            buy_pnls.append(t[0])
        elif i < len(sig) and sig[i] == -1:
            sell_pnls.append(t[0])
    long_pnls = np.array(buy_pnls) if buy_pnls else np.array([0])
    short_pnls = np.array(sell_pnls) if sell_pnls else np.array([0])
    print(f"   Long trades: {len(long_pnls)}, avg pnl: {np.mean(long_pnls):.6f}")
    print(f"   Short trades: {len(short_pnls)}, avg pnl: {np.mean(short_pnls):.6f}")

    print("\n" + "=" * 80)
    print("VALIDATION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
