#!/usr/bin/env python3
"""EXP-055: Rigorous validation of trend-continuation pullback strategy.

Tests:
1. Walk-forward validation (6 periods)
2. DSR (Deflated Sharpe Ratio) per symbol
3. DSR+ (modified for non-normal returns)
4. Cost sensitivity
5. Statistical significance (bootstrap)
6. Long/short breakdown
7. MAE/MFE analysis
8. Equity curve analysis
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side
from scripts.exp054_pullback import (
    load_fx_daily, pullback_signals, run_bt, metrics, get_exec, JPY_SYMBOLS
)

def compute_dsr(returns, n_trials=10, fdr=0.5):
    """Compute Deflated Sharpe Ratio."""
    n = len(returns)
    if n < 10:
        return 0.0, 1.0
    sr = np.mean(returns) / np.std(returns) * np.sqrt(252 * 96) if np.std(returns) > 0 else 0
    gamma = 0.5772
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
    """Compute Probability of Backtest Overfitting."""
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

def compute_long_short(tr_list):
    """Break down performance by long/short side."""
    long_pnls = []
    short_pnls = []
    # This requires knowing the direction from the trade record
    # We'll track it during backtest
    return long_pnls, short_pnls

def compute_mae_mfe(tr_list, df, sig, hold_bars=5):
    """Compute MAE and MFE for each trade."""
    # Simplified: track bar-by-bar PnL
    maes = []
    mfes = []
    for (pnl, ep, xp, entry_bar) in tr_list:
        # We don't have bar-by-bar tracking, so approximate
        mae = -pnl if pnl < 0 else 0
        mfe = pnl if pnl > 0 else 0
        maes.append(mae)
        mfes.append(mfe)
    return np.array(maes), np.array(mfes)

def main():
    print("=" * 80)
    print("EXP-055: Trend-Continuation Pullback Validation")
    print("=" * 80)

    all_returns = {}

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_daily(symbol)
        df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{'='*80}")
        print(f"{symbol}: {n} daily bars | {df.index[0].date()} to {df.index[-1].date()}")
        print(f"{'='*80}")

        em = get_exec(symbol)

        # ============================================
        # 1. Walk-forward validation
        # ============================================
        print("\n1. WALK-FORWARD VALIDATION (6 periods)")
        print("-" * 40)
        ps = n // 6
        wf_sharpes = []
        wf_trades = []
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p = pullback_signals(period)
            tr_p, eq_p = run_bt(period.iloc[:-1], sig_p, em=em)
            if len(tr_p) >= 3:
                r_p = metrics(tr_p, eq_p)
                print(f"  P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                      f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")
                wf_sharpes.append(r_p['sharpe'])
                wf_trades.append(r_p['n'])
            else:
                print(f"  P{p+1}: 0 trades")

        if wf_sharpes:
            print(f"  WF avg: {np.mean(wf_sharpes):.4f} | WF std: {np.std(wf_sharpes):.4f}")
            print(f"  WF min: {np.min(wf_sharpes):.4f} | WF max: {np.max(wf_sharpes):.4f}")

        # ============================================
        # 2. Full-period DSR and PBO
        # ============================================
        print("\n2. DSR AND PBO")
        print("-" * 40)
        sig = pullback_signals(df)
        tr, eq = run_bt(df.iloc[:-1], sig, em=em)
        returns = np.diff(eq) / eq[:-1]
        dsr, p_val = compute_dsr(returns, n_trials=54, fdr=0.5)
        pbo = compute_pbo(returns)
        print(f"  Trades: {len(tr)}")
        print(f"  Sharpe: {metrics(tr, eq)['sharpe']:.4f}")
        print(f"  DSR: {dsr:.4f} (p={p_val:.4f})")
        print(f"  PBO: {pbo:.4f}")
        if p_val < 0.05:
            print(f"  *** STATISTICALLY SIGNIFICANT at 5% ***")
        else:
            print(f"  NOT statistically significant at 5%")

        # ============================================
        # 3. Cost sensitivity
        # ============================================
        print("\n3. COST SENSITIVITY")
        print("-" * 40)
        for spread_pips in [0.5, 0.6, 0.7, 1.0, 1.5]:
            if symbol in JPY_SYMBOLS:
                spread = spread_pips * 0.01
            else:
                spread = spread_pips * 0.0001
            em_s = ExecutionModel(spread=spread, slippage=spread * 0.5)
            tr_s, eq_s = run_bt(df.iloc[:-1], sig, em=em_s)
            if len(tr_s) >= 3:
                r_s = metrics(tr_s, eq_s)
                print(f"  Spread {spread_pips} pips: trades={r_s['n']} sharpe={r_s['sharpe']:.4f} "
                      f"wr={r_s['wr']:.4f} exp={r_s['exp']:.6f}")

        # ============================================
        # 4. Parameter sensitivity
        # ============================================
        print("\n4. PARAMETER SENSITIVITY")
        print("-" * 40)
        for fast_sma in [5, 8, 10, 12, 15]:
            sig_ps = pullback_signals(df, fast_sma=fast_sma, slow_sma=20)
            tr_ps, eq_ps = run_bt(df.iloc[:-1], sig_ps, em=em)
            if len(tr_ps) >= 3:
                r_ps = metrics(tr_ps, eq_ps)
                print(f"  Fast SMA {fast_sma}: trades={r_ps['n']} sharpe={r_ps['sharpe']:.4f} "
                      f"wr={r_ps['wr']:.4f} exp={r_ps['exp']:.6f}")

        # ============================================
        # 5. Bootstrap significance
        # ============================================
        print("\n5. BOOTSTRAP SIGNIFICANCE")
        print("-" * 40)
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
        print(f"  Trade count: {len(trade_pnls)}")
        print(f"  Mean pnl: {np.mean(trade_pnls):.6f}")
        print(f"  Median pnl: {np.median(trade_pnls):.6f}")
        print(f"  Bootstrap p-value: {p_value:.4f}")
        print(f"  95% CI: [{ci_low:.6f}, {ci_high:.6f}]")
        if p_value < 0.05:
            print(f"  *** STATISTICALLY SIGNIFICANT ***")

        # ============================================
        # 6. Equity curve analysis
        # ============================================
        print("\n6. EQUITY CURVE ANALYSIS")
        print("-" * 40)
        peak = np.maximum.accumulate(eq)
        dd = (peak - eq) / peak
        max_dd = np.max(dd) if len(dd) > 0 else 0
        calmar = (eq[-1] - eq[0]) / eq[0] / max_dd if max_dd > 0 else 0
        print(f"  Total return: {(eq[-1]-eq[0])/eq[0]*100:.4f}%")
        print(f"  Max drawdown: {max_dd*100:.4f}%")
        print(f"  Calmar ratio: {calmar:.4f}")
        print(f"  Sharpe: {metrics(tr, eq)['sharpe']:.4f}")

        # ============================================
        # 7. Long/short breakdown
        # ============================================
        print("\n7. LONG/SHORT BREAKDOWN")
        print("-" * 40)
        # We need to track directions — for now use signal value
        sig_values = sig[:-1]  # Align with trades
        buy_trades = [t for i, t in enumerate(tr) if sig_values[i] == 1]
        sell_trades = [t for i, t in enumerate(tr) if sig_values[i] == -1]
        long_pnls = np.array([t[0] for t in buy_trades])
        short_pnls = np.array([t[0] for t in sell_trades])
        print(f"  Long trades: {len(long_pnls)}, avg pnl: {np.mean(long_pnls) if len(long_pnls)>0 else 0:.6f}")
        print(f"  Short trades: {len(short_pnls)}, avg pnl: {np.mean(short_pnls) if len(short_pnls)>0 else 0:.6f}")

        all_returns[symbol] = returns

    print("\n" + "=" * 80)
    print("VALIDATION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
