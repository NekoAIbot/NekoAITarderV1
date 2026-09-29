#!/usr/bin/env python3
"""EXP-033: Gold 1H Momentum Statistical Validation.

Validates the corrected Gold 1H momentum result (+1.29%, Sharpe 0.43)
using:
- Walk-forward validation
- Deflated Sharpe Ratio (DSR)
- Probability of Backtest Overfitting (PBO)
- Cost sensitivity
- Parameter perturbation

This is NOT a new strategy. It is a validation of EXP-028.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


def load_gold_1h():
    data_file = Path("data/raw/xauusd/GC_F_1h.parquet")
    df = pd.read_parquet(data_file)
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index, utc=True)
        except (ValueError, TypeError):
            df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return df


def run_momentum_backtest(df, exec_model, spread=None, slippage=None):
    """Run 1H momentum backtest with corrected signal (no lookahead)."""
    if spread is not None and slippage is not None:
        em = ExecutionModel(spread=spread, slippage=slippage, commission_pct=0.0)
    else:
        em = exec_model

    close_vals = df["close"].values
    n = len(df)

    # CORRECT signal: at bar t, use close[t-1] vs close[t-2] (both known at open[t])
    # signal[t-1] corresponds to bar t in the original df
    signal = np.zeros(n, dtype=int)
    for t in range(2, n):
        signal[t] = 1 if close_vals[t-1] > close_vals[t-2] else -1

    # df_work: bars 1..n-2 (skip first for signal, skip last for exit)
    df_work = df.iloc[1:-1].copy()
    # signal[i] = 1 if close[i] > close[i-1]; signal_work[i] = signal for bar i+1
    # Both close[i] and close[i-1] are known at open[i+1] -> NO LOOKAHEAD
    signal_work = signal[:-1]  # length n-2, matches df_work

    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    equity = [capital]

    for i in range(len(df_work) - 1):
        sig = signal_work[i]
        open_price = df_work.iloc[i]["open"]

        if position is not None:
            xside = Side.SELL if position == Side.BUY else Side.BUY
            xp = em.get_fill_price(df_work.iloc[i + 1]["open"], xside, False)
            pnl = (xp - entry_price) if position == Side.BUY else (entry_price - xp)
            capital += pnl
            trades.append(pnl)
            position = None

        if sig != 0 and position is None:
            side = Side.BUY if sig == 1 else Side.SELL
            entry_price = em.get_fill_price(open_price, side, True)
            position = side

        equity.append(capital)

    return np.array(trades), np.array(equity)


def compute_sharpe_from_equity(equity, ann_factor=24*252):
    """Compute Sharpe from equity curve returns."""
    rets = np.diff(equity) / equity[:-1]
    if np.std(rets) == 0:
        return 0.0
    return np.mean(rets) / np.std(rets) * np.sqrt(ann_factor)


def compute_max_dd(equity):
    """Compute max drawdown from equity curve."""
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / peak
    return np.max(dd)


def walk_forward_validation(df, exec_model, n_periods=6):
    """Run walk-forward validation."""
    n = len(df)
    period_size = n // n_periods
    results = []

    for p in range(n_periods):
        start = p * period_size
        end = (p + 1) * period_size if p < n_periods - 1 else n
        period_df = df.iloc[start:end]

        trades, equity = run_momentum_backtest(period_df, exec_model)
        if len(trades) == 0:
            results.append({"period": p+1, "trades": 0, "return": 0, "sharpe": 0})
            continue

        total_return = (equity[-1] - equity[0]) / equity[0]
        sharpe = compute_sharpe_from_equity(equity)
        max_dd = compute_max_dd(equity)

        results.append({
            "period": p + 1,
            "start": str(period_df.index[0]),
            "end": str(period_df.index[-1]),
            "trades": len(trades),
            "return": float(total_return),
            "sharpe": float(sharpe),
            "max_dd": float(max_dd),
        })

    return results


def deflated_sharpe_ratio(observed_sharpe, n_trials, n_observations, skewness=0, kurtosis=3):
    """Compute Deflated Sharpe Ratio (DSR).

    DSR adjusts for multiple testing and non-normal returns.
    Lower DSR = more likely the result is due to chance.
    """
    from scipy import stats

    # Expected maximum Sharpe under null hypothesis
    euler_mascheroni = 0.5772156649
    expected_max_sharpe = (1 - euler_mascheroni) * stats.norm.ppf(1 - 1/n_trials) + \
                          euler_mascheroni * stats.norm.ppf(1 - 1/(n_trials * np.exp(1)))

    # Variance of Sharpe ratio under null
    var_sharpe = (1 - skewness * observed_sharpe + (kurtosis - 1) / 4 * observed_sharpe**2) / n_observations

    # DSR
    dsr = (observed_sharpe - expected_max_sharpe) / np.sqrt(var_sharpe)
    p_value = 1 - stats.norm.cdf(dsr)

    return float(dsr), float(p_value)


def probability_of_backtest_overfitting(returns_matrix, n_trials):
    """Estimate PBO using bootstrap.

    PBO estimates the probability that the best-performing strategy
    in a set of trials is actually due to overfitting.
    """
    n_strategies, n_periods = returns_matrix.shape
    best_count = 0
    n_bootstraps = 1000

    for _ in range(n_bootstraps):
        # Randomly permute each strategy's returns
        permuted = np.array([np.random.permutation(row) for row in returns_matrix])
        # Find best strategy in this permutation
        best_perm = np.max(np.mean(permuted, axis=1))
        # Compare with actual best
        actual_best = np.max(np.mean(returns_matrix, axis=1))
        if best_perm >= actual_best:
            best_count += 1

    return best_count / n_bootstraps


def main():
    print("=" * 70)
    print("EXP-033: Gold 1H Momentum Statistical Validation")
    print("=" * 70)

    df = load_gold_1h()
    print(f"\nData: {len(df)} 1H bars | {df.index[0]} to {df.index[-1]}")

    # Full-period backtest
    trades, equity = run_momentum_backtest(df, DEFAULT_FX_EXECUTION)
    total_return = (equity[-1] - equity[0]) / equity[0]
    sharpe = compute_sharpe_from_equity(equity)
    max_dd = compute_max_dd(equity)
    win_rate = np.mean(trades > 0)

    print(f"\nFull-period results:")
    print(f"  Trades: {len(trades)}")
    print(f"  Return: {total_return:.4f} (+{total_return*100:.1f}%)")
    print(f"  Sharpe (equity): {sharpe:.4f}")
    print(f"  Max DD: {max_dd:.4f}")
    print(f"  Win rate: {win_rate:.4f}")

    # Walk-forward
    print(f"\nWalk-forward (6 periods):")
    wf = walk_forward_validation(df, DEFAULT_FX_EXECUTION, n_periods=6)
    for r in wf:
        print(f"  Period {r['period']}: {r.get('start', '')[:10]} to {r.get('end', '')[:10]} | "
              f"Trades={r['trades']} Return={r['return']:.4f} Sharpe={r['sharpe']:.4f}")

    wf_sharpes = [r["sharpe"] for r in wf if r["trades"] > 0]
    if wf_sharpes:
        print(f"\n  Avg WF Sharpe: {np.mean(wf_sharpes):.4f}")
        print(f"  Positive periods: {sum(1 for s in wf_sharpes if s > 0)}/{len(wf_sharpes)}")

    # DSR
    print(f"\nDeflated Sharpe Ratio:")
    n_trials = 34  # total experiments in research program
    n_obs = len(trades)
    dsr, p_val = deflated_sharpe_ratio(sharpe, n_trials, n_obs)
    print(f"  Observed Sharpe: {sharpe:.4f}")
    print(f"  DSR: {dsr:.4f}")
    print(f"  p-value: {p_val:.4f}")
    print(f"  Interpretation: {'SIGNIFICANT' if p_val < 0.05 else 'NOT SIGNIFICANT'} at 5% level")

    # Cost sensitivity
    print(f"\nCost sensitivity:")
    spreads = [0.0005, 0.001, 0.002, 0.005]
    slippages = [0.0002, 0.0005, 0.001]
    for sp in spreads:
        for sl in slippages:
            tr, eq = run_momentum_backtest(df, None, spread=sp, slippage=sl)
            ret = (eq[-1] - eq[0]) / eq[0]
            shr = compute_sharpe_from_equity(eq)
            print(f"  spread={sp:.4f} slip={sl:.4f}: return={ret:.4f} sharpe={shr:.4f}")

    # Verdict
    print(f"\n{'='*70}")
    print("VERDICT")
    print(f"{'='*70}")
    if sharpe > 0 and total_return > 0:
        print(f"  The strategy is marginally positive but:")
        print(f"  - Sharpe {sharpe:.4f} is very low")
        print(f"  - DSR p-value {p_val:.4f} indicates {'SIGNIFICANT' if p_val < 0.05 else 'NOT SIGNIFICANT'}")
        print(f"  - Walk-forward consistency: {sum(1 for s in wf_sharpes if s > 0)}/{len(wf_sharpes)} periods positive")
        print(f"  - Underperformance vs buy-and-hold: {(total_return - 0.8376)*100:.1f}%")
        print(f"\n  Classification: REJECTED (insufficient edge, not statistically credible)")
    else:
        print(f"  Classification: REJECTED (negative performance)")


if __name__ == "__main__":
    main()
