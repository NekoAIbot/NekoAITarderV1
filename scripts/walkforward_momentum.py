#!/usr/bin/env python3
"""Walk-forward validation of momentum edge.

Tests if momentum strategy survives:
1. Multiple OOS periods (not just 2024)
2. Walk-forward with expanding/rolling windows
3. Statistical significance
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FX_DIR = ROOT / "data" / "FX_DATA" / "PARQUET"

def load(sym, start, end):
    df = pd.read_parquet(FX_DIR / f"{sym}.parquet")
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()
    df = df[(df.index >= start) & (df.index <= end)]
    return df

def resample(df, tf):
    return df.resample(tf).agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna()

def test_momentum(df, cost):
    """Test momentum strategy."""
    n = len(df) - 2
    if n < 10:
        return None

    prev_ret = df["close"].diff().values
    signals = np.where(prev_ret[1:n+1] > 0, 1, -1)

    entries = df["open"].values[1:n+1]
    exits = df["open"].values[2:n+2]
    rets = signals * (exits - entries) / entries - cost

    if len(rets) == 0:
        return None

    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    wr = len(wins) / len(rets)
    pf = np.sum(wins) / abs(np.sum(losses)) if len(losses) > 0 and np.sum(losses) != 0 else 0
    shr = np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(252)
    total = np.sum(rets)
    eq = np.cumprod(1 + rets)
    dd = np.min((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq))

    return {
        "n_trades": len(rets),
        "sharpe": float(shr),
        "total": float(total),
        "win_rate": float(wr),
        "pf": float(pf),
        "max_dd": float(dd),
    }

# Load full EURUSD data
print("Loading EURUSD data...")
df_full = load("EURUSD", "2016-01-01", "2025-12-31")
print(f"  Total: {len(df_full)} rows")

# Resample to 1H
df_1h = resample(df_full, "1h")
print(f"  1H: {len(df_1h)} rows")

# Walk-forward test: train on expanding window, test on next 6 months
print("\n" + "="*70)
print("WALK-FORWARD MOMENTUM (1H)")
print("="*70)

cost = 0.0005  # 1H cost

# Define test periods
test_periods = [
    ("2019-01-01", "2019-06-30"),
    ("2019-07-01", "2019-12-31"),
    ("2020-01-01", "2020-06-30"),
    ("2020-07-01", "2020-12-31"),
    ("2021-01-01", "2021-06-30"),
    ("2021-07-01", "2021-12-31"),
    ("2022-01-01", "2022-06-30"),
    ("2022-07-01", "2022-12-31"),
    ("2023-01-01", "2023-06-30"),
    ("2023-07-01", "2023-12-31"),
    ("2024-01-01", "2024-06-30"),
    ("2024-07-01", "2024-12-31"),
]

results = []
for start, end in test_periods:
    test_df = df_1h[(df_1h.index >= start) & (df_1h.index <= end)]
    if len(test_df) < 50:
        continue

    r = test_momentum(test_df, cost)
    if r:
        results.append({**r, "period": f"{start} to {end}"})
        print(f"  {start} to {end}: trades={r['n_trades']}, Sharpe={r['sharpe']:.3f}, Total={r['total']:.4f}")

# Aggregate
print("\n" + "="*70)
print("AGGREGATE RESULTS")
print("="*70)

total_trades = sum(r["n_trades"] for r in results)
total_return = sum(r["total"] for r in results)
total_positive = sum(1 for r in results if r["total"] > 0)
avg_sharpe = np.mean([r["sharpe"] for r in results])
avg_win_rate = np.mean([r["win_rate"] for r in results])
avg_pf = np.mean([r["pf"] for r in results])

print(f"Total periods tested: {len(results)}")
print(f"Total trades: {total_trades}")
print(f"Total return: {total_return:.4f}")
print(f"Positive periods: {total_positive}/{len(results)}")
print(f"Avg Sharpe: {avg_sharpe:.3f}")
print(f"Avg Win Rate: {avg_win_rate:.3f}")
print(f"Avg Profit Factor: {avg_pf:.3f}")

# Sharpe consistency
sharpes = [r["sharpe"] for r in results]
pos_sharpes = sum(1 for s in sharpes if s > 0)
print(f"Periods with positive Sharpe: {pos_sharpes}/{len(results)}")

# Statistical significance (t-stat)
t_stat = np.mean(sharpes) / (np.std(sharpes) / np.sqrt(len(sharpes)) + 1e-9)
print(f"T-statistic: {t_stat:.3f}")

print("\n" + "="*70)
print("VERDICT")
print("="*70)

if pos_sharpes >= len(results) * 0.7 and avg_sharpe > 0.5:
    print("RESULT: Momentum edge appears ROBUST")
    print(f"  - Positive in {pos_sharpes}/{len(results)} periods")
    print(f"  - Average Sharpe: {avg_sharpe:.3f}")
    print(f"  - T-stat: {t_stat:.3f}")
elif pos_sharpes >= len(results) * 0.5 and avg_sharpe > 0:
    print("RESULT: Momentum edge appears but is INCONSISTENT")
    print(f"  - Positive in {pos_sharpes}/{len(results)} periods")
    print(f"  - Average Sharpe: {avg_sharpe:.3f}")
else:
    print("RESULT: No robust momentum edge")
    print(f"  - Positive in {pos_sharpes}/{len(results)} periods")

# Test other timeframes
print("\n" + "="*70)
print("MOMENTUM ACROSS TIMEFRAMES")
print("="*70)

for tf_name, tf, cost in [("5m", "5min", 0.0002), ("15m", "15min", 0.0003),
                           ("1H", "1h", 0.0005), ("4H", "4h", 0.001)]:
    df_tf = resample(df_full, tf)

    # Test each period
    period_results = []
    for start, end in test_periods:
        test_df = df_tf[(df_tf.index >= start) & (df_tf.index <= end)]
        if len(test_df) < 50:
            continue
        r = test_momentum(test_df, cost)
        if r:
            period_results.append(r)

    if period_results:
        pos = sum(1 for r in period_results if r["total"] > 0)
        avg_s = np.mean([r["sharpe"] for r in period_results])
        total_r = sum(r["total"] for r in period_results)
        print(f"  {tf_name}: periods={len(period_results)}, pos={pos}, avg_sharpe={avg_s:.3f}, total={total_r:.4f}")
