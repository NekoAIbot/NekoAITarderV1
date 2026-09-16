#!/usr/bin/env python3
"""Multi-symbol momentum edge verification."""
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

symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF"]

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

cost = 0.0005

print("="*70)
print("MULTI-SYMBOL MOMENTUM EDGE (1H)")
print("="*70)

all_results = {}

for sym in symbols:
    print(f"\n{sym}:")
    df_full = load(sym, "2016-01-01", "2025-12-31")
    df_1h = resample(df_full, "1h")

    results = []
    for start, end in test_periods:
        test_df = df_1h[(df_1h.index >= start) & (df_1h.index <= end)]
        if len(test_df) < 50:
            continue
        r = test_momentum(test_df, cost)
        if r:
            results.append(r)

    if results:
        pos = sum(1 for r in results if r["total"] > 0)
        avg_s = np.mean([r["sharpe"] for r in results])
        total_r = sum(r["total"] for r in results)
        avg_trades = np.mean([r["n_trades"] for r in results])
        all_results[sym] = {
            "periods": len(results),
            "pos": pos,
            "avg_sharpe": avg_s,
            "total": total_r,
            "avg_trades": avg_trades,
        }
        print(f"  Periods: {len(results)}, Pos: {pos}, Avg Sharpe: {avg_s:.3f}, Total: {total_r:.4f}")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)

total_periods = sum(r["periods"] for r in all_results.values())
total_pos = sum(r["pos"] for r in all_results.values())
total_return = sum(r["total"] for r in all_results.values())
avg_sharpe = np.mean([r["avg_sharpe"] for r in all_results.values()])

print(f"Total symbols: {len(all_results)}")
print(f"Total periods: {total_periods}")
print(f"Positive periods: {total_pos}/{total_periods}")
print(f"Total return: {total_return:.4f}")
print(f"Avg Sharpe: {avg_sharpe:.3f}")

print(f"\n{'Symbol':<10} {'Periods':>8} {'Pos':>5} {'AvgSharpe':>10} {'Total':>10}")
print("-"*50)
for sym, r in sorted(all_results.items()):
    print(f"{sym:<10} {r['periods']:>8} {r['pos']:>5} {r['avg_sharpe']:>10.3f} {r['total']:>10.4f}")

print("\n" + "="*70)
print("VERDICT")
print("="*70)

if total_pos >= total_periods * 0.6 and avg_sharpe > 0.5:
    print("RESULT: Momentum edge is ROBUST across symbols")
    print(f"  - Positive in {total_pos}/{total_periods} periods")
    print(f"  - Average Sharpe: {avg_sharpe:.3f}")
elif total_pos >= total_periods * 0.5 and avg_sharpe > 0:
    print("RESULT: Momentum edge exists but is INCONSISTENT")
    print(f"  - Positive in {total_pos}/{total_periods} periods")
    print(f"  - Average Sharpe: {avg_sharpe:.3f}")
else:
    print("RESULT: No robust momentum edge")
    print(f"  - Positive in {total_pos}/{total_periods} periods")
