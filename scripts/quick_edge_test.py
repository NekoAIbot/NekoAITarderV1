#!/usr/bin/env python3
"""Minimal fast test: does ANY edge exist in this data?

Tests multiple baselines and timeframes.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FX_DIR = ROOT / "data" / "FX_DATA" / "PARQUET"

def load(sym, start, end, max_rows=5000):
    df = pd.read_parquet(FX_DIR / f"{sym}.parquet")
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()
    df = df[(df.index >= start) & (df.index <= end)]
    if max_rows and len(df) > max_rows:
        df = df.tail(max_rows)
    return df

def test_strategy(name, signals, df, cost=0.00015):
    """Test a strategy given a signal array (1=buy, -1=sell)."""
    n = len(df) - 2
    if len(signals) != n:
        signals = signals[:n]

    entries = df["open"].values[1:n+1]
    exits = df["open"].values[2:n+2]
    rets = signals * (exits - entries) / entries - cost

    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    wr = len(wins) / n if n > 0 else 0
    pf = np.sum(wins) / abs(np.sum(losses)) if len(losses) > 0 and np.sum(losses) != 0 else 0
    shr = np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(252)
    total = np.sum(rets)
    eq = np.cumprod(1 + rets)
    dd = np.min((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq))

    print(f"  {name}:")
    print(f"    Trades: {n}, Total: {total:.4f}, Sharpe: {shr:.3f}")
    print(f"    WinRate: {wr:.3f}, PF: {pf:.3f}, MaxDD: {dd:.4f}")
    print(f"    AvgWin: {np.mean(wins) if len(wins) > 0 else 0:.6f}, AvgLoss: {np.mean(losses) if len(losses) > 0 else 0:.6f}")
    return {"sharpe": shr, "total": total, "wr": wr, "pf": pf, "dd": dd}

# Test on multiple timeframes by resampling
print("Loading data (1m)...")
sym = "EURUSD"
df_1m = load(sym, "2024-01-01", "2024-12-31", max_rows=50000)
print(f"  {sym}: {len(df_1m)} rows (1m)")

# Resample to 5m, 15m, 1H
print("\nResampling...")
df_5m = df_1m.resample("5min").agg({
    "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
}).dropna()
df_15m = df_1m.resample("15min").agg({
    "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
}).dropna()
df_1h = df_1m.resample("1h").agg({
    "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
}).dropna()
df_4h = df_1m.resample("4h").agg({
    "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
}).dropna()
df_1d = df_1m.resample("1d").agg({
    "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
}).dropna()

print(f"  5m: {len(df_5m)} rows")
print(f"  15m: {len(df_15m)} rows")
print(f"  1H: {len(df_1h)} rows")
print(f"  4H: {len(df_4h)} rows")
print(f"  1D: {len(df_1d)} rows")

# Cost per timeframe (approximate)
costs = {
    "1m": 0.00015,
    "5m": 0.0002,
    "15m": 0.0003,
    "1H": 0.0005,
    "4H": 0.001,
    "1D": 0.002,
}

results = {}

for tf_name, df, cost in [("1m", df_1m, 0.00015), ("5m", df_5m, 0.0002),
                            ("15m", df_15m, 0.0003), ("1H", df_1h, 0.0005),
                            ("4H", df_4h, 0.001), ("1D", df_1d, 0.002)]:
    print(f"\n{'='*70}")
    print(f"TIMEFRAME: {tf_name} (cost={cost})")
    print(f"{'='*70}")

    n = len(df) - 2

    # Test 1: Buy & Hold
    signals_buy = np.ones(n)
    r = test_strategy("Buy&Hold", signals_buy, df, cost)
    results[f"{tf_name}_buyhold"] = r

    # Test 2: Random
    np.random.seed(42)
    signals_rand = np.random.choice([1, -1], size=n)
    r = test_strategy("Random", signals_rand, df, cost)
    results[f"{tf_name}_random"] = r

    # Test 3: Momentum
    prev_ret = df["close"].diff().values
    signals_mom = np.where(prev_ret[1:n+1] > 0, 1, -1)
    r = test_strategy("Momentum", signals_mom, df, cost)
    results[f"{tf_name}_momentum"] = r

    # Test 4: SMA Crossover
    sma_fast = df["close"].rolling(5).mean().values
    sma_slow = df["close"].rolling(20).mean().values
    raw_signals = np.where(sma_fast > sma_slow, 1, -1)
    signals_sma = raw_signals[:n]
    r = test_strategy("SMA_Xover", signals_sma, df, cost)
    results[f"{tf_name}_sma"] = r

# Summary
print("\n" + "="*70)
print("COMPARISON ACROSS TIMEFRAMES")
print("="*70)
print(f"{'Strategy':<20} {'Timeframe':<10} {'Sharpe':>10} {'Total':>10} {'WinRate':>10} {'PF':>10}")
print("-"*70)

for name, r in sorted(results.items()):
    tf, strat = name.rsplit("_", 1)
    print(f"{strat:<20} {tf:<10} {r['sharpe']:>10.3f} {r['total']:>10.4f} {r['wr']:>10.3f} {r['pf']:>10.3f}")

# Analysis
print("\n" + "="*70)
print("ANALYSIS")
print("="*70)

best = max(results.items(), key=lambda x: x[1]['sharpe'])
print(f"Best overall: {best[0]} with Sharpe={best[1]['sharpe']:.3f}")

if best[1]['sharpe'] > 0.5:
    print("RESULT: Potentially viable edge detected")
elif best[1]['sharpe'] > 0:
    print("RESULT: Weak positive edge")
else:
    print("RESULT: NO EDGE DETECTED")
    print("\nAll timeframes and strategies lose money after costs.")
    print("1M through 1D on EURUSD is indistinguishable from random walk.")
    print("\nPossible explanations:")
    print("  1. EURUSD is the most efficient market (tightest spreads, most participants)")
    print("  2. The data may have issues (zero volume, missing info)")
    print("  3. FX markets at these timeframes may not be predictable from price alone")
    print("\nRecommended next steps:")
    print("  1. Test other assets (crypto, indices)")
    print("  2. Test with news/macro data")
    print("  3. Test cross-asset signals (e.g., DXY, gold)")
    print("  4. Accept no edge and stop")
