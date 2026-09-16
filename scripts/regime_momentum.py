#!/usr/bin/env python3
"""Regime-filtered momentum research.

Tests if filtering momentum by market regime improves the edge.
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

def detect_regime(df, lookback=20):
    """Detect trending vs ranging regime."""
    sma_fast = df["close"].rolling(lookback // 2).mean()
    sma_slow = df["close"].rolling(lookback).mean()
    trend_strength = (sma_fast - sma_slow) / sma_slow

    # Volatility
    vol = df["close"].pct_change().rolling(lookback).std()

    # ADX-like: measure of directional movement
    up_moves = df["high"].diff()
    down_moves = -df["low"].diff()
    plus_dm = np.where((up_moves > down_moves) & (up_moves > 0), up_moves, 0)
    minus_dm = np.where((down_moves > up_moves) & (down_moves > 0), down_moves, 0)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs()
    ], axis=1).max(axis=1)

    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(lookback).mean() / tr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(lookback).mean() / tr

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    adx = dx.rolling(lookback).mean()

    return adx, trend_strength, vol

def test_momentum_regime_filtered(df, cost, adx_threshold=25):
    """Test momentum only when ADX > threshold (trending)."""
    n = len(df) - 2
    if n < 50:
        return None

    adx, trend_strength, vol = detect_regime(df)

    prev_ret = df["close"].diff().values
    raw_signals = np.where(prev_ret[1:n+1] > 0, 1, -1)

    # Filter: only trade when ADX > threshold
    adx_values = adx.values[1:n+1]
    regime_filter = adx_values > adx_threshold

    # Apply filter
    signals = np.where(regime_filter, raw_signals, 0)  # 0 = no trade

    # Calculate returns
    entries = df["open"].values[1:n+1]
    exits = df["open"].values[2:n+2]

    # Only calculate for non-zero signals
    mask = signals != 0
    if mask.sum() == 0:
        return None

    rets = signals[mask] * (exits[mask] - entries[mask]) / entries[mask] - cost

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
        "n_filtered": mask.sum(),
        "sharpe": float(shr),
        "total": float(total),
        "win_rate": float(wr),
        "pf": float(pf),
        "max_dd": float(dd),
        "avg_adx": float(np.mean(adx_values[mask])),
    }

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
        "n_filtered": n,
        "sharpe": float(shr),
        "total": float(total),
        "win_rate": float(wr),
        "pf": float(pf),
        "max_dd": float(dd),
        "avg_adx": 0.0,
    }

# Load data
print("Loading data...")
df_full = load("EURUSD", "2016-01-01", "2025-12-31")
df_1h = resample(df_full, "1h")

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

# Test different ADX thresholds
print("\n" + "="*70)
print("REGIME-FILTERED MOMENTUM (1H)")
print("="*70)

for adx_thresh in [0, 15, 20, 25, 30]:
    print(f"\nADX threshold: {adx_thresh}")
    results = []
    for start, end in test_periods:
        test_df = df_1h[(df_1h.index >= start) & (df_1h.index <= end)]
        if len(test_df) < 50:
            continue

        r = test_momentum_regime_filtered(test_df, cost, adx_threshold=adx_thresh)
        if r:
            results.append(r)

    if results:
        pos = sum(1 for r in results if r["total"] > 0)
        avg_s = np.mean([r["sharpe"] for r in results])
        total_r = sum(r["total"] for r in results)
        avg_trades = np.mean([r["n_trades"] for r in results])
        avg_filtered = np.mean([r["n_filtered"] for r in results])
        print(f"  Periods: {len(results)}, Pos: {pos}, Avg Sharpe: {avg_s:.3f}, Total: {total_r:.4f}")
        print(f"  Avg trades: {avg_trades:.0f}, Avg filtered: {avg_filtered:.0f}")

# Compare with raw momentum
print("\n" + "="*70)
print("RAW MOMENTUM (no filter)")
print("="*70)
results = []
for start, end in test_periods:
    test_df = df_1h[(df_1h.index >= start) & (df_1h.index <= end)]
    if len(test_df) < 50:
        continue
    r = test_momentum(test_df, cost)
    if r:
        results.append(r)

pos = sum(1 for r in results if r["total"] > 0)
avg_s = np.mean([r["sharpe"] for r in results])
total_r = sum(r["total"] for r in results)
print(f"Periods: {len(results)}, Pos: {pos}, Avg Sharpe: {avg_s:.3f}, Total: {total_r:.4f}")
