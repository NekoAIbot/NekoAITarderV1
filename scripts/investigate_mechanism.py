#!/usr/bin/env python3
"""Deep investigation of EXP-011 open-to-open edge mechanism.

Investigates:
1. Cost model realism
2. Open-to-open vs close-to-close returns
3. Session/time-of-day effects
4. Gap analysis
5. Leakage audit
"""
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


def investigate_open_to_open(df_1h, sym):
    """Investigate why open-to-open is profitable when close-to-close is not."""
    print(f"\n{'='*70}")
    print(f"OPEN-TO-OPEN EDGE INVESTIGATION: {sym}")
    print(f"{'='*70}")

    n = len(df_1h)
    if n < 100:
        return

    # === 1. Close-to-close analysis ===
    print("\n[1] CLOSE-TO-CLOSE ANALYSIS")
    print("-" * 70)

    close_ret = df_1h["close"].pct_change().dropna()
    prev_close_ret = close_ret[:-1].values
    next_close_ret = close_ret[1:].values

    # Alignment: do consecutive returns have same direction?
    alignment = np.mean(np.sign(prev_close_ret) == np.sign(next_close_ret))
    print(f"  Consecutive close-to-close alignment: {alignment:.4f}")

    # Autocorrelation
    autocorr = np.corrcoef(prev_close_ret, next_close_ret)[0, 1]
    print(f"  Close-to-close autocorrelation: {autocorr:.6f}")

    # === 2. Open-to-open analysis ===
    print("\n[2] OPEN-TO-OPEN ANALYSIS")
    print("-" * 70)

    open_ret = df_1h["open"].pct_change().dropna()
    prev_open_ret = open_ret[:-1].values
    next_open_ret = open_ret[1:].values

    alignment_oo = np.mean(np.sign(prev_open_ret) == np.sign(next_open_ret))
    print(f"  Consecutive open-to-open alignment: {alignment_oo:.4f}")

    autocorr_oo = np.corrcoef(prev_open_ret, next_open_ret)[0, 1]
    print(f"  Open-to-open autocorrelation: {autocorr_oo:.6f}")

    # === 3. Close-to-open gap analysis ===
    print("\n[3] CLOSE-TO-OPEN GAP ANALYSIS")
    print("-" * 70)

    close_to_open = (df_1h["open"].values[1:] - df_1h["close"].values[:-1]) / df_1h["close"].values[:-1]

    print(f"  Mean close-to-open gap: {np.mean(close_to_open):.6f}")
    print(f"  Std close-to-open gap: {np.std(close_to_open):.6f}")
    print(f"  Mean absolute gap: {np.mean(np.abs(close_to_open)):.6f}")

    # Gap direction vs next open-to-open return
    gap_direction = np.sign(close_to_open[:-1])
    next_oo_direction = np.sign(open_ret.values[1:])

    gap_alignment = np.mean(gap_direction == next_oo_direction)
    print(f"  Gap direction vs next open-to-open: {gap_alignment:.4f}")

    # === 4. Decompose strategy returns ===
    print("\n[4] STRATEGY RETURN DECOMPOSITION")
    print("-" * 70)

    # Strategy: signal from close[t-1] vs close[t-2], entry at open[t], exit at open[t+1]
    prev_close = df_1h["close"].values[:-2]
    curr_close = df_1h["close"].values[1:-1]
    signals = np.where(curr_close > prev_close, 1, -1)

    entries = df_1h["open"].values[1:-1]
    exits = df_1h["open"].values[2:]

    # Decompose returns
    open_to_open_ret = (exits - entries) / entries
    close_to_open_gap = (entries - df_1h["close"].values[:-2]) / df_1h["close"].values[:-2]
    open_to_close_ret = (df_1h["close"].values[1:-1] - entries) / entries

    # Strategy return = signal * open_to_open_ret
    strategy_ret = signals * open_to_open_ret

    # What fraction comes from gap vs intraday?
    gap_component = signals * close_to_open_gap
    intraday_component = signals * open_to_close_ret

    print(f"  Mean strategy return: {np.mean(strategy_ret):.6f}")
    print(f"  Mean gap component: {np.mean(gap_component):.6f}")
    print(f"  Mean intraday component: {np.mean(intraday_component):.6f}")
    print(f"  Gap contribution: {np.mean(gap_component) / (np.mean(strategy_ret) + 1e-9) * 100:.1f}%")
    print(f"  Intraday contribution: {np.mean(intraday_component) / (np.mean(strategy_ret) + 1e-9) * 100:.1f}%")

    # === 5. Session analysis ===
    print("\n[5] SESSION ANALYSIS")
    print("-" * 70)

    hours = df_1h.index.hour

    for hour in range(24):
        mask = hours[1:-1] == hour
        if mask.sum() < 10:
            continue

        hour_ret = strategy_ret[mask]
        hour_gap = gap_component[mask]
        hour_intraday = intraday_component[mask]

        print(f"  Hour {hour:02d}: trades={mask.sum():4d}, strat_ret={np.mean(hour_ret):.6f}, "
              f"gap={np.mean(hour_gap):.6f}, intraday={np.mean(hour_intraday):.6f}")

    # === 6. Day-of-week analysis ===
    print("\n[6] DAY-OF-WEEK ANALYSIS")
    print("-" * 70)

    dow = df_1h.index.dayofweek

    for day in range(5):
        mask = dow[1:-1] == day
        if mask.sum() < 10:
            continue

        day_ret = strategy_ret[mask]
        day_gap = gap_component[mask]

        print(f"  Day {day}: trades={mask.sum():4d}, strat_ret={np.mean(day_ret):.6f}, gap={np.mean(day_gap):.6f}")

    # === 7. Large gap analysis ===
    print("\n[7] LARGE GAP ANALYSIS")
    print("-" * 70)

    gap_threshold = np.percentile(np.abs(close_to_open), 90)
    large_gap_mask = np.abs(close_to_open[:-1]) > gap_threshold

    if large_gap_mask.sum() > 0:
        large_gap_ret = strategy_ret[large_gap_mask]
        small_gap_ret = strategy_ret[~large_gap_mask]

        print(f"  Large gaps (>{gap_threshold:.6f}): {large_gap_mask.sum()} trades, mean={np.mean(large_gap_ret):.6f}")
        print(f"  Small gaps: {(~large_gap_mask).sum()} trades, mean={np.mean(small_gap_ret):.6f}")

    # === 8. Volatility regime ===
    print("\n[8] VOLATILITY REGIME")
    print("-" * 70)

    volatility = df_1h["close"].pct_change().rolling(20).std().values[1:-1]
    vol_median = np.nanmedian(volatility)

    high_vol_mask = volatility > vol_median
    low_vol_mask = volatility <= vol_median

    if high_vol_mask.sum() > 0 and low_vol_mask.sum() > 0:
        high_vol_ret = strategy_ret[high_vol_mask]
        low_vol_ret = strategy_ret[low_vol_mask]

        print(f"  High volatility: {high_vol_mask.sum()} trades, mean={np.mean(high_vol_ret):.6f}")
        print(f"  Low volatility: {low_vol_mask.sum()} trades, mean={np.mean(low_vol_ret):.6f}")


def main():
    print("=" * 70)
    print("EXP-011 DEEP MECHANISM INVESTIGATION")
    print("=" * 70)

    symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF"]

    for sym in symbols:
        df_1h = resample(load(sym, "2019-01-01", "2024-12-31"), "1h")
        investigate_open_to_open(df_1h, sym)


if __name__ == "__main__":
    main()
