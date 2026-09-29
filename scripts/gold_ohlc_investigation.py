#!/usr/bin/env python3
"""EXP-112: Investigate Gold OHLC integrity violations."""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def investigate_ohlc_violations():
    print("=" * 70)
    print("EXP-112: Gold OHLC Integrity Investigation")
    print("=" * 70)
    
    p = Path("data/raw/xauusd/GC_F_daily.parquet")
    df = pd.read_parquet(p)
    
    # Find violations
    close_gt_high = df[df["close"] > df["high"]]
    close_lt_low = df[df["close"] < df["low"]]
    
    print(f"\nClose > High violations: {len(close_gt_high)}")
    if len(close_gt_high) > 0:
        print(close_gt_high[["open", "high", "low", "close"]].head(10))
        print(f"  Max violation: {(close_gt_high['close'] - close_gt_high['high']).max():.2f}")
    
    print(f"\nClose < Low violations: {len(close_lt_low)}")
    if len(close_lt_low) > 0:
        print(close_lt_low[["open", "high", "low", "close"]].head(10))
        print(f"  Max violation: {(close_lt_low['low'] - close_lt_low['close']).max():.2f}")
    
    # Check if violations are small (rounding errors) or large (data errors)
    if len(close_gt_high) > 0:
        violations = close_gt_high["close"] - close_gt_high["high"]
        print(f"\nClose > High violation stats:")
        print(f"  Mean: {violations.mean():.4f}")
        print(f"  Max: {violations.max():.4f}")
        print(f"  Min: {violations.min():.4f}")
    
    if len(close_lt_low) > 0:
        violations = close_lt_low["low"] - close_lt_low["close"]
        print(f"\nClose < Low violation stats:")
        print(f"  Mean: {violations.mean():.4f}")
        print(f"  Max: {violations.max():.4f}")
        print(f"  Min: {violations.min():.4f}")
    
    # Check if these are the same bars
    if len(close_gt_high) > 0 and len(close_lt_low) > 0:
        common = close_gt_high.index.intersection(close_lt_low.index)
        print(f"\nBars with both violations: {len(common)}")
    
    # Check date distribution of violations
    if len(close_gt_high) > 0:
        print(f"\nClose > High violations by year:")
        print(close_gt_high.groupby(close_gt_high.index.year).size())
    
    if len(close_lt_low) > 0:
        print(f"\nClose < Low violations by year:")
        print(close_lt_low.groupby(close_lt_low.index.year).size())
    
    # Check if violations are in the training period (2019-2024)
    train_start = pd.Timestamp("2019-01-01")
    train_end = pd.Timestamp("2024-12-31")
    
    train_violations = 0
    if len(close_gt_high) > 0:
        train_violations += len(close_gt_high[(close_gt_high.index >= train_start) & (close_gt_high.index <= train_end)])
    if len(close_lt_low) > 0:
        train_violations += len(close_lt_low[(close_lt_low.index >= train_start) & (close_lt_low.index <= train_end)])
    
    print(f"\nViolations in training period (2019-2024): {train_violations}")
    
    # Recommendation
    print(f"\nRecommendation:")
    if train_violations == 0:
        print("  No violations in training period. Safe to proceed.")
    elif train_violations < 10:
        print(f"  {train_violations} violations in training period. Likely rounding errors.")
        print("  Recommend: Clip close to [low, high] range before training.")
    else:
        print(f"  {train_violations} violations in training period. Data quality issue.")
        print("  Recommend: Investigate data source before proceeding.")

if __name__ == "__main__":
    investigate_ohlc_violations()
