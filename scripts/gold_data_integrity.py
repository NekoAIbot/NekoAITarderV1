#!/usr/bin/env python3
"""EXP-111: Gold data integrity verification.
Phase 1 — verify timestamps, OHLC integrity, missing data, duplicates, ordering.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def verify_gold_data():
    print("=" * 70)
    print("EXP-111: Gold Data Integrity Verification")
    print("=" * 70)
    
    results = {}
    
    # Check daily data
    p = Path("data/raw/xauusd/GC_F_daily.parquet")
    if not p.exists():
        print(f"ERROR: {p} not found")
        return None
    
    df = pd.read_parquet(p)
    print(f"\nDaily data: {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    print(f"Index type: {type(df.index)}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"Frequency: {pd.infer_freq(df.index)}")
    
    # Check for duplicates
    dup_count = df.index.duplicated().sum()
    print(f"\nDuplicate timestamps: {dup_count}")
    
    # Check for missing values
    print(f"\nMissing values per column:")
    for col in df.columns:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            print(f"  {col}: {n_missing} ({n_missing/len(df)*100:.2f}%)")
    
    # Check OHLC integrity
    print(f"\nOHLC integrity checks:")
    high_low = (df["high"] >= df["low"]).all()
    high_close = (df["high"] >= df["close"]).all()
    low_close = (df["low"] <= df["close"]).all()
    high_open = (df["high"] >= df["open"]).all()
    low_open = (df["low"] <= df["open"]).all()
    print(f"  high >= low: {high_low}")
    print(f"  high >= close: {high_close}")
    print(f"  low <= close: {low_close}")
    print(f"  high >= open: {high_open}")
    print(f"  low <= open: {low_open}")
    
    # Check for zero/negative values
    print(f"\nZero/negative values:")
    for col in df.columns:
        n_zero = (df[col] <= 0).sum()
        if n_zero > 0:
            print(f"  {col}: {n_zero} zero/negative values")
    
    # Check date ordering
    is_ordered = df.index.is_monotonic_increasing
    print(f"\nDate ordering: {'OK' if is_ordered else 'NOT ORDERED'}")
    
    # Check for gaps
    diffs = df.index.to_series().diff()
    expected_freq = pd.Timedelta(days=1)
    gaps = diffs[diffs > expected_freq]
    print(f"Gaps > 1 day: {len(gaps)}")
    if len(gaps) > 0:
        print(f"  Largest gap: {gaps.max()}")
    
    # Check for outliers (returns)
    df["ret"] = df["close"].pct_change()
    ret_std = df["ret"].std()
    outliers = df[abs(df["ret"]) > 5 * ret_std]
    print(f"\nReturn outliers (>5 std): {len(outliers)}")
    if len(outliers) > 0:
        print(f"  Largest |return|: {outliers['ret'].abs().max():.4f}")
    
    # Save results
    results = {
        "experiment_id": "EXP-111",
        "data_file": str(p),
        "n_rows": len(df),
        "columns": list(df.columns),
        "date_range": [str(df.index[0]), str(df.index[-1])],
        "duplicates": int(dup_count),
        "missing_values": {col: int(df[col].isna().sum()) for col in df.columns},
        "ohlc_integrity": {
            "high_ge_low": bool(high_low),
            "high_ge_close": bool(high_close),
            "low_le_close": bool(low_close),
            "high_ge_open": bool(high_open),
            "low_le_open": bool(low_open),
        },
        "date_ordered": bool(is_ordered),
        "gaps_gt_1day": len(gaps),
        "outliers_gt_5std": len(outliers),
    }
    
    return results

if __name__ == "__main__":
    results = verify_gold_data()
    if results:
        Path("models/exp111_gold_data_integrity.json").write_text(json.dumps(results, indent=2))
        print("\nResults saved.")
