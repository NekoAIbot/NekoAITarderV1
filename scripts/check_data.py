#!/usr/bin/env python3
"""Check data freshness."""
import pandas as pd

for sym, path in [
    ("EURUSD", "data/FX_DATA/PARQUET/EURUSD.parquet"),
    ("GBPUSD", "data/FX_DATA/PARQUET/GBPUSD.parquet"),
    ("AUDUSD", "data/FX_DATA/PARQUET/AUDUSD.parquet"),
    ("USDCHF", "data/FX_DATA/PARQUET/USDCHF.parquet"),
    ("XAUUSD", "data/raw/xauusd/GC_F_daily.parquet"),
]:
    try:
        df = pd.read_parquet(path)
        last = df.index[-1] if hasattr(df, "index") else df.iloc[-1, 0]
        print(f"{sym}: {len(df)} rows, latest={last}")
    except Exception as e:
        print(f"{sym}: ERROR {e}")
