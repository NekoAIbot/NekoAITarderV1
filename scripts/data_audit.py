#!/usr/bin/env python3
"""Data quality audit for FX research universe."""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

DATA_DIR = Path("data/FX_DATA/PARQUET")
SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF"]

def audit_symbol(symbol: str) -> dict:
    """Audit a single symbol's data quality."""
    file_path = DATA_DIR / f"{symbol}.parquet"
    if not file_path.exists():
        return {"error": f"File not found: {file_path}"}
    
    df = pd.read_parquet(file_path)
    
    # Basic info
    n_rows = len(df)
    start_time = df.index[0]
    end_time = df.index[-1]
    
    # Check for duplicates
    n_duplicates = df.index.duplicated().sum()
    
    # Check for missing values
    missing = df.isnull().sum().to_dict()
    
    # Check for out-of-order timestamps
    is_monotonic = df.index.is_monotonic_increasing
    
    # Check for zero/negative prices
    zero_prices = (df[["open", "high", "low", "close"]] <= 0).sum().sum()
    
    # Check OHLC consistency
    ohlc_errors = 0
    for col in ["open", "close"]:
        ohlc_errors += (df[col] > df["high"]).sum()
        ohlc_errors += (df[col] < df["low"]).sum()
    
    # Check for gaps (1-minute data should have no gaps during market hours)
    # For now, just report the time range
    time_span = end_time - start_time
    
    # Resample to 1H and check
    df_1h = df.resample("1h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }).dropna()
    
    return {
        "symbol": symbol,
        "timeframe": "1m",
        "n_rows": n_rows,
        "start_time": str(start_time),
        "end_time": str(end_time),
        "time_span_days": time_span.days,
        "n_duplicates": int(n_duplicates),
        "missing_values": missing,
        "is_monotonic": is_monotonic,
        "zero_prices": int(zero_prices),
        "ohlc_errors": int(ohlc_errors),
        "n_1h_bars": len(df_1h),
        "file_size_mb": file_path.stat().st_size / (1024 * 1024),
    }

def main():
    print("=" * 70)
    print("FX DATA QUALITY AUDIT")
    print("=" * 70)
    
    results = {}
    for symbol in SYMBOLS:
        print(f"\nAuditing {symbol}...")
        result = audit_symbol(symbol)
        results[symbol] = result
        
        if "error" in result:
            print(f"  ERROR: {result['error']}")
            continue
        
        print(f"  Rows: {result['n_rows']:,}")
        print(f"  Period: {result['start_time']} to {result['end_time']}")
        print(f"  Span: {result['time_span_days']} days")
        print(f"  1H bars: {result['n_1h_bars']:,}")
        print(f"  Duplicates: {result['n_duplicates']}")
        print(f"  Monotonic: {result['is_monotonic']}")
        print(f"  Zero prices: {result['zero_prices']}")
        print(f"  OHLC errors: {result['ohlc_errors']}")
        print(f"  File size: {result['file_size_mb']:.1f} MB")
    
    # Save results
    output_file = Path("models/data_quality_audit.json")
    output_file.parent.mkdir(exist_ok=True)
    import json
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nAudit saved to: {output_file}")

if __name__ == "__main__":
    main()
