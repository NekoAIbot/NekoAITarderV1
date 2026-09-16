#!/usr/bin/env python3
"""Download XAUUSD historical data from Dukascopy using dukascopy-node CLI."""
import subprocess
from pathlib import Path

TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]
FROM_DATE = "2010-01-01"   # deeper but manageable; adjust as needed
TO_DATE = "2025-12-31"


def download(timeframe: str, output_dir: Path) -> bool:
    out_file = output_dir / f"XAUUSD_{timeframe}.csv"
    if out_file.exists() and out_file.stat().st_size > 0:
        print(f"  Already exists: {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")
        return True
    cmd = [
        "npx", "dukascopy-node",
        "-i", "xauusd",
        "-from", FROM_DATE,
        "-to", TO_DATE,
        "-t", timeframe,
        "-f", "csv",
        "-dir", str(output_dir),
    ]
    print(f"  Downloading {timeframe}: {FROM_DATE} -> {TO_DATE} ...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            size = out_file.stat().st_size / 1024 if out_file.exists() else 0
            print(f"  Saved: {out_file} ({size:.1f} KB)")
            return True
        else:
            print(f"  ERROR (exit {result.returncode}): {result.stderr[:300]}")
            return False
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT for {timeframe}")
        return False
    except Exception as e:
        print(f"  EXCEPTION: {e}")
        return False


def main():
    output_dir = Path("data/raw/xauusd")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {output_dir}")
    for tf in TIMEFRAMES:
        download(tf, output_dir)


if __name__ == "__main__":
    main()
