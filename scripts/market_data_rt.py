#!/usr/bin/env python3
"""Flux Market Data Fetcher — real-time data for signal generation."""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any

DATA_PATHS = {
    "EURUSD": Path("data/FX_DATA/PARQUET/EURUSD.parquet"),
    "GBPUSD": Path("data/FX_DATA/PARQUET/GBPUSD.parquet"),
    "AUDUSD": Path("data/FX_DATA/PARQUET/AUDUSD.parquet"),
    "USDCHF": Path("data/FX_DATA/PARQUET/USDCHF.parquet"),
    "XAUUSD": Path("data/raw/xauusd/GC_F_daily.parquet"),
}


def load_market_data(symbol: str, lookback: int = 200) -> Optional[pd.DataFrame]:
    """Load recent market data for a symbol."""
    path = DATA_PATHS.get(symbol)
    if not path or not path.exists():
        return None
    
    if symbol == "XAUUSD":
        df = pd.read_parquet(path)
        df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    else:
        df = pd.read_parquet(path)
        df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    
    df = df.dropna()
    if len(df) < 50:
        return None
    
    return df.tail(lookback)


def get_current_price(symbol: str) -> Optional[float]:
    """Get the most recent close price."""
    df = load_market_data(symbol, lookback=1)
    if df is None or len(df) == 0:
        return None
    return float(df["close"].iloc[-1])


def get_price_at(symbol: str, index: int = -1) -> Optional[float]:
    """Get price at a specific index."""
    df = load_market_data(symbol)
    if df is None or len(df) == 0:
        return None
    try:
        return float(df["close"].iloc[index])
    except IndexError:
        return None


def get_ohlc(symbol: str, index: int = -1) -> Optional[Dict[str, float]]:
    """Get OHLC at a specific index."""
    df = load_market_data(symbol)
    if df is None or len(df) == 0:
        return None
    try:
        row = df.iloc[index]
        return {
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
        }
    except IndexError:
        return None


def main():
    print("Flux Market Data Fetcher")
    for symbol in ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]:
        price = get_current_price(symbol)
        print(f"  {symbol}: {price}")


if __name__ == "__main__":
    main()
