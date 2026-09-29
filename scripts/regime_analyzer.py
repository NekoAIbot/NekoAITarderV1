#!/usr/bin/env python3
"""Flux Regime Analyzer — detects market regime from price data."""
import pandas as pd
import numpy as np
from typing import Dict, Any


def detect_regime(df: pd.DataFrame) -> Dict[str, Any]:
    """Detect market regime from price data."""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    
    # Trend detection
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean() if len(close) >= 200 else None
    
    trend = "NEUTRAL"
    if sma20.iloc[-1] > sma50.iloc[-1]:
        trend = "BULLISH"
    elif sma20.iloc[-1] < sma50.iloc[-1]:
        trend = "BEARISH"
    
    # Volatility regime
    returns = close.pct_change()
    vol = returns.rolling(20).std()
    vol_pct = vol.rolling(100).rank(pct=True)
    current_vol_pct = vol_pct.iloc[-1] if len(vol_pct) > 0 else 0.5
    
    if current_vol_pct > 0.7:
        volatility = "HIGH"
    elif current_vol_pct < 0.3:
        volatility = "LOW"
    else:
        volatility = "NORMAL"
    
    # Structure
    recent_high = high.tail(20).max()
    recent_low = low.tail(20).min()
    current_price = close.iloc[-1]
    
    if current_price > recent_high * 0.99:
        structure = "BREAKOUT"
    elif current_price < recent_low * 1.01:
        structure = "BREAKDOWN"
    elif current_price > sma20.iloc[-1]:
        structure = "ABOVE_AVG"
    else:
        structure = "BELOW_AVG"
    
    # ATR
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1]
    atr_pct = (atr / current_price) * 100 if current_price > 0 else 0
    
    return {
        "trend": trend,
        "volatility": volatility,
        "structure": structure,
        "atr": float(atr),
        "atr_pct": float(atr_pct),
        "vol_percentile": float(current_vol_pct),
    }


def main():
    from scripts.market_data_rt import load_market_data
    print("Flux Regime Analyzer")
    for symbol in ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]:
        df = load_market_data(symbol)
        if df is not None:
            regime = detect_regime(df)
            print(f"  {symbol}: {regime['trend']} / {regime['volatility']} / {regime['structure']}")


if __name__ == "__main__":
    main()
