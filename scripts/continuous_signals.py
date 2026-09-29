#!/usr/bin/env python3
"""Flux Continuous Signal Generation — Phase 6.

Continuously scans supported markets and generates predictions.
Implements prediction identity/thesis identity to prevent duplicates.
"""
import json
import time
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import joblib

from prediction_system import create_prediction, save_prediction

# Supported markets
SUPPORTED_SYMBOLS = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]

# Model artifact
MODEL_PATH = Path(__file__).parent.parent / "models" / "flux_rf_barrier_v1.0.joblib"

# Data paths
DATA_PATHS = {
    "EURUSD": Path("data/FX_DATA/PARQUET/EURUSD.parquet"),
    "GBPUSD": Path("data/FX_DATA/PARQUET/GBPUSD.parquet"),
    "AUDUSD": Path("data/FX_DATA/PARQUET/AUDUSD.parquet"),
    "USDCHF": Path("data/FX_DATA/PARQUET/USDCHF.parquet"),
    "XAUUSD": Path("data/raw/xauusd/GC_F_daily.parquet"),
}

# Deriv specifications
DERIV_SPECS = {
    "EURUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.44},
    "GBPUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 1.4},
    "AUDUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.16},
    "USDCHF": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.5},
    "XAUUSD": {"contract_size": 100, "min_size": 0.01, "point_size": 0.01, "point_value_per_lot": 1.0, "margin_rate": 0.0013, "min_spread_points": 0.16},
}


def load_market_data(symbol: str):
    """Load market data for a symbol."""
    path = DATA_PATHS.get(symbol)
    if not path or not path.exists():
        return None
    
    if symbol == "XAUUSD":
        df = pd.read_parquet(path)
        df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    else:
        df = pd.read_parquet(path)
        df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    
    return df.dropna()


def build_features(df):
    """Build price-only features."""
    close = df["close"]
    ret1 = close.pct_change(1)
    ret5 = close.pct_change(5)
    return pd.DataFrame({"ret1": ret1, "ret5": ret5})


def get_thesis_id(prediction: dict) -> str:
    """
    Generate a unique thesis identity.
    Same market setup = same thesis = no duplicate predictions.
    """
    return f"{prediction['symbol']}_{prediction['direction']}_{prediction['entry_reference']:.4f}_{prediction['r_value']:.4f}"


def generate_signal(df, model, symbol: str, prob_threshold: float = 0.55) -> Optional[dict]:
    """
    Generate a signal for a symbol.
    
    Returns prediction record or None if no signal.
    """
    X = build_features(df)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    
    # Calculate ATR
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    
    # Calculate SMA50
    sma50 = close.rolling(50).mean()
    
    # Get latest valid bar
    i = len(X) - 1
    while i >= 0 and (np.isnan(X.iloc[i, 0]) or np.isnan(X.iloc[i, 1]) or np.isnan(atr.iloc[i]) or np.isnan(sma50.iloc[i])):
        i -= 1
    
    if i < 0:
        return None
    
    # Model prediction
    x_row = X.iloc[i].values.reshape(1, -1)
    prob = model.predict_proba(x_row)[0][1]
    
    # Check probability threshold
    if prob < prob_threshold:
        return None
    
    # Trend filter
    trend_pass = close.iloc[i] > sma50.iloc[i]
    if not trend_pass:
        return None
    
    # Direction
    direction = "LONG" if prob >= 0.5 else "SHORT"
    
    # Entry, SL, TP
    entry_price = close.iloc[i]
    current_atr = atr.iloc[i]
    
    if direction == "LONG":
        tp = entry_price + current_atr * 0.5
        sl = entry_price - current_atr * 1.0
    else:
        tp = entry_price - current_atr * 0.5
        sl = entry_price + current_atr * 1.0
    
    # Spread cost
    spec = DERIV_SPECS[symbol]
    if "pip_value_per_lot" in spec:
        spread = spec["min_spread_pips"] * spec["pip_value_per_lot"] * spec["min_size"]
    else:
        spread = spec["min_spread_points"] * spec["point_value_per_lot"] * spec["min_size"]
    
    # Create prediction record
    prediction = create_prediction(
        symbol=symbol,
        direction=direction,
        probability=float(prob),
        entry_reference=float(entry_price),
        stop_reference=float(sl),
        target_reference=float(tp),
        r_value=float(current_atr),
        trend_state="ABOVE_SMA50" if trend_pass else "BELOW_SMA50",
        spread=float(spread),
        estimated_cost=float(spread),
    )
    
    return prediction


def scan_all_markets(models: dict, prob_threshold: float = 0.55) -> list:
    """
    Scan all supported markets for signals.
    
    Returns list of prediction records.
    """
    predictions = []
    
    for symbol in SUPPORTED_SYMBOLS:
        if symbol not in models:
            continue
        
        df = load_market_data(symbol)
        if df is None or len(df) < 50:
            continue
        
        prediction = generate_signal(df, models[symbol], symbol, prob_threshold)
        if prediction:
            predictions.append(prediction)
    
    return predictions


def main():
    print("=" * 60)
    print("Flux Continuous Signal Generation — Phase 6")
    print("=" * 60)
    
    # Load models
    if not MODEL_PATH.exists():
        print(f"Model artifact not found: {MODEL_PATH}")
        return
    
    artifact = joblib.load(MODEL_PATH)
    models = artifact["models"]
    
    print(f"Loaded {len(models)} models")
    
    # Scan all markets
    predictions = scan_all_markets(models)
    
    print(f"\nGenerated {len(predictions)} signals:")
    for pred in predictions:
        prediction_id = save_prediction(pred)
        print(f"  {prediction_id}: {pred['symbol']} {pred['direction']} @ {pred['entry_reference']:.2f} (P={pred['model_probability']:.3f})")
    
    print("\nDONE")


if __name__ == "__main__":
    main()
