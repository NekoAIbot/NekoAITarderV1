#!/usr/bin/env python3
"""Flux Signal Generation Engine — uses frozen RF model + multi-TP logic."""
import sys
from pathlib import Path
from typing import Optional, Dict, Any

import pandas as pd
import numpy as np
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.market_data_rt import load_market_data
from scripts.regime_analyzer import detect_regime
from scripts.multi_tp import generate_tp_levels, calculate_atr
from scripts.signal_lifecycle import register_signal, create_signal_id

MODEL_PATH = PROJECT_ROOT / "models" / "flux_rf_barrier_v1.0.joblib"
SUPPORTED = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]


def load_model():
    """Load the frozen RF model artifact."""
    if not MODEL_PATH.exists():
        return None
    artifact = joblib.load(MODEL_PATH)
    # Artifact contains per-symbol models
    if isinstance(artifact, dict) and "models" in artifact:
        return artifact["models"]
    return artifact


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build price-only features matching training."""
    close = df["close"]
    ret1 = close.pct_change(1)
    ret5 = close.pct_change(5)
    return pd.DataFrame({"ret1": ret1, "ret5": ret5})


def generate_signal_for_symbol(
    symbol: str,
    model,
    prob_threshold: float = 0.55,
) -> Optional[Dict[str, Any]]:
    """Generate a signal for a single symbol using the frozen model."""
    df = load_market_data(symbol, lookback=200)
    if df is None or len(df) < 50:
        return None

    # Build features
    X = build_features(df)
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # ATR
    atr = calculate_atr(df)
    if np.isnan(atr) or atr <= 0:
        return None

    # SMA50 for trend filter
    sma50 = close.rolling(50).mean()

    # Get latest valid bar
    i = len(X) - 1
    while i >= 0 and (np.isnan(X.iloc[i, 0]) or np.isnan(X.iloc[i, 1])
                      or np.isnan(atr) or np.isnan(sma50.iloc[i])):
        i -= 1
    if i < 0:
        return None

    # Model prediction
    x_row = X.iloc[i].values.reshape(1, -1)
    prob = float(model.predict_proba(x_row)[0][1])

    if prob < prob_threshold:
        return None

    # Trend filter
    trend_pass = close.iloc[i] > sma50.iloc[i]
    if not trend_pass:
        return None

    direction = "LONG" if prob >= 0.5 else "SHORT"
    entry = float(close.iloc[i])

    # SL: 1R (ATR) from entry
    if direction == "LONG":
        sl = entry - atr
    else:
        sl = entry + atr

    # Generate multi-TP levels
    tp_result = generate_tp_levels(df, direction, entry, sl, atr, max_tps=5)
    tp_levels = tp_result["tp_levels"]
    tp_reasoning = tp_result["reasoning"]

    # Require at least 2 defensible TPs
    if len(tp_levels) < 2:
        return None

    # Regime
    regime = detect_regime(df)

    # Build features dict for storage
    features = {
        "ret1": float(X.iloc[i, 0]),
        "ret5": float(X.iloc[i, 1]),
    }

    # Build signal
    signal = {
        "signal_id": create_signal_id(),
        "symbol": symbol,
        "direction": direction,
        "entry": entry,
        "stop_loss": sl,
        "sl": sl,
        "tp_levels": tp_levels,
        "take_profit_1": tp_levels[0] if len(tp_levels) > 0 else None,
        "take_profit_2": tp_levels[1] if len(tp_levels) > 1 else None,
        "take_profit_3": tp_levels[2] if len(tp_levels) > 2 else None,
        "take_profit_4": tp_levels[3] if len(tp_levels) > 3 else None,
        "take_profit_5": tp_levels[4] if len(tp_levels) > 4 else None,
        "tp_reasoning": tp_reasoning,
        "atr": float(atr),
        "r_value": float(atr),
        "model_probability": prob,
        "confidence": prob,
        "model_version": "FLUX-RF-BARRIER-v1.0",
        "regime": regime["trend"],
        "volatility": regime["volatility"],
        "structure": regime["structure"],
        "timeframe": "M15",
        "features": features,
        "thesis": f"Model predicts {direction} with {prob:.0%} probability. "
                  f"Regime: {regime['trend']}, Vol: {regime['volatility']}.",
        "invalidation": f"Price closes {'below' if direction == 'LONG' else 'above'} SL.",
        "status": "PREDICTED",
    }

    return signal


def scan_all_markets(models: dict, prob_threshold: float = 0.55) -> list:
    """Scan all supported markets for signals."""
    signals = []
    for symbol in SUPPORTED:
        if symbol not in models:
            continue
        sig = generate_signal_for_symbol(symbol, models[symbol], prob_threshold)
        if sig:
            signals.append(sig)
    return signals


def main():
    print("Flux Signal Generation Engine")
    models = load_model()
    if models is None:
        print("Model not found")
        return
    signals = scan_all_markets(models)
    print(f"Generated {len(signals)} signals")
    for s in signals:
        print(f"  {s['symbol']} {s['direction']} @ {s['entry']:.5f} "
              f"(P={s['model_probability']:.3f}, TPs={len(s['tp_levels'])})")


if __name__ == "__main__":
    main()
