#!/usr/bin/env python3
"""Flux Prediction Outcome Monitor — Phase 4.

Monitors unresolved predictions and determines market outcomes.
Runs continuously to resolve predictions even if nobody executes them.
"""
import json
import time
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

from prediction_system import (
    get_unresolved_predictions,
    update_prediction_outcome,
    get_prediction,
    PREDICTIONS_FILE,
)

# Market data paths
DATA_PATHS = {
    "EURUSD": Path("data/FX_DATA/PARQUET/EURUSD.parquet"),
    "GBPUSD": Path("data/FX_DATA/PARQUET/GBPUSD.parquet"),
    "AUDUSD": Path("data/FX_DATA/PARQUET/AUDUSD.parquet"),
    "USDCHF": Path("data/FX_DATA/PARQUET/USDCHF.parquet"),
    "XAUUSD": Path("data/raw/xauusd/GC_F_daily.parquet"),
}


def load_market_data(symbol: str):
    """Load market data for outcome monitoring."""
    import pandas as pd
    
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


def check_prediction_outcome(prediction: dict, market_data) -> dict:
    """
    Check if a prediction's barriers were hit.
    
    Returns:
        dict with outcome_status, realized_outcome, mfe, mae, bars_held, theoretical_pnl
    """
    if market_data is None or len(market_data) == 0:
        return {"outcome_status": "UNRESOLVED"}
    
    entry_idx = None
    entry_price = prediction["entry_reference"]
    
    # Find the entry bar (closest to prediction timestamp)
    pred_time = prediction["timestamp"]
    for i, (idx, row) in enumerate(market_data.iterrows()):
        if str(idx)[:10] >= pred_time[:10]:
            entry_idx = i
            break
    
    if entry_idx is None:
        return {"outcome_status": "UNRESOLVED"}
    
    # Get entry bar data
    entry_bar = market_data.iloc[entry_idx]
    high = market_data["high"].iloc[entry_idx:]
    low = market_data["low"].iloc[entry_idx:]
    
    tp = prediction["target_reference"]
    sl = prediction["stop_reference"]
    max_bars = prediction.get("max_bars", 3)
    
    mfe = 0.0
    mae = 0.0
    outcome = None
    bars_held = 0
    
    # Check each bar
    for j in range(min(max_bars, len(high))):
        bars_held = j + 1
        current_high = high.iloc[j]
        current_low = low.iloc[j]
        
        # Update MFE/MAE
        if prediction["direction"] == "LONG":
            mfe = max(mfe, current_high - entry_price)
            mae = min(mae, current_low - entry_price)
        else:
            mfe = max(mfe, entry_price - current_low)
            mae = min(mae, entry_price - current_high)
        
        # Check barriers
        if prediction["direction"] == "LONG":
            if current_low <= sl:
                outcome = 0
                break
            if current_high >= tp:
                outcome = 1
                break
        else:
            if current_high >= sl:
                outcome = 0
                break
            if current_low <= tp:
                outcome = 1
                break
    
    # If neither barrier hit within max_bars
    if outcome is None:
        outcome_status = "EXPIRED"
        realized = 0  # Count as loss if neither hit
    elif outcome == 1:
        outcome_status = "RESOLVED"
        realized = 1
    else:
        outcome_status = "RESOLVED"
        realized = 0
    
    # Calculate theoretical PnL
    r_value = prediction.get("r_value", 1.0)
    if realized == 1:
        theoretical_pnl = r_value * 0.5  # +0.5R
    else:
        theoretical_pnl = -r_value * 1.0  # -1R
    
    return {
        "outcome_status": outcome_status,
        "realized_outcome": realized,
        "mfe": round(mfe, 4),
        "mae": round(mae, 4),
        "bars_held": bars_held,
        "theoretical_pnl": round(theoretical_pnl, 2),
    }


def monitor_predictions():
    """Check all unresolved predictions and update outcomes."""
    unresolved = get_unresolved_predictions()
    
    if not unresolved:
        print("No unresolved predictions to monitor.")
        return
    
    print(f"Monitoring {len(unresolved)} unresolved predictions...")
    
    for pred in unresolved:
        symbol = pred["symbol"]
        market_data = load_market_data(symbol)
        
        if market_data is None:
            print(f"  {pred['prediction_id']}: No market data for {symbol}")
            continue
        
        result = check_prediction_outcome(pred, market_data)
        
        if result["outcome_status"] != "UNRESOLVED":
            update_prediction_outcome(
                prediction_id=pred["prediction_id"],
                outcome_status=result["outcome_status"],
                realized_outcome=result.get("realized_outcome"),
                mfe=result.get("mfe"),
                mae=result.get("mae"),
                theoretical_pnl=result.get("theoretical_pnl"),
                bars_held=result.get("bars_held", 0),
                note=f"Auto-resolved: {result['outcome_status']}",
            )
            print(f"  {pred['prediction_id']}: {result['outcome_status']} (outcome={result.get('realized_outcome')})")
        else:
            print(f"  {pred['prediction_id']}: Still monitoring...")


def get_outcome_stats() -> dict:
    """Get statistics on prediction outcomes."""
    if not PREDICTIONS_FILE.exists():
        return {}
    
    total = 0
    resolved = 0
    expired = 0
    wins = 0
    losses = 0
    total_mfe = 0.0
    total_mae = 0.0
    
    with open(PREDICTIONS_FILE) as f:
        for line in f:
            record = json.loads(line.strip())
            total += 1
            if record["outcome_status"] == "RESOLVED":
                resolved += 1
                if record["realized_market_outcome"] == 1:
                    wins += 1
                else:
                    losses += 1
            elif record["outcome_status"] == "EXPIRED":
                expired += 1
            
            if record["mfe"] is not None:
                total_mfe += record["mfe"]
            if record["mae"] is not None:
                total_mae += record["mae"]
    
    win_rate = wins / (wins + losses) if (wins + losses) > 0 else 0.0
    avg_mfe = total_mfe / resolved if resolved > 0 else 0.0
    avg_mae = total_mae / resolved if resolved > 0 else 0.0
    
    return {
        "total": total,
        "resolved": resolved,
        "expired": expired,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "avg_mfe": round(avg_mfe, 4),
        "avg_mae": round(avg_mae, 4),
    }


def main():
    print("=" * 60)
    print("Flux Prediction Outcome Monitor — Phase 4")
    print("=" * 60)
    
    # Monitor existing predictions
    monitor_predictions()
    
    # Print stats
    stats = get_outcome_stats()
    print(f"\nOutcome stats: {stats}")
    
    print("\nDONE")


if __name__ == "__main__":
    main()
