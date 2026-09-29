#!/usr/bin/env python3
"""Flux Prediction Record System — Phase 3.

Every model prediction becomes a first-class persistent record.
Predictions exist independently of execution.
"""
import json
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

PREDICTIONS_FILE = Path(__file__).parent.parent / "models" / "predictions.jsonl"


def create_prediction(
    symbol: str,
    direction: str,
    probability: float,
    entry_reference: float,
    stop_reference: float,
    target_reference: float,
    r_value: float,
    trend_state: str,
    model_version: str = "FLUX-RF-BARRIER-v1.0",
    feature_version: str = "price_only_v1",
    data_version: str = "fx_gold_2019_2024_v1",
    spread: float = 0.0,
    estimated_cost: float = 0.0,
    market_state: str = "unknown",
) -> dict:
    """Create a new prediction record."""
    prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    
    record = {
        "prediction_id": prediction_id,
        "timestamp": timestamp,
        "symbol": symbol,
        "direction": direction,
        "model_probability": probability,
        "model_version": model_version,
        "feature_version": feature_version,
        "data_version": data_version,
        "entry_reference": entry_reference,
        "stop_reference": stop_reference,
        "target_reference": target_reference,
        "r_value": r_value,
        "trend_state": trend_state,
        "market_state": market_state,
        "spread": spread,
        "estimated_execution_cost": estimated_cost,
        "qualification_status": "PENDING",
        "execution_status": "NOT_EXECUTED",
        "manually_executed": False,
        "automatically_executed": False,
        "outcome_status": "UNRESOLVED",
        "outcome_timestamp": None,
        "realized_market_outcome": None,
        "mfe": None,
        "mae": None,
        "theoretical_pnl": None,
        "actual_execution_pnl": None,
        "bars_held": 0,
        "max_bars": 3,
        "notes": [],
    }
    
    return record


def save_prediction(record: dict):
    """Append prediction to persistent storage."""
    with open(PREDICTIONS_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record["prediction_id"]


def get_prediction(prediction_id: str) -> Optional[dict]:
    """Retrieve a prediction by ID."""
    if not PREDICTIONS_FILE.exists():
        return None
    
    with open(PREDICTIONS_FILE) as f:
        for line in f:
            record = json.loads(line.strip())
            if record["prediction_id"] == prediction_id:
                return record
    return None


def get_unresolved_predictions() -> list:
    """Get all predictions that are still being monitored."""
    if not PREDICTIONS_FILE.exists():
        return []
    
    unresolved = []
    with open(PREDICTIONS_FILE) as f:
        for line in f:
            record = json.loads(line.strip())
            if record["outcome_status"] == "UNRESOLVED":
                unresolved.append(record)
    return unresolved


def update_prediction_outcome(
    prediction_id: str,
    outcome_status: str,
    realized_outcome: Optional[float] = None,
    mfe: Optional[float] = None,
    mae: Optional[float] = None,
    theoretical_pnl: Optional[float] = None,
    bars_held: int = 0,
    note: str = "",
):
    """Update a prediction with its outcome."""
    if not PREDICTIONS_FILE.exists():
        return False
    
    records = []
    found = False
    
    with open(PREDICTIONS_FILE) as f:
        for line in f:
            record = json.loads(line.strip())
            if record["prediction_id"] == prediction_id:
                record["outcome_status"] = outcome_status
                record["outcome_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                record["realized_market_outcome"] = realized_outcome
                record["mfe"] = mfe
                record["mae"] = mae
                record["theoretical_pnl"] = theoretical_pnl
                record["bars_held"] = bars_held
                if note:
                    record["notes"].append(note)
                found = True
            records.append(record)
    
    if found:
        with open(PREDICTIONS_FILE, "w") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")
    
    return found


def get_prediction_stats() -> dict:
    """Get summary statistics for all predictions."""
    if not PREDICTIONS_FILE.exists():
        return {
            "total": 0,
            "resolved": 0,
            "unresolved": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
        }
    
    total = 0
    resolved = 0
    unresolved = 0
    wins = 0
    losses = 0
    
    with open(PREDICTIONS_FILE) as f:
        for line in f:
            record = json.loads(line.strip())
            total += 1
            if record["outcome_status"] == "RESOLVED":
                resolved += 1
                if record["realized_market_outcome"] == 1:
                    wins += 1
                elif record["realized_market_outcome"] == 0:
                    losses += 1
            else:
                unresolved += 1
    
    win_rate = wins / (wins + losses) if (wins + losses) > 0 else 0.0
    
    return {
        "total": total,
        "resolved": resolved,
        "unresolved": unresolved,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
    }


def main():
    print("=" * 60)
    print("Flux Prediction Record System — Phase 3")
    print("=" * 60)
    
    # Create a test prediction
    record = create_prediction(
        symbol="XAUUSD",
        direction="LONG",
        probability=0.82,
        entry_reference=2650.0,
        stop_reference=2625.0,
        target_reference=2662.5,
        r_value=25.0,
        trend_state="ABOVE_SMA50",
        spread=0.16,
        estimated_cost=0.16,
    )
    
    prediction_id = save_prediction(record)
    print(f"\nCreated prediction: {prediction_id}")
    print(f"  Symbol: {record['symbol']}")
    print(f"  Direction: {record['direction']}")
    print(f"  Probability: {record['model_probability']}")
    print(f"  Entry: {record['entry_reference']}")
    print(f"  SL: {record['stop_reference']}")
    print(f"  TP: {record['target_reference']}")
    
    # Retrieve it
    retrieved = get_prediction(prediction_id)
    print(f"\nRetrieved: {retrieved['prediction_id']}")
    
    # Update outcome
    update_prediction_outcome(
        prediction_id=prediction_id,
        outcome_status="RESOLVED",
        realized_outcome=1,
        mfe=20.0,
        mae=-5.0,
        theoretical_pnl=12.5,
        bars_held=2,
        note="TP hit",
    )
    
    # Get stats
    stats = get_prediction_stats()
    print(f"\nPrediction stats: {stats}")
    
    print("\nDONE")


if __name__ == "__main__":
    main()
