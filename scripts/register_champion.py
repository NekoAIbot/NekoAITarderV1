#!/usr/bin/env python3
"""Register the champion model in the model registry."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.model_registry import ModelRegistry, ModelRecord
from datetime import datetime, timezone

def main():
    registry = ModelRegistry()
    
    # Check if already registered
    existing = [r for r in registry.records if r.name == "RF Barrier +0.5R/-1R"]
    if existing:
        print(f"Model already registered: {existing[0].model_id}")
        print(f"Status: {existing[0].status}")
        return
    
    # Register the champion candidate
    record = ModelRecord(
        model_id="",  # Auto-generated
        name="RF Barrier +0.5R/-1R",
        version=1,
        model_type="RandomForestClassifier",
        feature_version="price_only_v1",
        dataset_version="fx_gold_2019_2024_v1",
        training_cutoff="2024-12-31",
        training_timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        symbols=["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"],
        n_samples=1271,
        validation_score=0.812,  # Holdout AUC
        oos_score=0.812,
        walk_forward_score=2.41,  # Avg Sharpe
        sharpe=2.41,
        max_drawdown=0.1092,
        win_rate=0.721,
        n_trades=470,
        status="candidate",
        promotion_reason="Research champion candidate — pending operational validation",
        rejection_reason=None,
        metadata={
            "tp_mult": 0.5,
            "sl_mult": 1.0,
            "hold_bars": 3,
            "trend_filter": "close > SMA50",
            "prob_threshold": 0.55,
            "r_definition": "ATR(14)",
            "features": ["ret1", "ret5"],
            "dsr_p": 0.0,
            "pbo": 0.0,
            "holdout_trades": 165,
            "holdout_pnl": 63900.99,
            "holdout_sharpe": 3.05,
            "holdout_auc": 0.812,
            "fx_gold_correlation": -0.1025,
        }
    )
    
    model_id = registry.add_record(record)
    print(f"Model registered: {model_id}")
    print(f"Name: {record.name}")
    print(f"Status: {record.status}")
    print(f"Symbols: {record.symbols}")
    print(f"Validation AUC: {record.validation_score}")
    print(f"Walk-forward Sharpe: {record.walk_forward_score}")
    
    # Print summary
    summary = registry.summary()
    print(f"\nRegistry summary: {summary}")

if __name__ == "__main__":
    main()
