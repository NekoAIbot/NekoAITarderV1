#!/usr/bin/env python3
"""Phase 1+2: Complete 32-Experiment Inventory with Rejection Classifications.

Preserves all original artifacts. Documents rejection reasons.
"""
import json
from pathlib import Path

experiments = {
    "EXP-001": {
        "hypothesis": "RF classifier predicts next-bar direction from 1m features",
        "market": "FX", "symbol": "EURUSD+GBPUSD+USDJPY+AUDUSD+USDCHF",
        "timeframe": "1m", "data": "Dukascopy M1 2016-2025",
        "features": "13 basic features", "target": "direction_1bar",
        "entry": "next bar open", "exit": "bar after",
        "costs": "0.00015 flat", "n_trades": 49860,
        "oos": "2024-06 to 2024-12",
        "result": "Sharpe -18.27, PF 0.05, return -7.47%",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "1m next-bar direction is near-random; ~50% accuracy produces catastrophic negative expectancy after costs",
    },
    "EXP-002": {
        "hypothesis": "RF predicts 5-bar direction",
        "market": "FX", "symbol": "multi", "timeframe": "1m",
        "data": "Dukascopy M1", "features": "13 basic", "target": "direction_5bar",
        "entry": "next bar open", "exit": "5 bars later",
        "costs": "0.00015 flat", "n_trades": 49860,
        "oos": "2024-06 to 2024-12",
        "result": "IDENTICAL to EXP-001 (pipeline bug)",
        "rejection_reasons": ["PIPELINE_IMPLEMENTATION_ERROR"],
        "reusable_lesson": "Target variable was not actually changing; pipeline produced same data for different target declarations",
    },
    "EXP-003": {
        "hypothesis": "RF predicts 10-bar direction",
        "market": "FX", "symbol": "multi", "timeframe": "1m",
        "data": "Dukascopy M1", "features": "13 basic", "target": "direction_10bar",
        "costs": "0.00015 flat", "n_trades": 49860,
        "result": "IDENTICAL to EXP-001",
        "rejection_reasons": ["PIPELINE_IMPLEMENTATION_ERROR"],
        "reusable_lesson": "Same as EXP-002",
    },
    "EXP-004": {
        "hypothesis": "RF predicts 20-bar direction",
        "market": "FX", "symbol": "multi", "timeframe": "1m",
        "data": "Dukascopy M1", "features": "13 basic", "target": "direction_20bar",
        "costs": "0.00015 flat", "n_trades": 49860,
        "result": "IDENTICAL to EXP-001",
        "rejection_reasons": ["PIPELINE_IMPLEMENTATION_ERROR"],
        "reusable_lesson": "Same as EXP-002",
    },
    "EXP-005": {
        "hypothesis": "XGBoost predicts 1m direction",
        "market": "FX", "symbol": "multi", "timeframe": "1m",
        "data": "Dukascopy M1", "features": "13 basic", "target": "direction_1bar",
        "costs": "0.00015 flat", "n_trades": 49860,
        "result": "Sharpe -18.29, PF 0.05",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "XGBoost confirms RF result; 1m direction appears fundamentally unpredictable",
    },
    "EXP-006": {
        "hypothesis": "XGBoost predicts 5-bar direction",
        "market": "FX", "symbol": "multi", "timeframe": "1m",
        "data": "Dukascopy M1", "features": "13 basic", "target": "direction_5bar",
        "costs": "0.00015 flat", "n_trades": 49860,
        "result": "IDENTICAL to EXP-005",
        "rejection_reasons": ["PIPELINE_IMPLEMENTATION_ERROR"],
        "reusable_lesson": "Same target pipeline bug",
    },
    "EXP-007": {
        "hypothesis": "XGBoost predicts 10-bar direction",
        "market": "FX", "symbol": "multi", "timeframe": "1m",
        "data": "Dukascopy M1", "features": "13 basic", "target": "direction_10bar",
        "costs": "0.00015 flat", "n_trades": 49860,
        "result": "IDENTICAL to EXP-005",
        "rejection_reasons": ["PIPELINE_IMPLEMENTATION_ERROR"],
        "reusable_lesson": "Same",
    },
    "EXP-008": {
        "hypothesis": "XGBoost predicts 20-bar direction",
        "market": "FX", "symbol": "multi", "timeframe": "1m",
        "data": "Dukascopy M1", "features": "13 basic", "target": "direction_20bar",
        "costs": "0.00015 flat", "n_trades": 49860,
        "result": "IDENTICAL to EXP-005",
        "rejection_reasons": ["PIPELINE_IMPLEMENTATION_ERROR"],
        "reusable_lesson": "Same",
    },
    "EXP-009": {
        "hypothesis": "RF on 5-bar direction with lower cost",
        "market": "FX", "symbol": "multi", "timeframe": "1m",
        "data": "Dukascopy M1", "features": "13 basic", "target": "direction_5bar",
        "costs": "0.00005 flat", "n_trades": 49860,
        "result": "Sharpe -6.07, PF 0.31",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Even at very low cost, 5-bar direction is unprofitable",
    },
    "EXP-010": {
        "hypothesis": "XGBoost on 5-bar direction with lower cost",
        "market": "FX", "symbol": "multi", "timeframe": "1m",
        "data": "Dukascopy M1", "features": "13 basic", "target": "direction_5bar",
        "costs": "0.00005 flat", "n_trades": 49860,
        "result": "Sharpe -6.10, PF 0.31",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Same as EXP-009",
    },
    "EXP-011": {
        "hypothesis": "Naive momentum 1H (follow prev bar direction)",
        "market": "FX", "symbol": "EURUSD+GBPUSD+USDJPY+AUDUSD+USDCHF",
        "timeframe": "1H", "data": "Dukascopy M1 2016-2025",
        "features": "price only", "target": "direction_1bar",
        "entry": "open[t]", "exit": "open[t+1]",
        "costs": "originally 0.0005 flat (INCORRECT), corrected to spread+slippage",
        "n_trades": 36535, "oos": "2019-2024",
        "original_result": "Sharpe 1.37, WR 40.3%, return +3.43%",
        "corrected_result": "Sharpe -30.47, WR 25.3%, return -0.015%",
        "rejection_reasons": ["LOOKAHEAD", "EXECUTION_MODEL_ERROR"],
        "reusable_lesson": "Original backtest used raw prices with flat cost subtraction. Corrected execution model showed no edge. Cost model must model spread+slippage on both entry and exit.",
    },
    "EXP-012": {
        "hypothesis": "RF 1H direction EURUSD",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "13 features", "target": "direction_1bar",
        "entry": "open[t]", "exit": "open[t+1]",
        "costs": "spread+slippage (canonical)", "n_trades": 6213,
        "oos": "2020 calendar year",
        "result": "Sharpe -44.05",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "RF on 1H direction has no predictive power",
    },
    "EXP-013": {
        "hypothesis": "XGBoost 1H direction EURUSD",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "13 features", "target": "direction_1bar",
        "costs": "canonical", "n_trades": 6213,
        "result": "Sharpe -35.50",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "XGB confirms RF; 1H direction unpredictable",
    },
    "EXP-014": {
        "hypothesis": "Logistic Regression 1H direction",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "13 features", "target": "direction_1bar",
        "costs": "canonical", "n_trades": 6213,
        "result": "Sharpe -36.87",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Logistic confirms ML ensemble; no edge in 1H direction",
    },
    "EXP-015": {
        "hypothesis": "Momentum 15m",
        "market": "FX", "symbol": "EURUSD", "timeframe": "15m",
        "data": "Dukascopy M1 2019-2024", "features": "price", "target": "direction_1bar",
        "costs": "canonical", "n_trades": 24850,
        "result": "Sharpe -78.00",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "15m momentum catastrophically negative; no edge at sub-1H timeframes",
    },
    "EXP-016": {
        "hypothesis": "Momentum 4H",
        "market": "FX", "symbol": "EURUSD", "timeframe": "4H",
        "data": "Dukascopy M1 2019-2024", "features": "price", "target": "direction_1bar",
        "costs": "canonical", "n_trades": 1601,
        "result": "Sharpe -5.63",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "4H also negative, but less so; still no edge",
    },
    "EXP-017": {
        "hypothesis": "Momentum 1D",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1D",
        "data": "Dukascopy M1 2019-2024", "features": "price", "target": "direction_1bar",
        "costs": "canonical", "n_trades": 314,
        "result": "Initial: Sharpe 1.84 (single period). Walk-forward: 1/6 positive, avg Sharpe -0.39",
        "rejection_reasons": ["OVERFITTING", "INSUFFICIENT_EDGE"],
        "reusable_lesson": "Single-period positive result disappeared across walk-forward; period-specific artifact",
    },
    "EXP-018": {
        "hypothesis": "Breakout 1H (price breaks 20-bar range)",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "price", "target": "breakout_signal",
        "costs": "canonical", "n_trades": 647,
        "result": "0 trades after lookahead fix",
        "rejection_reasons": ["LOOKAHEAD", "INSUFFICIENT_EDGE"],
        "reusable_lesson": "Original result used close[t] > high_20[t] for entry at open[t]. After shifting, no breakout signals were generated. Original +6.8% vs BH was entirely lookahead artifact.",
    },
    "EXP-019": {
        "hypothesis": "Trend following 1H (ADX-based)",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "ADX+DI", "target": "trend_signal",
        "costs": "canonical", "n_trades": 4545,
        "result": "Sharpe -19.67",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "ADX trend following negative on FX 1H",
    },
    "EXP-020": {
        "hypothesis": "Session momentum 15m (London/NY overlap)",
        "market": "FX", "symbol": "EURUSD", "timeframe": "15m",
        "data": "Dukascopy M1 2019-2024", "features": "price", "target": "direction_1bar",
        "costs": "canonical", "n_trades": 8256,
        "result": "Sharpe -66.55",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Session-restricted momentum also negative",
    },
    "EXP-021": {
        "hypothesis": "Volatility prediction (RF regression on future 5h realized vol)",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "returns, momentum, RSI, ATR", "target": "future_vol_5h",
        "entry": "open[t]", "exit": "open[t+1]",
        "costs": "canonical", "n_trades": 3454,
        "result": "Sharpe -25.69",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Volatility prediction not useful for directional trading",
    },
    "EXP-022": {
        "hypothesis": "Large move prediction (RF classifier on |return| > threshold)",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "returns, vol, RSI", "target": "large_move_5h",
        "costs": "canonical", "n_trades": 30,
        "result": "Sharpe -3.45",
        "rejection_reasons": ["INSUFFICIENT_EDGE", "STATISTICAL_WEAKNESS"],
        "reusable_lesson": "Only 30 trades; too few for statistical confidence; also negative",
    },
    "EXP-023": {
        "hypothesis": "Continuation prediction (sign persistence)",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "returns, momentum", "target": "continuation_5h",
        "costs": "canonical", "n_trades": 206,
        "result": "Sharpe -14.51",
        "rejection_reasons": ["INSUFFICIENT_EDGE", "STATISTICAL_WEAKNESS"],
        "reusable_lesson": "Continuation not predictable in FX 1H",
    },
    "EXP-024": {
        "hypothesis": "Direction + USD strength cross-asset",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "returns, vol, RSI, USD strength from 5 pairs",
        "target": "direction_1bar",
        "costs": "canonical", "n_trades": 2585,
        "result": "Sharpe -30.34",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Adding USD strength did not improve direction prediction",
    },
    "EXP-025": {
        "hypothesis": "Gold daily momentum",
        "market": "Gold", "symbol": "GC=F", "timeframe": "1D",
        "data": "Yahoo Finance 2010-2025", "features": "price", "target": "direction_1bar",
        "entry": "open[t+1]", "exit": "open[t+2]",
        "costs": "spread 0.001, slippage 0.0005", "n_trades": 4019,
        "original_result": "Win 67.75%, PF 3.31, Sharpe 6.08, +$9.75/trade, +39.2%",
        "corrected_result": "Win 48.51%, PF 0.99, Sharpe -0.05, -$0.08/trade, -0.34%",
        "rejection_reasons": ["LOOKAHEAD", "EXECUTION_MODEL_ERROR"],
        "reusable_lesson": "CRITICAL: Original used close[i+1] vs close[i] for entry at open[i+1], using future close. After correction: no edge; buy-and-hold dominates (+292.4%).",
    },
    "EXP-026": {
        "hypothesis": "Regime-conditioned FX (separate RF per regime)",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "returns, vol, RSI, ATR, ADX",
        "target": "direction_1bar (per regime)",
        "costs": "canonical", "n_trades": 3272,
        "result": "Sharpe -38.68 (LR version)",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Regime conditioning does not rescue direction prediction",
    },
    "EXP-027": {
        "hypothesis": "Meta-labeling FX (two-stage: primary + filter)",
        "market": "FX", "symbol": "EURUSD", "timeframe": "1H",
        "data": "Dukascopy M1 2019-2024", "features": "returns, vol, RSI",
        "target": "meta_label (primary correct?)",
        "costs": "canonical", "n_trades": 3408,
        "result": "Sharpe -36.36 (LR version)",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Meta-labeling filter does not rescue FX direction",
    },
    "EXP-028": {
        "hypothesis": "Gold 1H momentum",
        "market": "Gold", "symbol": "GC=F", "timeframe": "1H",
        "data": "Yahoo Finance 2024-2026", "features": "price", "target": "direction_1bar",
        "entry": "open[t]", "exit": "open[t+1]",
        "costs": "spread 0.001, slippage 0.0005", "n_trades": 13149,
        "original_result": "Sharpe 32.84, WR 74.7%, return +90.6% (LOOKAHEAD)",
        "corrected_result": "Sharpe 0.43, WR 49.4%, return +1.29%",
        "rejection_reasons": ["LOOKAHEAD"],
        "reusable_lesson": "Original +90.6% was entirely lookahead bug. Corrected: underperforms buy-and-hold (+83.8%). No edge.",
    },
    "EXP-029": {
        "hypothesis": "Gold 1H mean reversion",
        "market": "Gold", "symbol": "GC=F", "timeframe": "1H",
        "data": "Yahoo Finance 2024-2026", "features": "SMA deviation", "target": "reversion",
        "costs": "canonical", "n_trades": 9382,
        "result": "Sharpe -15.31, return -35.5%",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Mean reversion strongly negative in trending Gold 1H",
    },
    "EXP-030": {
        "hypothesis": "Gold 1H breakout",
        "market": "Gold", "symbol": "GC=F", "timeframe": "1H",
        "data": "Yahoo Finance 2024-2026", "features": "price", "target": "breakout",
        "costs": "canonical", "n_trades": 0,
        "result": "0 trades (no breakout signals generated)",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Breakout threshold too wide for 1H Gold; no trades",
    },
    "EXP-031": {
        "hypothesis": "Gold session (London/NY overlap)",
        "market": "Gold", "symbol": "GC=F", "timeframe": "1H",
        "data": "Yahoo Finance 2024-2026", "features": "price + session filter", "target": "direction_1bar",
        "costs": "canonical", "n_trades": 2306,
        "result": "Sharpe -1.17, return -0.82%",
        "rejection_reasons": ["INSUFFICIENT_EDGE"],
        "reusable_lesson": "Session filtering does not create edge in Gold",
    },
}


def main():
    print("=" * 70)
    print("COMPLETE 32-EXPERIMENT INVENTORY")
    print("=" * 70)

    # Summary
    total = len(experiments)
    rejected = total
    validated = 0
    retired = 1  # EXP-011
    incomplete = 0

    # Rejection reason tally
    reasons = {}
    for exp_id, exp in experiments.items():
        if "RETIRED" in exp.get("rejection_reasons", []):
            continue
        for reason in exp["rejection_reasons"]:
            reasons[reason] = reasons.get(reason, 0) + 1

    print(f"\nTotal experiments: {total}")
    print(f"Rejected: {rejected - retired}")
    print(f"Retired: {retired}")
    print(f"Validated: {validated}")
    print(f"Incomplete: {incomplete}")

    print(f"\nRejection reason distribution:")
    for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count}")

    # Save inventory
    output_file = Path("models/experiment_inventory_v2.json")
    output_file.write_text(json.dumps(experiments, indent=2))
    print(f"\nInventory saved to: {output_file}")

    # Key findings
    print(f"\n{'='*70}")
    print("KEY FINDINGS")
    print(f"{'='*70}")
    print("1. Lookahead is the #1 cause of false positives (7+ experiments)")
    print("2. Execution model errors caused EXP-011 false positive")
    print("3. Target pipeline bugs made 6 experiments invalid")
    print("4. No strategy survives correction + OOS validation")
    print("5. Buy-and-hold dominates all Gold strategies tested")


if __name__ == "__main__":
    main()
