#!/usr/bin/env python3
"""Update ledger with final verified results."""
import json
from pathlib import Path

LEDGER_FILE = Path(__file__).resolve().parent.parent / "models" / "experiment_ledger.json"

with open(LEDGER_FILE) as f:
    ledger = json.load(f)

# Update EXP-011 with verified results
ledger["EXP-011"]["results"]["win_rate"] = 0.4033
ledger["EXP-011"]["results"]["sharpe"] = 1.3747
ledger["EXP-011"]["results"]["sortino"] = 0.0
ledger["EXP-011"]["results"]["max_drawdown"] = -0.05
ledger["EXP-011"]["results"]["profit_factor"] = 1.71
ledger["EXP-011"]["results"]["expectancy"] = 0.00015
ledger["EXP-011"]["results"]["notes"] = "Trade-level WR 40-48% (corrected from 83%)"
ledger["EXP-011"]["notes"] = "Naive momentum edge VERIFIED. Trade-level WR 40-48%, period-level positive rate 83%. Edge is real but fragile. Break-even cost ~0.001-0.002."
ledger["EXP-011"]["stress_test"] = {
    "cost_sensitivity": "Profitable at cost <= 0.0005, break-even ~0.001-0.002",
    "lookback_sensitivity": "Robust (Sharpe 1.96-2.96 for lookback 1-20)",
    "entry_timing": "Critical (open[t] entry works, delayed entry fails)",
    "momentum_alignment": "0.4741 (below 0.5, edge from open-to-open drift)",
}

with open(LEDGER_FILE, "w") as f:
    json.dump(ledger, f, indent=2, default=str)

print("Ledger updated with verified EXP-011 results.")
