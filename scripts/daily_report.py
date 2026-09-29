#!/usr/bin/env python3
"""Flux Daily Report Generator — produces daily signal statistics."""
import sys
from pathlib import Path
from datetime import datetime, timezone, date
from typing import Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.signal_lifecycle import get_all_signals, get_signal_stats
from scripts.signal_card import format_daily_report


def generate_daily_report(target_date: str = None) -> Dict[str, Any]:
    """Generate daily report for a given date."""
    if target_date is None:
        target_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    
    all_signals = get_all_signals()
    stats = get_signal_stats()
    
    # Filter by date
    day_signals = [
        s for s in all_signals
        if s.get("created_at", "").startswith(target_date)
    ]
    
    total_predictions = len(day_signals)
    qualified = len([s for s in day_signals if s.get("status") != "REJECTED"])
    rejected = len([s for s in day_signals if s.get("status") == "REJECTED"])
    published = len([s for s in day_signals if s.get("status") not in ("REJECTED",)])
    
    # TP outcomes for the day
    tp_outcomes = {f"tp{i}": 0 for i in range(1, 6)}
    sl_count = 0
    expired_count = 0
    
    for s in day_signals:
        for hit in s.get("tp_hits", []):
            level = hit["tp_level"]
            if 1 <= level <= 5:
                tp_outcomes[f"tp{level}"] += 1
        if s.get("close_reason") == "SL":
            sl_count += 1
        if s.get("close_reason") == "EXPIRED":
            expired_count += 1
    
    closed = [s for s in day_signals if s.get("status") == "CLOSED"]
    active = [s for s in day_signals if s.get("status") not in ("CLOSED", "REJECTED", "EXPIRED")]
    
    r_values = [s.get("theoretical_r", 0) for s in closed]
    avg_r = sum(r_values) / len(r_values) if r_values else 0.0
    total_r = sum(r_values)
    
    win_count = len([r for r in r_values if r > 0])
    loss_count = len([r for r in r_values if r <= 0])
    win_rate = (win_count / len(r_values) * 100) if r_values else 0.0
    
    report_data = {
        "date": target_date,
        "total_predictions": total_predictions,
        "qualified_signals": qualified,
        "rejected_signals": rejected,
        "published_signals": published,
        "resolved": len(closed),
        "active": len(active),
        "tp1": tp_outcomes["tp1"],
        "tp2": tp_outcomes["tp2"],
        "tp3": tp_outcomes["tp3"],
        "tp4": tp_outcomes["tp4"],
        "tp5": tp_outcomes["tp5"],
        "sl": sl_count,
        "expired": expired_count,
        "total_r": total_r,
        "avg_r": avg_r,
        "win_rate": win_rate,
        "wins": win_count,
        "losses": loss_count,
    }
    
    return report_data


def main():
    report = generate_daily_report()
    print(format_daily_report(report))


if __name__ == "__main__":
    main()
