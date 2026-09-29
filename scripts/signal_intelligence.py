#!/usr/bin/env python3
"""Flux Signal Intelligence Orchestrator — ties all components together."""
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.signal_engine import load_model, scan_all_markets
from scripts.signal_lifecycle import register_signal, update_signal_status, get_signal
from scripts.signal_card import format_signal_card, format_tp_update, format_sl_update
from scripts.theoretical_monitor import monitor_all_active
from scripts.notification_throttle import can_notify, record_notification
from scripts.trader_notes import get_trader_note, format_trader_note
from scripts.daily_report import generate_daily_report, format_daily_report


def run_signal_cycle(chat_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Run one full signal intelligence cycle.
    
    1. Load model
    2. Scan markets
    3. Register signals
    4. Monitor active signals
    5. Return summary
    """
    models = load_model()
    if models is None:
        return {"ok": False, "error": "Model not found"}
    
    # Scan for new signals
    new_signals = scan_all_markets(models)
    
    # Register and publish new signals (deduplication handled by register_signal)
    published = []
    for signal in new_signals:
        sid = register_signal(signal)
        # Only update status if this is a new signal (not a duplicate)
        existing = get_signal(sid)
        if existing and existing.get("status") == "PREDICTED":
            update_signal_status(sid, "QUALIFIED")
        
        # Publish to Telegram if chat_id provided
        if chat_id and can_notify(f"signal_{sid}", min_interval=60):
            card = format_signal_card(signal)
            from scripts.telegram_bot_v2 import send_message
            send_message(chat_id, card)
            record_notification(f"signal_{sid}")
            published.append(sid)
    
    # Monitor active signals
    monitor_results = monitor_all_active()
    
    # Send TP/SL updates
    updates_sent = 0
    for result in monitor_results:
        sid = result["signal_id"]
        status = result["status"]
        
        if status.startswith("TP") and can_notify(f"tp_{sid}_{status}", min_interval=0):
            from scripts.telegram_bot_v2 import send_message
            signal = {"signal_id": sid}
            # Get full signal data
            from scripts.signal_lifecycle import get_signal
            full = get_signal(sid)
            if full:
                tp_level = int(status.replace("TP", "").replace("_HIT", ""))
                msg = format_tp_update(
                    full["symbol"], full["direction"],
                    tp_level, result.get("theoretical_r", 0),
                    full.get("regime", "N/A")
                )
                if chat_id:
                    send_message(chat_id, msg)
                record_notification(f"tp_{sid}_{status}")
                updates_sent += 1
        
        elif status == "SL_HIT" and can_notify(f"sl_{sid}", min_interval=0):
            from scripts.telegram_bot_v2 import send_message
            from scripts.signal_lifecycle import get_signal
            full = get_signal(sid)
            if full:
                msg = format_sl_update(
                    full["symbol"], full["direction"],
                    result.get("theoretical_r", -1.0)
                )
                if chat_id:
                    send_message(chat_id, msg)
                record_notification(f"sl_{sid}")
                updates_sent += 1
    
    return {
        "ok": True,
        "new_signals": len(new_signals),
        "published": len(published),
        "monitored": len(monitor_results),
        "updates_sent": updates_sent,
    }


def scan_and_register(models: dict) -> list:
    """Scan markets and register new signals. Returns list of signal dicts.
    
    Deduplication is handled by register_signal.
    """
    new_signals = scan_all_markets(models)
    registered = []
    for signal in new_signals:
        sid = register_signal(signal)
        existing = get_signal(sid)
        if existing and existing.get("status") == "PREDICTED":
            update_signal_status(sid, "QUALIFIED")
        registered.append(signal)
    return registered


def main():
    print("Flux Signal Intelligence Orchestrator")
    result = run_signal_cycle()
    print(f"Result: {result}")


if __name__ == "__main__":
    main()
