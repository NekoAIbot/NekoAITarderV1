#!/usr/bin/env python3
"""Flux Continuous Signal Orchestrator.

Runs continuous signal generation, publication, and monitoring.
Lightweight single-process runtime for Android/Termux.
"""
import os
import sys
import json
import time
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.signal_lifecycle import (
    get_active_signals,
    get_signal_stats,
    get_signal,
    register_signal,
    update_signal_status,
    record_tp_hit,
    close_signal,
)
from scripts.signal_engine import scan_all_markets, load_model
from scripts.signal_card import format_signal_card, format_signal_outcome, format_pre_signal
from scripts.theoretical_monitor import monitor_signal
from scripts.notification_throttle import can_notify


# ========================= Configuration =========================
SCAN_INTERVAL = int(os.getenv("FLUX_SCAN_INTERVAL", "300"))  # 5 minutes
MONITOR_INTERVAL = int(os.getenv("FLUX_MONITOR_INTERVAL", "60"))  # 1 minute
PRE_SIGNAL_DELAY = int(os.getenv("FLUX_PRE_SIGNAL_DELAY", "30"))  # 30 seconds
TELEGRAM_CHANNEL_ID = os.getenv("TELEGRAM_CHANNEL_ID", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

# ========================= Publication Tracking =========================
PUBLICATION_STATE_FILE = PROJECT_ROOT / "models" / "signal_publications.json"


def load_publications() -> dict:
    """Load publication tracking state."""
    if PUBLICATION_STATE_FILE.exists():
        return json.loads(PUBLICATION_STATE_FILE.read_text())
    return {}


def save_publications(state: dict):
    """Save publication tracking state."""
    PUBLICATION_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    PUBLICATION_STATE_FILE.write_text(json.dumps(state, indent=2, default=str))


def track_publication(signal_id: str, message_id: int, status: str = "published"):
    """Track a channel publication."""
    state = load_publications()
    state[signal_id] = {
        "message_id": message_id,
        "status": status,
        "published_at": datetime.now(timezone.utc).isoformat(),
        "attempts": state.get(signal_id, {}).get("attempts", 0) + 1,
    }
    save_publications(state)


def get_publication(signal_id: str) -> Optional[dict]:
    """Get publication info for a signal."""
    return load_publications().get(signal_id)


# ========================= Telegram Channel Publishing =========================
def send_to_channel(message: str, parse_mode: str = "HTML") -> Optional[int]:
    """Send message to the public channel. Returns message_id or None."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHANNEL_ID:
        return None
    
    try:
        import urllib.request
        import urllib.parse
        
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        data = urllib.parse.urlencode({
            "chat_id": TELEGRAM_CHANNEL_ID,
            "text": message,
            "parse_mode": parse_mode,
        }).encode()
        req = urllib.request.Request(url, data=data)
        resp = urllib.request.urlopen(req, timeout=15)
        result = json.loads(resp.read())
        if result.get("ok"):
            return result["result"]["message_id"]
        else:
            print(f"Channel publish failed: {result.get('description', 'unknown error')}")
            return None
    except Exception as e:
        print(f"Channel publish error: {e}")
        return None


def edit_channel_message(message_id: int, new_text: str, parse_mode: str = "HTML") -> bool:
    """Edit an existing channel message."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHANNEL_ID:
        return False
    
    try:
        import urllib.request
        import urllib.parse
        
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/editMessageText"
        data = urllib.parse.urlencode({
            "chat_id": TELEGRAM_CHANNEL_ID,
            "message_id": message_id,
            "text": new_text,
            "parse_mode": parse_mode,
        }).encode()
        req = urllib.request.Request(url, data=data)
        resp = urllib.request.urlopen(req, timeout=15)
        result = json.loads(resp.read())
        return result.get("ok", False)
    except Exception as e:
        print(f"Channel edit error: {e}")
        return False


# ========================= Continuous Pipeline =========================
def run_signal_scan(models: dict) -> List[str]:
    """Run one signal scan cycle with pre-signal → revalidation → confirmed publication."""
    from scripts.signal_intelligence import scan_and_register
    
    new_signals = scan_and_register(models)
    published = []
    
    for signal in new_signals:
        sid = signal.get("signal_id", "")
        if not sid:
            continue
        
        # Check if already published
        pub = get_publication(sid)
        if pub and pub.get("status") == "published":
            continue
        
        # Step 1: Pre-signal announcement
        pre_signal_msg = format_pre_signal(signal)
        pre_msg_id = send_to_channel(pre_signal_msg)
        if pre_msg_id:
            print(f"  Pre-signal published for {sid} (msg_id: {pre_msg_id})")
        
        # Step 2: Wait for revalidation period
        time.sleep(PRE_SIGNAL_DELAY)
        
        # Step 3: Revalidate — check if signal is still valid
        # Re-fetch the signal from store (it may have been updated by monitoring)
        current_signal = get_signal(sid)
        if not current_signal:
            print(f"  Signal {sid} no longer exists, skipping publication")
            continue
        
        # Check if signal is still active/qualified
        if current_signal.get("status") not in ("QUALIFIED", "PREDICTED", "MONITORING"):
            print(f"  Signal {sid} status is {current_signal.get('status')}, skipping publication")
            continue
        
        # Step 4: Publish confirmed signal
        card = format_signal_card(current_signal)
        message_id = send_to_channel(card)
        
        if message_id:
            track_publication(sid, message_id, "published")
            published.append(sid)
            print(f"  Confirmed signal {sid} published (msg_id: {message_id})")
        else:
            track_publication(sid, 0, "failed")
            print(f"  Failed to publish confirmed signal {sid}")
    
    return published


def run_monitor_cycle() -> List[dict]:
    """Run one monitoring cycle. Returns list of lifecycle updates."""
    active = get_active_signals()
    updates = []
    
    for signal in active:
        sid = signal.get("signal_id", "")
        result = monitor_signal(signal)
        status = result.get("status", "")
        
        if status.startswith("TP") and status.endswith("_HIT"):
            tp_level = int(status.replace("TP", "").replace("_HIT", ""))
            updates.append({"signal_id": sid, "event": "tp_hit", "level": tp_level})
            
            # Update channel message
            pub = get_publication(sid)
            if pub and pub.get("message_id"):
                updated_signal = get_signal(sid)
                if updated_signal:
                    new_card = format_signal_card(updated_signal)
                    edit_channel_message(pub["message_id"], new_card)
        
        elif status == "SL_HIT":
            updates.append({"signal_id": sid, "event": "sl_hit"})
            
            # Publish outcome to channel
            updated_signal = get_signal(sid)
            if updated_signal:
                outcome_msg = format_signal_outcome(updated_signal)
                send_to_channel(outcome_msg)
        
        elif status == "DATA_INTERRUPTED":
            updates.append({"signal_id": sid, "event": "data_interrupted"})
    
    return updates


def run_continuous():
    """Run the continuous signal pipeline."""
    print("=" * 60)
    print("Flux Continuous Signal Pipeline")
    print("=" * 60)
    print(f"Scan interval: {SCAN_INTERVAL}s")
    print(f"Monitor interval: {MONITOR_INTERVAL}s")
    print(f"Channel: {TELEGRAM_CHANNEL_ID or 'not configured'}")
    print()
    
    # Load models
    models = load_model()
    if not models:
        print("ERROR: Could not load models")
        return
    
    print(f"Loaded {len(models)} symbol models")
    
    last_scan = 0
    last_monitor = 0
    
    while True:
        now = time.time()
        
        # Signal scan
        if now - last_scan >= SCAN_INTERVAL:
            print(f"\n[{datetime.now(timezone.utc).isoformat()}] Running signal scan...")
            try:
                published = run_signal_scan(models)
                print(f"  Published {len(published)} new signals")
            except Exception as e:
                print(f"  Scan error: {e}")
            last_scan = now
        
        # Monitor cycle
        if now - last_monitor >= MONITOR_INTERVAL:
            try:
                updates = run_monitor_cycle()
                if updates:
                    print(f"  Lifecycle updates: {len(updates)}")
                    for u in updates:
                        print(f"    {u['signal_id']}: {u['event']}")
            except Exception as e:
                print(f"  Monitor error: {e}")
            last_monitor = now
        
        time.sleep(10)


if __name__ == "__main__":
    run_continuous()
